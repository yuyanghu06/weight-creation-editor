"""Exercise the standalone controller service with disposable weights and an Isaac stand-in."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread, Timer
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from src.astra_loop.controller_runner import ControllerRunner, serve_controller
from src.astra_loop.records import checked_reference, durable_record, read_json, reference
from src.astra_loop.runner import RUNNER_PROTOCOL
from src.astra_loop.simulator.isaac.client import MailboxClient, UnknownReply, checked_reply
from src.astra_loop.simulator.isaac.worker import BenchmarkWorker, CONTROLLER_HALF_SPEED, OfficialBackend
from src.astra_loop.simulator.joint_targets import USD_JOINTS, measured_state
from src.astra_loop.simulator.scenes import load_scene


TEST_ARCHITECTURE = {
    "hidden_width": 1, "layer_count": 0, "head_count": 1,
    "head_width": 1, "feedforward_width": 1,
}
TARGETS = [.5, -.25, .125, .25, -.125, .375]
INITIAL_ANGLES = [.125, .25, -.25, -.125, .25, -.375]


class DisposableEmbeddings:
    identity = {"source": "disposable"}
    parameter_count = 0

    def __init__(self):
        self.instructions = []
        self.observations = []

    def encode_text(self, instruction):
        self.instructions.append(instruction)
        return torch.zeros((1, 1024), dtype=torch.float32)

    def encode_images(self, references):
        sources = tuple((item["source_camera"], checked_reference(item)) for item in references)
        self.observations.append(sources)
        return torch.zeros((1, 1024)), torch.ones((1, 1024))


class DisposableIsaac:
    """Return a state partway to the target on the first native step."""

    control_dt = 1 / 30

    def __init__(self):
        self.trial_id = None
        self.angles = list(INITIAL_ANGLES)
        self.targets = []
        self.first_move_partial_steps = 1
        self.partial_shoulder_change = 0.0
        self.recording = None
        self.stop_sources = []
        self.step_started = Event()
        self.step_may_finish = Event()
        self.step_may_finish.set()

    def info(self):
        return {"controller_half_speed_supported": True}

    def load_scene(self, scene, *, motion_profile=None):
        if motion_profile != CONTROLLER_HALF_SPEED:
            raise ValueError("Did not request the controller speed")
        self.trial_id = scene["episode"]["trial_id"]
        self.angles = list(INITIAL_ANGLES)
        self.targets.clear()
        result = self.observe()
        result["joint_velocity_caps"] = {
            name: {"native_rad_s": 2.0, "applied_rad_s": 1.0} for name in USD_JOINTS
        }
        return result

    def set_camera_recording(self, recording):
        self.recording = recording

    def observe(self):
        return {
            "state": measured_state(USD_JOINTS, self.angles, [0.] * 6, [(-2., 2.)] * 6),
            "images": {
                "overhead": np.full((12, 16, 3), 10 + len(self.targets), dtype=np.uint8),
                "wrist": np.full((12, 16, 3), 200 - len(self.targets), dtype=np.uint8),
            },
            "frame_timing": "current_explicit_step",
            "terminated": False, "truncated": False,
            "evaluator": {"trial_id": self.trial_id},
        }

    def step_absolute(self, targets):
        if not self.targets:
            self.step_started.set()
            if not self.step_may_finish.wait(timeout=5):
                raise RuntimeError("The test did not release the disposable worker")
        self.targets.append(list(targets))
        shoulder = .25 + (len(self.targets) - 1) * self.partial_shoulder_change
        self.angles = ([shoulder, *targets[1:]] if len(self.targets) <= self.first_move_partial_steps else list(targets))
        result = self.observe()
        if self.recording is not None:
            self.recording.capture(lambda: result["images"])
        return result

    def stop_snapshot(self, *, end_source):
        self.stop_sources.append(end_source)
        result = self.observe()
        result["evaluator"].update(end_source=end_source, official_success=False, objects_in_bin=2)
        return result


class FixtureClient:
    uncertain = False

    def __init__(self, worker):
        self.worker = worker
        self.calls = []

    def request(self, method, arguments=None):
        self.calls.append((method, deepcopy(arguments or {})))
        request_id = str(len(self.calls))
        return checked_reply(self.worker.dispatch(
            {"request_id": request_id, "method": method, "arguments": arguments or {}},
        ), request_id)


class ControllerRunnerTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        scene_path = Path(__file__).resolve().parents[1] / "docs/astra-trials/run-2/config/scenes/trial-11.json"
        self.scene = load_scene(reference(scene_path))
        self.runner_path = self.root / "runner"
        self.embeddings = DisposableEmbeddings()
        self.backend = DisposableIsaac()
        self.scenes = {11: self.scene}
        self.client = FixtureClient(BenchmarkWorker(self.backend, self.root / "worker", self.scenes))
        self.identity = {"session_id": "disposable-isaac"}
        self.runner = self.new_runner()
        self.request_number = 0
        self.addCleanup(self.stop_thread)
        unavailable = patch("src.astra_loop.simulator.isaac.recording.which", return_value=None)
        unavailable.start()
        self.addCleanup(unavailable.stop)

    def stop_thread(self):
        self.backend.step_may_finish.set()
        if self.runner.thread is not None and self.runner.thread.is_alive():
            self.runner.interrupt_for_shutdown()

    def new_runner(self, *, resume=False, identity=None):
        return ControllerRunner(
            self.embeddings, self.client, self.scenes, self.runner_path,
            device="cpu", simulator_identity=identity or self.identity,
            configuration_ref={"kind": "disposable-config"}, resume=resume,
        )

    def call(self, method, arguments=None, *, request_id=None):
        self.request_number += 1
        request_id = request_id or f"test-{self.request_number}"
        reply = self.runner.dispatch({"request_id": request_id, "method": method, "arguments": arguments or {}})
        return checked_reply(reply, request_id)

    def prepare_controller(self):
        shapes = self.call("architecture", {"architecture": TEST_ARCHITECTURE})["shapes"]
        weights = {name: torch.zeros(shape, dtype=torch.float32) for name, shape in shapes.items()}
        weights["output.bias"].copy_(torch.tensor([*TARGETS, -1., -.15]))
        # The mean of the four input rows contains one quarter of the shoulder angle.
        # Stopping triggers above .15 radians, which the first native step already exceeds.
        weights["joint_input.weight"][0, 0] = 1.
        weights["output.weight"][7, 0] = 4.
        path = self.root / "authored.safetensors"
        save_file(weights, str(path))
        return self.call("create_controller", {
            "version_id": "authored", "architecture": TEST_ARCHITECTURE, "weights_ref": reference(path),
        })

    def start_trial(self, run_id="trial-one", version_id="authored", **settings):
        arguments = {
            "run_id": run_id, "trial_id": 11, "version_id": version_id,
            "instruction": "Use this exact instruction.", "arrival_tolerance_radians": .001,
            **settings,
        }
        request_id = f"start-{run_id}"
        accepted = self.call("run_trial", arguments, request_id=request_id)
        self.assertEqual(self.call("run_trial", arguments, request_id=request_id), accepted)
        return accepted

    def finish_trial(self, run_id="trial-one"):
        self.runner.thread.join(timeout=10)
        self.assertFalse(self.runner.thread.is_alive(), "Disposable trial did not finish")
        result_read = self.call("read_result", {"run_id": run_id})
        outcome = result_read["outcome"]
        self.assertTrue(outcome["ok"], outcome)
        result = outcome["result"]
        self.assertEqual(result["run_id"], run_id)
        self.assertEqual(result["evaluator"]["objects_in_bin"], 2)
        self.assertEqual(read_json(checked_reference(result_read["record_ref"])), outcome)
        self.assertTrue(checked_reference(outcome["result_ref"]).is_file())
        return result

    def test_native_motion_waits_for_arrival_then_invokes_the_controller(self):
        authored = self.prepare_controller()
        accepted = self.start_trial()
        self.assertEqual(accepted["manifest_ref"], authored["manifest_ref"])
        result = self.finish_trial()
        self.assertEqual(result["end_source"], "controller_stop")
        self.assertEqual(self.backend.targets, [TARGETS, TARGETS])
        self.assertEqual(self.backend.stop_sources, ["controller_stop"])
        self.assertEqual(result["native_control_steps"], 2)
        self.assertEqual(result["decisions"], 2)
        self.assertEqual(result["model_identity"]["manifest_ref"], authored["manifest_ref"])
        self.assertEqual(result["last_available_observation"]["state"]["joints"][0]["position"], TARGETS[0])
        self.assertEqual(self.embeddings.instructions, ["Use this exact instruction."])
        self.assertEqual(len(self.embeddings.observations), 2)
        self.assertEqual([camera for camera, _ in self.embeddings.observations[-1]], ["overhead", "wrist"])

        decisions = [read_json(checked_reference(ref)) for ref in result["decision_refs"]]
        for expected, decision in zip((INITIAL_ANGLES, TARGETS), decisions, strict=True):
            saved = load_file(checked_reference(decision["input_ref"]))
            torch.testing.assert_close(saved["joint_angles"], torch.tensor(expected), rtol=0, atol=0)
            self.assertEqual(decision["text_ref"], result["text_ref"])
        self.assertEqual(result["camera_recording"]["frame_count"], 3)
        self.assertTrue(checked_reference(result["camera_recording"]["completion_ref"]).is_file())
        first_pair = checked_reference(result["camera_recording"]["start_ref"]).parent / "frames" / "00000000"
        self.assertTrue((first_pair / "scene.png").is_file())
        self.assertTrue((first_pair / "wrist.png").is_file())

    def test_opted_in_stall_gives_controller_the_latest_frames_and_angles(self):
        self.prepare_controller()
        self.backend.first_move_partial_steps = 2
        retreat = [.375, *TARGETS[1:]]
        policy = iter([torch.tensor([*TARGETS, -1., -1.]), torch.tensor([*retreat, -1., -1.]),
                       torch.tensor([*retreat, -1., 1.])])
        with patch.object(self.runner.store, "materialize", return_value=lambda *_: next(policy)):
            admission = self.start_trial(allow_stall_recovery=True)
            result = self.finish_trial()

        self.assertTrue(admission["allow_stall_recovery"])
        self.assertTrue(result["allow_stall_recovery"])
        self.assertEqual(self.backend.targets, [TARGETS, TARGETS, retreat])
        self.assertEqual(result["end_source"], "controller_stop")
        event, = result["stall_events"]
        self.assertEqual(read_json(checked_reference(event["ref"])),
                         {key: value for key, value in event.items() if key != "ref"})
        self.assertEqual((event["decision"], event["after_native_steps"]), (1, 2))
        self.assertEqual(event["measured_joint_angles_radians"], [.25, *TARGETS[1:]])
        self.assertEqual(event["stall_tolerance_radians"], 0.0)
        self.assertEqual(event["absolute_joint_changes_radians"], [0.0] * 6)
        self.assertEqual(event["absolute_targets_radians"], TARGETS)
        self.assertEqual(event["absolute_joint_errors_radians"], [.25, 0, 0, 0, 0, 0])
        previous, latest = [read_json(checked_reference(ref)) for ref in event["simulator_reply_refs"]]
        self.assertEqual([step["method"] for step in (previous, latest)], ["step_absolute", "step_absolute"])
        self.assertEqual([step["arguments"]["targets"] for step in (previous, latest)], [TARGETS, TARGETS])
        first, recovery, _ = [read_json(checked_reference(ref)) for ref in result["decision_refs"]]
        self.assertEqual(recovery["simulator_reply_ref"], event["simulator_reply_refs"][1])
        self.assertGreater(recovery["observation_turn"], first["observation_turn"])
        saved = load_file(checked_reference(recovery["input_ref"]))
        torch.testing.assert_close(saved["joint_angles"], torch.tensor([.25, *TARGETS[1:]]), rtol=0, atol=0)
        self.assertEqual(self.embeddings.observations[1], tuple(
            (frame["source_camera"], checked_reference(frame)) for frame in latest["reply"]["observation"]["image_refs"]))

    def test_stall_tolerance_accepts_small_jitter_only_when_selected(self):
        self.prepare_controller()
        self.backend.first_move_partial_steps = 2
        cases = ((.000026, .00003, 2), (.000031, .00003, 3), (.000026, None, 3))
        for index, (change, setting, expected_steps) in enumerate(cases):
            with self.subTest(change=change, tolerance=setting):
                self.backend.partial_shoulder_change = change
                options = {"stall_tolerance_radians": setting} if setting is not None else {}
                run_id = f"tolerance-{index}"
                admission = self.start_trial(run_id, allow_stall_recovery=True, **options)
                result = self.finish_trial(run_id)
                self.assertEqual(admission["stall_tolerance_radians"], setting or 0.0)
                self.assertEqual(result["stall_tolerance_radians"], setting or 0.0)
                self.assertEqual(result["native_control_steps"], expected_steps)
                self.assertEqual(result["decisions"], 2)
                if expected_steps == 2:
                    event, = result["stall_events"]
                    self.assertEqual(event["stall_tolerance_radians"], setting)
                    self.assertAlmostEqual(event["absolute_joint_changes_radians"][0], change, places=10)
                    self.assertEqual(event["absolute_joint_changes_radians"][1:], [0.0] * 5)
                    decision = read_json(checked_reference(result["decision_refs"][1]))
                    self.assertEqual(decision["simulator_reply_ref"], event["simulator_reply_refs"][-1])
                else:
                    self.assertEqual(result["stall_events"], [])

    def test_stall_recovery_is_off_by_default(self):
        self.prepare_controller()
        self.backend.first_move_partial_steps = 2
        admission = self.start_trial()
        result = self.finish_trial()
        self.assertFalse(admission["allow_stall_recovery"])
        self.assertFalse(result["allow_stall_recovery"])
        self.assertEqual(result["stall_events"], [])
        self.assertEqual(self.backend.targets, [TARGETS] * 3)

    def test_stall_recovery_rejects_non_boolean_values_before_movement(self):
        for value in (1, "true", None):
            with self.subTest(value=value), self.assertRaisesRegex(RuntimeError, "must be a JSON boolean"):
                self.call("run_trial", {"run_id": "bad", "trial_id": 11, "instruction": "Run the saved scene.",
                          "arrival_tolerance_radians": .01, "allow_stall_recovery": value})
        self.assertEqual(self.client.calls, [])
        self.assertFalse((self.runner_path / "trials" / "bad").exists())

    def test_stall_tolerance_requires_a_finite_nonnegative_number_and_recovery(self):
        arguments = {"run_id": "bad", "trial_id": 11, "instruction": "Run the saved scene.",
                     "arrival_tolerance_radians": .01}
        for value in (-0.01, float("nan"), float("inf"), "0.00003"):
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                self.call("run_trial", {**arguments, "allow_stall_recovery": True, "stall_tolerance_radians": value})
        with self.assertRaisesRegex(RuntimeError, "requires allow_stall_recovery"):
            self.call("run_trial", {**arguments, "stall_tolerance_radians": .00003})
        self.assertEqual(self.client.calls, [])
        self.assertFalse((self.runner_path / "trials" / "bad").exists())

    def test_live_skip_waits_for_pending_move_then_refreshes_observation(self):
        self.prepare_controller()
        self.backend.step_may_finish.clear()
        self.start_trial()
        self.assertTrue(self.backend.step_started.wait(timeout=5))
        self.call("skip_turn", {"run_id": "trial-one", "issuer": "Astra fixture"}, request_id="_skip")
        self.backend.step_may_finish.set()
        result = self.finish_trial()

        self.assertEqual(self.backend.targets, [TARGETS, TARGETS])
        self.assertEqual(result["end_source"], "controller_stop")
        skip, = result["interventions"]
        self.assertEqual(skip["issuer"], "Astra fixture")
        self.assertEqual(skip["request_id"], "_skip")
        self.assertEqual(skip["outcome"], "skipped_and_observed")
        self.assertEqual(skip["after_native_steps"], 2)
        self.assertEqual([method for method, _ in self.client.calls],
                         ["load_scene", "step_absolute", "step_absolute", "observe", "stop_snapshot",
                          "finalize_camera_recording"])

    def test_live_stop_ends_pending_motion_at_the_next_confirmed_step(self):
        self.prepare_controller()
        self.backend.step_may_finish.clear()
        self.start_trial()
        self.assertTrue(self.backend.step_started.wait(timeout=5))
        self.call("stop_trial", {"run_id": "trial-one", "issuer": "Astra fixture"}, request_id="stop")
        self.backend.step_may_finish.set()
        result = self.finish_trial()

        self.assertEqual(self.backend.targets, [TARGETS])
        self.assertEqual(result["end_source"], "astra_stop")
        self.assertEqual(result["decisions"], 1)
        stop, = result["interventions"]
        self.assertEqual(stop["after_native_steps"], 1)
        self.assertEqual(stop["outcome"], "stopped_and_scored")
        self.assertEqual(stop["request_id"], "stop")

    def test_weight_edits_are_immutable_and_persist_across_restart(self):
        first = self.prepare_controller()
        edit = self.call("edit_controller", {
            "version_id": "edited", "base_version_id": "authored",
            "entries": [{"tensor": "output.bias", "index": [0], "value": .375}],
        })
        self.assertNotEqual(first["weights_ref"]["sha256"], edit["weights_ref"]["sha256"])
        self.call("select_controller", {"version_id": "edited"})

        self.runner = self.new_runner(resume=True)
        first_output = load_file(checked_reference(first["weights_ref"]))["output.bias"]
        self.assertEqual(first_output[0].item(), .5)
        entries = self.call("read_weights", {"locations": [{"tensor": "output.bias", "index": [0]}]})["entries"]
        self.assertEqual(entries[0]["value"], .375)
        self.assertEqual(self.call("inspect_controller")["manifest_ref"], edit["manifest_ref"])

    def test_resume_accepts_repacked_encoder_with_identical_contents(self):
        self.runner_path = self.root / "indexed-study"
        archived = {
            "snapshot": "original",
            "configuration": {"path": "original/config.json", "sha256": "configuration"},
            "index": {"path": "original/index.json", "sha256": "original-index"},
            "processor_files": {"tokenizer.json": {"path": "original/tokenizer.json", "sha256": "tokenizer"}},
            "retained_weights_sha256": "retained-tensors",
            "device": "cpu",
        }
        self.embeddings.identity = archived
        self.new_runner()
        relocated = deepcopy(archived)
        relocated["snapshot"] = "relocated"
        relocated["configuration"]["path"] = "relocated/config.json"
        relocated["index"] = None
        relocated["processor_files"]["tokenizer.json"]["path"] = "relocated/tokenizer.json"
        self.embeddings.identity = relocated
        self.new_runner(resume=True)
        self.assertEqual(read_json(self.runner_path / "study.json")["embeddings"], archived)

        for field, section in (("retained_weights_sha256", ()), ("sha256", ("configuration",)),
                               ("sha256", ("processor_files", "tokenizer.json")), ("device", ())):
            with self.subTest(field=field, section=section):
                changed = deepcopy(relocated)
                target = changed
                for key in section:
                    target = target[key]
                target[field] = "different"
                self.embeddings.identity = changed
                with self.assertRaisesRegex(ValueError, "same study config, encoder contents and saved scenes"):
                    self.new_runner(resume=True)

    def test_half_speed_uses_original_six_joint_limits_and_restores_legacy_speed(self):
        backend = OfficialBackend.__new__(OfficialBackend)
        backend.joint_ids = [4, 0, 6, 2, 5, 1]
        limits = torch.tensor([[2., 3., 4., 5., 6., 7., 8.]], dtype=torch.float32)
        original = limits.clone()
        applied = []

        def write(values, *, joint_ids):
            applied.append(values.clone())
            limits[:, joint_ids] = values

        robot = SimpleNamespace(
            data=SimpleNamespace(joint_vel_limits=limits), write_joint_velocity_limit_to_sim=write,
        )
        self.assertIsNone(backend._apply_motion_profile(robot, None))
        self.assertEqual(applied, [])
        caps = backend._apply_motion_profile(robot, CONTROLLER_HALF_SPEED)
        self.assertEqual(caps["shoulder_pan"], {"native_radians_per_second": 6., "applied_radians_per_second": 3.})
        self.assertEqual(limits[0, 3].item(), original[0, 3].item())

        self.assertEqual(backend._apply_motion_profile(robot, CONTROLLER_HALF_SPEED), caps)
        torch.testing.assert_close(applied[0], applied[1], rtol=0, atol=0)
        self.assertIsNone(backend._apply_motion_profile(robot, None))
        torch.testing.assert_close(limits, original, rtol=0, atol=0)

    def test_unknown_motion_blocks_same_worker_resume_and_does_not_replay(self):
        self.prepare_controller()
        request = self.client.request

        def disconnect_on_step(method, arguments=None):
            if method == "step_absolute" and self.backend.targets:
                self.client.uncertain = True
                raise UnknownReply("Disposable transport lost the step response")
            return request(method, arguments)

        with patch.object(self.client, "request", side_effect=disconnect_on_step):
            self.start_trial(allow_stall_recovery=True)
            self.runner.thread.join(timeout=10)
            self.assertFalse(self.runner.thread.is_alive())
        outcome = self.call("read_result", {"run_id": "trial-one"})["outcome"]
        self.assertFalse(outcome["ok"])
        self.assertTrue(outcome["simulator_state_unknown"])
        self.assertEqual(outcome["result"]["decisions"], 1)
        self.assertEqual(outcome["result"]["stall_events"], [])
        self.assertIsNone(outcome["result"]["evaluator"].get("official_success"))
        self.assertTrue(checked_reference(outcome["result"]["camera_recording"]["start_ref"]).is_file())

        with self.assertRaisesRegex(ValueError, "different verified simulator session"):
            self.new_runner(resume=True)
        calls = list(self.client.calls)
        self.runner = self.new_runner(resume=True, identity={"session_id": "different-isaac"})
        self.assertEqual(self.call("read_result", {"run_id": "trial-one"})["outcome"], outcome)
        self.assertEqual(self.client.calls, calls)

    def test_model_stop_movement_has_priority_when_both_stop_flags_are_active(self):
        self.prepare_controller()
        self.call("edit_controller", {
            "version_id": "both-stops", "base_version_id": "authored",
            "entries": [
                {"tensor": "output.bias", "index": [6], "value": .125},
                {"tensor": "output.bias", "index": [7], "value": .125},
            ],
        })
        self.start_trial(version_id="both-stops")
        result = self.finish_trial()
        self.assertEqual(result["end_source"], "controller_stop")
        self.assertEqual(result["decisions"], 1)
        self.assertEqual(self.backend.targets, [])
        self.assertEqual([method for method, _ in self.client.calls],
                         ["load_scene", "stop_snapshot", "finalize_camera_recording"])

    def test_file_mailbox_exposes_controller_mode_and_audits_request_replay(self):
        ready = Event()
        original = __import__("src.astra_loop.controller_runner", fromlist=["durable_record"]).durable_record

        def capture_ready(path, data):
            original(path, data)
            if path.name == "ready.json":
                ready.set()

        with patch("src.astra_loop.controller_runner.durable_record", side_effect=capture_ready):
            service = Thread(target=serve_controller, args=(self.runner, RUNNER_PROTOCOL), daemon=True)
            service.start()
            try:
                self.assertTrue(ready.wait(timeout=5))
                timed_out = Event()
                timer = Timer(5, timed_out.set)
                timer.start()
                try:
                    with MailboxClient(self.runner_path, protocol=RUNNER_PROTOCOL, stop_event=timed_out) as client:
                        self.assertEqual(client.ready["mode"], "controller")
                        first = client.request("status", request_id="_probe")
                        self.assertEqual(first, client.request("status", request_id="_probe"))
                        self.assertEqual(first, client.request("status", request_id="-probe"))
                        self.assertIn("create_controller", first["operations"])

                        pending = self.runner_path / "requests"
                        broken = pending / "0-malformed.pending"
                        broken.write_text("{", encoding="utf-8")
                        broken.rename(pending / "0-malformed.json")
                        durable_record(pending / "1-mismatch.json",
                                       {"request_id": "other-id", "method": "close", "arguments": {}})

                        nonfinite = pending / "2-nonfinite.pending"
                        nonfinite.write_text(
                            '{"request_id":"2-nonfinite","method":"close","arguments":{"value":NaN}}',
                            encoding="utf-8",
                        )
                        nonfinite.rename(pending / "2-nonfinite.json")

                        self.assertEqual(first, client.request("status", request_id="status-after-errors"))
                        for request_id in ("0-malformed", "1-mismatch", "2-nonfinite"):
                            error = read_json(self.runner_path / "replies" / f"{request_id}.json")
                            self.assertEqual(error["request_id"], request_id)
                            self.assertFalse(error["ok"])
                        self.assertEqual(client.request("close", request_id="close"), {"closed": True})
                finally:
                    timer.cancel()
            finally:
                self.runner.closed = True
                service.join(timeout=5)
                self.assertFalse(service.is_alive())


if __name__ == "__main__":
    unittest.main()
