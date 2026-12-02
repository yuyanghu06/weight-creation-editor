"""Real Run2 worker/backend logic with disposable official-environment stand-ins."""
import ast
from copy import deepcopy
from dataclasses import dataclass
import io
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from test_benchmark_contract import HERE, EXPECTED_IDS, official_source, runtime
import test_benchmark_contract as fixture_helpers


def frames(sequence=0):
    overhead = np.empty((480, 640, 3), dtype=np.uint8)
    wrist = np.empty_like(overhead)
    overhead[:] = [251, 7, 99]
    wrist[:] = [3, 127, 249]
    overhead[-1, -1] = [sequence % 256, 2, 4]
    wrist[-1, -1] = [8, sequence % 256, 10]
    return {"overhead": overhead, "wrist": wrist}


class FakeOfficialBackend:
    """Deterministic measured outputs, not a robot or geometry simulator."""
    def __init__(self, contract):
        self.contract = contract
        self.calls = []
        self.state = contract.measured_state(*fixture_helpers.ContractTests.joint_arrays())
        self.sequence, self.trial = 0, None
        self.step_failure = False
        self.terminal = False

    def info(self):
        self.calls.append(("info",))
        return {"fake_official_backend": True}

    def raw(self):
        return {"state": deepcopy(self.state), "images": frames(self.sequence),
            "frame_timing": "current_explicit_step", "terminated": False, "truncated": False,
            "evaluator": {"trial_id": self.trial, "objects_in_bin": 2, "object_count": 4,
                          "private_scene_positions": "SECRET_SCENE", "solver_debug": "SECRET_DEBUG"}}

    def reset(self, trial):
        self.calls.append(("reset", trial))
        self.sequence += 1
        self.trial = trial
        return self.raw()

    def observe(self):
        self.calls.append(("observe",))
        return self.raw()

    def step_absolute(self, targets):
        self.calls.append(("step_absolute", list(targets)))
        if self.step_failure:
            raise ConnectionError("The fake official step consumed a command, then lost its outcome")
        if self.terminal:
            raw = self.raw()
            raw.update(terminated=True, frame_timing="pre_terminal_step")
            raw["evaluator"].update(objects_in_bin=4, official_success=True,
                score_source="cached_pre_autoreset_bin_progress", terminal_frames_available=False)
            self.state["joints"][0]["position"] = -2.5  # different post-autoreset scene
            self.sequence += 100
            return raw
        for joint, target in zip(self.state["joints"], targets):
            joint["position"] = float(target)
        self.sequence += 1
        return self.raw()

    def stop_snapshot(self, *, end_source="qwen_stop", model_stop_reason=None):
        self.calls.append(("stop_snapshot",))
        raw = self.raw()
        raw["evaluator"].update(end_source=end_source, official_success=False, objects_in_bin=4,
                               score_source="current_official_diagnostics")
        if model_stop_reason is not None:
            raw["evaluator"]["model_stop_reason"] = model_stop_reason
        return raw

    def close(self):
        self.calls.append(("close",))


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="run2-worker-fixture-", dir=HERE)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.contract, self.module = runtime("benchmark_contract"), runtime("isaac_worker")
        source = official_source()
        self.trials = self.contract.load_trials(source / "tasks/val_set.jsonl", source / "tasks/layouts/val_set_layouts.jsonl")
        self.backend = FakeOfficialBackend(self.contract)
        self.worker = self.module.BenchmarkWorker(self.backend, self.root / "worker", self.trials)
        for target in ("socket.socket", "subprocess.Popen", "subprocess.run"):
            guard = patch(target, side_effect=AssertionError("No network/process in Run2 worker fixtures"))
            guard.start()
            self.addCleanup(guard.stop)

    def invoke(self, name, method, arguments=None):
        return self.worker.dispatch({"request_id": name, "method": method, "arguments": arguments or {}})

    def test_reset_restores_exact_trial_identity_and_fresh_images_with_truthful_overhead_alias(self):
        for trial in EXPECTED_IDS:
            reply = self.invoke("reset-" + str(trial), "reset", {"trial_id": trial})
            self.assertTrue(reply["ok"], reply)
            result = reply["result"]
            self.assertEqual(result["reset_identity"], self.trials[trial])
            observation = result["observation"]
            self.assertEqual(observation["camera_mapping"], {"front": "overhead", "wrist": "wrist"})
            self.assertEqual([ref["camera"] for ref in observation["image_refs"]], ["front", "wrist"])
            self.assertEqual([ref["source_camera"] for ref in observation["image_refs"]], ["overhead", "wrist"])
            expected = frames(self.backend.sequence)
            for ref in observation["image_refs"]:
                decoded = np.asarray(Image.open(ref["path"]))
                self.assertEqual(decoded.shape, (480, 640, 3))
                self.assertTrue(np.array_equal(decoded, expected[ref["source_camera"]]))
                self.assertEqual(self.contract.digest(ref["path"]), ref["sha256"])
        self.assertEqual([call[1] for call in self.backend.calls if call[0] == "reset"], list(EXPECTED_IDS))
        self.assertEqual(self.worker.turn_id, 5)
        self.assertEqual(len(list((self.worker.directory / "observations").glob("*/observation.json"))), 5)

    def test_valid_absolute_command_is_dispatched_unchanged_and_duplicate_never_steps_again(self):
        self.invoke("reset", "reset", {"trial_id": 11})
        targets = [1., .7, -.4, -.8, -.6, .3]  # .5rad pan change: deliberately above15degrees
        request = {"request_id": "move-once", "method": "step_absolute", "arguments": {"targets": targets}}
        reply = self.worker.dispatch(request)
        self.assertTrue(reply["ok"], reply)
        self.assertEqual(self.worker.dispatch(deepcopy(request)), reply)
        steps = [call for call in self.backend.calls if call[0] == "step_absolute"]
        self.assertEqual(steps, [("step_absolute", targets)])
        self.assertEqual(reply["result"]["feedback"]["arguments"]["absolute_targets_radians"], targets)
        self.assertEqual(reply["result"]["observation"]["state"]["joints"][0]["position"], 1.)
        changed = deepcopy(request)
        changed["arguments"]["targets"][0] = .9
        with self.assertRaises(ValueError):
            self.worker.dispatch(changed)
        self.assertEqual(len([call for call in self.backend.calls if call[0] == "step_absolute"]), 1)

    def test_invalid_native_target_is_never_dispatched_or_clipped(self):
        self.invoke("reset", "reset", {"trial_id": 11})
        reply = self.invoke("invalid", "step_absolute", {"targets": [.5, .7, -.4, -.8, -.6, .6]})
        self.assertFalse(reply["ok"])
        self.assertEqual([call for call in self.backend.calls if call[0] == "step_absolute"], [])

    def test_uncertain_step_is_cached_and_different_request_cannot_replay_it(self):
        self.invoke("reset", "reset", {"trial_id": 11})
        self.backend.step_failure = True
        request = {"request_id": "unknown", "method": "step_absolute", "arguments": {"targets": [.6, .7, -.4, -.8, -.6, .3]}}
        reply = self.worker.dispatch(request)
        self.assertFalse(reply["ok"])
        self.assertTrue(reply["error"]["execution_may_be_unknown"])
        self.assertEqual(self.worker.dispatch(request), reply)
        another = deepcopy(request)
        another["request_id"] = "new-id-same-unknown-command"
        self.assertFalse(self.worker.dispatch(another)["ok"])
        self.assertEqual(len([call for call in self.backend.calls if call[0] == "step_absolute"]), 1)

    def test_reset_that_mutates_then_loses_outcome_is_unknown_and_cannot_continue_old_pose(self):
        self.invoke("initial", "reset", {"trial_id": 11})
        original_reset = self.backend.reset
        def mutates_then_fails(trial):
            original_reset(trial)
            self.backend.state["joints"][0]["position"] = -1.7
            raise ConnectionError("Fixture reset moved the scene then lost its outcome")
        self.backend.reset = mutates_then_fails
        request = {"request_id": "failed-reset", "method": "reset", "arguments": {"trial_id": 12}}
        reply = self.worker.dispatch(request)
        self.assertFalse(reply["ok"])
        self.assertTrue(reply["error"]["execution_may_be_unknown"])
        self.assertFalse(self.worker.active)
        self.assertEqual(self.worker.dispatch(request), reply)
        self.assertEqual(len([call for call in self.backend.calls if call[0] == "reset"]), 2)
        self.assertFalse(self.invoke("no-old-pose", "step_absolute", {"targets": [.5, .7, -.4, -.8, -.6, .3]})["ok"])
        self.assertEqual([call for call in self.backend.calls if call[0] == "step_absolute"], [])

    def test_terminal_evaluator_score_is_separate_and_frames_are_honestly_pre_terminal(self):
        initial = self.invoke("reset", "reset", {"trial_id": 57})["result"]["observation"]
        self.backend.terminal = True
        result = self.invoke("terminal", "step_absolute", {"targets": [.5, .7, -.4, -.8, -.6, .3]})["result"]
        self.assertTrue(result["terminated"])
        self.assertEqual(result["evaluator"]["objects_in_bin"], 4)
        self.assertEqual(result["evaluator"]["score_source"], "cached_pre_autoreset_bin_progress")
        self.assertFalse(result["evaluator"]["terminal_frames_available"])
        self.assertEqual(result["observation"]["frame_timing"], "pre_terminal_step")
        self.assertEqual(result["observation"]["state"]["joints"][0]["position"], initial["state"]["joints"][0]["position"])
        self.assertNotEqual(self.backend.state["joints"][0]["position"], result["observation"]["state"]["joints"][0]["position"])
        projected = self.contract.model_projection(result)
        self.assertNotIn("evaluator", projected)
        self.assertNotIn("SECRET", json.dumps(projected))
        self.assertNotIn("objects_in_bin", json.dumps(projected))
        self.assertFalse(self.invoke("after-terminal", "step_absolute", {"targets": [.5, .7, -.4, -.8, -.6, .3]})["ok"])

    def test_early_qwen_stop_does_not_claim_unconfirmed_official_success(self):
        self.invoke("reset", "reset", {"trial_id": 59})
        result = self.invoke("qwen-stop", "stop_snapshot")["result"]
        self.assertEqual(result["feedback"]["tool"], "stop_movement")
        self.assertEqual(result["evaluator"]["objects_in_bin"], 4)
        self.assertFalse(result["evaluator"]["official_success"])
        self.assertEqual(result["evaluator"]["end_source"], "qwen_stop")
        self.assertEqual([call for call in self.backend.calls if call[0] == "step_absolute"], [])
        self.assertFalse(self.worker.active)

    def test_operator_cancel_unknown_and_invented_reasons_cannot_request_clean_failure_score(self):
        self.invoke("reset", "reset", {"trial_id": 11})
        before = len(self.backend.calls)
        for reason in ("", "cancelled", "operator_stopped", "unknown", "network_error", "action_marker"):
            with self.subTest(reason=reason):
                reply = self.invoke("forged-" + reason, "stop_snapshot", {"end_source": "model_no_action", "model_stop_reason": reason})
                self.assertFalse(reply["ok"])
                direct = self.module.OfficialBackend.__new__(self.module.OfficialBackend)
                with self.assertRaises(ValueError):
                    direct.stop_snapshot(end_source="model_no_action", model_stop_reason=reason)
        self.assertEqual(len(self.backend.calls), before)
        self.assertTrue(self.worker.active)

    def test_known_eos_or_format_failure_score_preserves_reason_and_does_not_step(self):
        for reason in ("eos", "invalid_reasoning_format"):
            self.invoke("reset-" + reason, "reset", {"trial_id": 11})
            reply = self.invoke("known-" + reason, "stop_snapshot", {"end_source": "model_no_action", "model_stop_reason": reason})
            self.assertTrue(reply["ok"], reply)
            result = reply["result"]
            self.assertEqual(result["feedback"]["tool"], "model_failure_snapshot")
            self.assertEqual(result["evaluator"]["end_source"], "model_no_action")
            self.assertEqual(result["evaluator"]["model_stop_reason"], reason)
            self.assertEqual(result["evaluator"]["score_source"], "current_official_diagnostics")
            self.assertFalse(result["evaluator"]["official_success"])
        self.assertFalse(any(call[0] == "step_absolute" for call in self.backend.calls))

    def test_stdio_reply_channel_contains_tagged_json_while_simulator_prints_go_to_stderr(self):
        original = self.backend.info
        def noisy_info():
            print("DISPOSABLE_SIMULATOR_DIAGNOSTIC")
            return original()
        self.backend.info = noisy_info
        requests = [json.dumps({"request_id": "info", "method": "info", "arguments": {}}),
                    json.dumps({"request_id": "close", "method": "close", "arguments": {}})]
        writer, stderr = io.StringIO(), io.StringIO()
        with patch.object(sys, "stderr", stderr):
            self.module.serve(self.worker, io.StringIO("\n".join(requests) + "\n"), writer)
        lines = writer.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(line.startswith(self.contract.PROTOCOL_TAG) for line in lines))
        self.assertEqual([json.loads(line[len(self.contract.PROTOCOL_TAG):])["request_id"] for line in lines], ["info", "close"])
        self.assertIn("DISPOSABLE_SIMULATOR_DIAGNOSTIC", stderr.getvalue())
        self.assertNotIn("DISPOSABLE_SIMULATOR_DIAGNOSTIC", writer.getvalue())

    def test_reset_parameters_match_safely_extracted_official_helper_with_pool_remapping(self):
        path = official_source() / "integrations/lerobot/lerobot_env_so101_bench/sim_server.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        node = next(item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == "_reset_params")
        namespace = {}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
        official = namespace["_reset_params"]
        class Episode:
            task_family = "bin"
            objects = ["red lego", "black camera", "blue sponge", "grey remote"]
            target_object_id = 2
            referent_object_ids = [0, 3]
            def reset_payload(self):
                return {"instruction": "Place each object in the plastic bin", "target_object_id": 2,
                        "referent_object_ids": [0, 3], "active_object_ids": [0, 1, 2, 3]}
        episode = Episode()
        layout = deepcopy(self.trials[57]["layout"])
        original = deepcopy(layout)
        pool = ["other_object", "blue sponge", "red lego", "grey remote", "black camera"]
        assets = ["object_" + str(i + 1) for i in range(len(pool))]
        actual = self.module.reset_parameters(episode, layout, pool, assets)
        expected = official(episode, deepcopy(layout), pool, assets)
        self.assertEqual(actual, expected)
        self.assertEqual(actual["fixed_active_object_ids"], (2, 4, 1, 3))
        self.assertEqual(actual["episode_spec"]["target_object_id"], 1)
        self.assertEqual(actual["episode_spec"]["referent_object_ids"], [2, 3])
        self.assertEqual(layout, original)


@dataclass
class Diagnostic:
    inside: int = 4
    total: int = 4
    evidence: str = "PRIVATE_CACHED_PRE_RESET_DIAGNOSTIC"
    @property
    def bin_progress(self):
        return self.inside, self.total


class OfficialBackendTerminalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)

    def backend(self, *, cached=True, success=True):
        import torch
        module, contract = runtime("isaac_worker"), runtime("benchmark_contract")
        backend = object.__new__(module.OfficialBackend)
        names, positions, velocities, bounds = fixture_helpers.ContractTests.joint_arrays()
        data = NS(joint_pos=torch.tensor([positions]), joint_vel=torch.tensor([velocities]),
                  joint_pos_limits=torch.tensor([bounds]), joint_vel_limits=torch.tensor([[3.] * len(names)]))
        robot = NS(joint_names=names, data=data)
        backend.unwrapped = NS(device=torch.device("cpu"), scene={"robot": robot},
            _so101_postmortem_failure_diagnostics=[Diagnostic()] if cached else None,
            _so101_failure_reasons=["none" if success else "confirmed_failure"])
        backend.obs = {"visual": {"rgb_" + name: torch.tensor(value).unsqueeze(0) for name, value in frames(5).items()}}
        backend.done, backend.last, backend.trial_id = False, None, 102
        actions = []
        class Env:
            def step(self, action):
                actions.append(action.clone())
                # The scene now belongs to the automatic reset, not the result
                # that just terminated. The cached terminal count stays4/4.
                data.joint_pos = torch.zeros_like(data.joint_pos)
                reset = {"visual": {"rgb_" + name: torch.tensor(value).unsqueeze(0) for name, value in frames(200).items()}}
                return reset, torch.tensor([1. if success else 0.]), torch.tensor([True]), torch.tensor([False]), {
                    "log": {"Episode_Termination/success": 1. if success else 0.}}
        backend.env = Env()
        return backend, actions

    def test_actual_official_backend_uses_cached_terminal_score_and_preserves_pre_step_frames(self):
        backend, actions = self.backend()
        before = backend.observe()
        result = backend.step_absolute([.5, .7, -.4, -.8, -.6, .3])
        self.assertEqual(len(actions), 1)
        self.assertEqual(result["evaluator"]["objects_in_bin"], 4)
        self.assertEqual(result["evaluator"]["object_count"], 4)
        self.assertTrue(result["evaluator"]["official_success"])
        self.assertEqual(result["evaluator"]["score_source"], "cached_pre_autoreset_bin_progress")
        self.assertEqual(result["state"], before["state"])
        self.assertEqual(result["frame_timing"], "pre_terminal_step")
        self.assertFalse(result["evaluator"]["terminal_frames_available"])
        self.assertTrue(np.array_equal(result["images"]["overhead"], before["images"]["overhead"]))
        self.assertFalse(np.array_equal(result["images"]["overhead"], frames(200)["overhead"]))
        self.assertTrue(backend.done)

    def test_missing_terminal_cache_is_unknown_instead_of_using_reset_score(self):
        backend, actions = self.backend(cached=False)
        with self.assertRaisesRegex(RuntimeError, "score is unknown"):
            backend.step_absolute([.5, .7, -.4, -.8, -.6, .3])
        self.assertEqual(len(actions), 1)

    def test_official_protocol_defaults_are_disclosed_without_run1_or_client_caps(self):
        backend, _ = self.backend()
        info = backend.info()
        self.assertEqual((info["physics_hz"], info["control_hz"]), (240, 30))
        self.assertEqual(info["initial_hold_simulated_seconds"], 1.5)
        self.assertEqual(info["four_object_episode_simulated_seconds"], 75)
        self.assertFalse(info["max_grasp_attempts_enforced"])
        self.assertFalse(info["jaw_error_limiter_enabled"])
        self.assertIsNone(info["target_delta_clamp"])
        self.assertFalse(info["wall_wait_advances_physics"])

    def test_actual_stop_snapshot_uses_official_confirmation_instead_of_four_objects_as_success(self):
        @dataclass
        class Condition:
            kind: str = "success"
            met: bool = False
        @dataclass
        class Conditions:
            conditions: tuple = ()
        for confirmed, reason in ((False, None), (True, None), (False, "invalid_reasoning_format"), (True, "eos")):
            with self.subTest(officially_confirmed=confirmed, model_stop_reason=reason):
                backend, actions = self.backend()
                backend.asset_names = ["object_1", "object_2", "object_3", "object_4"]
                backend.unwrapped.termination_manager = NS(get_term_cfg=lambda name: NS(params=(
                    {"confirm_time_s": 3.25, "min_episode_time_s": 5.} if name == "success" else
                    {"confirm_time_s": 3.25, "min_episode_time_s": 5., "enforce_max_grasp_attempts": False})))
                received = []
                def conditions(env, *, object_asset_names, bin_name, enforce_max_grasp_attempts,
                               success_min_episode_time_s, failure_min_episode_time_s, confirm_time_s):
                    received.append({"enforce_max_grasp_attempts": enforce_max_grasp_attempts,
                                     "confirm_time_s": confirm_time_s, "bin_name": bin_name})
                    return [Conditions((Condition(met=confirmed),))]
                def postmortem(env, assets, *, confirm_time_s):
                    self.assertEqual(confirm_time_s, 3.25)
                    return [Diagnostic()]
                top, mdp, term = ModuleType("so101_bench"), ModuleType("so101_bench.mdp"), ModuleType("so101_bench.mdp.terminations")
                top.__path__, mdp.__path__ = [], []
                top.mdp, mdp.terminations = mdp, term
                term.task_condition_diagnostics, term.benchmark_postmortem_failure_diagnostics = conditions, postmortem
                with patch.dict(sys.modules, {"so101_bench": top, "so101_bench.mdp": mdp, "so101_bench.mdp.terminations": term}):
                    result = backend.stop_snapshot() if reason is None else backend.stop_snapshot(
                        end_source="model_no_action", model_stop_reason=reason)
                self.assertEqual(result["evaluator"]["objects_in_bin"], 4)
                self.assertIs(result["evaluator"]["official_success"], confirmed)
                self.assertEqual(result["evaluator"]["end_source"], "qwen_stop" if reason is None else "model_no_action")
                if reason is not None:
                    self.assertEqual(result["evaluator"]["model_stop_reason"], reason)
                self.assertEqual(actions, [])
                self.assertFalse(received[0]["enforce_max_grasp_attempts"])
                self.assertEqual(received[0]["confirm_time_s"], 3.25)
                self.assertTrue(backend.done)

    def test_actual_reset_applies_official_layout_zeroes_velocity_holds_then_marks_start(self):
        import torch
        module = runtime("isaac_worker")
        contract = runtime("benchmark_contract")
        # The official benchmark task loader is CPU-only. Import that actual
        # pinned module rather than recreate its EpisodeSpec/reset_payload.
        source_path = official_source() / "source/so101_bench/so101_bench/benchmark.py"
        spec = importlib.util.spec_from_file_location("run2_independent_official_benchmark", source_path)
        source = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: source}):
            spec.loader.exec_module(source)
            rows = [json.loads(line) for line in (official_source() / "tasks/val_set.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            all_episodes = [source.episode_spec_from_json(row) for row in rows if row["trial_id"] in EXPECTED_IDS]
        episodes = {episode.metadata["trial_id"]: episode for episode in all_episodes if episode.metadata["trial_id"] in EXPECTED_IDS}
        trials = contract.load_trials(official_source() / "tasks/val_set.jsonl", official_source() / "tasks/layouts/val_set_layouts.jsonl")
        backend, _ = self.backend()
        backend.episodes = episodes
        backend.layouts = {trial: deepcopy(trials[trial]["layout"]) for trial in EXPECTED_IDS}
        backend.pool = list(dict.fromkeys(name for episode in episodes.values() for name in episode.objects))
        backend.asset_names = ["object_" + str(i + 1) for i in range(len(backend.pool))]
        backend.joint_ids = [backend.unwrapped.scene["robot"].joint_names.index(name) for name in contract.USD_JOINTS]
        backend.hold = torch.tensor([.5, .7, -.4, -.8, -.6, .3])
        backend.hold_steps, backend.control_dt = 45, 1 / 30
        trace = []
        robot = backend.unwrapped.scene["robot"]
        robot.data.default_joint_pos = torch.ones_like(robot.data.joint_pos)
        robot.data.default_joint_vel = torch.ones_like(robot.data.joint_vel)
        def write_state(position, velocity, *, joint_ids):
            robot.data.joint_pos[:, joint_ids] = position
            robot.data.joint_vel[:, joint_ids] = velocity
            trace.append(("write_joint_state", list(joint_ids)))
        robot.write_joint_state_to_sim = write_state
        robot.set_joint_position_target = lambda position, **kwargs: trace.append(("set_target",))
        robot.write_data_to_sim = lambda: trace.append(("robot_write",))
        class Scene(dict):
            def write_data_to_sim(self):
                trace.append(("scene_write",))
        env = backend.unwrapped
        env.scene = Scene(robot=robot)
        reset_term = NS(params={})
        env.cfg = NS(events=NS(reset_benchmark_scene=NS(params={})), num_rerenders_on_reset=2)
        env.event_manager = NS(get_term_cfg=lambda name: reset_term)
        env.sim = NS(forward=lambda: trace.append(("forward",)), has_rtx_sensors=lambda: True,
                     render=lambda: trace.append(("render",)))
        state = {"holds": 0, "resets": 0}
        def observation(**kwargs):
            trace.append(("compute", kwargs.get("update_history")))
            return {"visual": {"rgb_" + name: torch.tensor(value).unsqueeze(0)
                    for name, value in frames(state["resets"] * 50 + state["holds"]).items()}}
        env.observation_manager = NS(compute=observation)
        class Environment:
            def reset(self):
                state["resets"] += 1
                state["holds"] = 0
                trace.append(("reset",))
            def step(self, action):
                self_expected = backend.hold.unsqueeze(0)
                if not torch.equal(action, self_expected):
                    raise AssertionError("The official initial hold must use its unchanged initial pose")
                state["holds"] += 1
                trace.append(("hold", state["holds"]))
                return observation(), torch.zeros(1), torch.tensor([False]), torch.tensor([False]), {}
        backend.env = Environment()
        marked = []
        def mark_start(actual_env, **kwargs):
            marked.append((state["resets"], state["holds"], deepcopy(kwargs)))
            trace.append(("mark_start",))
        top, mdp = ModuleType("so101_bench"), ModuleType("so101_bench.mdp")
        top.__path__, mdp.__path__ = [], []
        top.mdp, mdp.mark_benchmark_robot_start = mdp, mark_start
        with patch.dict(sys.modules, {"so101_bench": top, "so101_bench.mdp": mdp}):
            first = backend.reset(11)
            second = backend.reset(12)
        self.assertEqual([item[:2] for item in marked], [(1, 45), (2, 45)])
        self.assertTrue(all(item[2]["force_robot_start_time"] for item in marked))
        self.assertEqual(trace[-1], ("mark_start",))
        self.assertTrue(torch.equal(robot.data.joint_vel[:, backend.joint_ids], torch.zeros((1, 6))))
        self.assertEqual(env.cfg.events.reset_benchmark_scene.params, reset_term.params)
        actual_layout = env.cfg.events.reset_benchmark_scene.params["episode_layout"]
        expected_by_name = {row["name"]: row for row in trials[12]["layout"]["objects"]}
        for row in actual_layout["objects"]:
            self.assertEqual(row["position"], expected_by_name[row["name"]]["position"])
            self.assertEqual(row["footprint_boxes"], expected_by_name[row["name"]]["footprint_boxes"])
        self.assertEqual(actual_layout["bin"], trials[12]["layout"]["bin"])
        self.assertFalse(np.array_equal(first["images"]["overhead"], second["images"]["overhead"]))
        self.assertEqual(backend.trial_id, 12)
        self.assertFalse(backend.done)


if __name__ == "__main__":
    unittest.main(verbosity=2)
