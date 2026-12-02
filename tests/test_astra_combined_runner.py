"""Independent disposable CPU checks for combined startup and weight-only loading.

Every external simulator/process/model-load/listener boundary is replaced. The
test creates only tiny metadata/text/PNG fixtures in OS temporary directories.
"""
from contextlib import contextmanager, redirect_stderr
from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import torch

from src.astra_loop import checkpoint_runtime as selected
from src.astra_loop import combined_runner as combined
from src.astra_loop.head_observation import HeadObservationRuntime
from src.astra_loop.run_logs import reference, write_new_json
from tests.test_astra_loop_head_observation import FixtureModel, FixtureProcessor


ROOT = Path(__file__).resolve().parents[1]
SCENE_EVIDENCE_SHA = "6bcf3a1b4f94450d724af51fa26092c08bf7bbe557a568136a389b375800c837"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    return reference(path)


def text_file(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")
    return reference(path)


def fixed_cases():
    names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    cases = []
    for index in range(5):
        targets = dict.fromkeys(names, 0.)
        targets[names[index]] = .02 * (index + 1)
        cases.append({"case_id": f"pose-{index+1:02d}", "role": "evaluation",
                      "instruction": "Reach this fixture's named absolute joint target pose.",
                      "start": {"positions": dict.fromkeys(names, 0.), "velocities": dict.fromkeys(names, 0.),
                                "position_tolerance": .002, "velocity_tolerance": .002},
                      "targets": targets})
    return cases


class StartupFixture:
    def __init__(self, root, full=False):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.checkpoint = self.root / "data/pretraining/runs/fixture/epoch-07"
        manifest = write_json(self.checkpoint / "stage2-manifest.json", {"files": {"processor/tokenizer_config.json": "fixture"}})
        training = write_json(self.root / "config/training.json", {"fixture": True})
        encoded = write_json(self.root / "metadata/encoding.json", {"identity": "fixture-encoding"})
        self.training = {"source_config": training["path"], "source_config_sha256": training["sha256"],
                         "runs_directory": str(self.root / "data/pretraining/runs")}
        self.metadata = {"optimizer_updates": 35,
                         "cursor": {"epoch_index_zero_based": 7, "pending_microbatches": 0},
                         "config": self.training, "encoded_identity": "fixture-encoding",
                         "base_model": {"model_id": "DISPOSABLE", "revision": "fixture"}, "action_token_id": 64}
        head_parameters = [{"name": "head.layers.0.weight", "shape": [3, 4], "dtype": "torch.float32"},
                           {"name": "head.layers.0.bias", "shape": [3], "dtype": "torch.float32"},
                           {"name": "head.layers.2.weight", "shape": [9, 3], "dtype": "torch.float32"},
                           {"name": "head.layers.2.bias", "shape": [9], "dtype": "torch.float32"}]
        facts = write_json(self.root / "metadata/facts.json", {
            "model_id": "DISPOSABLE", "revision": "fixture", "lora": {"marker_ids": [64]},
            "text": {"num_hidden_layers": 1, "hidden_size": 4, "intermediate_size": 4,
                     "layer_types": ["linear_attention"]},
            "head": {"width": 3, "motor_scale_radians": .125, "parameters": head_parameters}})
        self.acceptance = {"status": selected.FINAL_ACCEPTANCE, "exit_code": 0, "training_lock_free": True,
                           "selected_epoch": 7, "selected_optimizer_updates": 35,
                           "best_checkpoint": {"path": str(self.checkpoint), "manifest_sha256": manifest["sha256"],
                                               "optimizer_updates": 35}}
        acceptance = write_json(self.root / "metadata/acceptance.json", self.acceptance)
        source_hashes = {}
        for name in combined.REQUIRED_SOURCES:
            source_hashes[name] = text_file(self.root / name, "DISPOSABLE SOURCE PIN ONLY: " + name)["sha256"]
        worker = text_file(self.root / "external/start-worker.ps1", "DISPOSABLE NO-EXEC WORKER")
        api = text_file(self.root / "external/start-api.ps1", "DISPOSABLE NO-EXEC API")
        source_hashes[worker["path"]], source_hashes[api["path"]] = worker["sha256"], api["sha256"]
        stage = text_file(self.root / combined.SCENE_PATH, "DISPOSABLE ARCHIVED-STAGE PATH FIXTURE")
        manuals = [text_file(self.root / "docs/manual" / name, "DISPOSABLE MANUAL " + name)
                   for name in sorted(combined.MANUAL_NAMES)]
        self.spec = {"stage": stage, "base_url": "http://127.0.0.1:8765", "robot_prim": "/World/Robot",
                     "assets": [text_file(self.root / "assets/robot.usd", "DISPOSABLE ASSET")],
                     "manual_refs": manuals, "cameras": {
                         "front": {"prim_path": "/World/Robot/base/front_camera", "width": 640, "height": 480},
                         "wrist": {"prim_path": "/World/Robot/gripper/wrist_camera", "width": 640, "height": 480}},
                     "joint_order": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
                     "joint_limits": {name: {"lower": -1., "upper": 1.} for name in
                                      ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")},
                     "phase2_setup": {"arm_start_radians": dict.fromkeys(
                         ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"), 0.)},
                     "policy": {"max_delta_radians": .05}}
        spec = write_json(self.root / combined.SPEC_PATH, self.spec)
        self.config = {"schema_version": 1, "kind": "astra-combined-runner", "experiment_id": "cpu-fixture",
                       "project_root": str(self.root), "host": "127.0.0.1", "port": 18767,
                       "output_directory": "logs/session", "scene_id": combined.SCENE_ID,
                       "scene": stage, "environment_spec": spec, "manual_refs": manuals,
                       "source_hashes": source_hashes,
                       "simulator": {"worker_script": worker["path"], "api_script": api["path"],
                                     "api_project": str(self.root / "external"), "isaac_root": str(self.root / "isaac"),
                                     "worker_port": 8766, "api_port": 8765, "startup_timeout_seconds": 120},
                       "checkpoint": {"path": str(self.checkpoint), "manifest_sha256": manifest["sha256"]},
                       "checkpoint_acceptance": acceptance, "training_config": training,
                       "encoded_manifest": encoded, "architecture_facts": facts,
                       "trial_mode": "UNSELECTED", "live_enabled": False, "cases": [],
                       "caps": dict.fromkeys(("runs", "motor_dispatches", "decisions", "resets"), 0),
                       "per_run_caps": dict.fromkeys(("motor_dispatches", "decisions", "wall_seconds"), 0),
                       "objective": {"kind": "inspection"}}
        if full:
            self.config.update(trial_mode="FULL", live_enabled=True, cases=fixed_cases(),
                               objective={"kind": "five_pose_before_after"},
                               caps={"runs": 10, "decisions": 160, "motor_dispatches": 100, "resets": 10, "joint_commands": 300},
                               per_run_caps={"motor_dispatches": 10, "decisions": 16, "wall_seconds": 1200})
        self.config_path = self.root / "config/runner.json"
        self.ready_path = self.root / "ready.json"
        self.repin()

    def repin(self):
        config_ref = write_json(self.config_path, self.config)
        self.ready = {"schema_version": 1, "status": combined.READY_STATUS,
                      "experiment_id": self.config["experiment_id"], "config_sha256": config_ref["sha256"],
                      "source_hashes": deepcopy(self.config["source_hashes"])}
        self.ready_sha = write_json(self.ready_path, self.ready)["sha256"]

    def verify_selection(self, config=None):
        return selected.verify_selection(config or self.config,
                                         training_config_reader=lambda path: deepcopy(self.training),
                                         metadata_reader=lambda *args: deepcopy(self.metadata))


class CombinedStartupTests(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(torch.cuda.is_available(), "Run with CUDA_VISIBLE_DEVICES=-1")
        self.temp = tempfile.TemporaryDirectory(prefix="astra-combined-startup-cpu-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def fixture(self, name="one", full=False):
        return StartupFixture(self.root / name, full)

    def test_selection_reads_headers_only_and_rejects_latest_or_changed_acceptance(self):
        f = self.fixture()
        with patch("torch.load", side_effect=AssertionError("No tensor/training deserialization")):
            checked = f.verify_selection()
            self.assertTrue(checked["weight_only"])
            self.assertFalse(checked["training_state_deserialized"])
            self.assertEqual(checked["metadata"]["optimizer_updates"], 35)
            self.assertEqual(set(checked["processor_files"]), {"processor/tokenizer_config.json"})
            bad_acceptance = deepcopy(f.acceptance)
            bad_acceptance.update(selected_epoch=8, selected_optimizer_updates=40)
            f.config["checkpoint_acceptance"] = write_json(f.root / "metadata/acceptance.json", bad_acceptance)
            with self.assertRaisesRegex(ValueError, "best epoch-seven"):
                f.verify_selection()

    def test_selection_checks_manifest_config_encoding_cursor_and_base_identity(self):
        mutations = (("updates", lambda f: f.metadata.update(optimizer_updates=40)),
                     ("epoch", lambda f: f.metadata["cursor"].update(epoch_index_zero_based=8)),
                     ("pending", lambda f: f.metadata["cursor"].update(pending_microbatches=1)),
                     ("encoding", lambda f: f.metadata.update(encoded_identity="other")),
                     ("model", lambda f: f.metadata["base_model"].update(revision="other")),
                     ("marker", lambda f: f.metadata.update(action_token_id=65)))
        for name, mutate in mutations:
            with self.subTest(case=name):
                f = self.fixture(name)
                mutate(f)
                with self.assertRaises(ValueError):
                    f.verify_selection()

    def test_weight_only_default_loader_is_called_once_and_observer_is_mandatory(self):
        f = self.fixture()
        checked = f.verify_selection()
        model, processor = FixtureModel(), FixtureProcessor()
        proof = {"learned_tensors": 377, "learned_values": 5677065,
                 "portable_canonical_exact_match": True, "optimizer_updates": 35}
        with patch("src.pretraining.evaluate.load_evaluation_model", return_value=(model, processor, proof)) as portable, \
             patch("src.astra_loop.model_runtime.load_runtime", side_effect=AssertionError("Do not use old epoch03 loader")), \
             patch("torch.load", side_effect=AssertionError("No actual tensor load in fixture")):
            runtime = selected.load_runtime(checked, device="cpu")
        portable.assert_called_once_with(str(f.checkpoint), checked["metadata"], device="cpu")
        self.assertIsInstance(runtime, HeadObservationRuntime)
        self.assertIs(runtime.model, model)
        self.assertIs(runtime.processor, processor)
        self.assertFalse(runtime.architecture()["action_head"]["editable"])
        self.assertTrue(runtime.identity["weight_only"])
        self.assertFalse(runtime.identity["training_state_deserialized"])
        self.assertEqual(model.backbone.calls, 0)

    def test_loader_rejects_wrong_proof_or_unobserved_runtime(self):
        checked = self.fixture().verify_selection()
        proof = {"learned_tensors": 377, "learned_values": 5677065,
                 "portable_canonical_exact_match": True, "optimizer_updates": 35}
        for key, value in (("learned_tensors", 376), ("learned_values", 1),
                           ("portable_canonical_exact_match", False), ("optimizer_updates", 40)):
            with self.subTest(key=key):
                bad = {**proof, key: value}
                observer = Mock(side_effect=AssertionError("Bad proof must fail before wrapping"))
                with self.assertRaisesRegex(ValueError, "learned weights"):
                    selected.load_runtime(checked, device="cpu", load_fn=lambda *a, **k: (object(), object(), bad), observe_fn=observer)
                observer.assert_not_called()
        with self.assertRaisesRegex(ValueError, "mandatory head observation"):
            selected.load_runtime(checked, device="cpu", load_fn=lambda *a, **k: (FixtureModel(), FixtureProcessor(), proof),
                                  observe_fn=lambda runtime: runtime)

    def test_real_inspection_service_reads_and_analysis_refuse_motion_and_edits(self):
        f = self.fixture()
        checked = f.verify_selection()
        proof = {"learned_tensors": 377, "learned_values": 5677065,
                 "portable_canonical_exact_match": True, "optimizer_updates": 35}
        runtime = selected.load_runtime(checked, device="cpu", load_fn=lambda *a, **k: (FixtureModel(), FixtureProcessor(), proof))
        output = f.root / "inspection-service"
        output.mkdir()
        def robot_factory(actual, transport, spec, manuals, directory, caps, per_run):
            self.assertIs(actual, runtime)
            Path(directory).mkdir()
            return SimpleNamespace(directory=Path(directory).resolve(), blocked=False, counters={},
                                   run_case=Mock(side_effect=AssertionError("Inspection may not move")))
        service = combined.build_service(combined.read_config(f.config_path), runtime, f.spec, output,
                                         robot_factory=robot_factory)
        architecture = service.request("architecture", "architecture")
        self.assertTrue(architecture["ok"], architecture)
        description = json.loads(Path(architecture["result"]["architecture_ref"]["path"]).read_bytes())
        self.assertIn("action_head", description)
        read = service.request("head-weight", "read_weight", {"name": "head.layers.0.weight"})
        self.assertTrue(read["ok"], read)
        for name, operation, arguments in (("run", "run", {"case_id": "absent", "version_id": "baseline", "run_id": "no-move"}),
                                            ("proposal", "propose", {"id": "no-edit", "updates": []}),
                                            ("namespace-edit", "analysis", {"code": "save_edit('also-no-edit', [])"})):
            response = service.request(name, operation, arguments)
            self.assertFalse(response["ok"], response)
        response = service.request("analysis", "analysis", {"code": "counter = 2\nprint(load('head.layers.0.weight').shape)"})
        self.assertTrue(response["ok"], response)
        response = service.request("analysis-again", "analysis", {"code": "assert counter == 2"})
        self.assertTrue(response["ok"], response)
        service.robot.run_case.assert_not_called()

    def test_tampered_pins_and_ready_refuse_before_any_startup(self):
        for name in ("source", "stage", "spec", "asset", "manual", "checkpoint", "acceptance", "ready"):
            with self.subTest(case=name):
                f = self.fixture(name)
                paths = {"source": f.root / next(iter(combined.REQUIRED_SOURCES)),
                         "stage": Path(f.config["scene"]["path"]), "spec": Path(f.config["environment_spec"]["path"]),
                         "asset": Path(f.spec["assets"][0]["path"]), "manual": Path(f.config["manual_refs"][0]["path"]),
                         "checkpoint": f.checkpoint / "stage2-manifest.json",
                         "acceptance": Path(f.config["checkpoint_acceptance"]["path"]), "ready": f.ready_path}
                with paths[name].open("ab") as stream:
                    stream.write(b" changed")
                ensure, load = Mock(), Mock()
                with self.assertRaises((ValueError, json.JSONDecodeError)):
                    combined.run(f.config_path, f.ready_path, f.ready_sha,
                                 selection_fn=f.verify_selection, ensure_fn=ensure, load_fn=load)
                ensure.assert_not_called()
                load.assert_not_called()
                self.assertFalse((f.root / "logs/session").exists())

    def test_inspection_allowances_old_goal_objective_and_unsafe_paths_are_rejected(self):
        for name in ("allowance", "old-goal-score", "withdrawn-degree-objective", "output", "host", "scene"):
            with self.subTest(case=name):
                f = self.fixture(name)
                if name == "allowance": f.config["caps"]["runs"] = 1
                elif name == "old-goal-score": f.config["objective"] = {"kind": "joint_goal_progress"}
                elif name == "withdrawn-degree-objective": f.config["objective"] = {"kind": "movement_prediction_degrees"}
                elif name == "output": f.config["output_directory"] = "data/pretraining/unsafe"
                elif name == "host": f.config["host"] = "0.0.0.0"
                else: f.config["scene_id"] = "old-epoch03-pilot"
                f.repin()
                ensure = Mock()
                with self.assertRaises(ValueError):
                    combined.run(f.config_path, f.ready_path, f.ready_sha, ensure_fn=ensure)
                ensure.assert_not_called()

    def lifecycle(self, f, *, fail_simulator=False, fail_lock=False):
        events, held = [], [False]
        identities = {"ready": not fail_simulator, "owned_processes": [{"pid": 987, "creation_time": "fixture-only", "role": "isaac_worker_listener"}],
                      "reused_processes": [{"pid": 986, "creation_time": "fixture-api", "role": "isaac_api_listener"}],
                      "preflight_report": "DISPOSABLE_PRECHECK_PATH"}
        runtime = object()
        @contextmanager
        def lock(runs, output):
            events.append("lock-enter")
            if fail_lock: raise BlockingIOError("fixture existing training lock")
            held[0] = True
            try: yield
            finally:
                held[0] = False
                events.append("lock-exit")
        def ensure(path, simulator, output):
            self.assertTrue(held[0])
            self.assertTrue((f.root / "logs/session/startup-once.json").exists())
            self.assertEqual(Path(path), Path(f.config["environment_spec"]["path"]))
            self.assertEqual(simulator, f.config["simulator"])
            self.assertEqual(Path(output), f.root / "logs/session/simulator-startup")
            events.append("sim-ready" if not fail_simulator else "sim-failed")
            return deepcopy(identities)
        def load(checked):
            self.assertTrue(held[0])
            self.assertIn("sim-ready", events)
            events.append("one-model-load")
            return runtime
        def service(config, actual, spec, output):
            self.assertIs(actual, runtime)
            self.assertEqual(spec, f.spec)
            self.assertNotIn("frozen_observation", config)
            events.append("service-created")
            return SimpleNamespace(architecture_ref=write_new_json(Path(output) / "architecture.json", {"fixture": True}),
                                   namespace={"fixture": 1}, stop=threading.Event())
        def serve(service, host, port):
            self.assertTrue(held[0])
            self.assertEqual((host, port), ("127.0.0.1", 18767))
            events.append("serve-drained")
            service.stop.set()
        def cleanup(resources):
            self.assertTrue(held[0])
            events.append("model-cleanup")
            combined._cleanup(resources)
        kwargs = dict(selection_fn=f.verify_selection, lock_factory=lock, ensure_fn=ensure,
                      load_fn=load, service_factory=service, serve_fn=serve, cleanup_fn=cleanup)
        return events, identities, kwargs

    def test_startup_order_single_load_cleanup_and_retained_simulator_identity(self):
        f = self.fixture()
        events, identities, kwargs = self.lifecycle(f)
        stopped = combined.run(f.config_path, f.ready_path, f.ready_sha, **kwargs)
        self.assertEqual(events, ["lock-enter", "sim-ready", "one-model-load", "service-created", "serve-drained", "model-cleanup", "lock-exit"])
        result = json.loads(Path(stopped["path"]).read_bytes())
        self.assertTrue(result["training_lock_released"])
        self.assertTrue(result["model_resources_released"])
        self.assertFalse(result["simulator_shutdown_requested"])
        self.assertEqual(result["simulator"], identities)
        ready = json.loads((f.root / "logs/session/startup-ready.json").read_bytes())
        self.assertTrue(ready["language_observation"])
        self.assertTrue(ready["movement_head_observation"])

    def test_full_physical_pose_start_uses_one_load_and_no_withdrawn_prediction_route(self):
        f = self.fixture(full=True)
        events, _, kwargs = self.lifecycle(f)
        combined.run(f.config_path, f.ready_path, f.ready_sha, **kwargs)
        self.assertEqual(events[:4], ["lock-enter", "sim-ready", "one-model-load", "service-created"])
        self.assertEqual(events.count("one-model-load"), 1)
        self.assertNotIn("src/astra_loop/degree_comparison.py", combined.REQUIRED_SOURCES)
        self.assertIn("src/astra_loop/pose_trial.py", combined.REQUIRED_SOURCES)

    def test_simulator_failure_never_loads_and_consumed_output_blocks_relaunch(self):
        f = self.fixture()
        events, _, kwargs = self.lifecycle(f, fail_simulator=True)
        with self.assertRaisesRegex(RuntimeError, "Simulator"):
            combined.run(f.config_path, f.ready_path, f.ready_sha, **kwargs)
        self.assertEqual(events, ["lock-enter", "sim-failed", "model-cleanup", "lock-exit"])
        self.assertTrue((f.root / "logs/session/startup-once.json").exists())
        failed = json.loads((f.root / "logs/session/startup-or-service-failed.json").read_bytes())
        self.assertEqual(failed["status"], "failed_no_relaunch")
        with self.assertRaises(FileExistsError):
            combined.run(f.config_path, f.ready_path, f.ready_sha, **kwargs)
        self.assertEqual(events.count("sim-failed"), 1)

    def test_lock_conflict_refuses_before_simulator_or_model(self):
        f = self.fixture()
        events, _, kwargs = self.lifecycle(f, fail_lock=True)
        with self.assertRaises(BlockingIOError):
            combined.run(f.config_path, f.ready_path, f.ready_sha, **kwargs)
        self.assertEqual(events, ["lock-enter"])
        self.assertFalse((f.root / "logs/session/startup-once.json").exists())

    def test_cli_has_no_injection_flags_and_wrapper_environment_is_process_only(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as rejected:
            combined.main(["--config", "fixture", "--ready", "fixture", "--ready-sha256", "fixture", "--load-fn", "fake"])
        self.assertEqual(rejected.exception.code, 2)
        wrapper = (ROOT / "scripts/start-astra-runner.ps1").read_text()
        self.assertIn("$taskPriorPythonPath = $env:PYTHONPATH", wrapper)
        self.assertIn("$env:PYTHONPATH = $taskPriorPythonPath", wrapper)
        self.assertIn("finally", wrapper)
        self.assertIn("-m src.astra_loop.combined_runner", wrapper)
        self.assertNotIn("SetEnvironmentVariable", wrapper)
        self.assertNotIn("setx", wrapper.lower())

    def test_accepted_scene_evidence_remains_unchanged(self):
        path = ROOT / "milestones/astra-combined-runner-20261116/tests/phase2-scene-reference.json"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), SCENE_EVIDENCE_SHA)


if __name__ == "__main__":
    unittest.main(verbosity=2)
