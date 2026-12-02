"""Independent goal-runner checks using only disposable CPU/files/fake transport.

No saved model, actual GPU, network/listener, process or simulator is launched.
Scripted improvements are software fixtures, never evidence of robot quality.
"""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.astra_loop import goal_runner as goal
from src.astra_loop import checkpoint_runtime
from src.astra_loop.run_logs import canonical, read_reference, reference, write_new_json
from tests.test_astra_combined_runner import StartupFixture, write_json, text_file
from tests.test_astra_loop_candidates import FakeRuntime, update
from tests.test_astra_loop_robot import Clock, ConsistentTransport, head, fixture_spec
from tests.test_astra_pose_trial import FreshStateFixture, ModelRuntime


ROOT = Path(__file__).resolve().parents[1]


class Startup:
    def __init__(self, root):
        self.legacy = StartupFixture(root)
        self.root, self.spec = self.legacy.root, self.legacy.spec
        self.config = deepcopy(self.legacy.config)
        for key in ("trial_mode", "live_enabled", "cases", "caps", "per_run_caps", "objective"):
            self.config.pop(key)
        self.cases = []
        for index in range(5):
            targets = dict.fromkeys(self.spec["joint_order"], 0.)
            targets["shoulder_pan"] = .1 * (index + 1)
            self.cases.append({"case_id": f"P0{index+1}", "role": "evaluation",
                "instruction": f"Reach the exact absolute fixture pose P0{index+1}.",
                "start": {"positions": dict.fromkeys(self.spec["joint_order"], 0.),
                          "velocities": dict.fromkeys(self.spec["joint_order"], 0.),
                          "position_tolerance": .002, "velocity_tolerance": .002}, "targets": targets})
        self.config.update(kind="astra-joint-goal-runner", goal=deepcopy(self.cases[0]),
            goal_definition_ref=write_json(self.root / "metadata/initial-five-poses.json", {"cases": self.cases}),
            allowances={"python_executions": 300, "model_tests": 50},
            per_test_caps={"motor_dispatches": 10, "decisions": 16, "wall_seconds": 1200},
            starting_version="baseline", device="cuda:0",
            simulator={"api_origin": "http://127.0.0.1:8765",
                       "worker": {"pid": 111, "native_creation": "worker-native", "port": 8766},
                       "api": {"pid": 222, "native_creation": "api-native", "port": 8765}})
        self.config["simulator_root_receipt"] = write_json(self.root / "metadata/root-simulator.json", {
            "simulator": deepcopy(self.config["simulator"]), "scene": self.config["scene"]})
        for name in goal.REQUIRED_SOURCES:
            self.config["source_hashes"][name] = text_file(self.root / name, "fixture source: " + name)["sha256"]
        self.config_path, self.ready_path = self.root / "config/goal.json", self.root / "metadata/ready.json"
        self.output = self.root / "logs/session"
        self.events = []
        self.lock_active = False
        self.runtime = StartRuntime()
        self.repin()

    def repin(self):
        config = write_json(self.config_path, self.config)
        self.ready = {"schema_version": 1, "status": goal.READY_STATUS, "experiment_id": self.config["experiment_id"],
                      "config_sha256": config["sha256"], "source_hashes": deepcopy(self.config["source_hashes"])}
        self.ready_sha = write_json(self.ready_path, self.ready)["sha256"]

    def selected(self, config):
        self.events.append("selection")
        return self.legacy.verify_selection(config)

    @contextmanager
    def lock(self, runs, output):
        self.events.append("lock:enter")
        self.lock_active = True
        try:
            yield
        finally:
            self.events.append("lock:exit")
            self.lock_active = False

    def attach(self, config, spec, output):
        assert self.lock_active and spec == self.spec
        self.events.append("attach")
        return {"attached": True, "simulator_started": False, "identities": deepcopy(config["simulator"])}

    def load(self, checked, *, device):
        assert self.lock_active and device == "cuda:0"
        self.events.append("load")
        self.runtime.identity = {"checkpoint": checked["checkpoint"], "weight_only": True}
        return self.runtime

    def service(self, config, runtime, spec, output):
        assert self.lock_active and runtime is self.runtime and spec == self.spec
        self.events.append("service")
        return SimpleNamespace(architecture_ref=write_json(Path(output) / "fixture-architecture.json", runtime.architecture()))

    def serve(self, service, host, port):
        assert self.lock_active
        self.events.append("serve")

    def cleanup(self, resources):
        assert self.lock_active
        self.events.append("cleanup")
        resources.clear()

    def run(self, **extra):
        options = {"selection_fn": self.selected, "attach_fn": self.attach, "load_fn": self.load,
                   "lock_factory": self.lock, "service_factory": self.service, "serve_fn": self.serve,
                   "cleanup_fn": self.cleanup, "identity_fn": lambda: {"pid": -1, "native_creation": "cpu", "instance_id": "fixture"}}
        options.update(extra)
        return goal.run(self.config_path, self.ready_path, self.ready_sha, **options)


class StartRuntime:
    def __init__(self):
        self.parameter = SimpleNamespace(device="cuda:0", requires_grad=False, grad=None)
        self.model = SimpleNamespace(parameters=lambda: [self.parameter], named_modules=lambda: [("", self.model)])
        self.identity, self.version_id = {}, "baseline"

    def architecture(self):
        return {"language_layer_count": 24, "action_head": {"editable": False}}


class EditingRuntime(FakeRuntime):
    def architecture(self):
        value = super().architecture()
        value["action_head"] = {"editable": False}
        return value


class FastRobot:
    """Measured-result stand-in for service accounting; physical path tested below."""
    def __init__(self, directory, spec):
        self.directory, self.spec = Path(directory).resolve(), spec
        self.directory.mkdir(parents=True)
        self.blocked, self.calls, self.on_run = False, [], None
        self.counters = dict.fromkeys(("runs", "motor_dispatches", "decisions", "resets", "joint_commands"), 0)
        self.errors = []

    def run_case(self, run_id, case, version_id, stop):
        self.calls.append((run_id, deepcopy(case), version_id))
        (self.directory / run_id).mkdir()
        if self.on_run:
            self.on_run()
        self.counters["runs"] += 1
        self.counters["resets"] += 1
        self.counters["decisions"] += 3  # One model-test request, several inner decisions.
        error = self.errors.pop(0) if self.errors else 2.
        if isinstance(error, Exception):
            self.blocked = True
            raise error
        comparable = error is not None
        if not comparable:
            self.blocked = True
        row = {"run_id": run_id, "case_id": case["case_id"], "case_role": case["role"], "version_id": version_id,
               "target_radians": deepcopy(case["targets"]), "comparable": comparable,
               "status": "pose_measured" if comparable else "pose_uncomparable", "end_status": "model_stopped" if comparable else "unknown",
               "mean_absolute_error_degrees": error, "max_absolute_error_degrees": error,
               "actual_radians": {n: t - math.radians(error) for n, t in case["targets"].items()} if comparable else None,
               "absolute_error_degrees": dict.fromkeys(self.spec["joint_order"], error),
               "signed_error_degrees": dict.fromkeys(self.spec["joint_order"], error)}
        row["result_ref"] = write_json(self.directory / run_id / "goal-result.json", row)
        return row


class ServiceFixture:
    def __init__(self, root, rows=12):
        self.root = Path(root)
        self.spec = fixture_spec(self.root / "assets")
        start = {n: 0. for n in self.spec["joint_order"]}
        self.case = {"case_id": "P01", "role": "evaluation", "instruction": "Reach the exact absolute CPU fixture pose.",
                     "start": {"positions": start, "velocities": dict(start), "position_tolerance": .002, "velocity_tolerance": .002},
                     "targets": {**start, "shoulder_pan": .2}}
        self.config = {"experiment_id": "one-native-goal", "goal": self.case,
                       "manual_refs": self.spec["manual_refs"],
                       "allowances": {"python_executions": 300, "model_tests": 50},
                       "per_test_caps": {"motor_dispatches": 10, "decisions": 16, "wall_seconds": 1200}}
        self.runtime = EditingRuntime(rows=rows)
        self.robot = FastRobot(self.root / "runs", self.spec)
        self.manager = goal.GoalCandidateManager(self.runtime, self.root / "candidates", "FULL")
        self.service = goal.GoalService(self.config, self.runtime, self.robot, self.manager, self.root / "service")

    def request(self, rid, op, args=None):
        return self.service.request(rid, op, args)

    def save(self, rid, version, updates):
        return self.request(rid, "analysis", {"code": "save_edit(" + repr(version) + ", " + repr(updates) + ")"})

    def run(self, rid, run_id, version="baseline", **extra):
        return self.request(rid, "run", {"run_id": run_id, "version_id": version, **extra})


class GoalRunnerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.assertFalse(torch.cuda.is_initialized())
        self.temp = tempfile.TemporaryDirectory(prefix="astra-goal-cpu-")
        self.addCleanup(self.temp.cleanup)
        self.root, self.index = Path(self.temp.name), 0
        self.network = patch("socket.socket", side_effect=AssertionError("No network in goal tests"))
        self.process = patch("subprocess.run", side_effect=AssertionError("No process starts in goal tests"))
        self.network.start(); self.process.start()
        self.addCleanup(self.network.stop); self.addCleanup(self.process.stop)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def startup(self):
        self.index += 1
        return Startup(self.root / f"startup-{self.index}")

    def service(self, rows=12):
        self.index += 1
        return ServiceFixture(self.root / f"service-{self.index}", rows)

    def test_config_pins_exact_goal_and_whole_run_caps_before_any_startup(self):
        for kind in ("goal", "source", "allowance", "fractional", "device", "checkpoint", "ready"):
            with self.subTest(kind=kind):
                f = self.startup()
                if kind == "goal": f.config["goal"]["targets"]["shoulder_pan"] += .01; f.repin()
                elif kind == "source": (f.root / "src/astra_loop/goal_runner.py").write_bytes(b"changed")
                elif kind == "allowance": f.config["allowances"]["model_tests"] = 51; f.repin()
                elif kind == "fractional": f.config["allowances"]["python_executions"] = 300.; f.repin()
                elif kind == "device": f.config["device"] = "cpu"; f.repin()
                elif kind == "checkpoint": (f.legacy.checkpoint / "stage2-manifest.json").write_bytes(b"changed")
                else: f.ready["experiment_id"] = "different"; f.ready_sha = write_json(f.ready_path, f.ready)["sha256"]
                with self.assertRaises((ValueError, KeyError)):
                    f.run()
                self.assertNotIn("attach", f.events)
                self.assertNotIn("load", f.events)
                self.assertFalse(f.output.exists())

    def test_attach_uses_only_get_and_checks_both_native_identities_before_and_after(self):
        f = self.startup()
        config = goal.read_config(f.config_path)
        events = []
        def process(pid): return {"pid": pid, "creation_time": "worker-native" if pid == 111 else "api-native"}
        def listeners(port): return [{"pid": 111 if port == 8766 else 222,
                                      "creation_time": "worker-native" if port == 8766 else "api-native", "address": "127.0.0.1"}]
        class Transport:
            def request(self, method, path): events.append((method, path)); return SimpleNamespace(data={})
        def preflight(transport, spec, output):
            for route in ("/v1/state", "/v1/runtime-info", "/v1/scene-manifest", "/v1/cameras/front", "/v1/cameras/wrist", "/v1/state"):
                transport.request("GET", route)
            value = {"ready": True, "unchanged_paused_state": True}
            write_json(Path(output) / "report.json", value)
            return value
        result = goal.verify_attach(config, f.spec, f.root / "attach", listeners_fn=listeners, process_fn=process,
            preflight_fn=preflight, transport_factory=lambda origin: Transport())
        self.assertTrue(result["attached"])
        self.assertFalse(result["simulator_started"])
        self.assertEqual(len(events), 6)
        self.assertTrue(all(method == "GET" for method, _ in events))
        for kind in ("process", "listener", "unready", "mutation", "identity-changed"):
            with self.subTest(kind=kind):
                def changed_process(pid):
                    value = process(pid)
                    if kind == "process" or kind == "identity-changed" and events and events[-1][1] == "changed":
                        value["creation_time"] = "reused-pid"
                    return value
                def changed_preflight(transport, spec, output):
                    if kind == "mutation": transport.request("POST", "/v1/commands", {"operation": "reset"})
                    value = preflight(transport, spec, output)
                    if kind == "identity-changed": events.append(("marker", "changed"))
                    if kind == "unready": value["ready"] = False
                    return value
                bad_listeners = (lambda port: [{**listeners(port)[0], "address": "0.0.0.0"}]) if kind == "listener" else listeners
                with self.assertRaises(ValueError):
                    goal.verify_attach(config, f.spec, f.root / ("attach-" + kind), listeners_fn=bad_listeners,
                        process_fn=changed_process, preflight_fn=changed_preflight, transport_factory=lambda origin: Transport())

    def test_one_loader_after_attach_then_cleanup_and_global_claim_prevents_refill(self):
        f = self.startup()
        with patch.object(checkpoint_runtime, "load_runtime", side_effect=f.load) as loader:
            stopped = f.run(load_fn=None)
        self.assertEqual(loader.call_count, 1)
        self.assertEqual(f.events, ["selection", "lock:enter", "attach", "load", "service", "serve", "cleanup", "lock:exit"])
        self.assertTrue(read_reference(stopped)["lock_released"])
        self.assertFalse(read_reference(stopped)["simulator_shutdown_requested"])
        self.assertEqual(json.loads((f.output / "ready.json").read_bytes())["default_text_head_observation"], True)
        f.config["output_directory"] = "logs/different-output"
        f.repin()
        with self.assertRaises(FileExistsError): f.run()
        self.assertEqual(f.events.count("load"), 1)
        self.assertFalse((f.root / "logs/different-output").exists())

    def test_attach_failure_or_lock_conflict_never_load_and_consumes_identity(self):
        for kind in ("attach", "lock"):
            with self.subTest(kind=kind):
                f = self.startup()
                def bad_attach(*args): raise ValueError("fixture existing scene mismatch")
                @contextmanager
                def bad_lock(*args):
                    raise ValueError("fixture lock busy")
                    yield
                with self.assertRaises(ValueError):
                    f.run(**({"attach_fn": bad_attach} if kind == "attach" else {"lock_factory": bad_lock}))
                self.assertNotIn("load", f.events)
                self.assertTrue((f.output / "failed-no-relaunch.json").exists())
                with self.assertRaises(FileExistsError): f.run()

    def test_cuda_only_and_mandatory_head_guards_are_not_optional_cli_flags(self):
        for kind in ("cpu", "trainable", "offload", "head"):
            with self.subTest(kind=kind):
                f = self.startup()
                if kind == "cpu": f.runtime.parameter.device = "cpu"
                elif kind == "trainable": f.runtime.parameter.requires_grad = True
                elif kind == "offload": f.runtime.model.hf_device_map = {"x": "disk"}
                else: f.runtime.architecture = lambda: {"language_layer_count": 24}
                with self.assertRaises(ValueError): f.run()
                self.assertNotIn("serve", f.events)
                self.assertEqual(f.events.count("cleanup"), 1)
        with patch.object(goal, "run") as run, patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                goal.main(["--config", "c", "--ready", "r", "--ready-sha256", "h", "--cpu"])
        run.assert_not_called()

    def test_build_service_derived_physical_caps_and_shared_runtime(self):
        f = self.service()
        seen = {}
        def candidate(runtime, directory, mode): seen["candidate_runtime"] = runtime; return "candidate"
        def robot(runtime, transport, spec, manuals, directory, caps, per):
            seen.update(robot_runtime=runtime, caps=caps, per=per); return "robot"
        def service(config, runtime, robot, candidates, directory):
            self.assertIs(runtime, f.runtime); self.assertEqual((robot, candidates), ("robot", "candidate")); return "service"
        value = goal.build_service(f.config, f.runtime, f.spec, f.root / "built", transport_factory=lambda _: "transport",
                                  candidate_factory=candidate, robot_factory=robot, service_factory=service)
        self.assertEqual(value, "service")
        self.assertIs(seen["candidate_runtime"], f.runtime)
        self.assertIs(seen["robot_runtime"], f.runtime)
        self.assertEqual(seen["caps"], {"runs": 50, "resets": 50, "motor_dispatches": 500, "decisions": 800, "joint_commands": 3000})

    def test_counted_analysis_dedup_errors_busy_and_direct_save_admission(self):
        f = self.service()
        with self.assertRaises(ValueError): f.manager.propose("outside", [update()])
        first = f.request("a1", "analysis", {"code": "x = 10"})
        self.assertTrue(first["ok"])
        self.assertEqual(first, f.request("a1", "analysis", {"code": "x = 10"}))
        with self.assertRaises(ValueError): f.request("a1", "analysis", {"code": "x = 11"})
        self.assertFalse(f.request("a2", "analysis", {"code": "raise ValueError('admitted failure')"})["ok"])
        self.assertFalse(f.request("a3", "analysis", {"code": "invalid syntax @"})["ok"])
        self.assertFalse(f.request("wrong", "analysis", {"code": 1})["ok"])
        f.service.serial.acquire()
        try: self.assertFalse(f.request("busy", "analysis", {"code": "x = 99"})["ok"])
        finally: f.service.serial.release()
        self.assertEqual(f.service.counts, {"python_executions": 3, "model_tests": 0})
        self.assertEqual(f.service.namespace["x"], 10)
        events = [json.loads(p.read_bytes()) for p in (f.service.directory / "allowance-events").glob("*.json")]
        self.assertEqual([e["request_id"] for e in events], ["a1", "a2", "a3"])
        self.assertTrue(all(not e["refund_allowed"] for e in events))

    def test_all300_analysis_executions_are_durable_and_continuation_cannot_refill(self):
        f = self.service()
        f.service.namespace["n"] = 0
        for index in range(300):
            self.assertTrue(f.request(f"py-{index}", "analysis", {"code": "n += 1"})["ok"])
        self.assertEqual(f.service.namespace["n"], 300)
        f.service.namespace["n"] = 0  # A new numerical workspace variable is not a new allowance.
        self.assertFalse(f.request("py-over", "analysis", {"code": "n += 1"})["ok"])
        self.assertEqual(f.service.namespace["n"], 0)
        self.assertEqual(f.service.counts["python_executions"], 300)
        events = list((f.service.directory / "allowance-events").glob("*.json"))
        self.assertEqual(len(events), 300)
        self.assertEqual(json.loads(sorted(events)[-1].read_bytes())["counts"]["python_executions"], 300)
        with self.assertRaises(FileExistsError):
            goal.GoalService(f.config, f.runtime, f.robot, f.manager, f.service.directory)

    def test_50_live_rollouts_count_once_each_allow_retakes_and_diagnostics_not_inner_decisions(self):
        f = self.service()
        for index in range(50):
            response = f.run(f"request-{index}", f"retake-{index}", diagnostic="elbow diagnostic" if index else None)
            self.assertTrue(response["ok"], response)
        self.assertEqual(f.service.counts, {"python_executions": 0, "model_tests": 50})
        self.assertEqual(f.robot.counters["decisions"], 150)
        self.assertFalse(f.run("over", "retake-over")["ok"])
        self.assertEqual(len(f.robot.calls), 50)
        self.assertTrue(all(case == f.case for _, case, _ in f.robot.calls))
        replay = f.run("request-0", "retake-0", diagnostic=None)
        self.assertTrue(replay["ok"])
        self.assertEqual(len(f.robot.calls), 50)
        self.assertEqual(f.service.counts["model_tests"], 50)

    def test_wrong_goal_or_instruction_replacement_and_busy_requests_do_not_consume(self):
        f = self.service()
        for args in ({"goal_id": "P02"}, {"case_id": "P03"}, {"instruction": "different"}, {"targets": {"x": 1}}):
            self.assertFalse(f.run("invalid-" + str(len(list((f.service.directory / "requests").iterdir()))), "bad", **args)["ok"])
        f.service.serial.acquire()
        try: self.assertFalse(f.run("busy-run", "not-dispatched")["ok"])
        finally: f.service.serial.release()
        self.assertEqual(f.service.counts["model_tests"], 0)
        self.assertFalse(f.request("new-goal", "new_goal", {"goal_id": "P02"})["ok"])
        self.assertEqual(f.robot.calls, [])

    def test_free_repeated_original_relative_edits_select_restores_previous_only_and_records_reload(self):
        f = self.service()
        original = f.runtime.read_weight("language.0.weight")
        model_id = id(f.runtime.model)
        self.assertTrue(f.save("save1", "v1", [update(column=1, rows=[0], deltas=[.25])])["ok"])
        first = f.request("sel1", "select", {"id": "v1"})
        self.assertTrue(first["ok"])
        self.assertTrue(first["result"]["in_place_reload"])
        self.assertFalse(first["result"]["second_model_allocated"])
        self.assertTrue(f.save("save2", "v2", [update(column=2, rows=[1], deltas=[.5])])["ok"])
        second = f.request("sel2", "select", {"id": "v2"})
        self.assertTrue(second["ok"])
        expected = original.copy(); expected[1, 2] += .5
        self.assertTrue(np.array_equal(f.runtime.read_weight("language.0.weight"), expected))
        self.assertEqual(id(f.runtime.model), model_id)
        self.assertGreaterEqual(f.runtime.clear_calls, 2)
        self.assertTrue(Path(second["result"]["reload_ref"]["path"]).exists())
        self.assertFalse(f.save("overwrite", "v1", [update()])["ok"])
        self.assertEqual(f.service.counts["python_executions"], 3)
        self.assertEqual(f.service.counts["model_tests"], 0)
        self.assertTrue(f.request("baseline", "select", {"id": "baseline"})["ok"])
        self.assertTrue(np.array_equal(f.runtime.read_weight("language.0.weight"), original))
        with patch.object(f.runtime, "_clear_positions", side_effect=RuntimeError("fixture cache clear failed after write")):
            self.assertFalse(f.request("failed-reload", "select", {"id": "v1"})["ok"])
        self.assertFalse(f.manager.weights_verified)
        failed = list(f.manager.directory.glob("reload-*-failed.json"))
        self.assertEqual(len(failed), 1)
        self.assertFalse(json.loads(failed[0].read_bytes())["weights_verified"])
        self.assertFalse(f.request("no-false-baseline", "select", {"id": "baseline"})["ok"])

    def test_candidate_bounds_head_read_only_manifest_tamper_and_copy_reads(self):
        f = self.service(rows=1025)
        too_many = [update(column=0, rows=range(1025), deltas=[.25] * 1025), update(column=1, rows=range(1025), deltas=[.25] * 1025)]
        self.assertFalse(f.save("oversized", "oversized", too_many)["ok"])
        self.assertFalse(f.save("head", "head", [update(name="head.weight", rows=[0], deltas=[.2])])["ok"])
        self.assertFalse(f.save("columns", "columns", [update(column=i, rows=[0], deltas=[.25]) for i in range(3)])["ok"])
        self.assertTrue(f.save("small", "small", [update(rows=[0], deltas=[.25])])["ok"])
        before = f.runtime.read_weight("language.0.weight")
        saved = f.manager.candidates["small"]["manifest_ref"]
        Path(saved["path"]).write_bytes(b"tampered")
        self.assertFalse(f.request("tampered-select", "select", {"id": "small"})["ok"])
        self.assertTrue(np.array_equal(f.runtime.read_weight("language.0.weight"), before))
        counts = deepcopy(f.service.counts)
        read = f.request("read-copy", "read_weight", {"name": "language.0.weight"})
        array = np.load(read["result"]["array_ref"]["path"], allow_pickle=False)
        array[:] = 99
        self.assertTrue(np.array_equal(f.runtime.read_weight("language.0.weight"), before))
        activation = f.robot.directory / "fixture.npy"
        np.save(activation, np.arange(6), allow_pickle=False)
        reply = f.request("read-activation", "read_activation", {"name": str(activation)})
        self.assertTrue(reply["ok"], reply)
        self.assertEqual(f.service.counts, counts)

    def test_active_test_blocks_edits_and_busy_analysis_before_counting(self):
        f = self.service()
        self.assertTrue(f.save("save", "v1", [update(rows=[0], deltas=[.25])])["ok"])
        snapshots = []
        def during():
            self.assertTrue(f.service.active.is_set())
            with self.assertRaises(ValueError): f.manager.apply("v1")
            with self.assertRaises(ValueError): f.manager.propose("v2", [update()])
            snapshots.append(f.request("busy-analysis", "analysis", {"code": "x = 1"}))
        f.robot.on_run = during
        self.assertTrue(f.run("running", "run-1")["ok"])
        self.assertFalse(snapshots[0]["ok"])
        self.assertEqual(f.runtime.version_id, "baseline")
        self.assertEqual(f.service.counts, {"python_executions": 1, "model_tests": 1})

    def test_unknown_flags_block_all_mutations_and_finish_but_allow_counted_diagnosis(self):
        for flag in ("service", "robot", "weights"):
            with self.subTest(flag=flag):
                f = self.service()
                self.assertTrue(f.run("baseline", "known")["ok"])
                if flag == "service": f.service.blocked = True
                elif flag == "robot": f.robot.blocked = True
                else: f.manager.weights_verified = False
                self.assertTrue(f.request("diagnose", "analysis", {"code": "print('historical diagnosis')"})["ok"])
                self.assertFalse(f.save("denied-save", "bad", [update()])["ok"])
                self.assertFalse(f.request("denied-select", "select", {"id": "baseline"})["ok"])
                self.assertFalse(f.run("denied-run", "not-run")["ok"])
                self.assertFalse(f.request("denied-finish", "finish", {"version_id": "baseline", "explanation": "old result"})["ok"])
                self.assertIsNone(f.service.final_judgment)
                self.assertEqual(f.service.counts, {"python_executions": 2, "model_tests": 1})
                self.assertTrue(f.request("comparison", "comparison")["ok"])
                self.assertTrue(f.request("stop", "stop")["ok"])

    def test_known_then_unknown_keeps_receipts_counts_and_never_replays_or_promotes(self):
        f = self.service()
        f.robot.errors = [2., None]
        self.assertTrue(f.run("known-request", "known")["ok"])
        response = f.run("unknown-request", "unknown")
        self.assertTrue(response["ok"])
        self.assertFalse(response["result"]["comparable"])
        self.assertEqual(f.run("unknown-request", "unknown"), response)
        self.assertEqual(len(f.robot.calls), 2)
        self.assertEqual(f.service.counts["model_tests"], 2)
        pair = f.request("pair", "comparison", {"before_run_id": "known", "after_run_id": "unknown"})["result"]
        self.assertFalse(pair["paired_comparison"]["comparable"])
        self.assertIsNone(pair["paired_comparison"]["mean_error_improvement_degrees"])
        self.assertTrue(pair["best_measured_is_historical"])
        self.assertIsNone(pair["final_chosen"])
        self.assertFalse(f.run("new-after-unknown", "after")["ok"])
        self.assertFalse(f.request("finish", "finish", {"version_id": "baseline", "explanation": "previous result"})["ok"])
        self.assertEqual(len(f.robot.calls), 2)

    def test_unfinished_request_returns_no_replay_without_charge(self):
        f = self.service()
        args = {"code": "x = 1"}
        self.assertTrue(f.request("pending", "analysis", args)["ok"])
        (f.service.directory / "requests/pending/result.json").unlink()
        f.service.namespace["x"] = 100
        self.assertEqual(f.request("pending", "analysis", args), {"ok": False, "status": "in_progress_no_replay"})
        self.assertEqual(f.service.namespace["x"], 100)
        self.assertEqual(f.service.counts["python_executions"], 1)

    def test_baseline_best_and_final_degree_comparison_ties_keep_earlier(self):
        f = self.service()
        f.robot.errors = [2., 1., 1., .5]
        self.assertTrue(f.run("b", "baseline-run")["ok"])
        for index in (1, 2):
            self.assertTrue(f.save(f"s{index}", f"v{index}", [update(column=index, rows=[0], deltas=[.25])])["ok"])
            self.assertTrue(f.run(f"r{index}", f"edited-{index}", f"v{index}")["ok"])
        first = f.request("comparison", "comparison", {"before_run_id": "baseline-run", "after_run_id": "edited-1"})["result"]
        self.assertEqual(first["best_measured"]["run_id"], "edited-1")
        self.assertEqual(first["paired_comparison"]["mean_error_improvement_degrees"], 1.)
        self.assertEqual(set(first["paired_comparison"]["absolute_error_improvement_degrees"].values()), {1.})
        self.assertFalse(first["checkpoint_promotion"])
        self.assertFalse(f.request("finish-unmeasured", "finish", {"version_id": "not-measured", "explanation": "no"})["ok"])
        result = f.request("finish", "finish", {"version_id": "v1", "explanation": "Choose the earlier tied measured version.", "findings": ["CPU fixture only"]})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["result"]["final_chosen"]["version_id"], "v1")
        self.assertFalse(f.run("late", "late", "v1")["ok"])
        self.assertFalse(f.save("late-save", "late", [update()])["ok"])
        self.assertTrue(f.request("stop", "stop")["ok"])
        self.assertTrue((f.service.directory / "final-judgment.json").exists())

    def test_real_fake_motion_fresh_final_views_six_errors_and_new_rollout_history(self):
        spec = fixture_spec(self.root / "motion-assets")
        fixture = FreshStateFixture(spec)
        fixture.after_release_pan = .23
        start = {j["name"]: j["position"] for j in fixture.initial["joints"]}
        case = {"case_id": "P01", "role": "evaluation", "instruction": "Reach the six absolute fixture joint targets.",
                "start": {"positions": start, "velocities": dict.fromkeys(start, 0.), "position_tolerance": .002, "velocity_tolerance": .002},
                "targets": {**start, "shoulder_pan": .2}}
        runtime = ModelRuntime([head([.02, 0, 0, 0, 0, 0]), head(stops=(-1., 1.)),
                                head([.02, 0, 0, 0, 0, 0]), head(stops=(-1., 1.))])
        robot = goal.GoalExecutor(runtime, ConsistentTransport(fixture), spec, spec["manual_refs"], self.root / "motion-runs",
            {"runs": 50, "motor_dispatches": 500, "decisions": 800, "resets": 50, "joint_commands": 1500},
            {"motor_dispatches": 10, "decisions": 16, "wall_seconds": 1200}, clock=Clock())
        first = robot.run_case("first", case, "baseline", threading.Event())
        second = robot.run_case("second", case, "baseline", threading.Event())
        self.assertEqual([x["camera"] for x in first["final_view_refs"]], ["front", "wrist"])
        self.assertTrue(first["final_views_fresh"])
        self.assertEqual(first["actual_radians"]["shoulder_pan"], .23)
        for name in spec["joint_order"]:
            expected = math.degrees(case["targets"][name] - first["actual_radians"][name])
            self.assertAlmostEqual(first["signed_error_degrees"][name], expected)
            self.assertAlmostEqual(first["absolute_error_degrees"][name], abs(expected))
        self.assertAlmostEqual(first["mean_absolute_error_degrees"], sum(first["absolute_error_degrees"].values()) / 6)
        self.assertAlmostEqual(first["max_absolute_error_degrees"], max(first["absolute_error_degrees"].values()))
        self.assertNotIn("score", first)
        self.assertEqual(runtime.inputs[0]["provenance"]["history"], [])
        self.assertEqual(runtime.inputs[2]["provenance"]["history"], [])
        self.assertEqual(len(runtime.inputs[1]["provenance"]["history"]), 1)
        self.assertEqual(len(runtime.inputs[3]["provenance"]["history"]), 1)
        for result in (first, second):
            for key in ("result_ref", "pose_result_ref", "final_view_start_ref", "final_view_end_ref"):
                read_reference(result[key])
            for frame in result["final_view_refs"]:
                self.assertEqual(reference(frame["image_ref"]["path"]), frame["image_ref"])
                read_reference(frame["raw_response_ref"])
        capped_fixture = FreshStateFixture(spec)
        capped_runtime = ModelRuntime([head([.02, 0, 0, 0, 0, 0])])
        capped = goal.GoalExecutor(capped_runtime, ConsistentTransport(capped_fixture), spec, spec["manual_refs"],
            self.root / "known-cap-runs",
            {"runs": 50, "motor_dispatches": 500, "decisions": 800, "resets": 50, "joint_commands": 1500},
            {"motor_dispatches": 10, "decisions": 1, "wall_seconds": 1200}, clock=Clock())
        measured_cap = capped.run_case("capped", case, "baseline", threading.Event())
        self.assertTrue(measured_cap["comparable"])
        self.assertTrue(measured_cap["final_views_fresh"])
        self.assertEqual(measured_cap["end_status"], "decision_cap")
        self.assertFalse(measured_cap["model_completed"])
        self.assertEqual(len(capped_runtime.inputs), 1)
        self.assertAlmostEqual(measured_cap["mean_absolute_error_degrees"], sum(
            abs(math.degrees(case["targets"][n] - measured_cap["actual_radians"][n])) for n in spec["joint_order"]) / 6)

    def test_unknown_final_camera_blocks_later_execution_without_replaying_motion(self):
        spec = fixture_spec(self.root / "unknown-assets")
        class LostCamera(FreshStateFixture):
            def handle(self, method, path, payload=None):
                if self.release_seen and method == "GET" and path == "/v1/cameras/wrist":
                    raise ConnectionError("fixture final wrist reply lost")
                return super().handle(method, path, payload)
        fixture = LostCamera(spec)
        start = {j["name"]: j["position"] for j in fixture.initial["joints"]}
        case = {"case_id": "P01", "role": "evaluation", "instruction": "Reach fixture target.",
                "start": {"positions": start, "velocities": dict.fromkeys(start, 0.), "position_tolerance": .002, "velocity_tolerance": .002},
                "targets": {**start, "shoulder_pan": .2}}
        runtime = ModelRuntime([head(stops=(-1., 1.))])
        robot = goal.GoalExecutor(runtime, ConsistentTransport(fixture), spec, spec["manual_refs"], self.root / "unknown-runs",
            {"runs": 50, "motor_dispatches": 500, "decisions": 800, "resets": 50, "joint_commands": 1500},
            {"motor_dispatches": 10, "decisions": 16, "wall_seconds": 1200}, clock=Clock())
        result = robot.run_case("one", case, "baseline", threading.Event())
        self.assertFalse(result["comparable"])
        self.assertTrue(robot.blocked)
        self.assertFalse(result["final_views_fresh"])
        self.assertEqual(len(result["final_view_refs"]), 1)
        calls = len(fixture.calls)
        with self.assertRaises(Exception): robot.run_case("two", case, "baseline", threading.Event())
        self.assertEqual(len(fixture.calls), calls)
        self.assertEqual(robot.counters["runs"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
