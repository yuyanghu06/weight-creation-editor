"""Independent physical-pose flow checks using fake transport, never Isaac.

The real RobotSession/RobotExecutor execute deterministic fake reset/move/read
responses. Fake model outputs are scripted; this is software evidence, not robot
performance or a claim that a weight edit caused the scripted improvement.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.astra_loop import pose_trial as pose
from src.astra_loop.run_logs import read_reference
from src.astra_loop.robot_runtime import UnknownExecution
from tests.test_astra_loop_candidates import FakeRuntime, update
from tests.test_astra_loop_robot import (ResetFixture, ConsistentTransport, ScriptedRuntime,
                                        Clock, head, fixture_spec)


CAPS = {"runs": 10, "motor_dispatches": 100, "decisions": 160, "joint_commands": 300, "resets": 10}
PER_RUN = {"motor_dispatches": 10, "decisions": 16, "wall_seconds": 1200}


class FreshStateFixture(ResetFixture):
    def __init__(self, spec):
        super().__init__(spec)
        self.release_seen = False
        self.final_state_failure = False
        self.final_state_running = False
        self.after_release_pan = None
        self.final_reads = 0
        self.direct_reset_reply = False

    def handle(self, method, path, payload=None):
        if (method, path) == ("POST", "/v1/commands") and payload["operation"] == "reset":
            self.release_seen = False
            if self.direct_reset_reply:
                status, value = super().handle(method, path, payload)
                return status, value["state"]
        if method == "DELETE" and path.startswith("/v1/lease/"):
            reply = super().handle(method, path, payload)
            self.release_seen = True
            if self.after_release_pan is not None:
                self.state["joints"][0]["position"] = self.after_release_pan
            return reply
        if (method, path) == ("GET", "/v1/state") and self.release_seen:
            self.final_reads += 1
            if self.final_state_failure:
                self.calls.append((method, path, deepcopy(payload)))
                raise ConnectionError("TEST ONLY final state reply lost")
            reply = super().handle(method, path, payload)
            if self.final_state_running:
                reply[1]["running"] = True
            return reply
        return super().handle(method, path, payload)


class ModelRuntime(FakeRuntime):
    def __init__(self, heads):
        super().__init__(rows=20)
        self.heads, self.inputs, self.after = deepcopy(heads), [], None

    def decide(self, *args):
        return ScriptedRuntime.decide(self, *args)


class PoseTrialTests(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(torch.cuda.is_available(), "Run with CUDA_VISIBLE_DEVICES=-1")
        self.temp = tempfile.TemporaryDirectory(prefix="astra-five-pose-fake-only-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.spec = fixture_spec(self.root / "assets")
        self.fixture = FreshStateFixture(self.spec)
        self.clock = Clock()
        self.names = self.spec["joint_order"]
        self.start = {joint["name"]: joint["position"] for joint in self.fixture.initial["joints"]}
        self.spec["phase2_setup"] = {"arm_start_radians": deepcopy(self.start)}
        self.cases = []
        for index in range(5):
            targets = deepcopy(self.start)
            targets["shoulder_pan"] = .2 + .01 * index
            self.cases.append({"case_id": f"fixture-pose-{index+1}", "role": "evaluation",
                               "instruction": f"Reach the named absolute joint positions for fixture pose {index+1}.",
                               "start": {"positions": deepcopy(self.start), "velocities": dict.fromkeys(self.names, 0.),
                                         "position_tolerance": .002, "velocity_tolerance": .002},
                               "targets": targets})
        self.config = {"objective": {"kind": "five_pose_before_after"}, "trial_mode": "FULL", "live_enabled": True,
                       "cases": deepcopy(self.cases), "caps": deepcopy(CAPS), "per_run_caps": deepcopy(PER_RUN)}

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def motor_commands(self):
        return [payload for method, path, payload in self.fixture.calls
                if (method, path) == ("POST", "/v1/commands") and payload["operation"] == "move_joints"]

    def executor(self, heads, *, name="runs", per_run=None, caps=None):
        runtime = ModelRuntime(heads)
        executor = pose.PoseTrialExecutor(runtime, ConsistentTransport(self.fixture), self.spec,
                                          self.spec["manual_refs"], self.root / name,
                                          caps or CAPS, per_run or PER_RUN, clock=self.clock)
        return executor, runtime

    def verify_reference(self, ref):
        self.assertEqual(hashlib.sha256(Path(ref["path"]).read_bytes()).hexdigest(), ref["sha256"])

    def test_config_accepts_generic_absolute_targets_and_rejects_incomplete_or_unsafe_cases(self):
        pose.validate_pose_config(self.config, self.spec)
        for kind in ("four-cases", "duplicate-id", "missing-joint", "nonfinite", "limit", "wrong-start", "wrong-velocity", "all-wrong-start", "all-wrong-velocity", "loose-position", "loose-velocity"):
            with self.subTest(kind=kind):
                changed = deepcopy(self.config)
                if kind == "four-cases": changed["cases"].pop()
                elif kind == "duplicate-id": changed["cases"][1]["case_id"] = changed["cases"][0]["case_id"]
                elif kind == "missing-joint": changed["cases"][0]["targets"].pop(self.names[-1])
                elif kind == "nonfinite": changed["cases"][0]["targets"][self.names[0]] = float("nan")
                elif kind == "limit": changed["cases"][0]["targets"][self.names[0]] = 2.
                elif kind == "wrong-start": changed["cases"][0]["start"]["positions"][self.names[0]] += .1
                elif kind == "wrong-velocity": changed["cases"][0]["start"]["velocities"][self.names[0]] = .1
                elif kind == "all-wrong-start":
                    for case in changed["cases"]: case["start"]["positions"][self.names[0]] += .03
                elif kind == "all-wrong-velocity":
                    for case in changed["cases"]: case["start"]["velocities"][self.names[0]] = .1
                elif kind == "loose-position":
                    for case in changed["cases"]: case["start"]["position_tolerance"] = .1
                else:
                    for case in changed["cases"]: case["start"]["velocity_tolerance"] = .1
                with self.assertRaises(ValueError):
                    pose.validate_pose_config(changed, self.spec)

    def test_real_fake_movement_and_fresh_final_state_override_stale_legacy_state(self):
        self.fixture.after_release_pan = .23
        executor, runtime = self.executor([head([.02, 0, 0, 0, 0, 0]), head(stops=(-1., 1.))])
        result = executor.run_case("pose-1", self.cases[0], "baseline", threading.Event())
        self.assertEqual(result["status"], "pose_measured")
        self.assertTrue(result["comparable"])
        self.assertEqual(result["end_status"], "model_stopped")
        self.assertEqual(result["actual_radians"]["shoulder_pan"], .23)
        self.assertEqual(len(self.motor_commands()), 1)
        self.assertEqual(len(runtime.inputs), 2)
        self.assertIn("Actual completed tool result", str(runtime.inputs[1]["messages"]))
        self.assertEqual(self.fixture.final_reads, 1)
        self.assertEqual(self.fixture.calls[-1][:2], ("GET", "/v1/state"))
        expected_signed = {name: math.degrees(self.cases[0]["targets"][name] - result["actual_radians"][name]) for name in self.names}
        for name in self.names:
            self.assertAlmostEqual(result["signed_error_degrees"][name], expected_signed[name])
            self.assertAlmostEqual(result["absolute_error_degrees"][name], abs(expected_signed[name]))
        self.assertAlmostEqual(result["mean_absolute_error_degrees"], sum(map(abs, expected_signed.values())) / 6)
        self.assertAlmostEqual(result["max_absolute_error_degrees"], max(map(abs, expected_signed.values())))
        legacy = read_reference(result["legacy_result_ref"])
        self.assertAlmostEqual(legacy["final_state"]["joints"][0]["position"], .121)
        self.assertNotEqual(result["final_state_ref"], result["legacy_result_ref"])
        self.assertEqual(read_reference(result["final_state_ref"])["joints"][0]["position"], .23)
        self.assertNotIn("score", result)
        for key in ("legacy_result_ref", "final_state_ref", "paired_start_ref", "reset_ref"):
            self.verify_reference(result[key])
        self.assertEqual(len(result["decision_refs"]), 2)
        for ref in result["decision_refs"]:
            self.verify_reference(ref)

    def test_failed_paired_start_stops_before_motion_and_cannot_replay(self):
        self.fixture.wrong_reset = True
        executor, runtime = self.executor([head([.02, 0, 0, 0, 0, 0])])
        result = executor.run_case("bad-start", self.cases[0], "baseline", threading.Event())
        self.assertFalse(result["comparable"])
        self.assertEqual(result["status"], "pose_uncomparable")
        self.assertEqual(self.motor_commands(), [])
        self.assertEqual(runtime.inputs, [])
        self.assertTrue(executor.blocked)
        before = len(self.fixture.calls)
        with self.assertRaises((UnknownExecution, ValueError)):
            executor.run_case("no-replacement", self.cases[0], "baseline", threading.Event())
        self.assertEqual(len(self.fixture.calls), before)

    def test_actual_worker_direct_state_reset_shape_is_preserved_and_comparable(self):
        self.fixture.direct_reset_reply = True
        executor, runtime = self.executor([head([.02, 0, 0, 0, 0, 0]), head(stops=(-1., 1.))])
        result = executor.run_case("direct-reset", self.cases[0], "baseline", threading.Event())
        self.assertTrue(result["comparable"], result["comparability_errors"])
        reset = read_reference(result["reset_ref"])
        self.assertEqual(reset["reply"]["backend"], "isaac")
        self.assertIn("joints", reset["reply"])
        self.assertNotIn("state", reset["reply"])
        self.assertEqual(len(runtime.inputs), 2)
        self.assertEqual(len(self.motor_commands()), 1)
        self.assertEqual(self.fixture.final_reads, 1)

    def test_unknown_reset_move_release_or_final_read_blocks_later_without_replay(self):
        for mode in ("reset", "move", "release", "final-read", "unpaused-final"):
            with self.subTest(mode=mode):
                self.fixture = FreshStateFixture(self.spec)
                if mode == "reset": self.fixture.lose_reset = True
                elif mode == "move": self.fixture.fail_move = True
                elif mode == "release": self.fixture.false_release = True
                elif mode == "final-read": self.fixture.final_state_failure = True
                else: self.fixture.final_state_running = True
                executor, runtime = self.executor([head([.02, 0, 0, 0, 0, 0]), head(stops=(-1., 1.))], name=mode)
                result = executor.run_case("uncertain", self.cases[0], "baseline", threading.Event())
                self.assertFalse(result["comparable"])
                self.assertEqual(result["status"], "pose_uncomparable")
                self.assertTrue(executor.blocked)
                if mode in {"final-read", "unpaused-final"}:
                    self.assertIsNone(result["mean_absolute_error_degrees"])
                before = len(self.fixture.calls)
                with self.assertRaises((UnknownExecution, ValueError)):
                    executor.run_case("cannot-replay", self.cases[0], "baseline", threading.Event())
                self.assertEqual(len(self.fixture.calls), before)
                resets = [p for m, path, p in self.fixture.calls if (m, path) == ("POST", "/v1/commands") and p["operation"] == "reset"]
                self.assertEqual(len(resets), 1)
                self.assertLessEqual(len(self.motor_commands()), 1)
                releases = [1 for m, path, p in self.fixture.calls if m == "DELETE" and path.startswith("/v1/lease/")]
                self.assertLessEqual(len(releases), 1)

    def test_known_decision_cap_has_honest_final_pose_and_runtime_end_status(self):
        executor, runtime = self.executor([head(), head()], per_run={**PER_RUN, "decisions": 2})
        result = executor.run_case("capped", self.cases[0], "baseline", threading.Event())
        self.assertTrue(result["comparable"])
        self.assertEqual(result["end_status"], "decision_cap")
        self.assertFalse(result["model_completed"])
        self.assertEqual(len(runtime.inputs), 2)
        self.assertEqual(self.motor_commands(), [])
        expected = math.degrees(.2 - .1) / 6
        self.assertAlmostEqual(result["mean_absolute_error_degrees"], expected)
        self.assertEqual(self.fixture.final_reads, 1)
        self.assertFalse(executor.blocked)

    def test_one_proposal_gate_and_existing_two_column_limits_cannot_be_bypassed(self):
        runtime = FakeRuntime(rows=20)
        baseline_ready = [False]
        manager = pose.PoseTrialCandidateManager(runtime, self.root / "candidates", "FULL", baseline_ready=lambda: baseline_ready[0])
        with self.assertRaises(ValueError):
            manager.propose("too-early", [update(rows=[0], deltas=[.25])])
        baseline_ready[0] = True
        proposal = manager.propose("one-edit", [update(rows=[0], deltas=[.25])])
        self.assertEqual(proposal["effective_changes"], 1)
        with self.assertRaises(ValueError): manager.propose("second", [update(rows=[1], deltas=[.25])])
        for operation in (lambda: manager.scale("s", "one-edit", [0., 0.], [1., 1.]),
                          lambda: manager.removals("r", "one-edit", list(range(10))),
                          lambda: manager.discard("one-edit")):
            with self.assertRaises(ValueError): operation()
        other = pose.PoseTrialCandidateManager(runtime, self.root / "bounds", "FULL", baseline_ready=lambda: True)
        groups = [update(column=column, rows=[0], deltas=[.25]) for column in range(3)]
        with self.assertRaisesRegex(ValueError, "two columns"):
            other.propose("too-wide", groups)
        with self.assertRaises(ValueError):
            other.propose("head-edit", [{"name": "head.weight", "column": 0, "rows": [0], "deltas": [.25]}])

    def service(self, heads, name="service-trial"):
        executor, runtime = self.executor(heads, name=name + "-runs")
        manager = pose.PoseTrialCandidateManager(runtime, self.root / (name + "-candidates"), "FULL")
        service = pose.PoseTrialService(self.config, runtime, executor, manager, self.root / name)
        return service, executor, runtime, manager

    def request_run(self, service, request_id, case, version):
        return service.request(request_id, "run", {"run_id": request_id + "-run", "case_id": case["case_id"], "version_id": version})

    def test_five_baseline_one_edit_five_edited_exact_order_and_all_thirty_errors(self):
        script = []
        for delta in [.02] * 5 + [.03] * 5:
            script += [head([delta, 0, 0, 0, 0, 0]), head(stops=(-1., 1.))]
        service, executor, runtime, manager = self.service(script)
        edit = [update(rows=[0], deltas=[.25])]
        for request_id, operation, arguments in (
                ("early-proposal", "propose", {"id": "too-early", "updates": edit}),
                ("early-namespace", "analysis", {"code": f"save_edit('too-early-namespace', {edit!r})"})):
            self.assertFalse(service.request(request_id, operation, arguments)["ok"])
        wrong = self.request_run(service, "wrong-baseline-order", self.cases[1], "baseline")
        self.assertFalse(wrong["ok"])
        self.assertEqual(runtime.inputs, [])
        self.assertEqual(self.fixture.calls, [])
        baseline = []
        for index, case in enumerate(self.cases):
            result = self.request_run(service, "before-" + str(index), case, "baseline")
            self.assertTrue(result["ok"], result)
            self.assertTrue(result["result"]["comparable"], result)
            baseline.append(result["result"])
        before_calls = len(self.fixture.calls)
        repeated = self.request_run(service, "before-0", self.cases[0], "baseline")
        self.assertEqual(repeated["result"], baseline[0])
        self.assertEqual(len(self.fixture.calls), before_calls)
        self.assertFalse(self.request_run(service, "duplicate-pair", self.cases[0], "baseline")["ok"])
        self.assertTrue(service.request("save-one-edit", "analysis", {"code": f"saved = save_edit('one-edit', {edit!r})"})["ok"])
        self.assertEqual(manager.original_proposal, "one-edit")
        self.assertFalse(service.request("second-edit", "propose", {"id": "second-edit", "updates": edit})["ok"])
        for operation, args in (("scale", {"id": "scaled", "original_id": "one-edit"}),
                                ("removals", {"prefix": "removed", "source_id": "one-edit", "seeds": list(range(10))}),
                                ("accept", {"id": "one-edit"}), ("discard", {"id": "one-edit"})):
            self.assertFalse(service.request("forbidden-" + operation, operation, args)["ok"])
        incomplete = service.request("before-edited-data", "comparison")["result"]
        self.assertEqual(incomplete["status"], "incomplete")
        self.assertIsNone(incomplete["mean_improvement_degrees"])
        self.assertIsNone(incomplete["improved"])
        self.assertFalse(self.request_run(service, "wrong-edited-order", self.cases[1], "one-edit")["ok"])
        edited = []
        for index, case in enumerate(self.cases):
            response = self.request_run(service, "after-" + str(index), case, "one-edit")
            self.assertTrue(response["ok"], response)
            self.assertTrue(response["result"]["comparable"], response)
            edited.append(response["result"])
        comparison = service.request("final-comparison", "comparison")["result"]
        self.assertEqual(comparison["status"], "complete")
        self.assertEqual(comparison["case_order"], [case["case_id"] for case in self.cases])
        self.assertEqual(comparison["paired_coverage"], {"paired_poses": 5, "required_poses": 5, "joint_values": 30, "required_joint_values": 30})
        baseline_errors, edited_errors = [], []
        for index, row in enumerate(comparison["poses"]):
            self.assertTrue(row["comparable_pair"])
            self.assertEqual(row["baseline"]["result_ref"], baseline[index]["result_ref"])
            self.assertEqual(row["edited"]["result_ref"], edited[index]["result_ref"])
            for joint in self.names:
                target = self.cases[index]["targets"][joint]
                before_q = .121 if joint == "shoulder_pan" else self.start[joint]
                after_q = .131 if joint == "shoulder_pan" else self.start[joint]
                before_error, after_error = math.degrees(abs(target-before_q)), math.degrees(abs(target-after_q))
                baseline_errors.append(before_error)
                edited_errors.append(after_error)
                self.assertAlmostEqual(row["baseline"]["absolute_error_degrees"][joint], before_error)
                self.assertAlmostEqual(row["edited"]["absolute_error_degrees"][joint], after_error)
                self.assertAlmostEqual(row["absolute_error_improvement_degrees"][joint], before_error-after_error)
        self.assertAlmostEqual(comparison["baseline_mean_absolute_error_degrees"], sum(baseline_errors)/30)
        self.assertAlmostEqual(comparison["edited_mean_absolute_error_degrees"], sum(edited_errors)/30)
        self.assertAlmostEqual(comparison["mean_improvement_degrees"], (sum(baseline_errors)-sum(edited_errors))/30)
        self.assertTrue(comparison["improved"])
        self.assertFalse(comparison["promotion_performed"])
        self.assertIsNone(manager.accepted)
        self.assertEqual(executor.counters, {"runs": 10, "motor_dispatches": 10, "decisions": 20, "resets": 10, "joint_commands": 10})
        self.assertEqual(len(self.motor_commands()), 10)
        self.assertFalse(self.request_run(service, "extra-eleventh", self.cases[0], "one-edit")["ok"])
        restored = service.request("restore-baseline", "select", {"id": "baseline"})
        self.assertTrue(restored["ok"], restored)
        self.assertEqual(runtime.version_id, "baseline")
        self.assertTrue(np.array_equal(runtime.read_weight("language.0.weight"), np.ones((20, 8), dtype=np.float32)))
        self.assertFalse(service.request("reapply-after-trial", "select", {"id": "one-edit"})["ok"])

    def test_uncomparable_pose_stops_trial_blocks_edits_and_cannot_claim_improvement(self):
        self.fixture.final_state_failure = True
        service, executor, runtime, manager = self.service([head([.02, 0, 0, 0, 0, 0]), head(stops=(-1., 1.))])
        response = self.request_run(service, "uncertain-first-pose", self.cases[0], "baseline")
        self.assertTrue(response["ok"], response)
        self.assertFalse(response["result"]["comparable"])
        self.assertTrue(service.stop.is_set())
        calls = len(self.fixture.calls)
        self.assertFalse(self.request_run(service, "must-not-continue", self.cases[1], "baseline")["ok"])
        self.assertEqual(len(self.fixture.calls), calls)
        self.assertFalse(service.request("no-edit", "analysis", {"code": f"save_edit('forbidden', {[update(rows=[0], deltas=[.25])]!r})"})["ok"])
        comparison = service.request("incomplete-comparison", "comparison")["result"]
        self.assertEqual(comparison["status"], "incomplete")
        self.assertIsNone(comparison["mean_improvement_degrees"])
        self.assertIsNone(comparison["improved"])
        self.assertEqual(comparison["paired_coverage"]["joint_values"], 0)
        self.assertFalse(comparison["promotion_performed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
