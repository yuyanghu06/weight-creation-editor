"""Independent CPU checks for the large-goal experiment software.

All observations and model outputs here are disposable fixtures. They do not
contact Isaac, start a listener, load Qwen or establish robot performance.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch

from src.astra_loop import goal_runner as goal
from src.astra_loop import general_goal as general
from src.astra_loop.run_logs import read_reference, reference
from tests.test_astra_goal_runner import Startup, EditingRuntime
from tests.test_astra_combined_runner import write_json
from tests.test_astra_loop_robot import ConsistentTransport, Clock, head, fixture_spec
from tests.test_astra_pose_trial import FreshStateFixture, ModelRuntime


PER = {"motor_dispatches": 160, "decisions": 256, "wall_seconds": 3600}
CAPS = {"runs": 50, "resets": 50, "motor_dispatches": 8000,
        "decisions": 12800, "joint_commands": 24000}


def case_for(kind, start, case_id="G01"):
    case = {"case_id": case_id, "role": "evaluation", "kind": kind,
            "instruction": "CPU fixture: perform the assigned " + kind + " goal.",
            "start": {"positions": deepcopy(start), "velocities": dict.fromkeys(start, 0.),
                      "position_tolerance": .002, "velocity_tolerance": .002}}
    if kind == "joint_target":
        case["targets"] = {**start, "shoulder_pan": 1.5}
        case["success_criteria"] = {"max_absolute_error_degrees": 2., "require_model_stop": True}
    elif kind == "visual_reach":
        case["success_criteria"] = {"description": "Open hand near and above the red block.",
                                    "judging": "native_astra_visual"}
    else:
        case["success_criteria"] = {"joint": "shoulder_pan", "lower_waypoint": -1.8,
                                    "upper_waypoint": 1.8, "min_span_radians": 3.6,
                                    "require_model_stop": True}
    return case


class MeasuredPanFixture(FreshStateFixture):
    """Command and measured response deliberately need not be the same angle."""
    def __init__(self, spec, measurements=(), final_problem=None):
        super().__init__(spec)
        self.measurements = list(measurements)
        self.final_problem = final_problem
        for joint in self.state["joints"]:
            limits = spec["joint_limits"][joint["name"]]
            joint.update(lower=limits["lower"], upper=limits["upper"])
        self.state["joints"][0]["position"] = 0.
        self.initial = deepcopy(self.state)
        for joint in self.manifest["configured_robot"]["runtime_joints"]:
            limits = spec["joint_limits"][joint["runtime_name"]]
            joint["limits"].update(lower=limits["lower"], upper=limits["upper"])

    def handle(self, method, path, payload=None):
        status, value = super().handle(method, path, payload)
        if ((method, path) == ("POST", "/v1/commands")
                and payload["operation"] == "move_joints" and self.measurements):
            measured = self.measurements.pop(0)
            self.state["joints"][0]["position"] = measured
            value["joints"] = deepcopy(self.state["joints"])
        if self.release_seen and method == "GET" and path.startswith("/v1/cameras/"):
            if self.final_problem == "missing-image":
                value["data_base64"] = ""
            elif self.final_problem == "stale-image":
                value["simulation_time"] -= 1.
        return status, value


class BroadRobot:
    def __init__(self, root, spec, rows):
        self.directory, self.spec = Path(root), spec
        self.directory.mkdir(parents=True)
        self.rows = list(rows)
        self.blocked, self.calls = False, []
        self.counters = dict.fromkeys(CAPS, 0)

    def run_case(self, run_id, case, version_id, stop):
        self.calls.append((run_id, deepcopy(case), version_id))
        (self.directory / run_id).mkdir()
        self.counters["runs"] += 1
        row = deepcopy(self.rows.pop(0))
        row.update(run_id=run_id, case_id=case["case_id"], case_role=case["role"],
                   version_id=version_id)
        row["result_ref"] = write_json(self.directory / run_id / "goal-result.json", row)
        return row


class LargeGoalTests(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(torch.cuda.is_available(), "Run with CUDA_VISIBLE_DEVICES=-1")
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(prefix="astra-large-goal-cpu-")
        self.addCleanup(self.temp.cleanup)
        self.root, self.index = Path(self.temp.name), 0
        for target in ("socket.socket", "subprocess.run", "subprocess.Popen"):
            guard = patch(target, side_effect=AssertionError("No network or process starts in CPU fixtures"))
            guard.start()
            self.addCleanup(guard.stop)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def motion(self, kind, heads, measurements=(), final_problem=None, per=None):
        self.index += 1
        spec = fixture_spec(self.root / f"assets-{self.index}")
        spec["joint_limits"]["shoulder_pan"] = {"lower": -1.91986, "upper": 1.91986}
        fixture = MeasuredPanFixture(spec, measurements, final_problem)
        start = {j["name"]: j["position"] for j in fixture.initial["joints"]}
        spec["phase2_setup"] = {"arm_start_radians": deepcopy(start)}
        case = case_for(kind, start)
        runtime = ModelRuntime(heads)
        executor = goal.GoalExecutor(runtime, ConsistentTransport(fixture), spec,
            spec["manual_refs"], self.root / f"runs-{self.index}", CAPS, per or PER, clock=Clock())
        return executor, fixture, runtime, case

    def startup(self, kind):
        self.index += 1
        fixture = Startup(self.root / f"startup-{self.index}")
        start = fixture.config["goal"]["start"]["positions"]
        case = case_for(kind, start)
        if kind == "joint_target":
            case["targets"]["shoulder_pan"] = .9
        elif kind == "joint_sweep":
            case["success_criteria"].update(lower_waypoint=-.9, upper_waypoint=.9, min_span_radians=1.8)
        fixture.config.update(goal=case, per_test_caps=deepcopy(PER),
                              output_directory="docs/astra-trails/fixture-experiment")
        fixture.config["goal_definition_ref"] = write_json(fixture.root / "metadata/large-goals.json", {"cases": [case]})
        fixture.output = fixture.root / fixture.config["output_directory"]
        fixture.repin()
        return fixture

    def visual_service(self, *, completed=True):
        self.index += 1
        root = self.root / f"visual-service-{self.index}"
        spec = fixture_spec(root / "assets")
        case = case_for("visual_reach", dict.fromkeys(spec["joint_order"], 0.), "G04")
        refs = []
        for camera in ("front", "wrist"):
            path = root / f"{camera}.png"
            path.write_bytes(("CPU fixture image " + camera).encode())
            refs.append({"camera": camera, "image_ref": reference(path)})
        row = {"comparable": True, "goal_kind": "visual_reach", "goal_met": None,
               "requires_native_judgment": True, "final_views_fresh": True,
               "model_completed": completed, "end_status": "model_stopped" if completed else "decision_cap",
               "success_criteria": deepcopy(case["success_criteria"]), "final_view_refs": refs}
        config = {"experiment_id": "visual-native-fixture", "goal": case,
                  "manual_refs": spec["manual_refs"], "allowances": {"python_executions": 300, "model_tests": 50},
                  "per_test_caps": deepcopy(PER)}
        runtime = EditingRuntime(rows=12)
        robot = BroadRobot(root / "runs", spec, [row, row])
        manager = goal.GoalCandidateManager(runtime, root / "candidates", "FULL")
        service = goal.GoalService(config, runtime, robot, manager, root / "service")
        return service, robot, row

    def visual_findings(self, row, outcome="failure", run_id="measured"):
        return {"visual_judgment": {"run_id": run_id, "outcome": outcome,
                "explanation": "CPU fixture judgment; actual experiments require native Astra to inspect the images.",
                "evidence_refs": [deepcopy(x["image_ref"]) for x in row["final_view_refs"]]}}

    def test_three_goal_kinds_bind_their_real_criteria_without_broad_targets(self):
        for kind in ("joint_target", "visual_reach", "joint_sweep"):
            with self.subTest(kind=kind):
                fixture = self.startup(kind)
                config = goal.read_config(fixture.config_path)
                goal.verify_startup(config, fixture.ready_path, fixture.ready_sha)
                self.assertNotIn("targets", config["goal"] if kind != "joint_target" else {})
                fixture.config["goal"]["success_criteria"]["unexpected_assignment_change"] = True
                fixture.repin()
                with self.assertRaises((ValueError, KeyError)):
                    goal.verify_startup(goal.read_config(fixture.config_path), fixture.ready_path, fixture.ready_sha)

    def test_actual_five_assignments_are_large_and_include_two_honest_broad_goals(self):
        root = Path(__file__).resolve().parents[1]
        assignment = json.loads((root / "milestones/astra-large-goals-20261116/goals.json").read_bytes())
        spec = json.loads((root / goal.SPEC_PATH).read_bytes())
        cases = assignment["cases"]
        self.assertEqual([case["kind"] for case in cases], ["joint_target"] * 3 + ["visual_reach", "joint_sweep"])
        self.assertEqual([case["case_id"] for case in cases], [f"G0{n}" for n in range(1, 6)])
        self.assertEqual(assignment["per_test_caps"], PER)
        for case in cases:
            general.validate_goal(case, spec)
        for case in cases[:3]:
            changes = [abs(case["targets"][name] - case["start"]["positions"][name]) for name in spec["joint_order"]]
            self.assertGreaterEqual(max(changes), 1.19)
        self.assertNotIn("targets", cases[3])
        self.assertNotIn("targets", cases[4])
        criteria = cases[4]["success_criteria"]
        limits = spec["joint_limits"][criteria["joint"]]
        self.assertGreaterEqual(criteria["min_span_radians"] / (limits["upper"] - limits["lower"]), .9)

    def test_docs_logs_are_bounded_and_same_experiment_cannot_move_to_refill(self):
        fixture = self.startup("visual_reach")
        stopped = fixture.run()
        self.assertTrue(read_reference(stopped)["lock_released"])
        fixture.config["output_directory"] = "docs/astra-trails/replacement"
        fixture.repin()
        with self.assertRaises(FileExistsError):
            fixture.run()
        self.assertEqual(fixture.events.count("load"), 1)
        for path in ("docs/astra-trails", "docs/other", "../outside", "logs"):
            fixture.config["output_directory"] = path
            fixture.repin()
            with self.subTest(path=path), self.assertRaises(ValueError):
                goal.read_config(fixture.config_path)

    def test_long_caps_are_exact_integers_and_preserve_fifty_rollout_allowance(self):
        fixture = self.startup("joint_sweep")
        self.assertGreaterEqual(PER["motor_dispatches"], math.ceil(1.8/.05) + math.ceil(3.6/.05))
        goal.read_config(fixture.config_path)
        for key, value in (("motor_dispatches", 161), ("decisions", 256.), ("wall_seconds", 3601)):
            fixture.config["per_test_caps"] = {**PER, key: value}
            fixture.repin()
            with self.subTest(key=key), self.assertRaises(ValueError):
                goal.read_config(fixture.config_path)
        fixture.config["per_test_caps"] = deepcopy(PER)
        fixture.config["allowances"]["model_tests"] = 51
        fixture.repin()
        with self.assertRaises(ValueError):
            goal.read_config(fixture.config_path)

    def test_build_derives_large_aggregate_caps_without_extra_model_allowance(self):
        fixture = self.startup("visual_reach")
        seen = {}
        def robot(runtime, transport, spec, manuals, directory, caps, per):
            seen.update(caps=caps, per=per)
            return object()
        goal.build_service(fixture.config, fixture.runtime, fixture.spec, fixture.root / "built",
            transport_factory=lambda _: object(), candidate_factory=lambda *args: object(),
            robot_factory=robot, service_factory=lambda *args: object())
        self.assertEqual(seen, {"caps": {**CAPS, "joint_commands": 48000}, "per": PER})

    def test_actual_small_movement_does_not_complete_a_large_exact_target(self):
        executor, fixture, runtime, case = self.motion("joint_target",
            [head([.02, 0, 0, 0, 0, 0]), head(stops=(-1., 1.))], [.021])
        result = executor.run_case("large-target", case, "baseline", threading.Event())
        self.assertTrue(result["comparable"], result)
        self.assertFalse(result["goal_met"])
        self.assertTrue(result["model_completed"])
        self.assertEqual(result["actual_radians"]["shoulder_pan"], .021)
        self.assertAlmostEqual(result["changed_joint_mean_absolute_error_degrees"], math.degrees(1.5-.021))
        self.assertAlmostEqual(result["max_absolute_error_degrees"], math.degrees(1.5-.021))
        self.assertTrue(result["final_views_fresh"])
        self.assertEqual([x["camera"] for x in result["final_view_refs"]], ["front", "wrist"])
        self.assertEqual(len(runtime.inputs), 2)
        self.assertIsNone(fixture.lease)

    def test_exact_success_needs_two_degree_accuracy_and_a_natural_stop(self):
        for stopped in (True, False):
            with self.subTest(stopped=stopped):
                heads = [head([.02, 0, 0, 0, 0, 0])]
                if stopped:
                    heads.append(head(stops=(-1., 1.)))
                executor, _, _, case = self.motion("joint_target", heads, [1.48],
                    per=PER if stopped else {**PER, "decisions": 1})
                result = executor.run_case("accuracy", case, "baseline", threading.Event())
                self.assertTrue(result["comparable"], result)
                self.assertEqual(result["goal_met"], stopped)
                self.assertLess(result["max_absolute_error_degrees"], 2.)
                self.assertEqual(result["model_completed"], stopped)

    def test_visual_reach_runs_without_any_surrogate_joint_target_or_distance(self):
        executor, fixture, runtime, case = self.motion("visual_reach", [head(stops=(-1., 1.))])
        result = executor.run_case("visual", case, "baseline", threading.Event())
        self.assertTrue(result["comparable"], result)
        self.assertTrue(result["requires_native_judgment"])
        self.assertIsNone(result["goal_met"])
        self.assertIsNone(result["sweep_measurement"])
        self.assertNotIn("targets", case)
        self.assertNotIn("target_radians", result)
        self.assertNotIn("mean_absolute_error_degrees", result)
        self.assertNotIn("distance", result)
        self.assertTrue(result["final_views_fresh"])
        self.assertIn(case["instruction"], str(runtime.inputs[0]["messages"]))
        self.assertIsNone(fixture.lease)

    def test_sweep_uses_confirmed_positions_and_rejects_wrong_order_or_small_motion(self):
        for values, met in (([-1.81, 1.81], True), ([1.81, -1.81], False), ([-.02, .02], False)):
            with self.subTest(measured=values):
                executor, _, _, case = self.motion("joint_sweep",
                    [head([.02, 0, 0, 0, 0, 0]), head([.02, 0, 0, 0, 0, 0]), head(stops=(-1., 1.))], values)
                result = executor.run_case("sweep", case, "baseline", threading.Event())
                self.assertTrue(result["comparable"], result)
                self.assertEqual(result["goal_met"], met)
                measured = result["sweep_measurement"]
                self.assertFalse(measured["commanded_targets_used"])
                self.assertEqual(measured["ordered_waypoints_reached"], met)
                self.assertAlmostEqual(measured["span_radians"], max([0., *values]) - min([0., *values]))
                self.assertEqual([s["position_radians"] for s in measured["samples"]], [0., *values, values[-1]])
                self.assertTrue(all("measured_reply_ref" in s for s in measured["samples"][1:-1]))

    def test_sweep_cannot_succeed_from_commanded_targets_in_place_of_measured_angles(self):
        executor, _, _, case = self.motion("joint_sweep",
            [head([.02, 0, 0, 0, 0, 0]), head([.02, 0, 0, 0, 0, 0]), head(stops=(-1., 1.))], [-.02, .02])
        result = executor.run_case("command-not-achievement", case, "baseline", threading.Event())
        directory = executor.directory / "command-not-achievement"
        count = 0
        for path in sorted((directory / "robot/events").glob("*.json")):
            record = json.loads(path.read_bytes())
            if record["event"].get("kind") != "issued":
                continue
            value = (-1.81, 1.81)[count]
            record["event"]["motion"]["targets"]["shoulder_pan"] = value
            raw_path = directory / "robot" / record["event"]["post_state_raw_ref"]
            raw = json.loads(raw_path.read_bytes())
            raw["motion"]["targets"]["shoulder_pan"] = value
            record["snapshot"]["measured_state"]["motion"]["targets"]["shoulder_pan"] = value
            raw_path.write_text(json.dumps(raw))
            path.write_text(json.dumps(record))
            count += 1
        measured = general.sweep_measurement(case, directory, executor.spec,
            read_reference(result["reset_ref"])["reply"]["state"], result["final_state"])
        self.assertEqual(count, 2)
        self.assertAlmostEqual(measured["span_radians"], .04)
        self.assertFalse(measured["ordered_waypoints_reached"])
        self.assertFalse(measured["required_span_reached"])

    def test_sweep_rejects_unconfirmed_event_or_reply_mismatch(self):
        executor, _, _, case = self.motion("joint_sweep",
            [head([.02, 0, 0, 0, 0, 0]), head(stops=(-1., 1.))], [-1.81])
        result = executor.run_case("bad-evidence", case, "baseline", threading.Event())
        directory = executor.directory / "bad-evidence"
        for path in sorted((directory / "robot/events").glob("*.json")):
            record = json.loads(path.read_bytes())
            if record["event"].get("kind") == "issued":
                record["snapshot"]["measured_state"]["joints"][0]["position"] = 1.81
                path.write_text(json.dumps(record))
                break
        with self.assertRaisesRegex(ValueError, "differ"):
            general.sweep_measurement(case, directory, executor.spec,
                read_reference(result["reset_ref"])["reply"]["state"], result["final_state"])

    def test_known_sweep_cap_does_not_claim_success_despite_measured_span(self):
        executor, _, _, case = self.motion("joint_sweep",
            [head([.02, 0, 0, 0, 0, 0]), head([.02, 0, 0, 0, 0, 0])], [-1.81, 1.81],
            per={**PER, "decisions": 2})
        result = executor.run_case("capped", case, "baseline", threading.Event())
        self.assertTrue(result["comparable"], result)
        self.assertTrue(result["sweep_measurement"]["ordered_waypoints_reached"])
        self.assertFalse(result["goal_met"])
        self.assertEqual(result["end_status"], "decision_cap")
        self.assertFalse(result["model_completed"])
        self.assertFalse(executor.blocked)

    def test_missing_or_stale_final_images_block_later_executions_and_success(self):
        for problem in ("missing-image", "stale-image"):
            for kind in ("joint_target", "visual_reach", "joint_sweep"):
                with self.subTest(problem=problem, kind=kind):
                    executor, fixture, _, case = self.motion(kind,
                        [head([.02, 0, 0, 0, 0, 0]), head(stops=(-1., 1.))], [1.48], problem)
                    result = executor.run_case("missing", case, "baseline", threading.Event())
                    self.assertFalse(result["comparable"])
                    self.assertFalse(result["final_views_fresh"])
                    self.assertFalse(result["goal_met"])
                    self.assertTrue(executor.blocked)
                    before = len(fixture.calls)
                    with self.assertRaises(Exception):
                        executor.run_case("cannot-replay", case, "baseline", threading.Event())
                    self.assertEqual(len(fixture.calls), before)

    def test_unknown_final_state_blocks_broad_goal_without_replay(self):
        executor, fixture, _, case = self.motion("visual_reach", [head(stops=(-1., 1.))])
        fixture.final_state_failure = True
        result = executor.run_case("unknown-state", case, "baseline", threading.Event())
        self.assertFalse(result["comparable"])
        self.assertTrue(executor.blocked)
        self.assertFalse(result["final_view_refs"])
        before = len(fixture.calls)
        with self.assertRaises(Exception):
            executor.run_case("no-replacement", case, "baseline", threading.Event())
        self.assertEqual(len(fixture.calls), before)

    def test_visual_comparison_has_no_automatic_numeric_best_or_pose_score(self):
        service, robot, _ = self.visual_service()
        args = {"run_id": "measured", "version_id": "baseline"}
        result = service.request("original", "run", args)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result, service.request("original", "run", args))
        self.assertEqual(service.counts, {"python_executions": 0, "model_tests": 1})
        self.assertEqual(len(robot.calls), 1)
        self.assertTrue(service.request("second", "run", {"run_id": "retake", "version_id": "baseline"})["ok"])
        report = service.request("compare", "comparison", {"before_run_id": "measured", "after_run_id": "retake"})
        self.assertTrue(report["ok"], report)
        report = report["result"]
        self.assertIsNone(report["best_measured"])
        self.assertTrue(report["requires_native_judgment"])
        self.assertTrue(report["paired_comparison"]["comparable"])
        self.assertTrue(report["paired_comparison"]["requires_native_judgment"])
        self.assertNotIn("mean_error_improvement_degrees", report["paired_comparison"])
        self.assertFalse(report["checkpoint_promotion"])
        self.assertEqual(service.counts["model_tests"], 2)

    def test_visual_finish_requires_selected_actual_run_and_both_unchanged_images(self):
        for invalid in ("missing", "wrong-run", "one-image", "other-image", "tampered-image"):
            with self.subTest(invalid=invalid):
                service, _, row = self.visual_service()
                self.assertTrue(service.request("run", "run", {"run_id": "measured", "version_id": "baseline"})["ok"])
                findings = self.visual_findings(row)
                if invalid == "missing":
                    findings = {}
                elif invalid == "wrong-run":
                    findings["visual_judgment"]["run_id"] = "not-measured"
                elif invalid == "one-image":
                    findings["visual_judgment"]["evidence_refs"].pop()
                elif invalid == "other-image":
                    findings["visual_judgment"]["evidence_refs"].reverse()
                else:
                    Path(row["final_view_refs"][0]["image_ref"]["path"]).write_bytes(b"changed after measurement")
                reply = service.request("finish", "finish", {"version_id": "baseline", "explanation": "Fixture only.", "findings": findings})
                self.assertFalse(reply["ok"], reply)
                self.assertFalse(service.finished)
                self.assertEqual(service.counts["model_tests"], 1)
                self.assertTrue(service.request("stop", "stop")["ok"])

    def test_visual_known_failure_or_uncertainty_can_finish_but_capped_success_cannot(self):
        for outcome, completed, accepted in (("failure", True, True), ("uncertain", False, True), ("success", False, False), ("success", True, True)):
            with self.subTest(outcome=outcome, completed=completed):
                service, _, row = self.visual_service(completed=completed)
                self.assertTrue(service.request("run", "run", {"run_id": "measured", "version_id": "baseline"})["ok"])
                reply = service.request("finish", "finish", {"version_id": "baseline", "explanation": "Fixture judgment.",
                    "findings": self.visual_findings(row, outcome)})
                self.assertEqual(reply["ok"], accepted, reply)
                self.assertEqual(service.finished, accepted)
                self.assertFalse(service.robot.blocked)
                self.assertEqual(service.counts["model_tests"], 1)
                if accepted:
                    self.assertEqual(reply["result"]["final_chosen"]["findings"]["visual_judgment"]["outcome"], outcome)
                    self.assertEqual(reply["result"]["shutdown_operation"], "stop")
                    self.assertTrue((service.directory / "final-judgment.json").exists())
                self.assertTrue(service.request("stop", "stop")["ok"])

    def test_visual_unknown_execution_blocks_judgment_even_with_prior_images(self):
        service, _, row = self.visual_service()
        self.assertTrue(service.request("run", "run", {"run_id": "measured", "version_id": "baseline"})["ok"])
        service.blocked = True
        reply = service.request("finish", "finish", {"version_id": "baseline", "explanation": "Old images cannot resolve unknown execution.",
            "findings": self.visual_findings(row, "success")})
        self.assertFalse(reply["ok"])
        self.assertIsNone(service.final_judgment)
        self.assertTrue(service.request("read-only", "analysis", {"code": "print('historical evidence only')"})["ok"])
        self.assertEqual(service.counts, {"python_executions": 1, "model_tests": 1})
        self.assertTrue(service.request("stop", "stop")["ok"])


if __name__ == "__main__":
    unittest.main()
