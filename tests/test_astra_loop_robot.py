"""Independent robot-support checks using real RobotSession and fake transport only."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import threading
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from src.tools import RobotSession, TransportError
from fixtures import FakeTransport, fixture_spec
from test_phase1_executor import ExecutorFixture
from src.astra_loop.robot_runtime import RobotExecutor, UnknownExecution, RunEnded, decode_proposal, verify_start, score_case


def head(motors=None, stops=(-1., -1.), returning=1.):
    return {"motors": list(motors or [0.] * 6), "stop_logits": list(stops), "return_logit": returning}


class Clock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class ResetFixture(ExecutorFixture):
    def __init__(self, spec):
        super().__init__(spec)
        self.initial = deepcopy(self.state)
        self.lose_reset = False
        self.wrong_reset = False
        self.false_release = False

    def handle(self, method, path, payload=None):
        if (method, path) == ("POST", "/v1/commands") and payload["operation"] == "reset":
            self.calls.append((method, path, deepcopy(payload)))
            assert payload["lease_id"] == self.lease
            self.state = deepcopy(self.initial)
            if self.wrong_reset:
                self.state["joints"][0]["position"] += .1
            if self.lose_reset:
                raise ConnectionError("TEST ONLY: reset occurred, reply lost")
            return 200, {"status": "reset", "state": deepcopy(self.state)}
        if method == "DELETE" and path.startswith("/v1/lease/") and self.false_release:
            self.calls.append((method, path, deepcopy(payload)))
            return 200, {"released": False}
        return super().handle(method, path, payload)


class ConsistentTransport(FakeTransport):
    def request(self, *args, **kwargs):
        # Existing fixtures import tools as a top-level package. The new support
        # imports src.tools; convert only the fixture's exception namespace.
        from tools import TransportError as FixtureTransportError
        try:
            return super().request(*args, **kwargs)
        except FixtureTransportError as error:
            raise TransportError(str(error), error.reply) from error


class ScriptedRuntime:
    identity = {"checkpoint": {"manifest_sha256": "CPU-FAKE-ONLY"}}
    version_id = "baseline"

    def __init__(self, heads, after=None):
        self.heads, self.after, self.inputs = deepcopy(heads), after, []

    def decide(self, live, log, decision_id):
        index = len(self.inputs)
        if index >= len(self.heads):
            raise AssertionError("The fixture may not invent an extra model decision")
        self.inputs.append(deepcopy(live))
        context = log.start_decision(decision_id, live)
        result = log.finish_decision(context, {"stop_reason": "action_marker", "generated_text": "TEST ONLY own model action.<|robot_action|>",
            "generated_token_ids": [3, 64], "raw_head": self.heads[index]}, [])
        if self.after:
            self.after(index)
        return result


class RobotCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="astra-robot-fake-only-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.spec = fixture_spec(self.root / "assets")
        self.fixture = ResetFixture(self.spec)
        self.events, self.raw = [], {}
        def recorded(event, raw, snapshot):
            self.events.append(deepcopy(event))
            self.raw.update(raw)
        self.session = RobotSession({"example_id": "NEW-ASTRA-FIXTURE", "attempt_id": "only-attempt",
            "phase": "astra_loop_test", "owner": "TEST-ONLY-EXCLUSIVE"}, ConsistentTransport(self.fixture), self.spec, recorded)
        self.clock = Clock()
        self.case = {"case_id": "fixed-eval", "role": "evaluation", "instruction": "TEST ONLY: move shoulder pan to .2 radians.",
            "start": {"positions": {j["name"]: j["position"] for j in self.fixture.state["joints"]},
                      "velocities": {j["name"]: j["velocity"] for j in self.fixture.state["joints"]},
                      "position_tolerance": .002, "velocity_tolerance": .002}, "targets": {"shoulder_pan": .2}}

    def commands(self):
        return [payload for method, path, payload in self.fixture.calls if (method, path) == ("POST", "/v1/commands") and payload["operation"] == "move_joints"]

    def executor(self, runtime, caps=None, per_run=None, name="executor"):
        return RobotExecutor(runtime, ConsistentTransport(self.fixture), self.spec, self.spec["manual_refs"], self.root / name,
            caps or {"runs": 29, "motor_dispatches": 87, "decisions": 232, "resets": 29},
            per_run or {"motor_dispatches": 3, "decisions": 8, "wall_seconds": 120}, clock=self.clock)

    def test_raw_deadband_duration_and_whole_proposal_rejections_without_transport(self):
        raw = head([.002, -.002, .0021, 0, 0, 0])
        decoded = decode_proposal(raw, self.fixture.state, self.spec)
        self.assertEqual(decoded["raw"], raw)
        self.assertEqual(decoded["effective_motors"], [0., 0., .0021, 0., 0., 0.])
        self.assertEqual(decoded["calls"], [{"tool": "elbow_flex", "delta_radians": .0021}])
        self.assertEqual(decoded["duration_seconds"], .1)
        valid = decode_proposal(head([.05, -.02, 0, 0, 0, 0]), self.fixture.state, self.spec)
        self.assertAlmostEqual(valid["duration_seconds"], .75)
        self.assertEqual(valid["joint_commands"], 2)
        self.assertEqual(valid["motor_dispatches"], 1)
        self.assertEqual(decode_proposal(head(returning=0., stops=(0., -1.)), self.fixture.state, self.spec)["kind"], "stop_turn")
        invalid = [head([.01] * 4 + [0, 0]), head([.01, 0, 0, 0, 0, 0], stops=(1, -1)),
                   head(stops=(0, 0)), head(returning=-.0001), head([float("nan"), 0, 0, 0, 0, 0]), head([.051, 0, 0, 0, 0, 0])]
        before = len(self.fixture.calls)
        for proposal in invalid:
            with self.subTest(proposal=proposal), self.assertRaises(ValueError):
                decode_proposal(proposal, self.fixture.state, self.spec)
        self.assertEqual(len(self.fixture.calls), before)
        slow = deepcopy(self.fixture.state)
        slow["joints"][0]["max_command_speed"] = .001
        with self.assertRaisesRegex(ValueError, "maximum shared duration"):
            decode_proposal(head([.05, 0, 0, 0, 0, 0]), slow, self.spec)
        limit = deepcopy(self.fixture.state)
        limit["joints"][0]["position"] = .999
        with self.assertRaisesRegex(ValueError, "native limits"):
            decode_proposal(head([.01, 0, 0, 0, 0, 0]), limit, self.spec)

    def test_real_session_hold_group_stop_refresh_endstop_exact_raw_feedback_and_counts(self):
        runtime = ScriptedRuntime([head([.002, -.002, 0, 0, 0, 0]), head([.02, -.01, 0, .01, 0, 0]),
                                   head(stops=(1, -1)), head(stops=(-1, 1))])
        executor = self.executor(runtime)
        result = executor.run_case("one-new-run", self.case, "baseline", threading.Event())
        self.assertEqual(result["status"], "model_stopped")
        self.assertEqual((result["motor_dispatches"], result["decisions"]), (1, 4))
        self.assertEqual(executor.counters, {"runs": 1, "motor_dispatches": 1, "decisions": 4, "resets": 1, "joint_commands": 3})
        self.assertEqual(len(self.commands()), 1)
        command = self.commands()[0]["arguments"]
        self.assertEqual(set(command["targets"]), {"shoulder_pan", "shoulder_lift", "wrist_flex"})
        self.assertAlmostEqual(command["targets"]["shoulder_pan"], .12)
        self.assertAlmostEqual(command["duration"], .3)
        self.assertAlmostEqual(self.fixture.state["simulation_time"], .3)
        self.assertAlmostEqual(result["score"], .21)
        self.assertIsNone(self.fixture.lease)
        self.assertEqual(runtime.inputs[3]["turn_id"], 2)
        self.assertEqual([m["role"] for m in runtime.inputs[3]["messages"]], ["system", "user"])
        self.assertIn('"tool":"stop_turn"', runtime.inputs[3]["messages"][1]["content"][-1]["text"])
        self.assertNotIn("TEST ONLY own model action", str(runtime.inputs[3]["messages"]))
        self.assertIn('"physics_advanced":false', str(runtime.inputs[1]["messages"]))
        interpretation = json.loads((executor.directory / "one-new-run/decision-001/interpretation.json").read_bytes())
        self.assertEqual(interpretation["raw"]["motors"], [.002, -.002, 0, 0, 0, 0])
        self.assertEqual(interpretation["effective_motors"], [0.] * 6)

    def test_false_return_prevents_all_proposed_motor_and_control_transport_and_runtime_cleanup_is_separate(self):
        for label, motors in (("finite", [.02, 0, 0, 0, 0, 0]), ("nonfinite", [float("nan"), 0, 0, 0, 0, 0])):
            with self.subTest(raw_motors=label):
                runtime = ScriptedRuntime([head(motors, stops=(1, 1), returning=-1)])
                executor = self.executor(runtime, name=label)
                result = executor.run_case("false-return", self.case, "baseline", threading.Event())
                self.assertEqual(result["status"], "unsupported_action_mode_continuation")
                self.assertEqual(result["score"], 0.)
                self.assertEqual(len(self.commands()), 0)
                self.assertEqual(len(runtime.inputs), 1)
                self.assertFalse(result["model_stop_movement"])
                self.assertTrue(result["cleanup"]["runtime_cleanup"])
                self.assertTrue(result["cleanup"]["lease_release_requested"])
                events = [json.loads(p.read_bytes())["event"] for p in (executor.directory / "false-return/robot/events").glob("*.json")]
                self.assertFalse(any(e["kind"] == "control" for e in events))

    def test_reset_matching_or_lost_reply_consumes_one_reset_and_never_runs_model_or_replays(self):
        for label in ("mismatch", "lost"):
            with self.subTest(case=label):
                self.fixture.wrong_reset = label == "mismatch"
                self.fixture.lose_reset = label == "lost"
                runtime = ScriptedRuntime([])
                executor = self.executor(runtime, name=label)
                result = executor.run_case(label, self.case, "baseline", threading.Event())
                self.assertEqual((executor.counters["runs"], executor.counters["resets"], executor.counters["decisions"]), (1, 1, 0))
                self.assertEqual(result["score"], 0.)
                self.assertEqual(len(runtime.inputs), 0)
                if label == "lost":
                    self.assertTrue(executor.blocked)
                    before = len(self.fixture.calls)
                    with self.assertRaises(UnknownExecution):
                        executor.run_case("new-id-cannot-replay", self.case, "baseline", threading.Event())
                    self.assertEqual(len(self.fixture.calls), before)

    def test_unknown_movement_charged_once_then_new_id_cannot_bypass_hold(self):
        self.fixture.fail_move = True
        runtime = ScriptedRuntime([head([.01, 0, 0, 0, 0, 0])])
        executor = self.executor(runtime)
        result = executor.run_case("lost-move", self.case, "baseline", threading.Event())
        self.assertTrue(result["uncertainty_blocked"])
        self.assertEqual((result["motor_dispatches"], executor.counters["motor_dispatches"]), (1, 1))
        self.assertEqual(len(self.commands()), 1)
        before = len(self.fixture.calls)
        with self.assertRaises(UnknownExecution):
            executor.run_case("different-id", self.case, "baseline", threading.Event())
        self.assertEqual(len(self.fixture.calls), before)

    def test_deadline_decision_motor_and_zero_aggregate_caps_never_start_extra_operations(self):
        cases = [("wall", [head([.01, 0, 0, 0, 0, 0])], {"motor_dispatches": 3, "decisions": 8, "wall_seconds": 120}, lambda i: self.clock.advance(120.1), "wall_cap", 0, 1),
                 ("decision", [head()], {"motor_dispatches": 3, "decisions": 1, "wall_seconds": 120}, None, "decision_cap", 0, 1),
                 ("motor", [head([.01, 0, 0, 0, 0, 0])] * 2, {"motor_dispatches": 1, "decisions": 8, "wall_seconds": 120}, None, "motor_cap", 1, 2)]
        for label, heads, caps, after, expected, motors, decisions in cases:
            with self.subTest(case=label):
                self.clock.now = 0
                prior = len(self.commands())
                runtime = ScriptedRuntime(heads, after)
                executor = self.executor(runtime, per_run=caps, name=label)
                result = executor.run_case(label, self.case, "baseline", threading.Event())
                self.assertEqual(result["status"], expected)
                self.assertEqual((result["motor_dispatches"], result["decisions"]), (motors, decisions))
                self.assertEqual(len(self.commands()) - prior, motors)
                self.assertEqual(result["score"], 0.)
        executor = self.executor(ScriptedRuntime([]), caps={"runs": 0, "motor_dispatches": 0, "decisions": 0, "resets": 0}, name="inactive")
        prior = len(self.fixture.calls)
        with self.assertRaises(RunEnded):
            executor.run_case("unselected", self.case, "baseline", threading.Event())
        self.assertEqual(len(self.fixture.calls), prior)

    def test_start_checks_all_joint_velocities_scene_cameras_and_fixed_goal_score(self):
        observation = {"state": deepcopy(self.fixture.state)}
        self.assertTrue(verify_start(observation, self.spec, self.case, self.fixture.manifest, self.fixture.runtime)["verified"])
        bad = deepcopy(observation)
        bad["state"]["joints"][5]["velocity"] = .1
        with self.assertRaisesRegex(ValueError, "velocity mismatch"):
            verify_start(bad, self.spec, self.case, self.fixture.manifest, self.fixture.runtime)
        scene = deepcopy(self.fixture.manifest)
        scene["stage"]["root_layer"]["sha256"] = "wrong-scene"
        with self.assertRaises(ValueError):
            verify_start(observation, self.spec, self.case, scene, self.fixture.runtime)
        self.assertEqual(score_case(self.case, self.fixture.state, "runtime_ended")["score"], 0.)
        completed = deepcopy(self.fixture.state)
        completed["joints"][0]["position"] = .2
        self.assertEqual(score_case(self.case, completed, "model_stopped")["score"], 1.)

    def test_unconfirmed_lease_release_cannot_report_clean_model_completion(self):
        for label, raw in (("model-stop", head(stops=(-1, 1))), ("runtime-cleanup", head(returning=-1))):
            with self.subTest(release_path=label):
                self.fixture = ResetFixture(self.spec)
                self.fixture.false_release = True
                executor = self.executor(ScriptedRuntime([raw]), name=label)
                result = executor.run_case("false-release", self.case, "baseline", threading.Event())
                self.assertTrue(result["uncertainty_blocked"])
                self.assertFalse(result["model_stop_movement"])
                self.assertEqual(result["model_stop_movement_predicted"], label == "model-stop")
                self.assertEqual(result["score"], 0.)
                self.assertEqual(sum(method == "DELETE" for method, _, _ in self.fixture.calls), 1, "Never retry an uncertain release")

    def test_local_dense_or_nonfinite_rejection_feeds_actual_error_then_later_valid_proposal_executes(self):
        for label, rejected in (("dense", head([.02, .02, .02, .02, 0, 0])),
                                ("nonfinite", head([float("nan"), 0, 0, 0, 0, 0]))):
            with self.subTest(rejection=label):
                counts = {}
                holder = {}
                def after_decision(index):
                    if index == 0:
                        counts["after_rejected_generation"] = len(self.fixture.calls)
                    elif index == 1:
                        self.assertEqual(len(self.fixture.calls), counts["after_rejected_generation"], "Local rejection must make no transport request")
                        self.assertEqual(holder["executor"].counters["motor_dispatches"], 0)
                        self.assertEqual(holder["executor"].counters["decisions"], 2)
                runtime = ScriptedRuntime([rejected, head([.02, 0, 0, 0, 0, 0]), head(stops=(-1, 1))], after_decision)
                executor = self.executor(runtime, name=label)
                holder["executor"] = executor
                before_commands = len(self.commands())
                result = executor.run_case("reject-then-valid", self.case, "baseline", threading.Event())
                self.assertEqual(result["status"], "model_stopped")
                self.assertEqual((result["decisions"], result["motor_dispatches"]), (3, 1))
                self.assertEqual(executor.counters["joint_commands"], 1)
                self.assertEqual(len(self.commands()) - before_commands, 1)
                self.assertEqual(set(self.commands()[-1]["arguments"]["targets"]), {"shoulder_pan"})
                self.assertAlmostEqual(self.commands()[-1]["arguments"]["targets"]["shoulder_pan"], .12)
                self.assertEqual(runtime.inputs[0]["turn_id"], runtime.inputs[1]["turn_id"])
                self.assertEqual(runtime.inputs[0]["observation"]["state"], runtime.inputs[1]["observation"]["state"])
                run_dir = executor.directory / "reject-then-valid"
                interpretation = json.loads((run_dir / "decision-001/interpretation.json").read_bytes())
                feedback = json.loads((run_dir / "decision-001/feedback.json").read_bytes())["result"]
                self.assertEqual(interpretation["kind"], "rejected")
                self.assertEqual(interpretation["motor_deadband_radians"], .002)
                self.assertEqual(interpretation["motor_dispatches"], 0)
                self.assertEqual(interpretation["transport_requests"], 0)
                self.assertTrue(interpretation["error"])
                self.assertEqual(feedback["tool"], "local_proposal_rejection")
                self.assertEqual(feedback["status"], "rejected")
                self.assertFalse(feedback["actual_result"]["physics_advanced"])
                for key, value in interpretation.items():
                    self.assertEqual(feedback["actual_result"][key], value)
                latest = runtime.inputs[1]["messages"][-1]["content"][0]["text"]
                self.assertEqual(json.loads(latest.removeprefix("Actual completed tool result: ")), feedback)
                recorded = json.loads((run_dir / "decision-001/decision.json").read_bytes())
                if label == "dense":
                    self.assertEqual(interpretation["raw"], rejected)
                    self.assertEqual(interpretation["effective_motors"], [.02, .02, .02, .02, 0., 0.])
                    self.assertEqual(recorded["raw_head"], rejected)
                else:
                    self.assertEqual(interpretation["raw"]["motors"][0], {"invalid_number": "nan"})
                    self.assertEqual(recorded["raw_head"]["motors"][0], {"invalid_number": "nan"})

    def test_repeated_rejections_consume_decisions_not_motors_and_stop_at_existing_cap(self):
        dense = head([.01, .01, .01, .01, 0, 0])
        runtime = ScriptedRuntime([dense] * 8)
        executor = self.executor(runtime)
        result = executor.run_case("eight-rejections", self.case, "baseline", threading.Event())
        self.assertEqual(result["status"], "decision_cap")
        self.assertEqual((result["decisions"], result["motor_dispatches"], result["score"]), (8, 0, 0.))
        self.assertEqual(len(runtime.inputs), 8)
        self.assertEqual(len(self.commands()), 0)
        self.assertEqual(executor.counters["resets"], 1)
        for index in range(1, 9):
            feedback = json.loads((executor.directory / "eight-rejections" / f"decision-{index:03d}" / "feedback.json").read_bytes())
            self.assertEqual(feedback["result"]["status"], "rejected")


if __name__ == "__main__":
    unittest.main()
