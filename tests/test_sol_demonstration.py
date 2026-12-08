from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from src.astra_loop.records import checked_reference, durable_record, read_json, reference
from src.astra_loop.simulator.isaac.direct import DirectClient, serve_direct
from src.astra_loop.simulator.joint_targets import QWEN_JOINTS
from src.astra_loop.sol_demonstration import Demonstration, main


class FixtureWorker:
    def __init__(self, session, scene_ref, *, end_on_step=None, blocked_target=None, blocked_step_change=0.0):
        self.directory = (session / "worker-records").resolve()
        self.directory.mkdir()
        self.scene_ref = scene_ref
        self.calls = []
        self.position = 0.0
        self.end_on_step = end_on_step
        self.blocked_target = blocked_target
        self.blocked_step_change = blocked_step_change
        self.native_steps = 0
        (self.directory / "camera.png").write_bytes(b"camera fixture")

    def info(self):
        return {"benchmark_commit": "fixture", "scene_refs": {"11": self.scene_ref},
                "controller_half_speed_supported": True, "camera_recording_supported": True}

    @staticmethod
    def state(position):
        return {"joints": [{"name": name, "position": position, "lower": -1, "upper": 1}
                           for name in QWEN_JOINTS]}

    def dispatch(self, request):
        op, args = request["method"], request["arguments"]
        self.calls.append(op)
        recording_start = reference(self.directory / "camera.png")
        reply = {"request_id": request["request_id"], "ok": True}
        if op == "finalize_camera_recording":
            return {**reply, "result": {"status": "complete", "media_status": "available"}}
        if op == "step_absolute":
            self.native_steps += 1
            if args["targets"][0] != self.blocked_target:
                self.position += (args["targets"][0] - self.position) / 2
            else:
                self.position += self.blocked_step_change
        ended = self.native_steps == self.end_on_step
        result = {"observation": {"turn_id": len(self.calls), "status": "confirmed",
                  "state": self.state(-0.5 if ended else self.position),
                  "frame_timing": "pre_terminal_step" if ended else "current_explicit_step",
                  "image_refs": [{**recording_start, "camera": name} for name in ("front", "wrist")]},
                  "terminated": ended, "truncated": False, "evaluator": {"objects_in_bin": int(ended)},
                  "camera_recording": {"start_ref": recording_start, "media_status": "pending"}}
        if ended:
            result["terminal_state"] = {"state": self.state(self.position), "frame_timing": "terminal_pre_reset"}
        if op == "load_scene":
            result.update(args)
        return {**reply, "result": result}


class SolDemonstrationTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name)
        self.scene = self.directory / "scene.json"
        row = {"trial_id": 11, "instruction": "Place each object in the plastic bin"}
        durable_record(self.scene, {"schema_version": 1, "trial_id": 11,
                       "episode": {**row, "objects": ["toy"]}, "layout": {**row, "objects": [{"name": "toy"}]}})
        self.config = self.directory / "study.json"
        durable_record(self.config, {"schema_version": 1, "benchmark": {"commit": "fixture"},
                       "scene_refs": [reference(self.scene)]})
        self.session = self.directory / "worker"
        self.session.mkdir()
        self.demo = self.directory / "demo"

    def start_worker(self, **settings):
        worker = FixtureWorker(self.session, reference(self.scene), **settings)
        stop = threading.Event()
        thread = threading.Thread(target=serve_direct,
                                  args=(worker, self.session), kwargs={"is_running": lambda: not stop.is_set()})
        thread.start()
        self.addCleanup(lambda: (stop.set(), thread.join(5)))
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                read_json(self.session / "ready.json")
                return worker
            except (FileNotFoundError, PermissionError, json.JSONDecodeError):
                time.sleep(0.005)
        self.fail("Fixture worker did not become ready")

    def test_start_hold_arrive_and_finish_across_direct_connections(self):
        worker = self.start_worker()
        with DirectClient(self.session) as client:
            start = Demonstration(client, self.demo).start(self.config, 11, None)
            self.assertEqual(start["instruction"], "Place each object in the plastic bin")
        with DirectClient(self.session) as client:
            demo = Demonstration(client, self.demo)
            with self.assertRaisesRegex(ValueError, "outside measured"):
                demo.move([2.0] * 6, 1)
            hold = demo.move([0.4] * 6, 1, start["turn_id"])
            self.assertEqual(hold["completion"], "explicit_hold")
            self.assertEqual(hold["joint_positions"], [0.2] * 6)
        with DirectClient(self.session) as client:
            demo = Demonstration(client, self.demo)
            with self.assertRaisesRegex(ValueError, "older observation"):
                demo.move([0.4] * 6, None, start["turn_id"])
            self.assertEqual(demo.move([0.4] * 6, None)["completion"], "reached")
            result = read_json(checked_reference(demo.finish()["result_ref"]))
        records = [read_json(checked_reference(ref)) for ref in result["decision_refs"]]
        self.assertEqual(len(records), 3)
        self.assertEqual(records[0]["action"], [0.4] * 6 + [-1.0, -1.0])
        self.assertEqual(records[0]["measured_trajectory"][0]["joint_positions"], [0.2] * 6)
        self.assertEqual(records[-1]["action"][-2:], [-1.0, 1.0])
        self.assertEqual(records[-1]["confirmed_native_steps"], 0)
        self.assertEqual(result["camera_recording"]["media_status"], "available")
        self.assertEqual(worker.calls[-2:], ["stop_snapshot", "finalize_camera_recording"])

    def test_official_end_uses_terminal_measurements_and_never_sends_stop(self):
        worker = self.start_worker(end_on_step=1)
        with DirectClient(self.session) as client:
            demo = Demonstration(client, self.demo)
            demo.start(self.config, 11, None)
            report = demo.move([0.2] * 6, 50)
        self.assertEqual(report["joint_positions"], [0.1] * 6)
        result = read_json(checked_reference(report["result_ref"]))
        row = read_json(checked_reference(result["decision_refs"][0]))
        self.assertEqual(row["completion"], "benchmark_end")
        self.assertEqual(row["confirmed_native_steps"], 1)
        self.assertEqual(row["measured_trajectory"][0]["joint_positions"], [0.1] * 6)
        self.assertEqual(result["evaluator"]["objects_in_bin"], 1)
        self.assertEqual(worker.calls, ["load_scene", "step_absolute", "finalize_camera_recording"])

    def test_agent_chosen_window_can_end_early_on_arrival(self):
        worker = self.start_worker()
        with DirectClient(self.session) as client:
            Demonstration(client, self.demo).start(self.config, 11, None)
        command = ["--session-directory", str(self.session), "--directory", str(self.demo), "move"]
        early = StringIO()
        with redirect_stdout(early):
            self.assertEqual(main([*command, "--targets", *["0.015"] * 6, "--steps", "4"]), 0)
        reached = json.loads(early.getvalue())
        self.assertEqual((reached["completion"], reached["confirmed_native_steps"]), ("reached", 1))
        missed = StringIO()
        with redirect_stdout(missed):
            self.assertEqual(main([*command, "--targets", *["0.5"] * 6, "--steps", "2"]), 0)
        hold = json.loads(missed.getvalue())
        self.assertEqual((hold["completion"], hold["confirmed_native_steps"]), ("explicit_hold", 2))
        exact = StringIO()
        with redirect_stdout(exact):
            self.assertEqual(main([*command, "--targets", *map(str, hold["joint_positions"]),
                                   "--steps", "2", "--hold-exactly"]), 0)
        plain = json.loads(exact.getvalue())
        self.assertEqual((plain["completion"], plain["confirmed_native_steps"]), ("explicit_hold", 2))
        self.assertEqual(worker.calls, ["load_scene", *["step_absolute"] * 5])

    def test_cli_requires_positive_steps_before_contacting_worker(self):
        command = ["--session-directory", str(self.session), "--directory", str(self.demo),
                   "move", "--targets", *["0.0"] * 6]
        with patch("src.astra_loop.sol_demonstration.DirectClient") as client:
            cases = (([], "arguments are required: --steps"), (["--steps", "0"], "must be positive"),
                     (["--steps", "1", "--hold-exactly", "--stop-on-stall"], "not allowed with argument"),
                     (["--steps", "1", "--stall-tolerance-radians=0.00003"], "requires --stop-on-stall"),
                     *((["--steps", "1", "--stop-on-stall", f"--stall-tolerance-radians={bad}"], "finite nonnegative")
                       for bad in ("nan", "inf", "-0.00003")))
            for options, message in cases:
                error = StringIO()
                with redirect_stderr(error), self.assertRaises(SystemExit) as raised:
                    main([*command, *options])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(message, error.getvalue())
            client.assert_not_called()

    def test_stop_on_stall_matches_two_fresh_replies_and_can_replan(self):
        worker = self.start_worker(blocked_target=0.5)
        with DirectClient(self.session) as client:
            Demonstration(client, self.demo).start(self.config, 11, None)
        command = ["--session-directory", str(self.session), "--directory", str(self.demo), "move", "--stop-on-stall"]
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main([*command, "--targets", *["0.5"] * 6, "--steps", "1"]), 0)
        short = json.loads(output.getvalue())
        self.assertEqual((short["completion"], short["confirmed_native_steps"]), ("explicit_hold", 1))
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main([*command, "--targets", *["0.5"] * 6, "--steps", "9"]), 0)
        blocked = json.loads(output.getvalue())
        self.assertEqual((blocked["completion"], blocked["confirmed_native_steps"]), ("confirmed_stall", 2))
        self.assertEqual(blocked["joint_positions"], [0.0] * 6)
        self.assertEqual(len(blocked["image_refs"]), 2)
        row = read_json(checked_reference(blocked["decision_ref"]))
        self.assertEqual(row["action"], [0.5] * 6 + [-1.0, -1.0])
        self.assertEqual(row["completion"], "confirmed_stall")
        self.assertEqual(row["stall_tolerance_radians"], 0.0)
        self.assertEqual(row["absolute_joint_changes_radians"], [0.0] * 6)
        self.assertEqual([step["joint_positions"] for step in row["measured_trajectory"]], [[0.0] * 6] * 2)
        native = [read_json(self.session / "requests" / f"{step['request_id']}.json")
                  for step in row["measured_trajectory"]]
        self.assertEqual([receipt["arguments"]["targets"] for receipt in native], [[0.5] * 6] * 2)
        self.assertEqual(blocked["turn_id"], row["after_observation"]["turn_id"])
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main([*command, "--targets", *["0.015"] * 6, "--steps", "9",
                                   "--turn", str(blocked["turn_id"])]), 0)
        recovered = json.loads(output.getvalue())
        self.assertEqual((recovered["completion"], recovered["confirmed_native_steps"]), ("reached", 1))
        self.assertEqual(worker.calls, ["load_scene", *["step_absolute"] * 4])

    def test_stop_on_stall_records_opted_in_jitter_tolerance(self):
        self.start_worker(blocked_target=0.5, blocked_step_change=.000026)
        with DirectClient(self.session) as client:
            Demonstration(client, self.demo).start(self.config, 11, None)
        command = ["--session-directory", str(self.session), "--directory", str(self.demo), "move", "--stop-on-stall",
                   "--targets", *["0.5"] * 6, "--steps", "3"]
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(command), 0)
        exact = json.loads(output.getvalue())
        self.assertEqual((exact["completion"], exact["confirmed_native_steps"]), ("explicit_hold", 3))
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main([*command, "--stall-tolerance-radians", "0.00003"]), 0)
        blocked = json.loads(output.getvalue())
        self.assertEqual((blocked["completion"], blocked["confirmed_native_steps"]), ("confirmed_stall", 2))
        measured = read_json(checked_reference(blocked["decision_ref"]))
        self.assertEqual(measured["stall_tolerance_radians"], .00003)
        for change in measured["absolute_joint_changes_radians"]:
            self.assertAlmostEqual(change, .000026, places=10)


if __name__ == "__main__":
    unittest.main()
