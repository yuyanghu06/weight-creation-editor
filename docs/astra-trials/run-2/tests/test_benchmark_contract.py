"""Independent CPU checks of the public scene and raw-radian command contract."""
from copy import deepcopy
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
RUN2 = HERE.parent
PACKAGE = "runtime"
EXPECTED_IDS = (11, 12, 57, 59, 102)
EXPECTED_QWEN = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
EXPECTED_USD = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")
SOURCE_PINS = {
    "tasks/val_set.jsonl": "e2433371ee13063e36f5e7386a49f1ff3d7635e16c27a95903ecd09338e4b5c1",
    "tasks/layouts/val_set_layouts.jsonl": "1e03d708b73e221470f6d94f9d9463870f52790023df02b4470c31038ec81505",
}
EXPECTED_OBJECTS = {
    11: ["green shoes", "orange walkie talkie", "yellow screwdriver", "hose splitter"],
    12: ["white air pump", "grey camera", "altoids container", "white die"],
    57: ["red lego", "black camera", "blue sponge", "grey remote"],
    59: ["grey scissors", "yellow flash drive", "brown paintbrush", "black trimmer"],
    102: ["toy dinosaur", "playing cards", "blue controller", "razor"],
}


def runtime(name):
    if PACKAGE not in sys.modules:
        package = ModuleType(PACKAGE)
        package.__package__ = PACKAGE
        package.__path__ = [str(RUN2 / "runtime")]
        sys.modules[PACKAGE] = package
    return importlib.import_module(PACKAGE + "." + name)


def official_source():
    value = os.environ.get("RUN2_OFFICIAL_SOURCE")
    if not value:
        raise AssertionError("Bind the actual pinned official source with RUN2_OFFICIAL_SOURCE")
    return Path(value).resolve()


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="run2-contract-fixture-", dir=HERE)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.contract = runtime("benchmark_contract")
        for target in ("socket.socket", "subprocess.Popen", "subprocess.run"):
            guard = patch(target, side_effect=AssertionError("No network or process in Run2 CPU fixtures"))
            guard.start()
            self.addCleanup(guard.stop)

    @staticmethod
    def joint_arrays():
        # Deliberately permute the native storage order and include an unrelated
        # fixed joint. Hand-calculated expected values below use Qwen order.
        return (["Jaw", "Elbow", "Rotation", "Wrist_Roll", "Pitch", "Wrist_Pitch", "fixed_visual_joint"],
                [.3, -.4, .5, -.6, .7, -.8, 9.],
                [.03, -.04, .05, -.06, .07, -.08, 0.],
                [[-.1, .5], [-2., 2.], [-3., 3.], [-2., 2.], [-2., 2.], [-2., 2.], [8., 10.]])

    def state(self):
        return self.contract.measured_state(*self.joint_arrays())

    def test_exact_official_five_rows_and_layout_metadata_are_preserved(self):
        source = official_source()
        for name, expected in SOURCE_PINS.items():
            self.assertEqual(hashlib.sha256((source / name).read_bytes()).hexdigest(), expected)
        episodes = source / "tasks/val_set.jsonl"
        layouts = source / "tasks/layouts/val_set_layouts.jsonl"
        by_id = {row["trial_id"]: row for row in map(json.loads, episodes.read_text(encoding="utf-8").splitlines()) if row}
        layout_by_id = {row["trial_id"]: row for row in map(json.loads, layouts.read_text(encoding="utf-8").splitlines()) if row}
        loaded = self.contract.load_trials(episodes, layouts)
        self.assertEqual(tuple(loaded), EXPECTED_IDS)
        for trial_id in EXPECTED_IDS:
            self.assertEqual(loaded[trial_id]["episode"], by_id[trial_id])
            self.assertEqual(loaded[trial_id]["layout"], layout_by_id[trial_id])
            self.assertEqual(loaded[trial_id]["episode"]["objects"], EXPECTED_OBJECTS[trial_id])
            self.assertEqual(loaded[trial_id]["episode"]["instruction"], "Place each object in the plastic bin")
            self.assertEqual(len(loaded[trial_id]["layout"]["objects"]), 4)
            self.assertIn("footprint_boxes", loaded[trial_id]["layout"]["objects"][0])
        self.assertEqual(loaded[12]["episode"]["domain_randomization"]["background_mesh_index"], 14.)
        self.assertEqual(loaded[59]["episode"]["domain_randomization"]["background_mesh_index"], 15.)
        self.assertEqual(loaded[102]["episode"]["domain_randomization"]["background_mesh_index"], 4.)

    def test_raw_usd_joint_storage_is_reordered_without_calibration_or_sign_changes(self):
        self.assertEqual(tuple(self.contract.QWEN_JOINTS), EXPECTED_QWEN)
        self.assertEqual(tuple(self.contract.USD_JOINTS), EXPECTED_USD)
        self.assertEqual(tuple(self.contract.TRIAL_IDS), EXPECTED_IDS)
        state = self.state()
        self.assertEqual([joint["name"] for joint in state["joints"]], list(EXPECTED_QWEN))
        self.assertEqual([joint["position"] for joint in state["joints"]], [.5, .7, -.4, -.8, -.6, .3])
        self.assertEqual([joint["velocity"] for joint in state["joints"]], [.05, .07, -.04, -.08, -.06, .03])
        self.assertEqual(state["units"], "raw_USD_radians")
        self.assertTrue(all(joint["units"] == "radians" for joint in state["joints"]))

    def test_relative_radians_use_latest_measured_pose_without_run1_or_15degree_clamp(self):
        state = self.state()
        original = deepcopy(state)
        result = self.contract.absolute_targets(state, [-.2, .15, .6, -.4, .25, -.1])
        for actual, expected in zip(result, [.3, .85, .2, -1.2, -.35, .2]):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(state, original)
        # Both .6rad and the jaw's raw .2rad survive unchanged. They are not
        # normalized LeRobot values, old .05rad moves, or a 15-degree tick cap.
        self.assertAlmostEqual(result[2] - state["joints"][2]["position"], .6)
        self.assertAlmostEqual(result[5], .2)
        state["joints"][0]["position"] = -.9
        latest = self.contract.absolute_targets(state, [0.1, 0., 0., 0., 0., 0.])
        self.assertAlmostEqual(latest[0], -.8)

    def test_invalid_or_native_out_of_bounds_vector_is_rejected_without_clipping(self):
        for label, delta in (("jaw-native-bound", [0., 0., 0., 0., 0., .3]),
                             ("nan", [float("nan"), 0., 0., 0., 0., 0.]),
                             ("infinite", [0., float("inf"), 0., 0., 0., 0.])):
            with self.subTest(case=label), self.assertRaises((ValueError, TypeError)):
                self.contract.absolute_targets(self.state(), delta)

    def test_actual_joint_specific_velocity_limits_are_not_replaced_with_run1_speed(self):
        arrays = self.joint_arrays()
        state = self.contract.measured_state(*arrays, velocity_limits=[2.9, 3.1, 3.2, 3.3, 3.4, 4.2, 0.])
        self.assertEqual([joint["native_velocity_limit"] for joint in state["joints"]], [3.2, 3.4, 3.1, 4.2, 3.3, 2.9])

    def test_model_projection_keeps_real_observation_and_tool_facts_without_score_or_debug(self):
        observation = {"status": "confirmed", "turn_id": 3, "state": self.state(), "image_refs": [],
            "camera_mapping": {"front": "overhead", "wrist": "wrist"},
            "frame_timing": "actual_current_observation", "diagnostics": "SECRET_OBSERVATION_DIAGNOSTIC"}
        reply = {"observation": observation,
            "feedback": {"tool": "motor_group", "arguments": {"relative_radians": [.1, 0., 0., 0., 0., 0.]},
                "status": "issued", "actual_result": {"bin_progress": [4, 4], "debug": "SECRET_RESULT"}},
            "evaluator": {"bin_progress": [4, 4], "privileged_positions": "SECRET_SCENE"},
            "diagnostics": "SECRET_LOG", "reward": 1., "is_success": True}
        projected = self.contract.model_projection(reply)
        self.assertEqual(set(projected), {"observation", "feedback"})
        self.assertEqual(projected["feedback"], {"tool": "motor_group", "arguments": reply["feedback"]["arguments"], "status": "issued"})
        self.assertEqual(projected["observation"]["state"], observation["state"])
        self.assertEqual(projected["observation"]["camera_mapping"]["front"], "overhead")
        self.assertNotIn("SECRET", json.dumps(projected))
        self.assertNotIn("bin_progress", json.dumps(projected))

    def test_duplicate_or_wrong_layout_cannot_silently_select_another_scene(self):
        source = official_source()
        episodes = source / "tasks/val_set.jsonl"
        original = (source / "tasks/layouts/val_set_layouts.jsonl").read_text(encoding="utf-8")
        rows = [json.loads(line) for line in original.splitlines() if line.strip()]
        selected = next(row for row in rows if row["trial_id"] == 11)
        bad = deepcopy(rows)
        next(row for row in bad if row["trial_id"] == 11)["objects"][0]["name"] = "WRONG_OBJECT"
        wrong_path = self.root / "wrong-layout.jsonl"
        wrong_path.write_text("\n".join(json.dumps(row) for row in bad) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.contract.load_trials(episodes, wrong_path)
        duplicate = self.root / "duplicate-layout.jsonl"
        duplicate.write_text(original + "\n" + json.dumps(selected) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.contract.load_trials(episodes, duplicate)


if __name__ == "__main__":
    unittest.main(verbosity=2)
