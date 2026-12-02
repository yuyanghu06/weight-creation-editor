"""CPU-only checks for the worker's confirmed current-step score."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from src.astra_loop.records import read_json, write_record
from src.astra_loop.simulator.isaac.worker import BenchmarkWorker, OfficialBackend, _cached_current_step_score
from src.astra_loop.simulator.joint_targets import USD_JOINTS, measured_state
from src.astra_loop.simulator.observations import model_projection
from src.astra_loop.simulator.scenes import load_scenes


def native_cache(step=45, common=95, inside=2, total=4, success=False):
    return SimpleNamespace(episode_length_buf=np.array([step]), common_step_counter=common,
        _so101_pm_tracker_available=True, _so101_pm_last_episode_step=np.array([step]),
        _so101_success_confirmation_last_episode_step=np.array([step]),
        _so101_success_confirmed_current=np.array([success]),
        _so101_postmortem_failure_diagnostics=[SimpleNamespace(bin_progress=(inside, total))],
        _so101_postmortem_goal_metrics=[{"name": "objects_inside_bin", "value": float(inside), "threshold": float(total)}])


class FixtureBackend(OfficialBackend):
    def __init__(self):
        self.move_count = 0
        self.terminal = False
        self.fail_move = False
        self.score_at_reset = True

    def load_scene(self, scene):
        self.trial_id = scene["episode"]["trial_id"]
        self.object_count = len(scene["episode"]["objects"])
        self.unwrapped = native_cache()
        self.unwrapped._so101_pm_tracker_available = self.score_at_reset
        return self.observe()

    def observe(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        return {"state": measured_state(USD_JOINTS, [0.] * 6, [0.] * 6, [[-1., 1.]] * 6),
            "images": {"overhead": image, "wrist": image}, "frame_timing": "current_explicit_step",
            "evaluator": {"trial_id": self.trial_id}}

    def step_absolute(self, targets):
        self.move_count += 1
        if self.fail_move:
            raise ConnectionError("disposable failure after the worker dispatched motion")
        step = self.unwrapped.episode_length_buf[0].item() + 1
        self.unwrapped = native_cache(step=step, common=self.unwrapped.common_step_counter + 1, inside=3)
        raw = self.observe()
        if self.terminal:
            raw.update(terminated=True, frame_timing="pre_terminal_step", evaluator={
                "trial_id": self.trial_id, "objects_in_bin": 4, "object_count": 4,
                "official_success": True, "score_source": "cached_pre_autoreset_bin_progress"})
        return raw

    def stop_snapshot(self):
        raw = self.observe()
        raw["evaluator"].update(official_success=False, objects_in_bin=2, object_count=4,
            score_source="current_official_diagnostics")
        return raw


class CurrentStepCacheTests(unittest.TestCase):
    def test_each_official_cache_source_matches_the_expected_step(self):
        expected = {"episode_step": 45, "common_step_counter": 95, "official_success": True,
                    "objects_in_bin": 4, "object_count": 4}
        for removed in (None, "_so101_postmortem_goal_metrics", "_so101_postmortem_failure_diagnostics"):
            with self.subTest(removed=removed):
                env = native_cache(inside=4, success=True)
                if removed:
                    delattr(env, removed)
                self.assertEqual(_cached_current_step_score(env, 4), expected)
        other_scene = native_cache(inside=1, total=1, success=True)
        self.assertEqual(_cached_current_step_score(other_scene, 1), {**expected, "objects_in_bin": 1, "object_count": 1})

    def test_stale_missing_or_invalid_scores_are_omitted(self):
        for field, value in (
            ("_so101_pm_tracker_available", False),
            ("_so101_pm_last_episode_step", [44]),
            ("_so101_success_confirmation_last_episode_step", [44]),
            ("_so101_success_confirmed_current", [1]),
            ("common_step_counter", 44),
            ("_so101_postmortem_goal_metrics", [{"name": "objects_inside_bin", "value": 2.5, "threshold": 4.0}]),
            ("_so101_postmortem_goal_metrics", [{"name": "objects_inside_bin", "value": 3.0, "threshold": 4.0}]),
            ("_so101_postmortem_failure_diagnostics", [SimpleNamespace(bin_progress=(2, 3))]),
        ):
            with self.subTest(field=field, value=value):
                env = native_cache()
                setattr(env, field, value)
                self.assertIsNone(_cached_current_step_score(env, 4))
        self.assertIsNone(_cached_current_step_score(native_cache(inside=5), 4))
        self.assertIsNone(_cached_current_step_score(native_cache(), 1))
        env = native_cache()
        del env._so101_postmortem_failure_diagnostics, env._so101_postmortem_goal_metrics
        self.assertIsNone(_cached_current_step_score(env, 4))


class CurrentStepWorkerReplyTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        objects = ["a", "b", "c", "d"]
        instruction = "Place all four items in the bin."
        self.refs = [write_record(self.directory / f"scene-{trial}.json", {
            "schema_version": 1, "trial_id": trial,
            "episode": {"trial_id": trial, "objects": objects, "instruction": instruction},
            "layout": {"trial_id": trial, "objects": [{"name": item} for item in objects],
                       "task_family": "bin", "instruction": instruction},
        }) for trial in (11, 12)]
        self.backend = FixtureBackend()
        self.worker = BenchmarkWorker(self.backend, self.directory / "worker", load_scenes({"scene_refs": self.refs}))

    def request(self, name, method, **arguments):
        return self.worker.dispatch({"request_id": name, "method": method, "arguments": arguments})

    def test_scores_match_the_confirmed_frame_and_survive_an_observe_after_rejection(self):
        load = self.request("reset", "load_scene", scene_ref=self.refs[0])["result"]
        self.assertEqual(load["current_step_score"], {"trial_id": 11, "scene_ref": self.refs[0],
            "reset_turn_id": 1, "observation_turn_id": 1, "score_source": "cached_current_step_bin_progress",
            "episode_step": 45, "common_step_counter": 95, "official_success": False,
            "objects_in_bin": 2, "object_count": 4})
        move = self.request("move", "step_absolute", targets=[0.1] * 6)["result"]
        self.assertEqual(move["current_step_score"]["episode_step"], 46)
        self.assertEqual(move["current_step_score"]["objects_in_bin"], 3)
        rejection = self.request("invalid", "step_absolute", targets=[9.0] * 6)
        self.assertFalse(rejection["ok"])
        observed = self.request("observe", "observe")["result"]
        self.assertEqual(observed["current_step_score"], {**move["current_step_score"], "observation_turn_id": 3})
        self.assertEqual(observed["observation"]["episode_step"], 46)
        self.assertEqual(observed["observation"]["common_step_counter"], 96)
        self.assertEqual(self.backend.move_count, 1)
        self.assertEqual(read_json(self.worker.directory / "requests/000004/reply.json")["result"], observed)
        self.assertEqual(read_json(self.worker.directory / "observations/000003/observation.json"), observed["observation"])
        projection = model_projection(observed)
        self.assertNotIn("current_step_score", projection)
        self.assertNotIn("episode_step", projection["observation"])
        self.assertNotIn("common_step_counter", projection["observation"])

    def test_reset_updates_the_score_epoch_even_without_an_initial_score(self):
        self.request("first", "load_scene", scene_ref=self.refs[0])
        self.backend.score_at_reset = False
        reset = self.request("second", "load_scene", scene_ref=self.refs[1])["result"]
        self.assertNotIn("current_step_score", reset)
        move = self.request("move", "step_absolute", targets=[0.1] * 6)["result"]
        self.assertEqual(move["current_step_score"]["reset_turn_id"], reset["observation"]["turn_id"])
        self.assertEqual(move["current_step_score"]["trial_id"], 12)
        self.assertEqual(move["current_step_score"]["scene_ref"], self.refs[1])

    def test_stop_terminal_and_unconfirmed_movement_exclude_the_current_score(self):
        for name, method, arguments, expected_source in (
            ("stop", "stop_snapshot", {}, "current_official_diagnostics"),
            ("terminal", "step_absolute", {"targets": [0.1] * 6}, "cached_pre_autoreset_bin_progress"),
        ):
            with self.subTest(name=name):
                self.request(f"reset-{name}", "load_scene", scene_ref=self.refs[0])
                self.backend.terminal = name == "terminal"
                outcome = self.request(name, method, **arguments)["result"]
                self.assertNotIn("current_step_score", outcome)
                self.assertEqual(outcome["evaluator"]["score_source"], expected_source)
        self.request("reset-unknown", "load_scene", scene_ref=self.refs[0])
        self.backend.fail_move = True
        failure = self.request("failed", "step_absolute", targets=[0.1] * 6)
        self.assertTrue(failure["error"]["execution_may_be_unknown"])
        self.assertNotIn("current_step_score", self.request("after-unknown", "observe")["result"])


if __name__ == "__main__":
    unittest.main()
