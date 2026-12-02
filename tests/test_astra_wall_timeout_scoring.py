"""Verify cutoff scores using saved CPU replies and a controllable wall clock."""

from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.astra_loop.records import canonical, read_json, write_record
from src.astra_loop.records.decision import DecisionLog
from src.astra_loop.simulator.joint_targets import QWEN_JOINTS
from src.astra_loop.tools.weight_editing.allowance import EditAllowance
from src.astra_loop.trials.execute import run_trial, verified_wall_timeout


class CutoffTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        episode = {"trial_id": 11, "instruction": "Place the test items in the bin", "objects": list("abcd")}
        scene_ref = write_record(self.root / "scene.json", {"episode": episode})
        self.scene = {"scene_ref": scene_ref, "episode": episode}
        self.reset = {"terminated": False, "truncated": False, "observation": self.observation(10),
                      "scene_ref": scene_ref, "reset_identity": self.scene,
                      "feedback": {"tool": "load_scene", "status": "issued", "arguments": {"trial_id": 11}}}
        self.step = {"terminated": False, "truncated": False, "observation": self.observation(11),
                     "feedback": {"tool": "move_joints", "status": "issued"}}
        self.step["observation"].update(episode_step=1, common_step_counter=83)
        self.step["current_step_score"] = {"trial_id": 11, "scene_ref": scene_ref, "reset_turn_id": 10,
            "observation_turn_id": 11, "score_source": "cached_current_step_bin_progress", "episode_step": 1,
            "common_step_counter": 83, "official_success": False, "objects_in_bin": 2, "object_count": 4}
        self.allowance = EditAllowance.__new__(EditAllowance)
        self.allowance.original_checkpoint = {"path": "fixture", "manifest_sha256": "a" * 64}
        self.allowance.manifest = {"original_fingerprints": {"known": "unchanged"}}
        self.allowance.manifest_ref = write_record(self.root / "allowance.json", self.allowance.manifest)
        self.allowance.unique_model_scalar_count = 50000
        self.allowance.maximum_changed_scalars = 10
        self.allowance.diagnostic_trial_ids = (11, 12, 57, 59, 102)
        self.audit = {"original_checkpoint": self.allowance.original_checkpoint, "current_changed_scalars": 0,
            "allowance_manifest_ref": self.allowance.manifest_ref, "unique_model_scalar_count": 50000,
            "maximum_changed_scalars": 10, "protected_components_unchanged": True, "within_allowance": True,
            "current_state_sha256": hashlib.sha256(canonical(self.allowance.manifest["original_fingerprints"]).encode()).hexdigest(),
            "editing_enabled": False}
        self.allowance.audit_current = lambda: self.audit

    def observation(self, turn):
        state = {"joints": [{"name": name, "position": 0.0, "lower": -1.0, "upper": 1.0} for name in QWEN_JOINTS]}
        return {"status": "confirmed", "turn_id": turn, "state": state, "image_refs": [],
                "camera_mapping": {}, "frame_timing": "current_explicit_step"}

    def run_to_cutoff(self, name, *, unknown=False, at_reset=False, observe_as=None, move_first=True, counter_delta=0):
        clock, requests = [0.0], []
        client = SimpleNamespace(uncertain=False)

        def request(method, arguments=None):
            self.assertLess(clock[0], 3600, "deadline must prevent any further command")
            requests.append(method)
            if method == "load_scene":
                self.assertEqual(arguments, {"scene_ref": self.scene["scene_ref"]})
                if at_reset:
                    clock[0] = 3600
                return self.reset
            if method == "observe":
                self.assertIsNotNone(observe_as)
                self.assertIsNone(arguments)
                clock[0] = 3600
                anchor = self.step if move_first else self.reset
                observation = deepcopy(anchor["observation"])
                observation["turn_id"] += 1
                observation["episode_step"] += counter_delta
                score = {**anchor["current_step_score"], "observation_turn_id": observation["turn_id"],
                         "episode_step": observation["episode_step"]}
                return {"terminated": False, "truncated": False, "observation": observation,
                        "feedback": {"tool": "observe", "status": "issued"}, "current_step_score": score}
            self.assertEqual(method, "step_absolute")
            self.assertEqual(arguments, {"targets": [0.1] * 6})
            client.uncertain = unknown
            if observe_as is None:
                clock[0] = 3600
            return self.step

        client.request = request
        decision = {"stop_reason": "action_marker", "raw_head": {"motors": [0.1] * 6,
                    "stop_logits": [-1, -1], "return_logit": 1}}

        def decide(*_, **__):
            if observe_as and (not move_first or "step_absolute" in requests):
                raw = {**decision["raw_head"], "motors": [2] * 6} if observe_as == "reject" else {
                    **decision["raw_head"], "stop_logits": [1, -1]}
                return {**decision, "raw_head": raw}
            return decision

        runtime = SimpleNamespace(version_id="baseline", identity={"checkpoint": self.allowance.original_checkpoint},
            start_session=lambda *_: None, prepare_session_input=lambda _: {}, decide=decide,
            record_session_feedback=lambda *_, **__: None)
        with patch.object(DecisionLog, "record_feedback", return_value={}):
            result = run_trial(runtime, client, self.scene, 11, [], self.root / name, timeout_seconds=3600,
                               clock=lambda: clock[0], allowance=self.allowance)
        expected_requests = ["load_scene"]
        if not at_reset and move_first:
            expected_requests.append("step_absolute")
        if observe_as is not None:
            expected_requests.append("observe")
        self.assertEqual(requests, expected_requests)
        self.assertEqual(result["end_source"], "wall_timeout")
        return result

    def test_uses_exact_last_reply_without_any_post_deadline_request(self):
        result = self.run_to_cutoff("scored")
        self.assertEqual(result["evaluator"], {**self.step["current_step_score"], "end_source": "wall_timeout"})
        self.assertEqual(read_json(result["timeout_ref"]["path"])["last_confirmed_reply"], self.step)
        path = Path(result["result_ref"]["path"])
        self.assertTrue(verified_wall_timeout(result, path))
        result["evaluator"]["objects_in_bin"] = 3
        self.assertFalse(verified_wall_timeout(result, path))

    def test_confirmed_reset_score_is_valid_without_a_movement(self):
        self.reset["observation"].update(episode_step=0, common_step_counter=82)
        self.reset["current_step_score"] = {**self.step["current_step_score"],
            "observation_turn_id": 10, "episode_step": 0, "common_step_counter": 82, "objects_in_bin": 0}
        result = self.run_to_cutoff("at-reset", at_reset=True)
        self.assertEqual(result["movement_dispatches"], 0)
        self.assertTrue(verified_wall_timeout(result, Path(result["result_ref"]["path"])))

    def test_observe_after_rejection_or_stop_turn_keeps_the_native_step(self):
        result = self.run_to_cutoff("reject-after-move", observe_as="reject")
        detail = read_json(result["timeout_ref"]["path"])
        self.assertEqual(detail["last_confirmed_reply"]["feedback"]["status"], "rejected")
        self.assertEqual(result["movement_dispatches"], 1)
        self.assertEqual(result["evaluator"]["observation_turn_id"], 12)
        self.assertTrue(verified_wall_timeout(result, Path(result["result_ref"]["path"])))

        result = self.run_to_cutoff("after-stop-turn", observe_as="stop_turn")
        self.assertTrue(verified_wall_timeout(result, Path(result["result_ref"]["path"])))
        result = self.run_to_cutoff("wrong-observe-step", observe_as="reject", counter_delta=1)
        self.assertEqual(result["evaluator"], {})

    def test_rejection_after_scored_reset_can_use_unchanged_reset_step(self):
        self.reset["observation"].update(episode_step=0, common_step_counter=82)
        self.reset["current_step_score"] = {**self.step["current_step_score"],
            "observation_turn_id": 10, "episode_step": 0, "common_step_counter": 82, "objects_in_bin": 0}
        result = self.run_to_cutoff("reject-at-reset", observe_as="reject", move_first=False)
        self.assertEqual(result["movement_dispatches"], 0)
        self.assertEqual(result["evaluator"]["observation_turn_id"], 11)
        self.assertTrue(verified_wall_timeout(result, Path(result["result_ref"]["path"])))

    def test_missing_stale_uncertain_and_terminal_scores_are_unscored(self):
        original = deepcopy(self.step)
        for name in ("missing", "stale-reset", "stale-turn", "stale-step", "wrong-scene", "bad-count", "unknown", "terminal"):
            with self.subTest(name=name):
                self.step = deepcopy(original)
                score = self.step["current_step_score"]
                if name == "missing":
                    self.step.pop("current_step_score")
                if name == "stale-reset":
                    score["reset_turn_id"] = 3
                if name == "stale-turn":
                    score["observation_turn_id"] = 10
                if name == "stale-step":
                    score["episode_step"] = 0
                if name == "wrong-scene":
                    score["scene_ref"] = {}
                if name == "bad-count":
                    score["object_count"] = 3
                if name == "terminal":
                    self.step["terminated"] = True
                result = self.run_to_cutoff(name, unknown=name == "unknown")
                self.assertEqual(result["evaluator"], {})
                self.assertNotIn("timeout_ref", result)

    def test_baseline_gate_requires_the_real_saved_timeout_and_reset(self):
        timeout = self.run_to_cutoff("baseline-timeout")
        refs = [timeout["result_ref"]]
        for trial in self.allowance.diagnostic_trial_ids[1:]:
            row = {"trial_id": trial, "checkpoint": self.allowance.original_checkpoint,
                   "starting_edit_allowance_audit": self.audit, "ending_edit_allowance_audit": self.audit,
                   "last_available_observation": self.observation(trial), "end_source": "qwen_stop",
                   "evaluator": {"trial_id": trial, "end_source": "qwen_stop", "official_success": False,
                                 "objects_in_bin": 1, "object_count": 4, "score_source": "current_official_diagnostics"}}
            refs.append(write_record(self.root / f"normal-{trial}.json", row))
        self.allowance._validate_baseline_refs(refs)
        result_path = Path(timeout["result_ref"]["path"])
        unscored = read_json(result_path)
        unscored.pop("timeout_ref")
        unscored["evaluator"] = {}
        legacy_ref = write_record(result_path.parent / "legacy-unscored.json", unscored)
        with self.assertRaises(ValueError):
            self.allowance._validate_baseline_refs([legacy_ref, *refs[1:]])
        (result_path.parent / "reset-reply.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.allowance._validate_baseline_refs(refs)
