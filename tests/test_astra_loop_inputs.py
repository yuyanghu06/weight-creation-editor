"""Independent local-processor and actual-observation input checks; no robot/model."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.pretraining.dataset import ACTION_TOKEN
from src.pretraining.encoding import load_processor
from src.astra_loop.model_runtime import prepare_live_input, encode_live_input
from src.astra_loop.run_logs import RunLog, reference, read_reference

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ActualInputCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        if torch.cuda.is_initialized() or torch.cuda.is_available():
            raise AssertionError("Actual-processor-only tests require CUDA_VISIBLE_DEVICES=-1")
        example = ROOT / "data/phase_2/phase2-lift-hold-008"
        record = read(example / "final/record.json")
        cls.attempt = example / "raw" / record["selected_attempt"]
        original = read(cls.attempt / "input.json")
        cls.manuals = original["manual_refs"]
        cls.task = read(example / "request.json")["instruction"]
        sequence = read(record["phase2_sequence_ref"]["path"])["sequence"]
        cls.sequence = sequence
        cls.observation = next(entry["observation"] for entry in sequence if entry["kind"] == "observation"
                               and entry["observation"].get("status") == "confirmed" and "state" in entry["observation"])
        cls.reference_window = json.loads((ROOT / "data/pretraining/prepared-phase2-stage2-v1/windows.jsonl").read_text(encoding="utf-8").splitlines()[0])
        cls.later_observation = next(entry["observation"] for entry in sequence if entry["kind"] == "observation"
            and entry["observation"].get("status") == "confirmed" and "state" in entry["observation"] and entry["turn_id"] == 2)
        cls.boundary_result = next(entry["result"] for entry in sequence if entry["kind"] == "tool_result" and entry["event_sequence"] == 38)
        cls.later_window = json.loads((ROOT / "data/pretraining/prepared-phase2-stage2-v1/windows.jsonl").read_text(encoding="utf-8").splitlines()[1])
        parent = ROOT / "data/pretraining/runs/stage2-saved3-20261114-01/epoch-03/processor"
        base = read(ROOT / "data/pretraining/models/model-source.json")
        cls.processor = load_processor(base["snapshot_path"], {"images": {"min_pixels": 4096, "max_pixels": 131072}}, parent)
        cls.original_template = cls.processor.chat_template
        cls.protected = [Path(ref["path"]) for ref in cls.manuals]
        cls.protected += [cls.attempt / ref["path"] for ref in cls.observation["image_refs"]]
        cls.protected += [cls.attempt / ref["path"] for ref in cls.later_observation["image_refs"]]
        cls.protected += [p for p in parent.iterdir() if p.is_file()]
        cls.before = {str(path): digest(path) for path in cls.protected}

    @classmethod
    def tearDownClass(cls):
        if cls.before != {str(path): digest(path) for path in cls.protected}:
            raise AssertionError("Actual manuals/images/selected processor changed")
        if cls.processor.chat_template != cls.original_template or torch.cuda.is_initialized():
            raise AssertionError("The original template or CPU-only boundary changed")

    def make_live(self, history=(), observation=None):
        return prepare_live_input(self.manuals, self.task, observation or self.observation, self.attempt, history=history)

    def test_actual_current_input_matches_stage2_original_prefix_and_original_processor_pixels_ids(self):
        live = self.make_live()
        self.assertEqual(live["messages"], self.reference_window["messages"][:2])
        self.assertEqual(live["turn_id"], self.observation["turn_id"])
        self.assertEqual(live["observation"], self.observation)
        self.assertEqual(live["provenance"]["history"], [])
        self.assertEqual([m["role"] for m in live["messages"]], ["system", "user"])
        baseline = self.processor.apply_chat_template(self.reference_window["messages"][:2],
            tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=True, return_tensors="pt")
        encoded = encode_live_input(self.processor, live)
        self.assertEqual(set(encoded), {key for key, value in baseline.items() if isinstance(value, torch.Tensor)})
        for key, value in baseline.items():
            if isinstance(value, torch.Tensor):
                self.assertTrue(torch.equal(value, encoded[key]), key)
        self.assertEqual(encoded["image_grid_thw"].shape[0], 2)
        marker = self.processor.tokenizer.convert_tokens_to_ids(ACTION_TOKEN)
        self.assertEqual(int(encoded["input_ids"].eq(marker).sum()), 0)
        self.assertLess(encoded["input_ids"].shape[1], 49152)
        self.assertNotIn("vectors", encoded)
        self.assertNotIn("text_targets", encoded)
        self.assertNotIn("marker_positions", encoded)

    def test_context_overflow_refuses_without_truncation_and_bad_current_inputs_refuse(self):
        live = self.make_live()
        with self.assertRaisesRegex(ValueError, "nothing was truncated"):
            encode_live_input(self.processor, live, total_cap=10)
        bad = deepcopy(self.observation)
        bad["status"] = "uncertain"
        with self.assertRaisesRegex(ValueError, "confirmed"):
            self.make_live(observation=bad)
        bad = deepcopy(self.observation)
        bad["image_refs"].reverse()
        with self.assertRaisesRegex(ValueError, "front and wrist"):
            self.make_live(observation=bad)
        bad = deepcopy(self.observation)
        bad["image_refs"][0]["sha256"] = "wrong-current-frame"
        with self.assertRaisesRegex(ValueError, "frame changed"):
            self.make_live(observation=bad)
        wrong_manuals = deepcopy(self.manuals)
        wrong_manuals[0]["sha256"] = "wrong-manual"
        with self.assertRaisesRegex(ValueError, "manual changed"):
            prepare_live_input(wrong_manuals, self.task, self.observation, self.attempt)

    def save_action(self, log, decision_id="d1", live=None):
        context = log.start_decision(decision_id, live or self.make_live())
        return log.finish_decision(context, {"stop_reason": "action_marker",
            "generated_text": "TEST ONLY: I will move." + ACTION_TOKEN,
            "generated_token_ids": [3, 64], "raw_head": {"motors": [.01, 0, 0, 0, 0, 0], "stop_logits": [-1, -1], "return_logit": 1}}, [])

    def test_only_completed_same_turn_history_enters_after_current_observation_and_exact_real_feedback(self):
        with tempfile.TemporaryDirectory(prefix="astra-own-history-") as folder:
            log = RunLog(Path(folder) / "run", "own-run", {"selected": "CPU fixture identity"})
            first = self.save_action(log)
            self.assertEqual(log.history_for_turn(self.observation["turn_id"]), [])
            actual = {"status": "issued", "request_id": "fixture-actual-001", "measured_joint_radians": [.11, -.1, .2, 0, 0, .1]}
            log.record_feedback("d1", actual)
            history = log.history_for_turn(self.observation["turn_id"])
            live = self.make_live(history)
            self.assertEqual(live["messages"][:2], self.reference_window["messages"][:2])
            self.assertEqual([m["role"] for m in live["messages"]], ["system", "user", "assistant", "user"])
            self.assertEqual(live["messages"][2]["content"][0]["text"], first["generated_text"])
            text = live["messages"][3]["content"][0]["text"]
            self.assertEqual(json.loads(text.removeprefix("Actual completed tool result: ")), actual)
            self.assertEqual(live["provenance"]["history_identity"], ["own-run", "baseline"])
            self.assertEqual(live["provenance"]["history"], history)
            self.assertEqual(len([part for m in live["messages"] for part in m["content"] if part["type"] == "image"]), 2)
            with self.assertRaisesRegex(ValueError, "cannot be recorded twice"):
                log.record_feedback("d1", actual)

    def test_foreign_turn_run_version_out_of_order_or_changed_history_ref_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="astra-history-refuse-") as folder:
            log = RunLog(Path(folder) / "first", "first-run", {"selected": "fixture"})
            self.save_action(log)
            log.record_feedback("d1", {"actual": "first"})
            first = log.history_for_turn(self.observation["turn_id"])
            another_turn = deepcopy(self.observation)
            another_turn["turn_id"] += 1
            with self.assertRaisesRegex(ValueError, "chronological own-turn"):
                self.make_live(first, another_turn)
            other = RunLog(Path(folder) / "other", "other-run", {"selected": "fixture"}, version_id="different-version")
            self.save_action(other)
            other.record_feedback("d1", {"actual": "other"})
            with self.assertRaisesRegex(ValueError, "chronological own-turn"):
                self.make_live(first + other.history_for_turn(self.observation["turn_id"]))
            self.save_action(log, "d2", self.make_live(first))
            log.record_feedback("d2", {"actual": "second"})
            with self.assertRaisesRegex(ValueError, "chronological own-turn"):
                self.make_live(list(reversed(log.history_for_turn(self.observation["turn_id"]))))
            feedback_path = Path(first[0]["feedback_ref"]["path"])
            feedback = read(feedback_path)
            feedback["sequence"] = read_reference(first[0]["decision_ref"])["sequence"]
            feedback_path.write_text(json.dumps(feedback), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                self.make_live(first)
            own_rehashed = deepcopy(first)
            own_rehashed[0]["feedback_ref"] = reference(feedback_path)
            with self.assertRaisesRegex(ValueError, "chronological own-turn"):
                self.make_live(own_rehashed)

    def test_new_log_snapshots_exact_inputs_arrays_refs_and_refuses_overwriting_old_outputs(self):
        with tempfile.TemporaryDirectory(prefix="astra-immutable-records-") as folder:
            output = Path(folder) / "new-run"
            log = RunLog(output, "fixture-run", {"model_hash": "fixed-fixture-model"})
            with self.assertRaises(FileExistsError):
                RunLog(output, "other-run", {})
            live = self.make_live()
            original = deepcopy(live)
            context = log.start_decision("d1", live)
            self.assertEqual(live, original)
            saved = read_reference(context["input_ref"])
            self.assertEqual(len(saved["provenance"]["snapshots"]), 5)
            for item in saved["provenance"]["snapshots"]:
                self.assertEqual(item["original"]["sha256"], item["snapshot"]["sha256"])
                self.assertEqual(digest(item["snapshot"]["path"]), item["snapshot"]["sha256"])
            values = torch.tensor([.25, -.5], dtype=torch.bfloat16)
            record = log.finish_decision(context, {"stop_reason": "eos", "generated_token_ids": [2], "generated_text": "<eos>", "raw_head": None},
                [{"values": values, "layer": 0, "module": "actual.layer.0", "kind": "layer_output", "row": "last_generated", "token_index": 3, "token_id": 2}])
            values.fill_(9)
            import numpy as np
            activation = record["activations"][0]
            self.assertTrue(np.array_equal(np.load(activation["array_ref"]["path"], allow_pickle=False), np.array([.25, -.5], dtype=np.float32)))
            self.assertEqual(activation["source_dtype"], "torch.bfloat16")
            self.assertEqual(activation["stored_dtype"], "float32")
            self.assertEqual(digest(activation["array_ref"]["path"]), activation["array_ref"]["sha256"])
            self.assertEqual(digest(activation["model_ref"]["path"]), activation["model_ref"]["sha256"])
            with self.assertRaises(FileExistsError):
                log.start_decision("d1", live)
            with self.assertRaisesRegex(ValueError, "actual emitted action"):
                log.record_feedback("d1", {"invented": True})
        with self.assertRaisesRegex(ValueError, "outside original"):
            RunLog(ROOT / "data/pretraining/runs/new-forbidden-pilot-fixture", "forbidden", {})

    def test_actual_manual_output_guard_uses_disposable_project_and_never_writes_original_manuals(self):
        from src.astra_loop import run_logs
        with tempfile.TemporaryDirectory(prefix="astra-protected-manual-fixture-") as folder:
            project = Path(folder)
            manuals = project / "docs/manual"
            manuals.mkdir(parents=True)
            sentinel = manuals / "original.md"
            sentinel.write_bytes(b"DISPOSABLE ORIGINAL MANUAL MUST STAY UNCHANGED")
            before = digest(sentinel)
            with patch.object(run_logs, "__file__", str(project / "src/astra_loop/run_logs.py")), \
                 self.assertRaisesRegex(ValueError, "outside original"):
                RunLog(manuals / "new-pilot-records", "forbidden", {})
            self.assertEqual(digest(sentinel), before)
            self.assertFalse((manuals / "new-pilot-records").exists())

    def boundary_pair(self, folder):
        log = RunLog(Path(folder) / "boundary-run", "same-run", {"selected": "fixture"})
        context = log.start_decision("prior-stop-turn", self.make_live())
        decision = log.finish_decision(context, {"stop_reason": "action_marker",
            "generated_text": "TEST ONLY: refresh the observation." + ACTION_TOKEN,
            "generated_token_ids": [3, 64], "raw_head": {"motors": [0.] * 6, "stop_logits": [1., -1.], "return_logit": 1.}}, [])
        feedback_ref = log.record_feedback("prior-stop-turn", deepcopy(self.boundary_result))
        return log, {"decision_ref": decision["decision_ref"], "feedback_ref": feedback_ref}

    def test_real_later_turn_prefix_pixels_ids_include_only_verified_prior_stop_reply_context(self):
        with tempfile.TemporaryDirectory(prefix="astra-real-later-turn-") as folder:
            log, pair = self.boundary_pair(folder)
            live = prepare_live_input(self.manuals, self.task, self.later_observation, self.attempt, boundary_feedback=pair)
            self.assertEqual(live["messages"], self.later_window["messages"][:2])
            compact = live["messages"][1]["content"][-1]["text"]
            self.assertEqual(compact, 'Actual completed tool result: {"arguments":{},"status":"issued","tool":"stop_turn"}')
            self.assertEqual(live["provenance"]["boundary_feedback"], pair)
            self.assertEqual(live["provenance"]["boundary_identity"], ["same-run", "baseline"])
            self.assertEqual(live["provenance"]["history"], [])
            self.assertEqual([m["role"] for m in live["messages"]], ["system", "user"])
            self.assertNotIn("TEST ONLY: refresh", str(live["messages"]))
            baseline = self.processor.apply_chat_template(self.later_window["messages"][:2], tokenize=True,
                add_generation_prompt=True, enable_thinking=False, return_dict=True, return_tensors="pt")
            encoded = encode_live_input(self.processor, live)
            for key, value in baseline.items():
                if isinstance(value, torch.Tensor):
                    self.assertTrue(torch.equal(value, encoded[key]), key)
            marker = self.processor.tokenizer.convert_tokens_to_ids(ACTION_TOKEN)
            self.assertEqual(int(encoded["input_ids"].eq(marker).sum()), 0)
            self.assertEqual(encoded["image_grid_thw"].shape[0], 2)
            self.assertEqual(read_reference(pair["feedback_ref"])["result"], self.boundary_result)
            # Preserve same-turn completed history after the boundary, without replaying prior text.
            context = log.start_decision("later-own-action", live)
            log.finish_decision(context, {"stop_reason": "action_marker", "generated_text": "Own turn-two action." + ACTION_TOKEN,
                "generated_token_ids": [4, 64], "raw_head": {"motors": [.01, 0, 0, 0, 0, 0], "stop_logits": [-1., -1.], "return_logit": 1.}}, [])
            log.record_feedback("later-own-action", {"tool": "wrist_roll", "arguments": {"delta_radians": .01}, "status": "issued"})
            with_history = prepare_live_input(self.manuals, self.task, self.later_observation, self.attempt,
                history=log.history_for_turn(2), boundary_feedback=pair)
            self.assertEqual(with_history["messages"][:2], live["messages"])
            self.assertEqual([m["role"] for m in with_history["messages"]], ["system", "user", "assistant", "user"])

    def test_pending_foreign_wrong_observation_or_unpredicted_stop_boundary_cannot_enter_context(self):
        for mutation in ("pending", "foreign-run", "foreign-version", "wrong-next-turn", "changed-state", "wrong-stop", "history-before-boundary"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory(prefix="astra-bad-boundary-") as folder:
                log, pair = self.boundary_pair(folder)
                decision, feedback = read_reference(pair["decision_ref"]), read_reference(pair["feedback_ref"])
                history = ()
                if mutation == "pending":
                    feedback["result"]["status"] = "pending"
                elif mutation == "foreign-run":
                    feedback["run_id"] = "foreign-run"
                elif mutation == "foreign-version":
                    feedback["version_id"] = "foreign-version"
                elif mutation == "wrong-next-turn":
                    feedback["result"]["observation"]["turn_id"] = 3
                elif mutation == "changed-state":
                    feedback["result"]["observation"]["state"]["joints"][0]["position"] += .1
                elif mutation == "wrong-stop":
                    decision["raw_head"]["stop_logits"] = [-1., 1.]
                elif mutation == "history-before-boundary":
                    # A valid own-turn pair with an earlier sequence is still not available after this boundary.
                    self.save_action(log, "later", prepare_live_input(self.manuals, self.task, self.later_observation, self.attempt))
                    log.record_feedback("later", {"status": "issued"})
                    history = log.history_for_turn(2)
                    later_decision = read_reference(history[0]["decision_ref"])
                    later_decision["sequence"] = 1
                    Path(history[0]["decision_ref"]["path"]).write_text(json.dumps(later_decision), encoding="utf-8")
                    history[0]["decision_ref"] = reference(history[0]["decision_ref"]["path"])
                    later_feedback = read_reference(history[0]["feedback_ref"])
                    later_feedback["decision_ref"] = history[0]["decision_ref"]
                    later_feedback["sequence"] = 2
                    Path(history[0]["feedback_ref"]["path"]).write_text(json.dumps(later_feedback), encoding="utf-8")
                    history[0]["feedback_ref"] = reference(history[0]["feedback_ref"]["path"])
                Path(pair["decision_ref"]["path"]).write_text(json.dumps(decision), encoding="utf-8")
                pair["decision_ref"] = reference(pair["decision_ref"]["path"])
                feedback["decision_ref"] = pair["decision_ref"]
                Path(pair["feedback_ref"]["path"]).write_text(json.dumps(feedback), encoding="utf-8")
                pair["feedback_ref"] = reference(pair["feedback_ref"]["path"])
                with self.assertRaises(ValueError):
                    prepare_live_input(self.manuals, self.task, self.later_observation, self.attempt, history=history, boundary_feedback=pair)


if __name__ == "__main__":
    unittest.main()
