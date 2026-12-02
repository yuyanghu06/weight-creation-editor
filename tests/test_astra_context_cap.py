"""CPU-only context-budget checks; never loads a saved Qwen model.

The existing tiny backbone and real small ActionHead are disposable fixtures.
Only saved JSON configuration is read from the real model/checkpoint.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from test_astra_loop_head_observation import FixtureModel, FixtureProcessor
from src.astra_loop import model_runtime
from src.astra_loop.head_observation import with_head_observation
from src.astra_loop.run_logs import RunLog


PROJECT = Path(__file__).resolve().parents[1]
TOTAL = 131072
OUTPUT = 20480


class LongProcessor(FixtureProcessor):
    def __init__(self, length):
        super().__init__()
        source = json.loads((PROJECT / "data/pretraining/models/model-source.json").read_bytes())
        self.chat_template = (Path(source["snapshot_path"]) / "chat_template.jinja").read_text(encoding="utf-8")
        self.ids_tensor = (torch.arange(length, dtype=torch.long) % 50 + 7).unsqueeze(0)
        self.mask = torch.ones_like(self.ids_tensor)
        self.types = (torch.arange(length, dtype=torch.long) % 2).unsqueeze(0)
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        effective = kwargs.pop("chat_template")
        if effective != model_runtime.training_aligned_template(self.chat_template):
            raise AssertionError("Context fixture requires the verified training-aligned template")
        self.calls.append((deepcopy(messages), dict(kwargs)))
        return {"input_ids": self.ids_tensor.clone(), "attention_mask": self.mask.clone(),
                "mm_token_type_ids": self.types.clone(), "non_tensor_metadata": "ignored"}


class ContextCapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="astra-context-cpu-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.assertFalse(torch.cuda.is_initialized())
        self.no_network = patch("socket.socket", side_effect=AssertionError("No network in context-cap tests"))
        self.no_process = patch("subprocess.run", side_effect=AssertionError("No process launch in context-cap tests"))
        self.no_network.start()
        self.no_process.start()
        self.addCleanup(self.no_network.stop)
        self.addCleanup(self.no_process.stop)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def live(self):
        return {"messages": [{"role": "system", "content": [{"type": "text", "text": "Disposable control fixture."}]},
                             {"role": "user", "content": [{"type": "text", "text": "Synthetic token-budget check."}]}],
                "turn_id": 1, "provenance": {"manuals": [], "images": [], "history": [],
                                             "history_identity": None, "boundary_feedback": None}}

    def decide(self, length, script=None):
        model = FixtureModel()
        processor = LongProcessor(length)
        model.backbone.script = script if script is not None else [3] * (OUTPUT + 100)
        identity = {"checkpoint": {"path": "DISPOSABLE_CPU_ONLY", "manifest_sha256": "no-saved-model"}}
        runtime = with_head_observation(model_runtime.InferenceRuntime(model, processor, identity))
        saved = {name: p.detach().clone() for name, p in model.named_parameters()}
        log = RunLog(self.directory / ("run-" + str(length)), "budget-fixture", identity)
        with patch.object(model.backbone, "generate", wraps=model.backbone.generate) as generate, \
                patch.object(model.backbone.core.model, "forward", wraps=model.backbone.core.model.forward) as complete:
            result = runtime.decide(self.live(), log, "d1")
        for name, parameter in model.named_parameters():
            self.assertTrue(torch.equal(parameter, saved[name]), name)
            self.assertFalse(parameter.requires_grad)
            self.assertIsNone(parameter.grad)
        self.assertIsNone(model.backbone.core.model.rope_deltas)
        self.assertFalse(result["cache_retained_between_decisions"])
        self.assertEqual(complete.call_count, 1)
        full = complete.call_args.kwargs
        self.assertEqual(full["input_ids"].shape[1], length + result["generated_tokens"])
        self.assertTrue(torch.equal(full["input_ids"][:, :length], processor.ids_tensor))
        self.assertTrue(torch.equal(full["attention_mask"][:, :length], processor.mask))
        self.assertTrue(torch.equal(full["mm_token_type_ids"][:, :length], processor.types))
        self.assertTrue(torch.all(full["attention_mask"][:, length:] == 1))
        self.assertTrue(torch.all(full["mm_token_type_ids"][:, length:] == 0))
        self.assertFalse(full["use_cache"])
        self.assertTrue(full["return_dict"])
        return result, generate, processor

    def test_actual_base_and_selected_processor_metadata_support_131072(self):
        source = json.loads((PROJECT / "data/pretraining/models/model-source.json").read_bytes())
        snapshot = Path(source["snapshot_path"])
        pinned = {row["path"]: row["sha256"] for row in source["files"]}
        for name in ("config.json", "tokenizer_config.json"):
            self.assertEqual(hashlib.sha256((snapshot / name).read_bytes()).hexdigest(), pinned[name])
        base = json.loads((snapshot / "config.json").read_bytes())
        tokenizer = json.loads((snapshot / "tokenizer_config.json").read_bytes())
        self.assertEqual(base["text_config"]["max_position_embeddings"], 262144)
        self.assertEqual(tokenizer["model_max_length"], 262144)
        self.assertLessEqual(TOTAL, base["text_config"]["max_position_embeddings"])
        acceptance = json.loads((PROJECT / "milestones/pretraining-stage2-extend10-20261116/final-acceptance.json").read_bytes())
        checkpoint = Path(acceptance["best_checkpoint"]["path"])
        if not checkpoint.is_absolute():
            checkpoint = PROJECT / checkpoint
        manifest_path = checkpoint / "stage2-manifest.json"
        self.assertEqual(hashlib.sha256(manifest_path.read_bytes()).hexdigest(), acceptance["best_checkpoint"]["manifest_sha256"])
        manifest = json.loads(manifest_path.read_bytes())
        selected = checkpoint / "processor/tokenizer_config.json"
        expected = manifest["files"]["processor/tokenizer_config.json"]
        self.assertEqual(hashlib.sha256(selected.read_bytes()).hexdigest(), expected)
        self.assertEqual(json.loads(selected.read_bytes())["model_max_length"], 262144)

    def test_only_authorized_cap_constants_changed_and_both_stages_are_archived(self):
        archive = PROJECT / "milestones/astra-context-cap-128k-20261116/model_runtime.before-128k.py"
        previous = archive.read_bytes()
        current = (PROJECT / "src/astra_loop/model_runtime.py").read_bytes()
        before_output = (PROJECT / "milestones/astra-context-cap-128k-20261116/model_runtime.before-20k-output.py").read_bytes()
        self.assertEqual(hashlib.sha256(previous).hexdigest(), "92b0ac1529a3e70007d0641567c606371ebba69290810f4a56ed06403b364b97")
        self.assertEqual(hashlib.sha256(before_output).hexdigest(), "b04d265c10c734d7cc88aa29837ee880d90a12d6d8a4a3525a7e8668b71f40e8")
        self.assertEqual(before_output, previous.replace(b"TOTAL_TOKEN_CAP = 49152", b"TOTAL_TOKEN_CAP = 131072", 1))
        self.assertEqual(current, before_output.replace(b"NEW_TOKEN_CAP = 512", b"NEW_TOKEN_CAP = 20480", 1))
        self.assertEqual(model_runtime.TOTAL_TOKEN_CAP, TOTAL)
        self.assertEqual(model_runtime.NEW_TOKEN_CAP, OUTPUT)

    def test_encoder_accepts_above_old_cap_through_131072_without_padding_or_truncation(self):
        for length in (49153, 65536, TOTAL):
            with self.subTest(length=length):
                processor = LongProcessor(length)
                live = self.live()
                encoded = model_runtime.encode_live_input(processor, live)
                self.assertEqual(set(encoded), {"input_ids", "attention_mask", "mm_token_type_ids"})
                self.assertEqual(tuple(encoded["input_ids"].shape), (1, length))
                self.assertTrue(torch.equal(encoded["input_ids"], processor.ids_tensor))
                self.assertTrue(torch.equal(encoded["attention_mask"], processor.mask))
                self.assertTrue(torch.equal(encoded["mm_token_type_ids"], processor.types))
                messages, kwargs = processor.calls[0]
                self.assertEqual(messages, live["messages"])
                self.assertEqual(kwargs, {"tokenize": True, "add_generation_prompt": True,
                                          "enable_thinking": False, "return_dict": True, "return_tensors": "pt"})

    def test_encoder_refuses_131073_instead_of_slicing_the_prompt(self):
        processor = LongProcessor(TOTAL + 1)
        with self.assertRaisesRegex(ValueError, "context cap; nothing was truncated"):
            model_runtime.encode_live_input(processor, self.live())
        self.assertEqual(processor.ids_tensor.shape[1], TOTAL + 1)

    def test_large_prompt_generates_at_most_20480_and_uses_dynamic_cache(self):
        result, generate, _ = self.decide(65536)
        self.assertEqual(result["generation_budget"], {"new_token_cap": OUTPUT, "total_token_cap": TOTAL,
                                                       "allowed_new_tokens": OUTPUT, "truncated": False})
        self.assertEqual(result["generated_tokens"], 20480)
        self.assertEqual(result["completed_prefix_tokens"], 86016)
        self.assertEqual(result["stop_reason"], "new_token_cap")
        self.assertEqual(generate.call_count, 1)
        options = generate.call_args.kwargs
        self.assertEqual(options["max_new_tokens"], 20480)
        self.assertTrue(options["use_cache"])
        self.assertEqual(options["cache_implementation"], "dynamic")
        self.assertFalse(options["do_sample"])
        self.assertEqual(options["num_beams"], 1)
        self.assertNotIn("padding", options)
        self.assertNotIn("truncation", options)

        for terminal, reason in ((2, "eos"), (64, "action_marker")):
            with self.subTest(reason=reason):
                result, generate, _ = self.decide(4096 + terminal, script=[3, terminal, 3])
                self.assertEqual(generate.call_args.kwargs["max_new_tokens"], 20480)
                self.assertEqual(result["generated_token_ids"], [3, terminal])
                self.assertEqual(result["generated_tokens"], 2)
                self.assertEqual(result["stop_reason"], reason)
                self.assertEqual(result["raw_head"] is not None, terminal == 64)

    def test_131000_input_leaves_exactly_72_output_tokens(self):
        result, generate, _ = self.decide(131000)
        self.assertEqual(generate.call_args.kwargs["max_new_tokens"], 72)
        self.assertEqual(result["generation_budget"]["allowed_new_tokens"], 72)
        self.assertEqual(result["generated_tokens"], 72)
        self.assertEqual(result["completed_prefix_tokens"], TOTAL)
        self.assertEqual(result["stop_reason"], "total_context_cap")
        self.assertFalse(result["generation_budget"]["truncated"])

    def test_full_131072_input_has_no_generation_room_and_is_not_shortened(self):
        result, generate, processor = self.decide(TOTAL)
        generate.assert_not_called()
        self.assertEqual(result["generation_budget"]["allowed_new_tokens"], 0)
        self.assertEqual(result["generated_tokens"], 0)
        self.assertEqual(result["generated_token_ids"], [])
        self.assertEqual(result["prompt_tokens"], TOTAL)
        self.assertEqual(result["completed_prefix_tokens"], TOTAL)
        self.assertEqual(result["stop_reason"], "total_context_cap")
        self.assertEqual(processor.ids_tensor.shape[1], TOTAL)
        self.assertFalse(result["generation_budget"]["truncated"])

    def test_last_context_slot_can_naturally_emit_one_action_marker(self):
        result, generate, _ = self.decide(TOTAL - 1, script=[64, 3])
        self.assertEqual(generate.call_args.kwargs["max_new_tokens"], 1)
        self.assertEqual(result["generated_token_ids"], [64])
        self.assertEqual(result["stop_reason"], "action_marker")
        self.assertEqual(result["completed_prefix_tokens"], TOTAL)
        self.assertIsNotNone(result["raw_head"])
        captures = [a for a in result["activations"] if a.get("component") == "action_head"]
        self.assertEqual(len(captures), 7)
        self.assertTrue(all(a["token_index"] == TOTAL - 1 and a["token_id"] == 64 for a in captures))


if __name__ == "__main__":
    unittest.main(verbosity=2)
