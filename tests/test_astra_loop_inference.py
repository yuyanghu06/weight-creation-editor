"""Independent CPU-only native-marker, weight-only and activation evidence checks."""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import Qwen3_5ForConditionalGeneration

from src.pretraining.model import ACTION_TOKEN, build_model
from src.astra_loop.model_runtime import InferenceRuntime, load_runtime, verify_checkpoint
from src.astra_loop.run_logs import RunLog, reference
from tests.test_pretraining_model import OPTIONS, TinyProcessor, TinyTokenizer, tiny_config, batch

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ScriptedTokenizer(TinyTokenizer):
    eos_token_id = 2
    pad_token_id = 0

    def decode(self, tokens, **kwargs):
        words = {3: "I", 4: " move", 5: " now", 2: "<eos>", 64: ACTION_TOKEN}
        return "".join(words.get(int(token), f" token{token}") for token in tokens)


class ScriptedProcessor(TinyProcessor):
    def __init__(self, ids=None):
        super().__init__(ids)
        self.tokenizer = ScriptedTokenizer()
        self.ids = ids or [7, 8, 9]
        self.chat_template = "CPU fixture original non-thinking template"
        self.template_calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.template_calls.append((deepcopy(messages), dict(kwargs)))
        return {"input_ids": torch.tensor([self.ids]),
                "attention_mask": torch.ones((1, len(self.ids)), dtype=torch.long)}


class TinyRuntimeCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory(prefix="astra-tiny-native-")
        cls.snapshot = Path(cls.temp.name) / "base"
        torch.manual_seed(42)
        Qwen3_5ForConditionalGeneration(tiny_config()).save_pretrained(cls.snapshot)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(torch.cuda.is_available(), "Run these fixtures with CUDA_VISIBLE_DEVICES=-1")
        self.processor = ScriptedProcessor()
        self.model = build_model(self.snapshot, self.processor, deepcopy(OPTIONS), device="cpu")
        self.learned_names = tuple(name for name, parameter in self.model.named_parameters() if parameter.requires_grad)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        self.before = {name: value.detach().clone() for name, value in self.model.named_parameters()}
        self.identity = {"checkpoint": {"path": "DISPOSABLE_CPU_MODEL", "manifest_sha256": "fixture-selected-epoch03"},
                         "weight_only": True, "training_state_deserialized": False}
        self.runtime = InferenceRuntime(self.model, self.processor, self.identity)

    def live_input(self):
        return {"messages": [{"role": "user", "content": [{"type": "text", "text": "Current fixture observation only."}]}],
                "turn_id": 1, "provenance": {"manuals": [], "images": [], "history": [], "history_identity": None}}

    def generator(self, script):
        def generated(**kwargs):
            self.assertFalse(torch.is_grad_enabled())
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertFalse(self.model.training)
            self.assertEqual(kwargs["do_sample"], False)
            self.assertEqual(kwargs["num_beams"], 1)
            self.assertTrue(kwargs["use_cache"])
            self.assertEqual(kwargs["cache_implementation"], "dynamic")
            self.assertTrue(all(not kwargs[key] for key in ("output_scores", "output_logits", "output_hidden_states", "output_attentions")))
            self.assertEqual(kwargs["logits_to_keep"], 1)
            self.assertIn(64, kwargs["eos_token_id"])
            selected = []
            for token in script[:kwargs["max_new_tokens"]]:
                selected.append(token)
                if token in kwargs["eos_token_id"]:
                    break
            self.model.backbone.get_base_model().model.rope_deltas = torch.tensor([[999]])
            return torch.cat([kwargs["input_ids"], torch.tensor([selected], dtype=torch.long)], dim=1)
        return generated

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())
        for name, value in self.model.named_parameters():
            self.assertTrue(torch.equal(value, self.before[name]), name)
            self.assertFalse(value.requires_grad)
            self.assertIsNone(value.grad)

    def test_natural_marker_processed_once_before_head_and_exact_hook_rows_are_immutable(self):
        base = self.model.backbone.get_base_model()
        prefix = torch.tensor([[7, 8, 9, 3, 4, 64]])
        with torch.inference_mode():
            expected_hidden = base.model(input_ids=prefix, attention_mask=torch.ones_like(prefix), use_cache=False, return_dict=True).last_hidden_state[0]
            expected_action = self.model.head(expected_hidden[-1].unsqueeze(0))
        self.assertFalse(torch.equal(expected_hidden[-2], expected_hidden[-1]))
        seen_head, seen_prefix, expected_rows = [], [], {}
        handles = []
        for index, layer in enumerate(base.model.language_model.layers):
            def layer_output(module, args, output, index=index):
                hidden = output[0] if isinstance(output, tuple) else output
                for role, pos in (("last_prompt", 2), ("marker", 5)):
                    expected_rows[(index, "layer_output", role)] = hidden[0, pos].detach().cpu().float().numpy().copy()
            def mlp_input(module, args, index=index):
                for role, pos in (("last_prompt", 2), ("marker", 5)):
                    expected_rows[(index, "mlp_input", role)] = args[0][0, pos].detach().cpu().float().numpy().copy()
            handles += [layer.register_forward_hook(layer_output), layer.mlp.down_proj.register_forward_pre_hook(mlp_input)]
        handles += [self.model.head.register_forward_pre_hook(lambda module, args: seen_head.append(args[0].detach().clone()))]
        baseline_counts = {name: (len(module._forward_hooks), len(module._forward_pre_hooks)) for name, module in self.model.named_modules()}
        original_forward = base.model.forward
        def prefix_forward(**kwargs):
            self.assertIsNone(base.model.rope_deltas, "Generation position state must be discarded before recomputation")
            self.assertFalse(kwargs["use_cache"])
            seen_prefix.append(kwargs["input_ids"].clone())
            return original_forward(**kwargs)
        try:
            with tempfile.TemporaryDirectory(prefix="astra-marker-") as folder, \
                 patch.object(self.model.backbone, "generate", side_effect=self.generator([3, 4, 64, 5])) as generate, \
                 patch.object(base.model, "forward", side_effect=prefix_forward):
                log = RunLog(Path(folder) / "new-run", "fixture-run", self.identity)
                result = self.runtime.decide(self.live_input(), log, "decision-001")
                self.assertEqual(result["generated_token_ids"], [3, 4, 64])
                self.assertEqual(result["stop_reason"], "action_marker")
                self.assertEqual(generate.call_count, 1)
                self.assertEqual(len(seen_prefix), 1)
                self.assertTrue(torch.equal(seen_prefix[0], prefix))
                self.assertEqual(len(seen_head), 1)
                self.assertTrue(torch.equal(seen_head[0], expected_hidden[-1].unsqueeze(0)))
                self.assertFalse(torch.equal(seen_head[0], expected_hidden[-2].unsqueeze(0)))
                self.assertEqual(result["raw_head"]["motors"], expected_action["motors"][0].float().tolist())
                self.assertEqual(result["raw_head"]["stop_logits"], expected_action["stop_logits"][0].float().tolist())
                self.assertEqual(result["raw_head"]["return_logit"], float(expected_action["return_logits"][0]))
                self.assertEqual(len(result["activations"]), 8)
                for capture in result["activations"]:
                    path = capture["array_ref"]["path"]
                    self.assertEqual(digest(path), capture["array_ref"]["sha256"])
                    array = np.load(path, allow_pickle=False)
                    self.assertTrue(np.array_equal(array, expected_rows[(capture["layer"], capture["kind"], capture["row"])]))
                    self.assertEqual(capture["token_index"], 2 if capture["row"] == "last_prompt" else 5)
                    self.assertEqual(capture["token_id"], 9 if capture["row"] == "last_prompt" else 64)
                    self.assertEqual((capture["run_id"], capture["decision_id"], capture["version_id"]), ("fixture-run", "decision-001", "baseline"))
                    self.assertEqual(capture["input_ref"], result["input_ref"])
                    self.assertEqual(digest(capture["model_ref"]["path"]), capture["model_ref"]["sha256"])
                    self.assertEqual(json.loads(Path(capture["model_ref"]["path"]).read_bytes())["model_identity"], self.identity)
                self.assertTrue(result["parameters_unchanged"])
                self.assertFalse(result["cache_retained_between_decisions"])
                self.assertIsNone(base.model.rope_deltas)
        finally:
            for handle in handles:
                handle.remove()
        # Independent observer hooks are removed above; runtime's own hooks left no residue.
        for name, module in self.model.named_modules():
            self.assertEqual((len(module._forward_hooks), len(module._forward_pre_hooks)), (0, 0), name)

    def test_eos_cap_and_no_marker_never_call_head_or_invent_marker_and_keep_diagnostics(self):
        for name, script, expected in (("eos", [3, 2], "eos"), ("cap", [3] * 512, "new_token_cap"),
                                       ("stopped", [3], "generation_stopped_without_marker")):
            with self.subTest(case=name), tempfile.TemporaryDirectory(prefix="astra-no-action-") as folder, \
                 patch.object(self.model.backbone, "generate", side_effect=self.generator(script)), \
                 patch.object(self.model.head, "forward", side_effect=AssertionError("No emitted marker: numerical head must remain inactive")):
                result = self.runtime.decide(self.live_input(), RunLog(Path(folder) / "run", name, self.identity), "decision")
                self.assertEqual(result["stop_reason"], expected)
                self.assertIsNone(result["raw_head"])
                self.assertEqual(result["generated_token_ids"], script)
                self.assertNotIn(64, result["generated_token_ids"])
                self.assertEqual(result["generation_budget"]["new_token_cap"], 512)
                self.assertFalse(result["generation_budget"]["truncated"])
                self.assertEqual({c["row"] for c in result["activations"]}, {"last_prompt", "last_generated"})

    def test_existing_history_marker_is_not_a_new_action_and_fresh_decisions_get_no_old_cache(self):
        self.processor.ids = [7, 64, 9]
        with tempfile.TemporaryDirectory(prefix="astra-old-marker-") as folder, \
             patch.object(self.model.backbone, "generate", side_effect=self.generator([3, 2])) as generated, \
             patch.object(self.model.head, "forward", side_effect=AssertionError("Past marker is not a new action")):
            log = RunLog(Path(folder) / "run", "same-run", self.identity)
            first = self.runtime.decide(self.live_input(), log, "first")
            second = self.runtime.decide(self.live_input(), log, "second")
            self.assertEqual((first["stop_reason"], second["stop_reason"]), ("eos", "eos"))
            self.assertEqual(generated.call_count, 2)
            self.assertTrue(all("past_key_values" not in call.kwargs for call in generated.call_args_list))

    def test_total_context_boundary_is_visible_without_generating_or_inventing_head_output(self):
        from src.astra_loop import model_runtime
        self.assertEqual(model_runtime.TOTAL_TOKEN_CAP, 49152)
        with tempfile.TemporaryDirectory(prefix="astra-context-boundary-") as folder, \
             patch.object(model_runtime, "TOTAL_TOKEN_CAP", 3), \
             patch.object(self.model.backbone, "generate", side_effect=AssertionError("Full context has no token allowance")), \
             patch.object(self.model.head, "forward", side_effect=AssertionError("No generated marker")):
            result = self.runtime.decide(self.live_input(), RunLog(Path(folder) / "run", "boundary", self.identity), "d")
            self.assertEqual(result["stop_reason"], "total_context_cap")
            self.assertEqual(result["generated_token_ids"], [])
            self.assertIsNone(result["raw_head"])
            self.assertFalse(result["generation_budget"]["truncated"])

    def test_completed_prefix_preserves_tiny_multimodal_inputs_and_extends_only_text_positions(self):
        initial = batch()["model_inputs"]
        initial["input_ids"] = initial["input_ids"][:, :5]
        initial["attention_mask"] = initial["attention_mask"][:, :5]
        initial["mm_token_type_ids"] = initial["mm_token_type_ids"][:, :5]
        base = self.model.backbone.get_base_model()
        original = base.model.forward
        calls = []
        def capture(**kwargs):
            calls.append(kwargs)
            self.assertTrue(torch.equal(kwargs["pixel_values"], initial["pixel_values"]))
            self.assertTrue(torch.equal(kwargs["image_grid_thw"], initial["image_grid_thw"]))
            self.assertTrue(torch.equal(kwargs["mm_token_type_ids"][:, :5], initial["mm_token_type_ids"]))
            self.assertTrue(torch.equal(kwargs["mm_token_type_ids"][:, 5:], torch.zeros(1, 2, dtype=torch.long)))
            self.assertEqual(kwargs["attention_mask"].shape, (1, 7))
            return original(**kwargs)
        with tempfile.TemporaryDirectory(prefix="astra-tiny-image-") as folder, \
             patch.object(self.processor, "apply_chat_template", return_value=initial), \
             patch.object(self.model.backbone, "generate", side_effect=self.generator([3, 64])), \
             patch.object(base.model, "forward", side_effect=capture):
            result = self.runtime.decide(self.live_input(), RunLog(Path(folder) / "run", "tiny-image", self.identity), "d")
            self.assertEqual(result["stop_reason"], "action_marker")
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(result["raw_head"]["motors"]), 6)

    def test_architecture_uses_actual_tiny_mlp_names_dimensions_and_weight_reads_are_copies(self):
        architecture = self.runtime.architecture()
        parameters = dict(self.model.named_parameters())
        self.assertEqual(len(architecture["layers"]), 2)
        named = dict(self.model.named_parameters(remove_duplicate=False))
        described = {row["name"]: row for row in architecture["parameters"]}
        self.assertEqual(set(described), set(named))
        self.assertEqual(architecture["language_layer_count"], 2)
        self.assertEqual(architecture["attention_type_counts"], {"linear_attention": 1, "full_attention": 1})
        self.assertEqual(architecture["unique_parameter_arrays"], len(parameters))
        self.assertEqual(architecture["named_parameter_arrays"], len(named))
        self.assertEqual(architecture["unique_parameter_values"], sum(p.numel() for p in parameters.values()))
        for name, parameter in named.items():
            self.assertEqual(described[name]["shape"], list(parameter.shape))
            self.assertEqual(described[name]["numel"], parameter.numel())
            copied = self.runtime.read_weight(name)
            self.assertTrue(np.array_equal(copied, parameter.detach().float().cpu().numpy()))
            copied[...] = 123
            if described[name]["alias_of"]:
                self.assertIs(parameter, named[described[name]["alias_of"]])
        for row in architecture["layers"]:
            parameter = parameters[row["mlp_outgoing_parameter"]]
            self.assertEqual(row["shape"], [32, 64])
            self.assertEqual((row["output_width"], row["intermediate_units"]), (32, 64))
            copied = self.runtime.read_weight(row["mlp_outgoing_parameter"])
            expected = parameter.detach().float().cpu().numpy().copy()
            self.assertTrue(np.array_equal(copied, expected))
            copied[...] = 123
            self.assertTrue(np.array_equal(parameter.detach().float().cpu().numpy(), expected))
        self.assertEqual(architecture["source"], self.identity)

    def test_hooks_removed_and_no_completed_decision_published_if_prefix_capture_raises(self):
        base = self.model.backbone.get_base_model()
        with tempfile.TemporaryDirectory(prefix="astra-hook-error-") as folder, \
             patch.object(self.model.backbone, "generate", side_effect=self.generator([3, 64])), \
             patch.object(base.model.language_model.layers[1], "forward", side_effect=RuntimeError("fixture prefix failure")):
            log = RunLog(Path(folder) / "run", "fixture", self.identity)
            with self.assertRaisesRegex(RuntimeError, "fixture prefix failure"):
                self.runtime.decide(self.live_input(), log, "failed")
            self.assertFalse((log.directory / "failed/decision.json").exists())
            self.assertIsNone(base.model.rope_deltas)
            for module in self.model.modules():
                self.assertFalse(module._forward_hooks or module._forward_pre_hooks)

    def test_model_or_history_version_mismatch_rejects_before_generation(self):
        with tempfile.TemporaryDirectory(prefix="astra-wrong-version-") as folder, patch.object(self.model.backbone, "generate", side_effect=AssertionError("No generation for foreign history/model")):
            wrong = RunLog(Path(folder) / "wrong", "run", {"other-model": True})
            with self.assertRaisesRegex(ValueError, "model version"):
                self.runtime.decide(self.live_input(), wrong, "d1")
            good = RunLog(Path(folder) / "good", "run", self.identity)
            live = self.live_input()
            live["provenance"]["history_identity"] = ["other-run", "baseline"]
            with self.assertRaisesRegex(ValueError, "another run"):
                self.runtime.decide(live, good, "d2")
            boundary_live = self.live_input()
            boundary_live["provenance"]["boundary_identity"] = ["other-run", "baseline"]
            with self.assertRaisesRegex(ValueError, "boundary"):
                self.runtime.decide(boundary_live, good, "d3")

    def test_load_runtime_reuses_weight_only_loader_exact_canonical_and_forbids_training_state(self):
        from src.pretraining import evaluate
        from src.astra_loop import model_runtime
        self.assertEqual((evaluate.EXPECTED_LEARNED_TENSORS, evaluate.EXPECTED_LEARNED_VALUES), (377, 5677065))
        with tempfile.TemporaryDirectory(prefix="astra-selected-load-") as folder:
            weights = {name: self.before[name].clone() for name in self.learned_names}
            torch.save(weights, Path(folder) / "live-trainable-weights.pt")
            for name, parameter in self.model.named_parameters():
                parameter.requires_grad_(name in self.learned_names)
            metadata = {"base_model": {"snapshot_path": "ONLY_CPU_FIXTURE_BASE"}, "config": deepcopy(OPTIONS),
                        "action_token_id": 64, "optimizer_updates": 15}
            checked = {"checkpoint": {"path": folder, "manifest_sha256": "fixture-selected"}, "metadata": metadata,
                       "base_model": metadata["base_model"], "processor_files": {}, "weight_only": True, "training_state_deserialized": False}
            actual_load = torch.load
            touched = []
            def canonical_only(path, *args, **kwargs):
                touched.append(Path(path).name)
                if Path(path).name != "live-trainable-weights.pt":
                    raise AssertionError("No optimizer/RNG/pending tensor deserialization")
                return actual_load(path, *args, **kwargs)
            with ExitStack() as stack:
                stack.enter_context(patch.object(model_runtime, "verify_checkpoint", return_value=checked))
                stack.enter_context(patch("src.pretraining.encoding.load_processor", return_value=self.processor))
                stack.enter_context(patch("src.pretraining.model.build_model", return_value=self.model))
                stack.enter_context(patch.object(evaluate, "EXPECTED_LEARNED_TENSORS", len(weights)))
                stack.enter_context(patch.object(evaluate, "EXPECTED_LEARNED_VALUES", sum(v.numel() for v in weights.values())))
                stack.enter_context(patch("torch.load", side_effect=canonical_only))
                for forbidden in ("torch.optim.Optimizer.__init__", "torch.Tensor.backward", "torch.set_rng_state", "torch.cuda.set_rng_state_all", "random.setstate"):
                    stack.enter_context(patch(forbidden, side_effect=AssertionError("Forbidden training-state operation")))
                loaded = load_runtime(ROOT, "cpu")
            self.assertIs(loaded.model, self.model)
            self.assertEqual(touched, ["live-trainable-weights.pt"])
            proof = loaded.identity["learned_weights"]["learned_fingerprints"]
            self.assertEqual(set(proof), set(weights))
            for name, value in weights.items():
                expected = hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
                self.assertEqual(proof[name]["sha256"], expected)


class SelectedLoadingTests(unittest.TestCase):
    def test_actual_selected_header_hashes_verified_without_tensor_model_or_training_state_load(self):
        with patch("torch.load", side_effect=AssertionError("Header verification may not deserialize tensors")), \
             patch("src.pretraining.evaluate.load_evaluation_model", side_effect=AssertionError("Header verification may not construct a model")):
            checked = verify_checkpoint(ROOT)
            self.assertTrue(checked["weight_only"])
            self.assertFalse(checked["training_state_deserialized"])
            self.assertEqual(checked["checkpoint"]["manifest_sha256"], "0eacfc9d6ba82f557e8ce809a4ac2e7581f04b72a03c34208287c7ada89fddb7")
            self.assertEqual(checked["metadata"]["optimizer_updates"], 15)
            self.assertEqual(len(checked["processor_files"]), 4)
        for changed in ({"path": "data/pretraining/runs/stage2-saved3-smoke-20261114-01/checkpoint", "manifest_sha256": "other"},
                        {"path": "data/pretraining/runs/stage2-saved3-20261114-01/epoch-03", "manifest_sha256": "wrong"}):
            with self.subTest(ref=changed), self.assertRaisesRegex(ValueError, "only the selected"):
                verify_checkpoint(ROOT, changed)


if __name__ == "__main__":
    unittest.main()
