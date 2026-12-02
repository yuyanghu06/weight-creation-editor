"""CPU verification for the opt-in maximum number of sealed language blocks."""

from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from src.astra_loop.records import write_record
from src.astra_loop.tools.weight_editing.allowance import EditAllowance
from src.astra_loop.tools.weight_editing.policy import SCOPE, validate_edit_policy


TRIAL_IDS = [11, 12, 57, 59, 102]
PARAMETER_COUNT = 15_000
PREFIX = "backbone.base_model.model.model.language_model.layers."


def model_fixture():
    model = nn.Module()
    language = model
    for part in ("backbone", "base_model", "model", "model", "language_model"):
        member = nn.Module()
        setattr(language, part, member)
        language = member
    language.layers = nn.ModuleList()
    for _ in range(8):
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.down_proj = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        layer.mlp.lora_A = nn.Linear(2, 1, bias=False)
        language.layers.append(layer)
    model.head = nn.Linear(2, 9)
    remainder = PARAMETER_COUNT - sum(value.numel() for value in model.parameters())
    language.embed_tokens = nn.Embedding(remainder, 1)
    model.lm_head = nn.Module()
    model.lm_head.weight = language.embed_tokens.weight
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(1.0)
    return model


def tensor_name(layer):
    return PREFIX + f"{layer}.mlp.down_proj.weight"


def replacement(model, name, value=2.0):
    tensor = dict(model.named_parameters())[name].detach().clone()
    tensor.view(-1)[0] = value
    return tensor


class LayerLimitTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        base = write_record(self.root / "original.json", {"fixture": "original CPU model"})
        self.original = {"path": base["path"], "manifest_sha256": base["sha256"]}

    def config(self, name, **limits):
        return {"selected_trial_ids": TRIAL_IDS, "edit_allowance": {
            "store": str(self.root / name / "original-weights"), "scope": SCOPE,
            "fraction_numerator": 1, "fraction_denominator": 5_000,
            "layer_selection": {"required": True, "diagnostic_trial_ids": TRIAL_IDS, **limits}}}

    def evidence(self, allowance):
        audit = allowance.audit_current()
        baselines = [write_record(allowance.store / "fixtures" / f"trial-{trial_id}.json", {
            "trial_id": trial_id, "fixture": True, "checkpoint": self.original, "end_source": "qwen_stop",
            "starting_edit_allowance_audit": audit, "ending_edit_allowance_audit": audit,
            "last_available_observation": {"status": "confirmed", "frame_timing": "current_explicit_step"},
            "evaluator": {"trial_id": trial_id, "end_source": "qwen_stop", "official_success": False,
                          "objects_in_bin": 1, "object_count": 4, "score_source": "current_official_diagnostics"},
        }) for trial_id in TRIAL_IDS]
        analysis = write_record(allowance.store / "fixtures" / "analysis.json", {"fixture": "disposable layer evidence"})
        return baselines, analysis

    def open_allowance(self, name, **limits):
        policy = validate_edit_policy(self.config(name, **limits))
        allowance = EditAllowance.attach(model_fixture(), self.original, Path(policy.store), policy)
        return allowance, self.evidence(allowance)

    def test_maximum_admits_smaller_choices_and_all_six_actual_layers(self):
        for size in (1, 2, 3, 6):
            with self.subTest(size=size):
                allowance, evidence = self.open_allowance(f"choose-{size}", maximum_editable_layers=6)
                self.assertFalse(allowance.audit_current()["editing_enabled"])
                requested = list(reversed(range(size)))
                selected = allowance.seal_layers(requested, *evidence)
                self.assertEqual(selected["selected_layer_indices"], list(range(size)))
                self.assertEqual(allowance.manifest["maximum_editable_layers"], 6)
                reopened = EditAllowance.attach(model_fixture(), self.original, allowance.store, allowance.policy)
                self.assertEqual(reopened.audit_current()["selected_layer_indices"], list(range(size)))
                self.assertTrue(reopened.audit_current()["editing_enabled"])
                with self.assertRaises(ValueError):
                    reopened.seal_layers([0], *evidence)

    def test_seven_layers_refused_without_sealing_or_widening(self):
        with self.assertRaises(ValueError):
            validate_edit_policy(self.config("both-rules", editable_layer_count=2, maximum_editable_layers=6))
        allowance, evidence = self.open_allowance("limit", maximum_editable_layers=6)
        for layers in ([], list(range(7))):
            with self.subTest(layers=layers), self.assertRaises(ValueError):
                allowance.seal_layers(layers, *evidence)
        self.assertFalse((allowance.store / "layer-selection.json").exists())
        self.assertFalse(allowance.audit_current()["editing_enabled"])
        allowance.seal_layers(list(range(6)), *evidence)
        wider = validate_edit_policy(self.config("limit", maximum_editable_layers=7))
        with self.assertRaises(ValueError):
            EditAllowance.attach(model_fixture(), self.original, allowance.store, wider)

    def test_configuration_without_maximum_keeps_exact_count_and_original_manifest_shape(self):
        allowance, evidence = self.open_allowance("old-exact-two", editable_layer_count=2)
        self.assertNotIn("maximum_editable_layers", allowance.manifest)
        for count in (1, 3):
            with self.subTest(count=count), self.assertRaises(ValueError):
                allowance.seal_layers(list(range(count)), *evidence)
        self.assertEqual(allowance.seal_layers([3, 0], *evidence)["selected_layer_indices"], [0, 3])
        reopened = EditAllowance.attach(model_fixture(), self.original, allowance.store, allowance.policy)
        self.assertEqual(reopened.audit_current()["selected_layer_indices"], [0, 3])

    def test_six_selected_layers_share_one_original_weight_cap_and_protect_other_weights(self):
        allowance, evidence = self.open_allowance("cap", maximum_editable_layers=6)
        allowance.seal_layers(list(range(6)), *evidence)
        model = allowance.model
        initial = allowance.audit_current()
        self.assertEqual(initial["unique_model_scalar_count"], PARAMETER_COUNT)
        self.assertEqual(initial["maximum_changed_scalars"], PARAMETER_COUNT // 5_000)
        for protected in (tensor_name(6), "head.weight", PREFIX + "0.mlp.lora_A.weight"):
            with self.subTest(protected=protected), self.assertRaises(ValueError):
                allowance.prepare({protected: replacement(model, protected)})
        for layer in range(3):
            name = tensor_name(layer)
            applied = allowance.apply(allowance.prepare({name: replacement(model, name)}), f"edit-{layer}")
            self.assertEqual(applied["current_changed_scalars"], layer + 1)
        fourth = tensor_name(3)
        with self.assertRaises(ValueError):
            allowance.prepare({fourth: replacement(model, fourth)})
        full = allowance.audit_current()
        self.assertEqual(full["current_changed_scalars"], 3)
        first = tensor_name(0)
        swapped = allowance.prepare({first: replacement(model, first, 1.0), fourth: replacement(model, fourth)})
        allowance.apply(swapped, "restore-first-and-edit-fourth")
        final = allowance.audit_current()
        self.assertEqual(final["current_changed_scalars"], 3)
        self.assertEqual(final["per_tensor_difference_counts"][first], 0)
        self.assertEqual(final["per_tensor_difference_counts"][fourth], 1)
        self.assertTrue(final["protected_components_unchanged"])
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
