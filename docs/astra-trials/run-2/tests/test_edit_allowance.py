"""Approved 0.02% current-difference allowance with real small CPU Parameters."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from test_benchmark_contract import HERE, runtime
from layer_selection_fixtures import seal_fixture


PREFIX = "backbone.base_model.model.model.language_model.layers."


def make_model(total=15000, *, protected_alias=False, ordinary_alias=False):
    model = nn.Module()
    cursor = model
    for name in ("backbone", "base_model", "model", "model", "language_model"):
        child = nn.Module()
        setattr(cursor, name, child)
        cursor = child
    blocks = []
    for _ in range(24):
        block = nn.Module()
        block.mlp = nn.Module()
        block.mlp.down_proj = nn.Module()
        block.mlp.down_proj.base_layer = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        block.mlp.down_proj.lora_A = nn.ModuleDict({"default": nn.Linear(2, 1, bias=False)})
        block.self_attn = nn.Module()
        block.self_attn.q_proj = nn.Linear(2, 2, bias=False)
        block.input_layernorm = nn.LayerNorm(2)
        blocks.append(block)
    cursor.layers = nn.ModuleList(blocks)
    cursor.norm = nn.LayerNorm(2)
    model.head, model.vision = nn.Linear(2, 9), nn.Linear(2, 2)
    if protected_alias:
        model.vision.weight = cursor.layers[0].mlp.down_proj.base_layer.weight
    if ordinary_alias:
        cursor.layers[0].ordinary_alias = cursor.layers[0].mlp.down_proj.base_layer.weight
    remaining = total - sum(parameter.numel() for parameter in model.parameters())
    if remaining < 1:
        raise AssertionError("The fixture's requested actual Parameter count is too small")
    cursor.embed_tokens = nn.Embedding(remaining, 1)
    model.lm_head = nn.Module()
    model.lm_head.weight = cursor.embed_tokens.weight  # actual tied Parameter
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(1.)
            parameter.requires_grad_(False)
    if sum(parameter.numel() for parameter in model.parameters()) != total:
        raise AssertionError("This fixture must use actual N, not an allowance override")
    return model


class AllowanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="run2-allowance-fixture-", dir=HERE)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.module = runtime("edit_allowance")
        self.model = make_model()
        self.checkpoint = {"path": "CPU_VERIFIED_ORIGINAL", "manifest_sha256": "CPU_B0_PIN"}
        self.allowance = self.module.EditAllowance.attach(self.model, self.checkpoint, self.root / "B0-store")
        seal_fixture(self.allowance, self.root / "five-B0-records", pair=(0, 1))
        self.a = PREFIX + "0.mlp.down_proj.base_layer.weight"
        self.b = PREFIX + "0.self_attn.q_proj.weight"
        self.c = PREFIX + "0.input_layernorm.weight"

    def value(self, name, entries):
        value = dict(self.model.named_parameters(remove_duplicate=False))[name].detach().cpu().float().clone()
        for index, number in entries.items():
            value.reshape(-1)[index] = number
        return value

    def fingerprints(self, model=None):
        return {name: self.module._fingerprint(parameter) for name, parameter in (model or self.model).named_parameters()}

    def apply(self, replacements, name, **kwargs):
        prepared = self.allowance.prepare(replacements, **kwargs)
        return self.allowance.apply(prepared, name)

    def test_actual_unique_model_denominator_counts_tied_output_once_and_uses_floor_N_over_5000(self):
        audit = self.allowance.audit_current()
        self.assertEqual(audit["unique_model_scalar_count"], 15000)
        self.assertEqual(audit["maximum_changed_scalars"], 3)
        self.assertEqual(audit["current_changed_scalars"], 0)
        naive_alias_sum = sum(parameter.numel() for _, parameter in self.model.named_parameters(remove_duplicate=False))
        self.assertGreater(naive_alias_sum, 15000)
        model = make_model(4999)
        zero = self.module.EditAllowance.attach(model, self.checkpoint, self.root / "zero-slot-store")
        seal_fixture(zero, self.root / "zero-slot-baselines", pair=(0, 1))
        self.assertEqual(zero.maximum_changed_scalars, 0)
        replacement = dict(model.named_parameters())[self.a].detach().float().clone()
        replacement[0, 0] = 2.
        with self.assertRaisesRegex(ValueError, "before application"):
            zero.prepare({self.a: replacement})

    def test_bf16_rounded_noop_repeated_index_and_restoration_use_current_B0_differences(self):
        noop = self.allowance.prepare({self.a: self.value(self.a, {0: 1.0001})})
        self.assertEqual(noop.proposed_changed_scalars, 0)
        self.allowance.apply(noop, "rounded-noop")
        first = self.apply({self.a: self.value(self.a, {0: 2.})}, "first")
        second = self.apply({self.a: self.value(self.a, {0: 3.})}, "same-index-new-value")
        self.assertEqual((first["current_changed_scalars"], second["current_changed_scalars"]), (1, 1))
        restored = self.apply({self.a: self.value(self.a, {0: 1.})}, "back-to-B0")
        self.assertEqual(restored["current_changed_scalars"], 0)
        self.assertEqual(restored["remaining_changed_scalars"], 3)

    def test_attention_and_internal_norm_are_allowed_alongside_mlp_with_one_shared_budget(self):
        result = self.apply({self.a: self.value(self.a, {0: 2.}), self.b: self.value(self.b, {0: 2.}),
                             self.c: self.value(self.c, {0: 2.})}, "all-three-ordinary-families")
        self.assertEqual(result["current_changed_scalars"], 3)
        self.assertEqual(result["remaining_changed_scalars"], 0)
        self.assertEqual(dict(self.model.named_parameters())[self.a].dtype, torch.bfloat16)
        self.assertEqual(dict(self.model.named_parameters())[self.b].dtype, torch.float32)

    def test_oversize_candidate_is_refused_before_any_parameter_or_version_mutation(self):
        before, version = self.fingerprints(), self.allowance.version_id
        with self.assertRaisesRegex(ValueError, "before application"):
            self.allowance.prepare({self.a: self.value(self.a, {0: 2., 1: 2., 2: 2., 3: 2.})})
        self.assertEqual(self.fingerprints(), before)
        self.assertEqual(self.allowance.version_id, version)

    def test_complete_snapshot_resets_omitted_differences_and_releases_their_slots(self):
        self.apply({self.a: self.value(self.a, {0: 2.})}, "A")
        saved = self.allowance.snapshot(self.root / "only-A", "A")
        self.apply({self.b: self.value(self.b, {0: 3.})}, "A-plus-B")
        self.assertEqual(self.allowance.audit_current()["current_changed_scalars"], 2)
        restored = self.allowance.restore(saved, "restored-A")
        self.assertEqual(restored["current_changed_scalars"], 1)
        self.assertTrue(torch.equal(dict(self.model.named_parameters())[self.b], torch.ones((2, 2))))
        cleared = self.allowance.apply(self.allowance.prepare({}, complete_snapshot=True), "B0-complete")
        self.assertEqual(cleared["current_changed_scalars"], 0)

    def test_new_model_loads_original_B0_store_before_incoming_without_refilling_budget(self):
        self.apply({self.a: self.value(self.a, {0: 2.}), self.b: self.value(self.b, {0: 2.})}, "incoming-two")
        incoming = self.allowance.snapshot(self.root / "incoming", "incoming-two")
        fresh = make_model()
        next_goal = self.module.EditAllowance.attach(fresh, self.checkpoint, self.root / "B0-store")
        next_goal.restore(incoming, "incoming-restored")
        audit = next_goal.audit_current()
        self.assertEqual((audit["current_changed_scalars"], audit["remaining_changed_scalars"]), (2, 1))
        with self.assertRaisesRegex(ValueError, "same verified B0"):
            self.module.EditAllowance.attach(self.model, self.checkpoint, self.root / "B0-store")

    def test_lora_head_vision_embedding_output_and_final_norm_remain_protected(self):
        protected = [PREFIX + "0.mlp.down_proj.lora_A.default.weight", "head.weight", "vision.weight",
                     "backbone.base_model.model.model.language_model.embed_tokens.weight", "lm_head.weight",
                     "backbone.base_model.model.model.language_model.norm.weight"]
        before = self.fingerprints()
        for name in protected:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "ordinary language-block"):
                self.allowance.prepare({name: self.value(name, {0: 2.})})
        self.assertEqual(self.fingerprints(), before)

    def test_alias_to_protected_component_is_not_editable_and_ordinary_alias_is_not_double_counted(self):
        protected_model = make_model(protected_alias=True)
        guarded = self.module.EditAllowance.attach(protected_model, self.checkpoint, self.root / "protected-alias")
        seal_fixture(guarded, self.root / "protected-alias-baselines", pair=(0, 1))
        replacement = dict(protected_model.named_parameters())[self.a].detach().float().clone()
        replacement[0, 0] = 2.
        with self.assertRaisesRegex(ValueError, "ordinary language-block"):
            guarded.prepare({self.a: replacement})
        alias_model = make_model(ordinary_alias=True)
        shared = self.module.EditAllowance.attach(alias_model, self.checkpoint, self.root / "ordinary-alias")
        seal_fixture(shared, self.root / "ordinary-alias-baselines", pair=(0, 1))
        alias_name = PREFIX + "0.ordinary_alias"
        with self.assertRaisesRegex(ValueError, "duplicate aliases"):
            shared.prepare({self.a: replacement, alias_name: replacement})
        self.assertEqual(shared.unique_model_scalar_count, 15000)

    def test_stale_or_tampered_prepared_tensors_are_refused_before_mutating_model(self):
        stale = self.allowance.prepare({self.a: self.value(self.a, {0: 2.})})
        self.apply({self.b: self.value(self.b, {0: 2.})}, "intervening")
        before = self.fingerprints()
        with self.assertRaisesRegex(ValueError, "changed after"):
            self.allowance.apply(stale, "stale")
        self.assertEqual(self.fingerprints(), before)
        altered = self.allowance.prepare({self.a: self.value(self.a, {0: 2.})})
        altered.replacements[self.a][0, 0] = 3.
        with self.assertRaisesRegex(ValueError, "tensors changed"):
            self.allowance.apply(altered, "tampered")
        self.assertEqual(self.fingerprints(), before)

    def test_original_store_foreign_snapshot_and_saved_payload_tampering_are_refused(self):
        self.apply({self.a: self.value(self.a, {0: 2.})}, "one")
        snapshot = self.allowance.snapshot(self.root / "snapshot", "one")
        manifest = json.loads(Path(snapshot["path"]).read_bytes())
        foreign = self.module.EditAllowance.attach(make_model(), {"path": "FOREIGN", "manifest_sha256": "OTHER"}, self.root / "foreign")
        with self.assertRaisesRegex(ValueError, "another original"):
            foreign.restore(snapshot, "foreign")
        payload = Path(manifest["weights"]["path"])
        payload.write_bytes(b"TAMPERED")
        before = self.fingerprints()
        with self.assertRaisesRegex(ValueError, "payload changed"):
            self.allowance.restore(snapshot, "tampered")
        self.assertEqual(self.fingerprints(), before)
        original_item = next(iter(self.allowance.manifest["original_tensors"].values()))
        (self.allowance.store / original_item["path"]).write_bytes(b"TAMPERED_ORIGINAL")
        with self.assertRaisesRegex(ValueError, "immutable original native tensor changed"):
            self.allowance.audit_current()


if __name__ == "__main__":
    unittest.main(verbosity=2)
