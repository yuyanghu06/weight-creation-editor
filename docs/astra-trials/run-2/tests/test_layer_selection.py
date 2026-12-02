"""Independent evidence and mutation tests for Run2's mandatory two-layer seal."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from test_benchmark_contract import HERE, runtime
from test_edit_allowance import make_model, PREFIX
from layer_selection_fixtures import write_baselines


class LayerSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="run2-selection-fixture-", dir=HERE)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.module, self.contract = runtime("edit_allowance"), runtime("benchmark_contract")
        self.model = make_model()
        self.checkpoint = {"path": "CPU_ORIGINAL_B0", "manifest_sha256": "CPU_ORIGINAL_HASH"}
        self.guard = self.module.EditAllowance.attach(self.model, self.checkpoint, self.root / "shared-store")
        self.refs, self.analysis = write_baselines(self.guard, self.root / "five-originals")
        self.a = PREFIX + "0.mlp.down_proj.base_layer.weight"

    def replacement(self, name, value=2.):
        result = dict(self.model.named_parameters())[name].detach().cpu().float().clone()
        result.reshape(-1)[0] = value
        return result

    def modified_ref(self, change, label):
        record = json.loads(Path(self.refs[0]["path"]).read_bytes())
        change(record)
        return self.contract.write_record(self.root / (label + ".json"), record)

    def test_before_seal_only_original_audit_and_original_snapshot_restore_are_allowed(self):
        audit = self.guard.audit_current()
        self.assertFalse(audit["editing_enabled"])
        self.assertIsNone(audit["selected_layer_indices"])
        snapshot = self.guard.snapshot(self.root / "unsealed-B0", "baseline")
        self.assertEqual(self.guard.restore(snapshot, "restored-B0")["current_changed_scalars"], 0)
        for replacements in ({}, {self.a: self.replacement(self.a, 1.)}, {self.a: self.replacement(self.a)}):
            with self.subTest(replacements=list(replacements)), self.assertRaises(ValueError):
                self.guard.prepare(replacements)
        self.assertEqual(self.guard.audit_current()["current_changed_scalars"], 0)
        with torch.no_grad():
            dict(self.model.named_parameters())[self.a][0, 0] = 2.
        with self.assertRaises(ValueError):
            self.guard.audit_current()
        with self.assertRaises(ValueError):
            self.guard.seal_layers([0, 1], self.refs, self.analysis)
        self.assertFalse((self.guard.store / "layer-selection.json").exists())

    def test_pair_comes_from_actual_indices_and_is_immutable_without_a_required_ranking_algorithm(self):
        selection = self.guard.seal_layers([20, 7], self.refs, self.analysis)
        self.assertEqual(selection["selected_layer_indices"], [7, 20])
        audit = self.guard.audit_current()
        self.assertTrue(audit["editing_enabled"])
        self.assertEqual(audit["layer_selection_ref"], selection["layer_selection_ref"])
        before = Path(selection["layer_selection_ref"]["path"]).read_bytes()
        for pair in ([7, 20], [0, 1]):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                self.guard.seal_layers(pair, self.refs, self.analysis)
        self.assertEqual(Path(selection["layer_selection_ref"]["path"]).read_bytes(), before)

    def test_invalid_or_non_actual_layer_pairs_cannot_create_a_seal(self):
        for pair in ([], [0], [0, 1, 2], [0, 0], [-1, 1], [0, 24], [False, 1], ["0", 1], (0, 1)):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                self.guard.seal_layers(pair, self.refs, self.analysis)
            self.assertFalse((self.guard.store / "layer-selection.json").exists())

    def test_missing_duplicate_wrong_or_foreign_baseline_records_cannot_unlock_edits(self):
        invalid = {
            "missing": self.refs[:-1],
            "duplicate-path": [self.refs[0], self.refs[0], *self.refs[2:]],
        }
        changes = {
            "duplicate-trial": lambda row: row.update(trial_id=12),
            "wrong-trial": lambda row: row.update(trial_id=99),
            "foreign-checkpoint": lambda row: row["checkpoint"]["checkpoint"].update(manifest_sha256="FOREIGN"),
            "foreign-store": lambda row: row["starting_edit_allowance_audit"]["allowance_manifest_ref"].update(path="FOREIGN_STORE"),
            "edited-start": lambda row: row["starting_edit_allowance_audit"].update(current_changed_scalars=1),
            "edited-finish": lambda row: row["ending_edit_allowance_audit"].update(current_changed_scalars=1),
            "protected-change": lambda row: row["ending_edit_allowance_audit"].update(protected_components_unchanged=False),
            "wrong-state": lambda row: row["ending_edit_allowance_audit"].update(current_state_sha256="FOREIGN_STATE"),
            "wrong-denominator": lambda row: row["ending_edit_allowance_audit"].update(unique_model_scalar_count=999999),
            "already-selected": lambda row: row["ending_edit_allowance_audit"].update(editing_enabled=True),
        }
        for label, change in changes.items():
            invalid[label] = [self.modified_ref(change, label), *self.refs[1:]]
        for label, refs in invalid.items():
            with self.subTest(case=label), self.assertRaises(ValueError):
                self.guard.seal_layers([0, 1], refs, self.analysis)
        self.assertFalse(self.guard.audit_current()["editing_enabled"])
        self.assertFalse((self.guard.store / "layer-selection.json").exists())

    def test_interrupted_unknown_unscored_or_wrong_terminal_provenance_cannot_qualify(self):
        changes = {
            "cancelled": lambda row: row.update(end_source="cancelled"),
            "operator-stop": lambda row: row.update(end_source="operator_stopped"),
            "unknown": lambda row: row.update(end_source="unknown"),
            "missing-score": lambda row: row.update(evaluator={}),
            "unconfirmed-view": lambda row: row["last_available_observation"].update(status="unknown"),
            "reset-score": lambda row: row["evaluator"].update(score_source="reset_only"),
            "wrong-view-time": lambda row: row["last_available_observation"].update(frame_timing="post_autoreset"),
            "invented-success": lambda row: row["evaluator"].update(official_success="true"),
            "bad-count": lambda row: row["evaluator"].update(objects_in_bin=5),
            "unpreserved-failure": lambda row: row.update(end_source="model_no_action", evaluator={
                **row["evaluator"], "end_source": "model_no_action"}),
        }
        for label, change in changes.items():
            with self.subTest(case=label), self.assertRaises(ValueError):
                self.guard.seal_layers([0, 1], [self.modified_ref(change, label), *self.refs[1:]], self.analysis)
        self.assertFalse(self.guard.audit_current()["editing_enabled"])

    def test_matching_cancelled_operator_unknown_or_invented_failure_reasons_cannot_be_relabelled_clean(self):
        for reason in ("", "cancelled", "operator_stopped", "unknown", "network_error", "action_marker"):
            def forge(row):
                row.update(end_source="model_no_action", model_stop_reason=reason)
                row["evaluator"].update(end_source="model_no_action", model_stop_reason=reason)
            changed = self.modified_ref(forge, "forged-" + reason)
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                self.guard.seal_layers([0, 1], [changed, *self.refs[1:]], self.analysis)
        self.assertFalse(self.guard.audit_current()["editing_enabled"])

    def test_selected_pair_allows_mlp_attention_norm_but_rejects_other_blocks_before_mutation(self):
        self.guard.seal_layers([0, 2], self.refs, self.analysis)
        names = [self.a, PREFIX + "2.self_attn.q_proj.weight", PREFIX + "2.input_layernorm.weight"]
        receipt = self.guard.apply(self.guard.prepare({name: self.replacement(name) for name in names}), "three-types")
        self.assertEqual(receipt["current_changed_scalars"], 3)
        self.guard.apply(self.guard.prepare({}, complete_snapshot=True), "B0")
        outside = PREFIX + "1.self_attn.q_proj.weight"
        before = dict(self.model.named_parameters())[outside].detach().clone()
        with self.assertRaises(ValueError):
            self.guard.prepare({outside: self.replacement(outside)})
        self.assertTrue(torch.equal(dict(self.model.named_parameters())[outside], before))
        with torch.no_grad():
            dict(self.model.named_parameters())[outside][0, 0] = 2.
        # One changed value is within N//5000, but outside the globally sealed pair.
        self.assertEqual(self.guard.maximum_changed_scalars, 3)
        with self.assertRaises(ValueError):
            self.guard.audit_current()

    def test_fresh_original_attach_incoming_snapshot_keeps_pair_and_shared_used_count(self):
        selected = self.guard.seal_layers([0, 1], self.refs, self.analysis)
        self.guard.apply(self.guard.prepare({self.a: self.replacement(self.a)}), "one")
        incoming = self.guard.snapshot(self.root / "incoming", "one")
        manifest = json.loads(Path(incoming["path"]).read_bytes())
        self.assertEqual(manifest["layer_selection_ref"], selected["layer_selection_ref"])
        self.assertEqual(manifest["selected_layer_indices"], [0, 1])
        fresh = self.module.EditAllowance.attach(make_model(), self.checkpoint, self.guard.store)
        self.assertEqual(fresh.audit_current()["selected_layer_indices"], [0, 1])
        fresh.restore(incoming, "incoming-one")
        audit = fresh.audit_current()
        self.assertEqual((audit["current_changed_scalars"], audit["remaining_changed_scalars"]), (1, 2))
        self.assertEqual(audit["layer_selection_ref"], selected["layer_selection_ref"])
        self.assertEqual(audit["original_checkpoint"], self.checkpoint)
        with self.assertRaises(ValueError):
            fresh.seal_layers([2, 3], self.refs, self.analysis)

    def test_missing_or_empty_analysis_refuses_seal_without_imposing_an_analysis_method(self):
        empty = self.root / "empty-analysis.md"
        empty.write_text(" \n", encoding="utf-8")
        for supplied in ({"path": str(self.root / "missing"), "sha256": "missing"}, self.contract.reference(empty)):
            with self.subTest(reference=supplied), self.assertRaises(ValueError):
                self.guard.seal_layers([0, 1], self.refs, supplied)
        self.assertTrue(self.guard.seal_layers([0, 1], self.refs, self.analysis)["editing_enabled"])

    def test_baseline_analysis_selection_and_witness_tampering_block_audit_and_fresh_attach(self):
        self.guard.seal_layers([0, 1], self.refs, self.analysis)
        targets = [Path(self.refs[0]["path"]), Path(self.analysis["path"]),
                   self.guard.store / "layer-selection.json", self.guard.store / "layer-selection-ref.json"]
        for path in targets:
            original = path.read_bytes()
            try:
                path.write_bytes(original + b"\nTAMPERED")
                with self.subTest(path=path.name):
                    with self.assertRaises((ValueError, json.JSONDecodeError)):
                        self.guard.audit_current()
                    with self.assertRaises((ValueError, json.JSONDecodeError)):
                        self.module.EditAllowance.attach(make_model(), self.checkpoint, self.guard.store)
            finally:
                path.write_bytes(original)
        self.assertTrue(self.guard.audit_current()["editing_enabled"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
