"""Independent CPU checks for unrestricted production language-weight versions.

Only disposable BF16 arrays and files are used. These fixtures never open the
actual runner, load its checkpoint, contact Isaac, or initialize CUDA.
"""
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from tests.test_astra_turn_cancel import ALIAS, goal_module
from tests.test_astra_loop_candidates import FakeRuntime, update
from tests.test_astra_goal_runner import FastRobot
from tests.test_astra_loop_robot import fixture_spec
from src.astra_loop.run_logs import read_reference, reference, write_new_json


ROOT = Path(__file__).resolve().parents[1]


class ProtectedRuntime(FakeRuntime):
    """Editable outgoing matrices coexist with actual protected BF16 arrays."""
    def __init__(self, rows=12):
        super().__init__(rows=rows)
        for name in ("vision", "token_embedding", "language_attention", "language_norm"):
            setattr(self.model, name, nn.Linear(8, 8, bias=False, dtype=torch.bfloat16))
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.fill_(1.)
                parameter.requires_grad_(False)


class WeightVersionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(torch.cuda.is_available(), "Run with CUDA_VISIBLE_DEVICES=-1")
        self.temp = tempfile.TemporaryDirectory(prefix="astra-weight-versions-cpu-")
        self.addCleanup(self.temp.cleanup)
        self.root, self.index = Path(self.temp.name), 0
        for target in ("socket.socket", "subprocess.run", "subprocess.Popen"):
            guard = patch(target, side_effect=AssertionError("No network/process starts in weight version fixtures"))
            guard.start()
            self.addCleanup(guard.stop)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    @staticmethod
    def bits(runtime):
        return {name: parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                for name, parameter in runtime.model.named_parameters()}

    def manager(self, rows=12, **kwargs):
        self.index += 1
        runtime = FakeRuntime(rows=rows)
        manager = goal_module.GoalCandidateManager(runtime, self.root / f"candidates-{self.index}", "FULL",
                                                   analysis_admitted=lambda: True, **kwargs)
        return runtime, manager

    def service(self, rows=12, **kwargs):
        self.index += 1
        directory = self.root / f"service-{self.index}"
        spec = fixture_spec(directory / "assets")
        start = dict.fromkeys(spec["joint_order"], 0.)
        case = {"case_id": "G01", "role": "evaluation", "kind": "joint_target",
                "instruction": "CPU exact target fixture.",
                "start": {"positions": start, "velocities": dict(start), "position_tolerance": .002, "velocity_tolerance": .002},
                "targets": {**start, "shoulder_pan": .2},
                "success_criteria": {"max_absolute_error_degrees": 2., "require_model_stop": True}}
        config = {"project_root": str(self.root), "experiment_id": "CPU-weight-versions", "goal": case,
                  "manual_refs": spec["manual_refs"], "allowances": {"python_executions": 300, "model_tests": 50},
                  "per_test_caps": {"motor_dispatches": 160, "decisions": 256, "wall_seconds": 3600}}
        runtime = FakeRuntime(rows=rows)
        manager = goal_module.GoalCandidateManager(runtime, directory / "candidates", "FULL", **kwargs)
        self.store(runtime, manager)
        robot = FastRobot(directory / "runs", spec)
        service = goal_module.GoalService(config, runtime, robot, manager, directory / "service")
        return service, manager, robot

    def store(self, runtime, manager):
        versions = importlib.import_module(ALIAS + ".weight_versions")
        self.index += 1
        store = versions.WeightVersionStore(runtime, manager, self.root / f"versions-{self.index}",
                                             original_checkpoint=runtime.identity["checkpoint"])
        manager.weight_versions = store
        return store

    def inherited(self):
        prior_runtime, prior_manager = self.manager()
        prior_store = self.store(prior_runtime, prior_manager)
        prior_manager.propose("incoming-selected", [update(column=0, rows=[0], deltas=[.25]),
            update(name="language.1.weight", column=1, rows=[1], deltas=[-.25])])
        prior_manager.apply("incoming-selected")
        incoming = prior_store.snapshot("goal-one-final", "incoming-selected", final_selected=True)
        runtime, manager = self.manager()
        store = self.store(runtime, manager)
        model = runtime.model
        pointers = {name: p.data_ptr() for name, p in model.named_parameters()}
        store.restore_incoming(incoming)
        self.assertIs(runtime.model, model)
        self.assertEqual({name: p.data_ptr() for name, p in model.named_parameters()}, pointers)
        self.assertEqual(self.bits(runtime), self.bits(prior_runtime))
        return prior_runtime, prior_store, incoming, runtime, manager, store

    def lineage_fixture(self):
        runtime, manager = self.manager()
        store = self.store(runtime, manager)
        store.experiment_id = "goal-two"
        manager.propose("selected-two", [update(column=0, rows=[0], deltas=[.25])])
        manager.apply("selected-two")
        incoming = store.snapshot("final-two", "selected-two", final_selected=True)
        judgment = {"finished": True, "goal": {"case_id": "G02"},
                    "final_selected_weight_version_ref": incoming,
                    "final_chosen": {"version_id": "selected-two", "weight_version_ref": incoming}}
        self.index += 1
        judgment_ref = write_new_json(self.root / f"final-judgment-{self.index}.json", judgment)
        definition = {"weight_lineage_policy": "previous_experiment_final_selected", "sequence": [
            {"goal_id": "G01", "experiment_id": "goal-one", "reasoning_enabled": False},
            {"goal_id": "G02", "experiment_id": "goal-two", "reasoning_enabled": True},
            {"goal_id": "G03", "experiment_id": "goal-three", "reasoning_enabled": True}], "cases": [
            {"case_id": "G01", "experiment_id": "goal-one"},
            {"case_id": "G02", "experiment_id": "goal-two"},
            {"case_id": "G03", "experiment_id": "goal-three"}]}
        config = {"project_root": str(self.root), "experiment_id": "goal-three",
                  "goal": {"case_id": "G03"}, "reasoning_enabled": True,
                  "expected_predecessor_experiment_id": "goal-two", "incoming_weight_version_ref": incoming,
                  "predecessor_final_judgment_ref": judgment_ref}
        return config, definition, definition["cases"][2], judgment

    def test_production_accepts_three_columns_and3075_realized_changes(self):
        runtime, manager = self.manager(rows=1025)
        before = runtime.read_weight("language.0.weight")
        proposal = manager.propose("large-edit", [update(column=column, rows=range(1025), deltas=[.25] * 1025)
                                                    for column in range(3)])
        self.assertEqual(proposal["effective_changes"], 3075)
        self.assertEqual(proposal["columns"], 3)
        self.assertEqual(read_reference(proposal["manifest_ref"])["entries"], proposal["entries"])
        np.testing.assert_array_equal(runtime.read_weight("language.0.weight"), before)
        model, parameter = runtime.model, runtime.model.language[0].weight
        allocation = parameter.data_ptr()
        proof = manager.apply("large-edit")
        expected = before.copy()
        expected[:, :3] = 1.25
        np.testing.assert_array_equal(runtime.read_weight("language.0.weight"), expected)
        self.assertIs(runtime.model, model)
        self.assertIs(runtime.model.language[0].weight, parameter)
        self.assertEqual(parameter.data_ptr(), allocation)
        self.assertTrue(proof["in_place_reload"])
        self.assertFalse(proof["second_model_allocated"])

    def test_existing_protected_families_are_rejected_without_candidate_or_weight_changes(self):
        runtime = ProtectedRuntime()
        manager = goal_module.GoalCandidateManager(runtime, self.root / "protected", "FULL", analysis_admitted=lambda: True)
        original = {name: runtime.read_weight(name) for name, _ in runtime.model.named_parameters()}
        for index, name in enumerate(("head.weight", "vision.weight", "token_embedding.weight",
                                      "language_attention.weight", "language_norm.weight")):
            with self.subTest(name=name), self.assertRaises(ValueError):
                manager.propose(f"protected-{index}", [update(name=name, rows=[0], deltas=[.25])])
            self.assertNotIn(f"protected-{index}", manager.candidates)
            self.assertFalse((manager.directory / f"protected-{index}.json").exists())
        for name, value in original.items():
            np.testing.assert_array_equal(runtime.read_weight(name), value)

    def test_readonly_original_protected_weight_inspection_does_not_break_later_snapshot(self):
        runtime = ProtectedRuntime()
        manager = goal_module.GoalCandidateManager(runtime, self.root / "read-only-protected", "FULL", analysis_admitted=lambda: True)
        store = self.store(runtime, manager)
        original = self.bits(runtime)
        for name in ("head.weight", "vision.weight", "token_embedding.weight", "language_attention.weight", "language_norm.weight"):
            copied = manager.load_original(name)
            copied[:] = 999
        manager.propose("allowed-edit", [update(column=0, rows=[0], deltas=[.25])])
        manager.apply("allowed-edit")
        ref = store.snapshot("after-inspection", "allowed-edit", run_id="after-inspection")
        self.assertEqual([tensor["name"] for tensor in read_reference(ref)["tensors"]], ["language.0.weight"])
        for name, bits in original.items():
            if name != "language.0.weight":
                self.assertEqual(self.bits(runtime)[name], bits)
        self.assertFalse(store.blocked)

    def test_invalid_duplicate_nonfinite_and_outofrange_edits_still_fail_atomically(self):
        runtime, manager = self.manager()
        invalid = ([update(rows=[0, 0], deltas=[.25, .5])],
                   [update(rows=[0], deltas=[float("nan")])],
                   [update(rows=[0], deltas=[float("inf")])],
                   [update(column=8, rows=[0], deltas=[.25])],
                   [update(rows=[12], deltas=[.25])])
        before = runtime.read_weight("language.0.weight")
        for index, edits in enumerate(invalid):
            with self.subTest(index=index), self.assertRaises(ValueError):
                manager.propose(f"invalid-{index}", edits)
            self.assertNotIn(f"invalid-{index}", manager.candidates)
        np.testing.assert_array_equal(runtime.read_weight("language.0.weight"), before)

    def test_switching_complete_versions_restores_every_unselected_entry_in_same_model(self):
        runtime, manager = self.manager()
        original = {name: runtime.read_weight(name) for name, _ in runtime.model.named_parameters()}
        model = runtime.model
        pointers = {name: p.data_ptr() for name, p in runtime.model.named_parameters()}
        manager.propose("first", [update(column=0, rows=[0, 1], deltas=[.25, .5])])
        manager.propose("second", [update(name="language.1.weight", column=3, rows=[2], deltas=[-.25])])
        manager.apply("first")
        manager.apply("second")
        np.testing.assert_array_equal(runtime.read_weight("language.0.weight"), original["language.0.weight"])
        expected = original["language.1.weight"].copy()
        expected[2, 3] = .75
        np.testing.assert_array_equal(runtime.read_weight("language.1.weight"), expected)
        manager.apply("baseline")
        for name, value in original.items():
            np.testing.assert_array_equal(runtime.read_weight(name), value)
        self.assertIs(runtime.model, model)
        self.assertEqual({name: p.data_ptr() for name, p in runtime.model.named_parameters()}, pointers)

    def test_incoming_becomes_goal_baseline_and_local_deltas_keep_inherited_edits(self):
        prior, _, _, runtime, manager, store = self.inherited()
        self.assertEqual(runtime.version_id, "baseline")
        incoming_bits = self.bits(runtime)
        proposal = manager.propose("goal-two-edit", [update(column=0, rows=[0], deltas=[.25]),
                                                   update(column=3, rows=[3], deltas=[.5])])
        entry = next(entry for entry in proposal["entries"] if entry["column"] == 0)
        self.assertEqual(entry["baseline"], 1.25)
        self.assertEqual(entry["realized"], 1.5)
        manager.apply("goal-two-edit")
        self.assertEqual(runtime.read_weight("language.0.weight")[0, 0], 1.5)
        self.assertEqual(runtime.read_weight("language.1.weight")[1, 1], .75)
        final_ref = store.snapshot("goal-two-final", "goal-two-edit", final_selected=True)
        manifest = read_reference(final_ref)
        self.assertEqual(manifest["incoming_weight_version_ref"], store.incoming_ref)
        self.assertEqual({tensor["name"] for tensor in manifest["tensors"]},
                         {"language.0.weight", "language.1.weight"})
        original_hash = hashlib.sha256(np.ones((12, 8), dtype=np.float32).tobytes()).hexdigest()
        self.assertEqual({tensor["original_tensor_sha256"] for tensor in manifest["tensors"]}, {original_hash})
        self.assertEqual(proposal["goal_baseline_weight_version_ref"], store.incoming_ref)
        next_runtime, next_manager = self.manager()
        self.store(next_runtime, next_manager).restore_incoming(final_ref)
        self.assertEqual(self.bits(next_runtime), self.bits(runtime))
        manager.apply("baseline")
        self.assertEqual(self.bits(runtime), incoming_bits)
        self.assertEqual(self.bits(runtime), self.bits(prior))

    def test_overlap_can_explicitly_revert_original_while_zero_delta_retains_incoming(self):
        _, _, _, runtime, manager, store = self.inherited()
        manager.propose("explicit-revert", [update(column=0, rows=[0], deltas=[-.25]),
            update(name="language.1.weight", column=1, rows=[1], deltas=[0.])])
        manager.apply("explicit-revert")
        self.assertEqual(runtime.read_weight("language.0.weight")[0, 0], 1.)
        self.assertEqual(runtime.read_weight("language.1.weight")[1, 1], .75)
        ref = store.snapshot("reverted-final", "explicit-revert", final_selected=True)
        self.assertEqual([tensor["name"] for tensor in read_reference(ref)["tensors"]], ["language.1.weight"])
        next_runtime, next_manager = self.manager()
        self.store(next_runtime, next_manager).restore_incoming(ref)
        self.assertEqual(self.bits(next_runtime), self.bits(runtime))

    def test_run_snapshot_is_immutable_after_later_selection_and_source_manager_exit(self):
        runtime, manager = self.manager()
        store = self.store(runtime, manager)
        manager.propose("a", [update(column=0, rows=[0], deltas=[.25])])
        manager.apply("a")
        expected = self.bits(runtime)
        ref = store.snapshot("run-one", "a", run_id="run-one")
        bytes_before = Path(ref["path"]).read_bytes()
        manager.propose("b", [update(column=1, rows=[1], deltas=[.5])])
        manager.apply("b")
        self.assertEqual(Path(ref["path"]).read_bytes(), bytes_before)
        self.assertEqual(reference(ref["path"]), ref)
        manifest = read_reference(ref)
        self.assertFalse(manifest["final_selected"])
        self.assertEqual(manifest["run_id"], "run-one")
        restored = self.bits(FakeRuntime())
        for tensor in manifest["tensors"]:
            self.assertEqual(reference(tensor["blob_ref"]["path"]), tensor["blob_ref"])
            bits = np.load(tensor["blob_ref"]["path"], allow_pickle=False)
            self.assertEqual(bits.dtype, np.dtype("uint16"))
            restored[tensor["name"]] = bits.tobytes()
        self.assertEqual(restored, expected)
        self.assertNotEqual(restored, self.bits(runtime))
        later, later_manager = self.manager()
        later_store = self.store(later, later_manager)
        later_store.restore_saved_version(ref)
        self.assertEqual(self.bits(later), expected)
        rejected, rejected_manager = self.manager()
        original = self.bits(rejected)
        with self.assertRaises(ValueError):
            self.store(rejected, rejected_manager).restore_incoming(ref)
        self.assertEqual(self.bits(rejected), original)
        manager.apply("a")
        self.assertEqual(self.bits(runtime), expected)

    def test_snapshot_identifier_cannot_overwrite_prior_saved_version(self):
        runtime, manager = self.manager()
        store = self.store(runtime, manager)
        ref = store.snapshot("one-use", "baseline", run_id="r")
        original = Path(ref["path"]).read_bytes()
        with self.assertRaises((ValueError, FileExistsError)):
            store.snapshot("one-use", "baseline", run_id="different")
        self.assertEqual(Path(ref["path"]).read_bytes(), original)
        self.assertEqual(reference(ref["path"]), ref)

    def test_cumulative_bf16_bits_restore_exactly_after_rounding_across_three_goals(self):
        _, _, _, runtime, manager, store = self.inherited()
        manager.propose("rounded", [update(column=0, rows=[0], deltas=[.01171875]),
                                    update(column=4, rows=[4], deltas=[.00390625])])
        manager.apply("rounded")
        expected = torch.tensor(1.25 + .01171875, dtype=torch.bfloat16).item()
        self.assertEqual(runtime.read_weight("language.0.weight")[0, 0], expected)
        ref = store.snapshot("rounded-final", "rounded", final_selected=True)
        third, third_manager = self.manager()
        third_store = self.store(third, third_manager)
        third_store.restore_incoming(ref)
        self.assertEqual(self.bits(third), self.bits(runtime))
        third_manager.propose("third-new-matrix", [update(name="language.1.weight", column=5, rows=[5], deltas=[.5])])
        third_manager.apply("third-new-matrix")
        final = third_store.snapshot("third-final", "third-new-matrix", final_selected=True)
        fourth, fourth_manager = self.manager()
        self.store(fourth, fourth_manager).restore_incoming(final)
        self.assertEqual(self.bits(fourth), self.bits(third))
        self.assertEqual(fourth.read_weight("language.0.weight")[0, 0], expected)
        self.assertEqual(fourth.read_weight("language.1.weight")[1, 1], .75)
        self.assertEqual(fourth.read_weight("language.1.weight")[5, 5], 1.5)

    def test_changed_snapshot_reference_and_different_original_checkpoint_are_rejected(self):
        runtime, manager = self.manager()
        store = self.store(runtime, manager)
        manager.propose("saved", [update(column=0, rows=[0], deltas=[.25])])
        manager.apply("saved")
        ref = store.snapshot("saved-final", "saved", final_selected=True)
        fresh, fresh_manager = self.manager()
        before = self.bits(fresh)
        with self.assertRaises((ValueError, AssertionError)):
            self.store(fresh, fresh_manager).restore_incoming({**ref, "sha256": "0" * 64})
        self.assertEqual(self.bits(fresh), before)
        other, other_manager = self.manager()
        other.identity["checkpoint"]["manifest_sha256"] = "different-original"
        before = self.bits(other)
        with self.assertRaises((ValueError, AssertionError)):
            self.store(other, other_manager).restore_incoming(ref)
        self.assertEqual(self.bits(other), before)

    def test_service_saves_each_run_and_carries_final_selection_into_fresh_goal_baseline(self):
        service, manager, robot = self.service()
        edited = service.request("edit-a", "analysis", {"code":
            "save_edit('a', [{'name':'language.0.weight','column':0,'rows':[0],'deltas':[.25]}])"})
        self.assertTrue(edited["ok"], edited)
        run = service.request("test-a", "run", {"run_id": "a-measured", "version_id": "a"})
        self.assertTrue(run["ok"], run)
        run_ref = run["result"]["weight_version_ref"]
        run_manifest = read_reference(run_ref)
        self.assertEqual(run_manifest["run_id"], "a-measured")
        self.assertEqual(run_manifest["local_version_id"], "a")
        self.assertFalse(run_manifest["final_selected"])
        self.assertTrue(run_manifest["complete_cumulative_weights"])
        self.assertEqual(service.request("select-baseline", "select", {"id": "baseline"})["ok"], True)
        baseline_run = service.request("test-baseline", "run", {"run_id": "baseline-measured", "version_id": "baseline"})
        self.assertTrue(baseline_run["ok"], baseline_run)
        self.assertNotEqual(run_ref, baseline_run["result"]["weight_version_ref"])
        self.assertEqual(reference(run_ref["path"]), run_ref)
        final = service.request("finish-a", "finish", {"version_id": "a", "explanation": "Select the measured CPU version."})
        self.assertTrue(final["ok"], final)
        final_ref = final["result"]["final_selected_weight_version_ref"]
        self.assertEqual(final_ref, service.final_judgment["weight_version_ref"])
        self.assertTrue(read_reference(final_ref)["final_selected"])
        self.assertEqual(service.counts, {"python_executions": 1, "model_tests": 2})
        self.assertEqual(len(robot.calls), 2)
        fresh, fresh_manager = self.manager()
        self.store(fresh, fresh_manager).restore_incoming(final_ref)
        self.assertEqual(self.bits(fresh), self.bits(service.runtime))
        self.assertEqual(fresh.version_id, "baseline")

    def test_restore_rejects_tampered_tensor_blob_and_protected_tensor_manifest(self):
        runtime, manager = self.manager()
        store = self.store(runtime, manager)
        manager.propose("saved", [update(column=0, rows=[0], deltas=[.25])])
        manager.apply("saved")
        ref = store.snapshot("safe-final", "saved", final_selected=True)
        protected = read_reference(ref)
        protected["tensors"][0]["name"] = "head.weight"
        protected_ref = write_new_json(self.root / "protected-manifest.json", protected)
        fresh, fresh_manager = self.manager()
        original = self.bits(fresh)
        with self.assertRaises(ValueError):
            self.store(fresh, fresh_manager).restore_incoming(protected_ref)
        self.assertEqual(self.bits(fresh), original)
        manifest = read_reference(ref)
        blob = Path(manifest["tensors"][0]["blob_ref"]["path"])
        data = bytearray(blob.read_bytes())
        data[-1] ^= 1
        blob.write_bytes(data)
        other, other_manager = self.manager()
        original = self.bits(other)
        with self.assertRaises(ValueError):
            self.store(other, other_manager).restore_incoming(ref)
        self.assertEqual(self.bits(other), original)

    def test_run_snapshot_save_failure_blocks_next_test_and_keeps_counted_failure_receipt(self):
        service, manager, robot = self.service()
        versions = importlib.import_module(ALIAS + ".weight_versions")
        original_writer = versions.write_new_json
        def fail_snapshot(path, value):
            if Path(path).parent.name == "snapshots":
                raise OSError("CPU fixture full disk while saving weight version")
            return original_writer(path, value)
        arguments = {"run_id": "already-executed", "version_id": "baseline"}
        with patch.object(versions, "write_new_json", side_effect=fail_snapshot):
            failed = service.request("run-save-failed", "run", arguments)
        self.assertFalse(failed["ok"])
        self.assertIn("full disk", failed["error"])
        self.assertEqual(service.counts, {"python_executions": 0, "model_tests": 1})
        self.assertEqual(len(robot.calls), 1)
        self.assertIn("already-executed", service.used_run_ids)
        self.assertTrue(service.blocked)
        self.assertTrue(service.weight_versions.blocked)
        self.assertTrue(manager.frozen)
        self.assertFalse(read_reference(reference(service.weight_versions.directory / "blocked.json"))["weights_unknown"])
        self.assertIn("weight_version_save_error", service.results[0])
        self.assertEqual(service.request("run-save-failed", "run", arguments), failed)
        next_request = service.request("no-following-test", "run", {"run_id": "next", "version_id": "baseline"})
        self.assertFalse(next_request["ok"])
        finish = service.request("no-finish-after-save-failure", "finish", {"version_id": "baseline", "explanation": "Cannot finish after failed save."})
        self.assertFalse(finish["ok"])
        self.assertFalse(service.finished)
        self.assertIsNone(service.weight_versions.final_selected_ref)
        self.assertEqual(len(robot.calls), 1)
        self.assertEqual(service.counts, {"python_executions": 0, "model_tests": 1})
        blocked = read_reference(reference(service.weight_versions.directory / "blocked.json"))
        self.assertTrue(blocked["no_retry_or_refund"])

    def test_continuous_lineage_requires_immediate_parent_selected_final_and_finished_judgment(self):
        config, definition, assignment, _ = self.lineage_fixture()
        goal_module._verify_continuous_lineage(config, definition, assignment)
        for key in ("incoming_weight_version_ref", "predecessor_final_judgment_ref", "expected_predecessor_experiment_id"):
            missing = deepcopy(config)
            missing.pop(key)
            with self.subTest(missing=key), self.assertRaises(ValueError):
                goal_module._verify_continuous_lineage(missing, definition, assignment)
        wrong = {**config, "expected_predecessor_experiment_id": "goal-one"}
        with self.assertRaises(ValueError):
            goal_module._verify_continuous_lineage(wrong, definition, assignment)

    def test_continuous_lineage_rejects_stale_goal_unfinished_or_different_selected_receipts(self):
        config, definition, assignment, judgment = self.lineage_fixture()
        variants = {"unfinished": {**judgment, "finished": False},
                    "stale-goal": {**judgment, "goal": {"case_id": "G01"}},
                    "different-version": {**judgment, "final_chosen": {**judgment["final_chosen"], "version_id": "not-selected"}},
                    "different-ref": {**judgment, "final_selected_weight_version_ref": {"path": "different", "sha256": "0" * 64}}}
        for name, altered in variants.items():
            altered_config = {**config, "predecessor_final_judgment_ref": write_new_json(self.root / f"judgment-{name}.json", altered)}
            with self.subTest(variant=name), self.assertRaises(ValueError):
                goal_module._verify_continuous_lineage(altered_config, definition, assignment)
        incoming = read_reference(config["incoming_weight_version_ref"])
        incoming["experiment_id"] = "goal-one"
        stale = write_new_json(self.root / "stale-parent-snapshot.json", incoming)
        stale_judgment = {**judgment, "final_selected_weight_version_ref": stale,
                          "final_chosen": {**judgment["final_chosen"], "weight_version_ref": stale}}
        altered_config = {**config, "incoming_weight_version_ref": stale,
                          "predecessor_final_judgment_ref": write_new_json(self.root / "stale-parent-judgment.json", stale_judgment)}
        with self.assertRaises(ValueError):
            goal_module._verify_continuous_lineage(altered_config, definition, assignment)

    def test_first_declared_goal_needs_no_incoming_but_assignment_identity_stays_exact(self):
        config, definition, _, _ = self.lineage_fixture()
        config = {"experiment_id": "goal-one", "project_root": str(self.root), "goal": {"case_id": "G01"}, "reasoning_enabled": False}
        first = definition["cases"][0]
        goal_module._verify_continuous_lineage(config, definition, first)
        with self.assertRaises(ValueError):
            goal_module._verify_continuous_lineage({**config, "experiment_id": "undeclared"}, definition, first)
        with self.assertRaises(ValueError):
            goal_module._verify_continuous_lineage({**config, "reasoning_enabled": True}, definition, first)
        duplicate = deepcopy(definition)
        duplicate["sequence"].append(deepcopy(duplicate["sequence"][0]))
        with self.assertRaises(ValueError):
            goal_module._verify_continuous_lineage(config, duplicate, duplicate["cases"][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
