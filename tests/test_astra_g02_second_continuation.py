"""CPU-only second G02 continuation checks; approvals are synthetic fixtures.

No fixture approval authorizes production or stands for the user's reply.
"""
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from tests import test_astra_g02_exact_continuation as first
from src.astra_loop.run_logs import canonical, read_reference, reference


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "milestones/astra-large-goals-20261116/staged-G02-second-recovery/src/astra_loop"
ALIAS = "src.astra_loop._g02_second_cpu"
DOWN, GATE, UP = first.DOWN, first.GATE, first.UP
NAMES = first.NAMES
OLD = ROOT / "docs/astra-trails/2026-11-16_G02/runner-01"
IMMEDIATE = ROOT / "docs/astra-trails/2026-11-16_G02/runner-solver-order-repair-01"
read, write = first.read, first.write_new_json


def staged(name):
    if ALIAS not in sys.modules:
        package = ModuleType(ALIAS)
        package.__package__ = ALIAS
        package.__path__ = [str(STAGE), str(ROOT / "src/astra_loop")]
        sys.modules[ALIAS] = package
    return importlib.import_module(ALIAS + "." + name)


@pytest.fixture(autouse=True)
def cpu_only():
    assert not torch.cuda.is_available() and not torch.cuda.is_initialized(), "CUDA_VISIBLE_DEVICES=-1 required"
    guards = [patch(name, side_effect=AssertionError("No network or process starts in second recovery fixtures"))
              for name in ("socket.socket", "subprocess.Popen", "subprocess.run")]
    for guard in guards: guard.start()
    try: yield
    finally:
        for guard in reversed(guards): guard.stop()
    assert not torch.cuda.is_initialized()


def cached_real_history():
    requests, bodies = {}, {}
    for root in (OLD, IMMEDIATE):
        for path in (root / "service/requests").glob("*/started.json"):
            started = read(path)
            assert path.parent.name not in requests
            receipt = read(path.with_name("result.json"))
            requests[path.parent.name] = {"sha256": started["sha256"], "receipt": receipt}
            bodies[path.parent.name] = started["request"]
    assert len(requests) == 24
    return requests, bodies


def synthetic_approval(folder, source_hashes, *, tolerance=1e-6, headroom=0):
    record = {"approved": True, "source": "explicit_user_message",
              "user_reply": "SYNTHETIC CPU FIXTURE ONLY; not an actual user approval.",
              "configured_max_radians_per_second": .1,
              "guard_tolerance_radians_per_second": tolerance,
              "native_headroom_radians_per_second": headroom,
              "guard_limit_radians_per_second": .1 + tolerance,
              "native_requested_limit_radians_per_second": .1 - headroom,
              "source_hashes": deepcopy(source_hashes)}
    return record, write(folder / "SYNTHETIC-approval.json", record)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    # Reproduce the accepted first restore with its real candidate application
    # path: inherited native values are cached before local candidates load.
    b = first.rig.__wrapped__(tmp_path / "first", monkeypatch)
    first_report = first.restore(b)
    for identifier, tensors in (("paired-stop-v3", [DOWN, GATE]), ("paired-late-marker-v4", [DOWN, GATE, UP])):
        delta = .75 if identifier.endswith("v3") else 1.
        payload = {name: b.manager.load_original(name) + np.float32(delta) for name in tensors}
        b.service.analysis_active = True
        try: b.manager.propose_tensors(identifier, payload)
        finally: b.service.analysis_active = False
        b.manager.apply(identifier)
    selected_ref = b.store.snapshot("run-g02-solver-06", "paired-late-marker-v4", run_id="g02-solver-06")
    current, goal, versions = first.tiny_runtime(), staged("goal_runner"), staged("weight_versions")
    manager = goal.GoalCandidateManager(current, tmp_path / "second/candidates", "FULL")
    store = versions.WeightVersionStore(current, manager, tmp_path / "second/versions",
        original_checkpoint=current.identity["checkpoint"], experiment_id="large-G02-20261116-01", incoming_ref=b.incoming_ref)
    manager.weight_versions = store
    config = deepcopy(b.config)
    config.pop("_g02_exact_continuation_state", None)
    config.update(project_root=str(tmp_path), checkpoint=current.identity["checkpoint"], output_directory=str(tmp_path / "second"))
    config["source_hashes"] = {"CPU_SYNTHETIC_SOURCE_SET": "fixture"}
    approval, approval_ref = synthetic_approval(tmp_path, config["source_hashes"])
    config["approved_speed_policy_ref"] = approval_ref
    requests, bodies = cached_real_history()
    summary = read(IMMEDIATE / "service/stop-summary.json")
    snapshot = read_reference(selected_ref)
    dummy = write(tmp_path / "SYNTHETIC-parent-proof.json", {"cpu_fixture": True})
    records = [{"record": {k: v for k, v in c.items() if k != "manifest_ref"}, "manifest_ref": c["manifest_ref"]}
               for c in b.manager.candidates.values()]
    state = {"counts": {"python_executions": 9, "model_tests": 6}, "counters": deepcopy(summary["results"][-1]["counters"]),
             "counter_sequence": 55, "results": deepcopy(summary["results"]),
             "used_run_ids": [row["run_id"] for row in summary["results"]], "requests": requests, "candidates": records,
             "selected_version": "paired-late-marker-v4", "selected_tensor_hashes": {t["name"]: t["effective_tensor_sha256"] for t in snapshot["tensors"]},
             "selected_weight_snapshot": snapshot, "selected_weight_version_ref": selected_ref,
             "incoming_weight_snapshot": read_reference(b.incoming_ref), "incoming_weight_version_ref": b.incoming_ref,
             "reload_sequence": 5, "parent_activation_hashes": {}, "parent_inventory_ref": dummy,
             "original_parent_inventory_ref": dummy, "parent_claim_ref": dummy, "original_parent_claim_ref": dummy,
             "parent_inventory_refs": [dummy, dummy], "parent_config_refs": [dummy, dummy], "parent_claim_refs": [dummy, dummy],
             "simulation_transition_ref": dummy, "first_restoration_ref": dummy,
             "approved_speed_policy_ref": approval_ref, "approved_speed_policy": approval}
    config["_g02_second_continuation_state"] = state
    helper = staged("g02_second_continuation")
    monkeypatch.setattr(helper, "INCOMING_SHA256", b.incoming_ref["sha256"])
    robot = first.FastRobot(tmp_path / "second/runs", first.fixture_spec(tmp_path / "second/assets"))
    service = goal.GoalService(config, current, robot, manager, tmp_path / "second/service")
    return SimpleNamespace(root=tmp_path, helper=helper, goal=goal, versions=versions, config=config, state=state,
        runtime=current, manager=manager, store=store, robot=robot, service=service,
        historical=b, first_restoration=first_report, bodies=bodies, approval=approval)


def restore(rig):
    return read_reference(rig.helper.restore_g02_second_continuation(rig.config, rig.service, rig.robot, rig.manager, rig.root / "second"))


def test_second_mode_imports_exact_staged_source_and_keeps_first_helper_active_unchanged():
    for name in ("goal_runner", "g02_second_continuation"):
        assert Path(staged(name).__file__).resolve() == (STAGE / (name + ".py")).resolve()
    assert Path(staged("g02_exact_continuation").__file__).resolve() == (ROOT / "src/astra_loop/g02_exact_continuation.py").resolve()


def test_mixed_five_tensor_current_v4_restores_in_place_with_four_catalogs_cross_parent_blobs_and_reload6(rig):
    model = rig.runtime.model
    pointers = {n: p.data_ptr() for n, p in model.named_parameters()}
    result = restore(rig)
    assert model is rig.runtime.model and pointers == {n: p.data_ptr() for n, p in model.named_parameters()}
    for name, _ in model.named_parameters():
        np.testing.assert_array_equal(rig.runtime.read_weight(name), rig.historical.runtime.read_weight(name))
    assert len(rig.manager.candidates) == 4 and rig.manager.reload_sequence == 6
    proof = read(rig.manager.directory / "reload-0006.json")
    assert set(proof["tensor_hashes"]) == {DOWN, GATE, UP}
    assert len(rig.state["selected_tensor_hashes"]) == 5
    for item in rig.state["candidates"]:
        copied = rig.manager.candidates[item["record"]["candidate_id"]]
        assert Path(copied["manifest_ref"]["path"]).read_bytes() == Path(item["manifest_ref"]["path"]).read_bytes()
    old_blob = rig.manager.candidates["paired-approach-v1"]["tensors"][0]["blob_ref"]["path"]
    assert Path(old_blob).parent == rig.historical.parent_manager.directory / "tensor-blobs"
    assert rig.store.incoming_ref == rig.historical.incoming_ref and rig.store.final_selected_ref is None
    assert rig.service.counts == {"python_executions": 9, "model_tests": 6}
    assert rig.robot.counter_sequence == 55 and rig.robot.calls == []
    assert result


def test_all_candidate_switches_keep_incoming_baseline_and_native_inheritance_without_double_application(rig):
    restore(rig)
    for name in ("baseline", "paired-approach-v1", "paired-inherited-channel-v2", "paired-stop-v3", "paired-late-marker-v4", "baseline"):
        rig.manager.apply(name)
        for tensor in (first.LORA_A, first.LORA_B):
            np.testing.assert_array_equal(rig.runtime.read_weight(tensor), rig.historical.incoming[tensor])
        if name == "baseline":
            for tensor in NAMES: np.testing.assert_array_equal(rig.runtime.read_weight(tensor), rig.historical.incoming[tensor])
    assert rig.store.incoming_ref == rig.historical.incoming_ref


def test_all24_actual_old_receipts_are_cached_without_python_motor_signal_or_budget_effects(rig):
    restore(rig)
    before = deepcopy(rig.service.counts)
    with patch.object(rig.service, "_dispatch", side_effect=AssertionError("Old requests must never dispatch")):
        for request_id, body in rig.bodies.items():
            assert rig.service.request(request_id, body["operation"], body["arguments"]) == rig.state["requests"][request_id]["receipt"]
    assert rig.service.counts == before and not rig.service.stop.is_set() and not rig.service.active.is_set()
    assert rig.robot.calls == [] and rig.service.results == rig.state["results"]
    for index in (2, 5):
        assert rig.service.results[index]["comparable"] is False and rig.service.results[index]["model_completed"] is False
    assert rig.service.results[3]["end_status"] == "native_ended_rollout" and rig.service.results[3]["model_completed"] is False
    with pytest.raises(ValueError): rig.service.request(next(iter(rig.bodies)), "analysis", {"code": "pass"})
    for run_id in rig.state["used_run_ids"]:
        assert not rig.service.request("no-replay-" + run_id, "run", {"run_id": run_id, "version_id": rig.state["selected_version"]})["ok"]
    assert rig.service.counts == before


def test_next_analysis10_rollout7_event16_and_counter56_consume_normally(rig):
    restore(rig)
    assert rig.service.request("new-analysis10", "analysis", {"code": "fresh_namespace_variable = 10"})["ok"]
    assert rig.service.counts == {"python_executions": 10, "model_tests": 6}
    assert (rig.service.directory / "allowance-events/0016.json").exists()
    assert rig.service.request("new-rollout7", "run", {"run_id": "cpu-new-rollout7", "version_id": rig.state["selected_version"]})["ok"]
    assert rig.service.counts == {"python_executions": 10, "model_tests": 7} and len(rig.robot.calls) == 1
    rig.robot.caps = dict.fromkeys(rig.robot.counters, 1000)
    staged("robot_runtime").RobotExecutor._consume(rig.robot, "runs")
    assert rig.robot.counter_sequence == 56 and (rig.robot.directory / "counters-0056.json").exists()


@pytest.mark.parametrize("fault", ["missing_incoming", "current_as_baseline", "reasoning_off", "cached_baseline", "changed_inherited_float32", "changed_selected_hash", "corrupt_cross_parent_blob"])
def test_bad_current_weight_or_baseline_state_refuses_restore_without_replay_or_final_selection(rig, fault):
    if fault == "missing_incoming": rig.config.pop("incoming_weight_version_ref")
    elif fault == "current_as_baseline": rig.store.incoming_ref = rig.state["selected_weight_version_ref"]
    elif fault == "reasoning_off": rig.runtime.reasoning_enabled = False
    elif fault == "cached_baseline": rig.manager.load_original(DOWN)
    elif fault == "changed_inherited_float32":
        with torch.no_grad(): dict(rig.runtime.model.named_parameters())[first.LORA_A][0, 0] += 1
    elif fault == "changed_selected_hash": rig.state["selected_tensor_hashes"][first.LORA_B] = "0" * 64
    else:
        path = Path(rig.state["candidates"][0]["record"]["tensors"][0]["blob_ref"]["path"])
        path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises((ValueError, KeyError)): restore(rig)
    assert rig.service.counts == {"python_executions": 0, "model_tests": 0} and rig.robot.calls == []
    assert rig.store.final_selected_ref is None and not rig.service.finished


@pytest.mark.parametrize("mode", ["missing", "unbound", "not_approved", "no_reply", "inferred_source", "changed_sources", "changed_guard", "both_options", "nan", "bool", "headroom_equals_ceiling"])
def test_real_explicit_approval_is_required_before_any_parent_hash_work_or_startup(tmp_path, monkeypatch, mode):
    helper = staged("g02_second_continuation")
    config = {"project_root": str(tmp_path), "source_hashes": {"synthetic": "fixed"}}
    approval, approval_ref = synthetic_approval(tmp_path, config["source_hashes"])
    if mode == "missing": pass
    elif mode == "unbound": config["approved_speed_policy_ref"] = {"path": "UNBOUND", "sha256": "UNBOUND"}
    else:
        if mode == "not_approved": approval["approved"] = False
        elif mode == "no_reply": approval["user_reply"] = "   "
        elif mode == "inferred_source": approval["source"] = "planner_recommendation"
        elif mode == "changed_sources": approval["source_hashes"] = {"unapproved": "different"}
        elif mode == "changed_guard": approval["guard_limit_radians_per_second"] = .2
        elif mode == "both_options": approval["native_headroom_radians_per_second"] = 1e-6
        elif mode == "nan": approval["guard_tolerance_radians_per_second"] = float("nan")
        elif mode == "bool": approval["guard_tolerance_radians_per_second"] = True
        else: approval["native_headroom_radians_per_second"] = .1
        path = tmp_path / "ALTERED-SYNTHETIC-approval.json"
        path.write_text(json.dumps(approval))
        config["approved_speed_policy_ref"] = reference(path)
    # Only explicit approval validation may run for these invalid states.
    with patch.object(helper.first, "_inventory", side_effect=AssertionError("Parent validation must not precede approval")):
        with pytest.raises(ValueError): helper.verify_g02_second_continuation(config, process_fn=lambda _: None, listeners_fn=lambda _: [])


def policy_fixture(tmp_path, tolerance=0, headroom=0, *, legacy=False):
    f = first.preflight_fixture(tmp_path / "preflight")
    approval, _ = synthetic_approval(tmp_path, {}, tolerance=tolerance, headroom=headroom)
    state, runtime = deepcopy(f.after), deepcopy(f.runtime)
    numeric = {key: approval[key] for key in ["guard_tolerance_radians_per_second", "native_headroom_radians_per_second",
                                             "guard_limit_radians_per_second", "native_requested_limit_radians_per_second"]}
    requested = .1 - headroom
    floor = np.float32(requested)
    if float(floor) > requested: floor = np.nextafter(floor, np.float32(0))
    physical = state["physical_speed_policy"]
    physical["applied_native_limits"] = physical["native_readback_limits"] = dict.fromkeys(first.fixture_spec(tmp_path / "names")["joint_order"], float(floor))
    if not legacy:
        physical.update(numeric)
        physical.update(guard_violating_samples=0, within_tolerance_excess_samples=0)
    for joint in state["joints"]: joint["max_command_speed"] = float(floor)
    runtime["simulation"]["physical_speed_policy"] = deepcopy(physical)
    runtime["simulation"]["solver_order_policy"] = deepcopy(state["solver_order_policy"])
    return SimpleNamespace(helper=staged("g02_second_continuation"), state=state, runtime=runtime, approval=approval, first=f)


@pytest.mark.parametrize("tolerance,headroom,legacy", [(0, 0, True), (0, 0, False), (1e-6, 0, False), (0, 1e-6, False)])
def test_policy_accepts_only_explicitly_matching_numeric_choice_and_legacy_defaults(tmp_path, tolerance, headroom, legacy):
    f = policy_fixture(tmp_path, tolerance, headroom, legacy=legacy)
    f.runtime["simulation"]["solver_order_policy"]["verification_boundary"] = "after_camera_initialization"
    f.helper._policy(f.state, f.runtime, f.approval)


@pytest.mark.parametrize("fault", ["missing_nonzero_mode", "wrong_guard", "wrong_native_cap", "runtime_mismatch", "solver_false", "scene_mismatch"])
def test_actual_policy_cannot_silently_differ_from_selected_tolerance_or_headroom(tmp_path, fault):
    f = policy_fixture(tmp_path, tolerance=1e-6)
    if fault == "missing_nonzero_mode": f.state["physical_speed_policy"].pop("guard_tolerance_radians_per_second")
    elif fault == "wrong_guard": f.state["physical_speed_policy"]["guard_limit_radians_per_second"] = .1
    elif fault == "wrong_native_cap": f.state["physical_speed_policy"]["native_readback_limits"]["wrist_roll"] = .2
    elif fault == "runtime_mismatch": f.runtime["simulation"]["physical_speed_policy"]["native_headroom_radians_per_second"] = 1e-6
    elif fault == "solver_false": f.state["solver_order_policy"]["readback_value"] = False
    else: f.state["solver_order_policy"]["scene_path"] = "/WrongScene"
    with pytest.raises(ValueError): f.helper._policy(f.state, f.runtime, f.approval)


def copy_small_history(tmp_path):
    roots = []
    for index, original in enumerate((OLD, IMMEDIATE)):
        target = tmp_path / ("original" if index == 0 else "immediate")
        paths = list((original / "service/requests").glob("*/*.json")) + list((original / "service/allowance-events").glob("*.json")) + list((original / "runs").glob("counters-*.json"))
        for path in paths:
            destination = target / path.relative_to(original)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
        roots.append(target)
    return tuple(roots)


def test_actual_split_history_derives24ids15events55counters_with_both_unknown_receipts_preserved():
    helper = staged("g02_second_continuation")
    entries, cached = helper._requests((OLD, IMMEDIATE))
    assert len(entries) == len(cached) == 24
    assert helper._accounting((OLD, IMMEDIATE), entries) == ({"python_executions": 9, "model_tests": 6}, helper.COUNTERS, 55)
    run_receipts = [x["receipt"]["result"] for x in entries.values() if x["started"]["request"]["operation"] == "run"]
    assert len(run_receipts) == 6
    assert {r["run_id"] for r in run_receipts if r["comparable"] is False} == {"g02-trial-03", "g02-solver-06"}


@pytest.mark.parametrize("fault", ["event_gap", "counter_gap", "refund", "counter_wrong_group_increment", "duplicate_request", "missing_cancel", "unfinished_receipt"])
def test_copied_two_parent_history_refuses_omissions_duplicate_ids_refunds_and_unfinished_requests(tmp_path, fault):
    helper = staged("g02_second_continuation")
    roots = copy_small_history(tmp_path)
    if fault == "event_gap": (roots[1] / "service/allowance-events/0010.json").unlink()
    elif fault == "counter_gap": (roots[1] / "runs/counters-0024.json").unlink()
    elif fault == "refund":
        p = roots[1] / "service/allowance-events/0015.json"; value = read(p); value["refund_allowed"] = True; p.write_text(json.dumps(value))
    elif fault == "counter_wrong_group_increment":
        p = roots[1] / "runs/counters-0055.json"; value = read(p); value["joint_commands"] -= 5; p.write_text(json.dumps(value))
    elif fault == "duplicate_request":
        original = next((roots[0] / "service/requests").iterdir()); shutil.copytree(original, roots[1] / "service/requests" / original.name)
    else:
        target = next(p for p in (roots[1] / "service/requests").iterdir() if read(p / "started.json")["request"]["operation"] == "cancel_turn")
        if fault == "missing_cancel": (target / "result.json").unlink()
        else: (target / "result.json").write_text(json.dumps({"ok": False, "status": "in_progress_no_replay"}))
    with pytest.raises((ValueError, FileNotFoundError)):
        entries, _ = helper._requests(roots)
        helper._accounting(roots, entries)


def tiny_reload_inputs(rig):
    roots = (rig.historical.parent_manager.directory.parent, rig.historical.manager.directory.parent)
    paths = sorted((p for root in roots for p in (root / "candidates").glob("reload-*.json")), key=lambda p: p.name)
    entries = {}
    for number, path in enumerate(paths, 1):
        if number == 3: continue
        proof = read(path)
        entries[f"select-{number}"] = {"started": {"request": {"operation": "select", "arguments": {"id": proof["version_id"]}}},
                                         "receipt": {"ok": True, "result": {**proof, "reload_ref": reference(path)}}}
    incoming = {t["name"]: t for t in rig.state["incoming_weight_snapshot"]["tensors"]}
    return roots, entries, incoming


def test_reload3_is_authenticated_startup_not_public_selection_and_sequence5_restores_as6(rig):
    roots, entries, incoming = tiny_reload_inputs(rig)
    assert len(entries) == 4
    assert rig.helper._reloads(roots, entries, rig.state["candidates"], incoming, rig.first_restoration) == 5
    result = restore(rig)
    assert result["selected_overlay_application"]["reload_ref"]["path"].endswith("reload-0006.json")


@pytest.mark.parametrize("fault", ["fake_select3", "missing_restore3", "changed_restore3"])
def test_startup_reload_cannot_be_rewritten_as_an_extra_selection_or_unproven_application(rig, fault):
    roots, entries, incoming = tiny_reload_inputs(rig)
    restoration = deepcopy(rig.first_restoration)
    if fault == "fake_select3":
        p = roots[1] / "candidates/reload-0003.json"; proof = read(p)
        entries["fake-select-3"] = {"started": {"request": {"operation": "select", "arguments": {"id": proof["version_id"]}}},
                                    "receipt": {"ok": True, "result": {**proof, "reload_ref": reference(p)}}}
    elif fault == "missing_restore3": restoration.pop("selected_overlay_application")
    else: restoration["selected_overlay_application"]["tensor_hashes"][DOWN] = "0" * 64
    with pytest.raises(ValueError): rig.helper._reloads(roots, entries, rig.state["candidates"], incoming, restoration)


def test_two_parent_catalog_deduplicates_exact_copies_and_accepts_original_blob_origins(rig, monkeypatch):
    roots, _, incoming = tiny_reload_inputs(rig)
    digests = {item["record"]["candidate_id"]: item["manifest_ref"]["sha256"] for item in rig.state["candidates"]}
    monkeypatch.setattr(rig.helper, "CANDIDATE_HASHES", digests)
    monkeypatch.setattr(rig.helper.first, "CANDIDATE_HASHES", {k: digests[k] for k in ["paired-approach-v1", "paired-inherited-channel-v2"]})
    candidates, copies = rig.helper._candidates(rig.root, roots, rig.runtime.identity, rig.historical.incoming_ref, incoming, rig.manager.allowed)
    assert len(candidates) == 4 and len(copies) == 6
    assert copies[(0, "paired-approach-v1")]["sha256"] == copies[(1, "paired-approach-v1")]["sha256"]


@pytest.mark.parametrize("fault", ["changed_same_id_copy", "wrong_cross_parent_blob_origin"])
def test_catalog_rejects_mutated_same_id_copy_and_even_bit_exact_blob_from_wrong_parent(rig, monkeypatch, fault):
    roots, _, incoming = tiny_reload_inputs(rig)
    digests = {item["record"]["candidate_id"]: item["manifest_ref"]["sha256"] for item in rig.state["candidates"]}
    if fault == "changed_same_id_copy":
        p = roots[1] / "candidates/paired-approach-v1.json"; value = read(p); value["source"]["CPU_TAMPER"] = True; p.write_text(json.dumps(value))
    else:
        p = roots[1] / "candidates/paired-stop-v3.json"; value = read(p)
        tensor = value["tensors"][0]; source = Path(tensor["blob_ref"]["path"])
        target = roots[0] / "candidates/tensor-blobs/wrong-origin-identical.npy"
        shutil.copyfile(source, target); tensor["blob_ref"] = reference(target)
        p.write_text(json.dumps(value)); digests["paired-stop-v3"] = reference(p)["sha256"]
    monkeypatch.setattr(rig.helper, "CANDIDATE_HASHES", digests)
    monkeypatch.setattr(rig.helper.first, "CANDIDATE_HASHES", {k: digests[k] for k in ["paired-approach-v1", "paired-inherited-channel-v2"]})
    with pytest.raises(ValueError): rig.helper._candidates(rig.root, roots, rig.runtime.identity, rig.historical.incoming_ref, incoming, rig.manager.allowed)


@pytest.mark.parametrize("tolerance,headroom,legacy", [(0, 0, True), (1e-6, 0, False), (0, 1e-6, False)])
def test_six_get_full_inventory_allows_only_camera_diagnostic_boundary_change(tmp_path, tolerance, headroom, legacy):
    f = policy_fixture(tmp_path, tolerance, headroom, legacy=legacy)
    p = f.first.folder
    before = deepcopy(f.state); before["solver_order_policy"]["verification_boundary"] = "after_camera_initialization"
    (p / f.first.report["starting_state_raw_ref"]).write_text(json.dumps(before))
    (p / f.first.report["ending_state_raw_ref"]).write_text(json.dumps(f.state))
    (p / f.first.report["raw_refs"][1]["response_raw_ref"]).write_text(json.dumps(f.runtime))
    files = [{"relative_path": q.relative_to(p).as_posix(), "ref": reference(q)} for q in p.rglob("*") if q.is_file()]
    assert f.helper._preflight(tmp_path, f.first.report_ref, f.state, f.first.pid, f.approval, files)["ready"] is True


def test_actual_template_rejects_unresolved_choice_before_parent_work(monkeypatch):
    helper = staged("g02_second_continuation")
    config = read(ROOT / "milestones/astra-large-goals-20261116/configs/G02-numeric-policy-repair.template.json")
    with patch.object(helper.first, "_inventory", side_effect=AssertionError("Unapproved startup must stop first")):
        with pytest.raises(ValueError, match="choice"):
            helper.verify_g02_second_continuation(config, process_fn=lambda _: None, listeners_fn=lambda _: [])


def test_real_closed_chain_with_only_approval_and_future_transition_synthetic_callbacks(monkeypatch):
    helper = staged("g02_second_continuation")
    config = read(ROOT / "milestones/astra-large-goals-20261116/configs/G02-numeric-policy-repair.template.json")
    config["simulator"]["worker"] = {"pid": 987654, "native_creation": "CPU_SYNTHETIC_NEW_WORKER", "port": 8766}
    approval = {"SYNTHETIC_CPU_CALLBACK_ONLY": True, "source_hashes": config["source_hashes"]}
    # No fake approval file is created or validated in the actual project.
    # Mandatory real approval is independently exercised by the preceding test.
    monkeypatch.setattr(helper, "_approved_policy", lambda _: approval)
    monkeypatch.setattr(helper, "_transition", lambda *args: deepcopy(read(IMMEDIATE / "service/stop-summary.json")["results"][-1]["final_state"]))
    processes = {p["pid"]: {"creation_time": p["native_creation"]} for p in config["simulator"].values() if isinstance(p, dict)}
    listeners = {p["port"]: [{"pid": p["pid"], "creation_time": p["native_creation"], "address": "127.0.0.1"}] for p in config["simulator"].values() if isinstance(p, dict)}
    state = helper.verify_g02_second_continuation(config, process_fn=lambda pid: processes.get(pid), listeners_fn=lambda port: listeners.get(port, []))
    assert state["counts"] == {"python_executions": 9, "model_tests": 6} and state["counter_sequence"] == 55
    assert len(state["requests"]) == 24 and len(state["candidates"]) == 4 and len(state["results"]) == 6
    assert state["reload_sequence"] == 5 and len(state["selected_tensor_hashes"]) == 5
    assert state["selected_weight_version_ref"]["sha256"] == "f0c3fc6f996eee1939fc514b9065798cdf18a1b12eadd4a1879ae0d16c6a5c10"
    assert all(state["results"][i]["comparable"] is False for i in (2, 5))
    assert state["results"][3]["end_status"] == "native_ended_rollout" and state["results"][3]["model_completed"] is False


def second_transition_fixture(tmp_path):
    t = first.transition_fixture(tmp_path)
    helper = staged("g02_second_continuation")
    approval, approval_ref = synthetic_approval(tmp_path / "approval", t.config["source_hashes"], tolerance=0, headroom=0)
    t.config["approved_speed_policy_ref"] = approval_ref
    transition = t.transition
    transition.update(kind=helper.TRANSITION_KIND, approved_speed_policy_ref=approval_ref,
                      old_partial_rows_03_and_06_stay_uncomparable=True,
                      old_runner_stopped_ref=write(tmp_path / helper.PARENT / "runner-stopped.json", {"CPU_FIXTURE_CLOSED": True}))
    launch = read_reference(transition["new_simulator_receipt_ref"])
    launch["approved_speed_policy_ref"] = approval_ref
    transition["new_simulator_receipt_ref"] = write(tmp_path / "approved-launch.json", launch)
    t.recovery["simulation_transition_ref"] = write(tmp_path / "second-transition.json", transition)
    t.helper, t.approval = helper, approval
    return t


def test_synthetic_transition_binds_approval_and_replaces_only_old_blocked_worker(tmp_path):
    t = second_transition_fixture(tmp_path)
    state = t.helper._transition(t.config, t.old_config, t.recovery, t.approval, lambda _: None)
    assert state == t.f.after


@pytest.mark.parametrize("fault", ["wrong_approval", "old_alive", "same_worker", "changed_api", "false_unknown_preservation", "zero_launch", "release_unconfirmed", "preflight_hash_tamper"])
def test_transition_rejects_missing_approval_binding_stale_process_or_changed_control_and_readiness(tmp_path, fault):
    t = second_transition_fixture(tmp_path)
    process_fn = lambda _: None
    if fault == "wrong_approval": t.transition["approved_speed_policy_ref"] = {"path": "unapproved", "sha256": "0" * 64}
    elif fault == "old_alive": process_fn = lambda _: {"creation_time": "CPU_OLD"}
    elif fault == "same_worker":
        t.config["simulator"]["worker"] = deepcopy(t.old_config["simulator"]["worker"])
        t.transition["new_simulator"] = deepcopy(t.config["simulator"])
    elif fault == "changed_api":
        t.config["simulator"]["api"]["pid"] += 1
        t.transition["new_simulator"] = deepcopy(t.config["simulator"])
    elif fault == "false_unknown_preservation": t.transition["old_partial_rows_03_and_06_stay_uncomparable"] = False
    elif fault == "zero_launch":
        launch = read_reference(t.transition["new_simulator_receipt_ref"]); launch["worker_launch_count"] = 0
        t.transition["new_simulator_receipt_ref"] = write(tmp_path / "bad-launch.json", launch)
    elif fault == "release_unconfirmed":
        control = deepcopy(t.control); control["current_control_release_confirmed"] = False
        t.transition["new_control_reconciliation_ref"] = write(tmp_path / "bad-control.json", control)
    else: (t.f.folder / t.f.report["raw_refs"][2]["response_raw_ref"]).write_text('{"tampered":true}')
    t.recovery["simulation_transition_ref"] = write(tmp_path / "bad-second-transition.json", t.transition)
    with pytest.raises(ValueError): t.helper._transition(t.config, t.old_config, t.recovery, t.approval, process_fn)


@pytest.mark.parametrize("fault", ["body", "route", "pose", "policy", "unlisted_file"])
def test_second_preflight_does_not_ignore_mutating_body_or_real_state_policy_and_hash_changes(tmp_path, fault):
    f = policy_fixture(tmp_path, tolerance=1e-6)
    p = f.first.folder
    (p / f.first.report["starting_state_raw_ref"]).write_text(json.dumps(f.state))
    (p / f.first.report["ending_state_raw_ref"]).write_text(json.dumps(f.state))
    (p / f.first.report["raw_refs"][1]["response_raw_ref"]).write_text(json.dumps(f.runtime))
    files = [{"relative_path": q.relative_to(p).as_posix(), "ref": reference(q)} for q in p.rglob("*") if q.is_file()]
    report_ref = f.first.report_ref
    if fault == "body":
        (p / f.first.report["raw_refs"][0]["request_raw_ref"]).write_text('{"operation":"reset"}'); files = None
    elif fault == "route":
        report = deepcopy(f.first.report); report["raw_refs"][3]["path"] = "/v1/commands"
        (p / "report.json").write_text(json.dumps(report)); report_ref = reference(p / "report.json"); files = None
    elif fault in ("pose", "policy"):
        after = deepcopy(f.state)
        if fault == "pose": after["joints"][0]["position"] += .1
        else: after["physical_speed_policy"]["guard_tolerance_radians_per_second"] = 0
        (p / f.first.report["ending_state_raw_ref"]).write_text(json.dumps(after)); files = None
    else: (p / "unlisted.png").write_bytes(b"unlisted")
    with pytest.raises(ValueError): f.helper._preflight(tmp_path, report_ref, f.state, f.first.pid, f.approval, files)


@pytest.mark.parametrize("fault", ["wrong_kind", "wrong_attempt", "wrong_goal", "refill", "existing_claim", "existing_output"])
def test_second_fixed_identity_and_oneuse_claim_prevent_generic_resume_or_refill(tmp_path, fault):
    helper = staged("g02_second_continuation")
    config = read(ROOT / "milestones/astra-large-goals-20261116/configs/G02-numeric-policy-repair.template.json")
    config["project_root"] = str(tmp_path)
    config["output_directory"] = str(tmp_path / helper.OUTPUT)
    config["recovery"]["parent_output_directory"] = str(tmp_path / helper.PARENT)
    _, config["approved_speed_policy_ref"] = synthetic_approval(tmp_path, config["source_hashes"])
    if fault == "wrong_kind": config["recovery"]["kind"] = "generic_resume"
    elif fault == "wrong_attempt": config["recovery"]["attempt_id"] = "fork"
    elif fault == "wrong_goal": config["goal"]["case_id"] = "G03"
    elif fault == "refill": config["allowances"]["model_tests"] = 51
    elif fault == "existing_claim": write(helper.continuation_claim_path(config), {"consumed": True})
    else: Path(config["output_directory"]).mkdir(parents=True)
    with patch.object(helper, "_closed_parent", side_effect=AssertionError("Invalid identity/claim must fail first")):
        with pytest.raises((ValueError, FileExistsError)):
            helper.verify_g02_second_continuation(config, process_fn=lambda _: None, listeners_fn=lambda _: [])


def test_actual_runner_startup_dispatch_stops_for_missing_user_choice_before_claim_lock_or_model(tmp_path, monkeypatch):
    from tests import test_astra_goal_runner as retained
    goal, helper = staged("goal_runner"), staged("g02_second_continuation")
    monkeypatch.setattr(retained, "goal", goal)
    fixture = retained.Startup(tmp_path / "runner-startup")
    fixture.config["recovery"] = {"kind": helper.KIND}
    fixture.config["incoming_weight_version_ref"] = write(tmp_path / "synthetic-incoming.json", {"CPU_FIXTURE": True})
    fixture.config["predecessor_final_judgment_ref"] = write(tmp_path / "synthetic-predecessor.json", {"CPU_FIXTURE": True})
    fixture.repin()
    with pytest.raises(ValueError, match="choice"):
        fixture.run()
    assert not set(fixture.events) & {"load", "serve", "lock:enter"}
    assert not helper.continuation_claim_path({"project_root": str(fixture.root)}).exists()


def relevant_regression_suite():
    # Only the retained current40 behavior checks; no prior whole-tree verifier
    # or old archived loader is claimed as evidence for this new helper.
    first.staged, first.ALIAS = staged, ALIAS
    return first.relevant_regression_suite()
