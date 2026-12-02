"""Independent CPU-only checks of the exact staged G03 continuation.

Historical records are authenticated read-only. Future repair/worker records
are explicitly synthetic disposable fixtures, never actual startup approval.
No CUDA, checkpoints, model forwards, sockets, Isaac, API, or motion is used.
"""
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from tests import test_astra_g02_exact_continuation as support
from tests import test_astra_g02_second_continuation as second
from src.astra_loop.run_logs import canonical, file_hash, read_reference, reference


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "milestones/astra-large-goals-20261116/staged-G03-recovery/src/astra_loop"
ALIAS = "src.astra_loop._g03_exact_independent_cpu"
OLD = ROOT / "docs/astra-trails/2026-11-17_G03/runner-01"
INCIDENT = ROOT / "docs/astra-trails/2026-11-17_G03/controller/physical-speed-incident-01"
DOWN, GATE, UP, LORA_A, LORA_B = support.DOWN, support.GATE, support.UP, support.LORA_A, support.LORA_B
NAMES = support.NAMES
read, write = support.read, support.write_new_json


def staged(name):
    if ALIAS not in sys.modules:
        package = ModuleType(ALIAS)
        package.__package__, package.__path__ = ALIAS, [str(STAGE), str(ROOT / "src/astra_loop")]
        sys.modules[ALIAS] = package
    return importlib.import_module(ALIAS + "." + name)


@pytest.fixture(autouse=True)
def cpu_only():
    assert not torch.cuda.is_available() and not torch.cuda.is_initialized(), "CUDA_VISIBLE_DEVICES=-1 required"
    guards = [patch(name, side_effect=AssertionError("CPU fixtures forbid network, process starts, and CUDA"))
              for name in ("socket.socket", "subprocess.Popen", "subprocess.run", "torch.cuda.init")]
    for guard in guards:
        guard.start()
    try:
        yield
    finally:
        for guard in reversed(guards):
            guard.stop()
    assert not torch.cuda.is_initialized()


def synthetic_repair(folder, source_hashes=None):
    helper = staged("g03_exact_continuation")
    research = folder / helper.RESEARCH_PLAN
    research.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / helper.RESEARCH_PLAN, research)
    numerical = write(folder / "SYNTHETIC-historical-numerical.json", {"cpu_fixture_only": True})
    acceptance = write(folder / "SYNTHETIC-source-acceptance.json", {"cpu_fixture_only": True})
    repair = {"kind": helper.REPAIR_KIND, "approved": True,
              "source": "explicit_user_authorized_controller_repair",
              "cpu_fixture_only": "SYNTHETIC; this is not actual approval or measured physics",
              "source_hashes": deepcopy(source_hashes or {"CPU_FIXTURE_SOURCE": "synthetic"}),
              "research_plan_ref": reference(research), "source_cpu_acceptance_ref": acceptance,
              "numerical_policy_ref": numerical, **helper.NUMERICAL_POLICY}
    repair_ref = write(folder / "SYNTHETIC-repair.json", repair)
    config = {"project_root": str(folder), "source_hashes": deepcopy(repair["source_hashes"]),
              "approved_speed_policy_ref": numerical, "approved_physics_repair_ref": repair_ref}
    return config, repair


def cached_real_history():
    helper = staged("g03_exact_continuation")
    entries, cached = helper._requests(OLD)
    return entries, cached, {key: item["started"]["request"] for key, item in entries.items()}


@pytest.fixture
def rig(tmp_path, monkeypatch):
    helper, goal, versions = staged("g03_exact_continuation"), staged("goal_runner"), staged("weight_versions")

    def pair(folder, incoming=None):
        runtime = support.tiny_runtime()
        manager = goal.GoalCandidateManager(runtime, folder / "candidates", "FULL", analysis_admitted=lambda: True)
        store = versions.WeightVersionStore(runtime, manager, folder / "versions",
                    original_checkpoint=runtime.identity["checkpoint"], experiment_id=helper.EXPERIMENT, incoming_ref=incoming)
        manager.weight_versions = store
        return runtime, manager, store

    original, im, ins = pair(tmp_path / "predecessor")
    inherited = {name: original.read_weight(name) + np.float32((i + 1) / 8.) for i, name in enumerate(NAMES)}
    im.propose_tensors("synthetic-predecessor-final", inherited)
    im.apply("synthetic-predecessor-final")
    incoming_ref = ins.snapshot("final-selected", "synthetic-predecessor-final", final_selected=True)
    prior, pm, ps = pair(tmp_path / "parent", incoming_ref)
    pm.propose_tensors(helper.SELECTED, {DOWN: pm.load_original(DOWN) + np.float32(.5)})
    pm.apply(helper.SELECTED)
    selected_ref = ps.snapshot("run-g03-02", helper.SELECTED, run_id="g03-02")
    current, manager, store = pair(tmp_path / "child", incoming_ref)
    config = read(ROOT / helper.PARENT_CONFIG)
    synthetic, repair = synthetic_repair(tmp_path)
    config.update(synthetic)
    config.update(checkpoint=current.identity["checkpoint"], incoming_weight_version_ref=incoming_ref,
                  output_directory=str(tmp_path / "child"))
    _, cached, bodies = cached_real_history()
    rows = deepcopy(read(OLD / "service/stop-summary.json")["results"])
    dummy = write(tmp_path / "SYNTHETIC-parent-proof.json", {"cpu_fixture_only": True})
    snapshot = read_reference(selected_ref)
    state = {"counts": deepcopy(helper.COUNTS), "counters": deepcopy(helper.COUNTERS), "counter_sequence": 14,
             "results": rows, "used_run_ids": deepcopy(helper.RUN_IDS), "requests": cached,
             "candidates": [{"record": {k: v for k, v in c.items() if k != "manifest_ref"}, "manifest_ref": c["manifest_ref"]}
                            for c in pm.candidates.values()], "selected_version": helper.SELECTED,
             "selected_weight_snapshot": snapshot, "selected_weight_version_ref": selected_ref,
             "selected_tensor_hashes": {t["name"]: t["effective_tensor_sha256"] for t in snapshot["tensors"]},
             "incoming_weight_snapshot": read_reference(incoming_ref), "incoming_weight_version_ref": incoming_ref,
             "reload_sequence": 1, "parent_activation_hashes": {}, "parent_inventory_ref": dummy,
             "parent_claim_ref": dummy, "parent_startup_acceptance_ref": dummy,
             "approved_physics_repair": repair, "approved_physics_repair_ref": config["approved_physics_repair_ref"],
             "simulation_transition_ref": dummy}
    config["_g03_exact_continuation_state"] = state
    monkeypatch.setattr(helper, "INCOMING_SHA256", incoming_ref["sha256"])
    robot = support.FastRobot(tmp_path / "child/runs", support.fixture_spec(tmp_path / "assets"))
    service = goal.GoalService(config, current, robot, manager, tmp_path / "child/service")
    return SimpleNamespace(root=tmp_path, helper=helper, goal=goal, versions=versions, config=config, state=state,
            runtime=current, manager=manager, store=store, robot=robot, service=service, prior=prior,
            parent_manager=pm, incoming=inherited, incoming_ref=incoming_ref, repair=repair, bodies=bodies)


def restore(rig):
    return read_reference(rig.helper.restore_g03_exact_continuation(rig.config, rig.service, rig.robot, rig.manager, rig.root / "child"))


def test_exact_staged_module_imports_and_shared_production_paths_are_transparent():
    for name in ("goal_runner", "g03_exact_continuation"):
        assert Path(staged(name).__file__).resolve() == (STAGE / (name + ".py")).resolve()
    for name in ("g02_exact_continuation", "g02_second_continuation", "weight_versions", "goal_recovery", "known_goal_continuation"):
        assert Path(staged(name).__file__).resolve() == (ROOT / "src/astra_loop" / (name + ".py")).resolve()
    assert staged("g03_exact_continuation")._numeric_policy is staged("g02_second_continuation")._policy


def test_original_incoming_current_five_native_tensors_restore_in_one_allocation_and_reload2(rig):
    model = rig.runtime.model
    pointers = {n: p.data_ptr() for n, p in model.named_parameters()}
    baseline_namespace = set(rig.service.namespace)
    report = restore(rig)
    assert rig.runtime.model is model
    assert pointers == {n: p.data_ptr() for n, p in model.named_parameters()}
    for name, _ in model.named_parameters():
        np.testing.assert_array_equal(rig.runtime.read_weight(name), rig.prior.read_weight(name))
    assert set(report["selected_overlay_application"]["tensor_hashes"]) == {DOWN}
    assert report["selected_overlay_application"]["reload_ref"]["path"].endswith("reload-0002.json")
    assert len(report["complete_cumulative_tensor_hashes"]) == 5
    assert sorted(t["dtype"] for t in rig.state["selected_weight_snapshot"]["tensors"]) == ["bfloat16"] * 3 + ["float32"] * 2
    assert rig.store.incoming_ref == rig.incoming_ref and rig.store.final_selected_ref is None
    assert report["ordinary_snapshot_used_as_goal_baseline"] is False
    assert report["historical_execution_resolved"] is False
    assert set(rig.service.namespace) == baseline_namespace
    assert not rig.service.finished and not rig.service.stop.is_set() and not rig.robot.blocked
    item = rig.state["candidates"][0]
    assert Path(rig.manager.candidates[rig.helper.SELECTED]["manifest_ref"]["path"]).read_bytes() == Path(item["manifest_ref"]["path"]).read_bytes()


def test_repeated_baseline_v1_switch_keeps_inheritance_and_original_hash_meanings(rig):
    restore(rig)
    for version in ("baseline", rig.helper.SELECTED, "baseline", rig.helper.SELECTED):
        rig.manager.apply(version)
        for name in NAMES:
            expected = rig.incoming[name] + (np.float32(.5) if version == rig.helper.SELECTED and name == DOWN else np.float32(0))
            np.testing.assert_array_equal(rig.runtime.read_weight(name), expected)
    snapshot = read_reference(rig.store.snapshot("new-startup", rig.helper.SELECTED))
    assert snapshot["incoming_weight_version_ref"] == rig.incoming_ref
    assert {t["name"]: t["effective_tensor_sha256"] for t in snapshot["tensors"]} == rig.state["selected_tensor_hashes"]
    incoming = {t["name"]: t for t in rig.state["incoming_weight_snapshot"]["tensors"]}
    local = rig.state["candidates"][0]["record"]["tensors"][0]
    assert local["original_tensor_sha256"] == incoming[DOWN]["effective_tensor_sha256"]
    assert local["original_tensor_sha256"] != incoming[DOWN]["original_tensor_sha256"]


def test_old_five_requests_including_stop_return_exact_cached_receipts_without_effects(rig):
    restore(rig)
    before = deepcopy(rig.service.counts)
    with patch.object(rig.robot, "run_case", side_effect=AssertionError("OLD MODEL/MOTION REPLAY")):
        for request_id, body in rig.bodies.items():
            assert rig.service.request(request_id, body["operation"], body["arguments"]) == rig.state["requests"][request_id]["receipt"]
    assert rig.service.counts == before == {"python_executions": 1, "model_tests": 2}
    assert rig.robot.calls == [] and not rig.service.stop.is_set() and not rig.service.finished
    assert rig.service.results == rig.state["results"] and rig.service.results[1]["comparable"] is False
    for request_id in rig.bodies:
        with pytest.raises(ValueError):
            rig.service.request(request_id, "analysis", {"code": "CHANGED = True"})
    for run_id in rig.helper.RUN_IDS:
        assert not rig.service.request("reused-" + run_id, "run", {"run_id": run_id, "version_id": rig.helper.SELECTED})["ok"]
    assert not rig.service.request("finish-unknown", "finish", {"version_id": rig.helper.SELECTED, "explanation": "still unknown"})["ok"]
    assert rig.store.final_selected_ref is None and rig.service.counts == before


def test_next_analysis2_test3_event4_counter15_use_fresh_namespace_and_consume_normally(rig):
    report = restore(rig)
    assert (report["next_analysis_number"], report["next_rollout_number"], report["next_allowance_event"], report["next_counter_sequence"]) == (2, 3, 4, 15)
    assert rig.service.request("fresh-analysis2", "analysis", {"code": "FRESH_G03_VALUE = 2"})["ok"]
    assert rig.service.namespace["FRESH_G03_VALUE"] == 2
    assert rig.service.counts == {"python_executions": 2, "model_tests": 2}
    assert (rig.service.directory / "allowance-events/0004.json").is_file()
    assert rig.service.request("fresh-test3", "run", {"run_id": "cpu-g03-new-03", "version_id": rig.helper.SELECTED})["ok"]
    assert rig.service.counts == {"python_executions": 2, "model_tests": 3} and len(rig.robot.calls) == 1
    assert rig.service.results[1] == rig.state["results"][1]
    rig.robot.caps = dict.fromkeys(rig.robot.counters, 1000)
    staged("robot_runtime").RobotExecutor._consume(rig.robot, "runs")
    assert rig.robot.counter_sequence == 15 and (rig.robot.directory / "counters-0015.json").is_file()


@pytest.mark.parametrize("fault", ["missing_incoming", "current_as_baseline", "reasoning_off", "cached_baseline", "changed_inherited_fp32", "changed_selected_hash", "corrupt_blob", "wrong_source", "wrong_goal_baseline", "wrong_dtype", "wrong_name", "wrong_original_hash", "already_stopped", "already_blocked", "already_finished"])
def test_wrong_weight_baseline_or_service_state_cannot_restore_or_serve_ready(rig, fault):
    if fault == "missing_incoming": rig.config.pop("incoming_weight_version_ref")
    elif fault == "current_as_baseline": rig.store.incoming_ref = rig.state["selected_weight_version_ref"]
    elif fault == "reasoning_off": rig.runtime.reasoning_enabled = False
    elif fault == "cached_baseline": rig.manager.load_original(DOWN)
    elif fault == "changed_inherited_fp32":
        with torch.no_grad(): dict(rig.runtime.model.named_parameters())[LORA_A][0, 0] += 1
    elif fault == "changed_selected_hash": rig.state["selected_tensor_hashes"][LORA_B] = "0" * 64
    elif fault == "corrupt_blob":
        p = Path(rig.state["candidates"][0]["record"]["tensors"][0]["blob_ref"]["path"]); p.write_bytes(p.read_bytes() + b"corrupt")
    elif fault == "already_stopped": rig.service.stop.set()
    elif fault == "already_blocked": rig.service.blocked = True
    elif fault == "already_finished": rig.service.finished = True
    else:
        item = rig.state["candidates"][0]
        record = item["record"]
        if fault == "wrong_source": record["source"]["untrusted"] = True
        elif fault == "wrong_goal_baseline": record["goal_baseline_weight_version_ref"] = rig.state["selected_weight_version_ref"]
        elif fault == "wrong_dtype": record["tensors"][0]["dtype"] = "float32"
        elif fault == "wrong_name": record["tensors"][0]["name"] = "output_head.weight"
        else: record["tensors"][0]["original_tensor_sha256"] = "0" * 64
        p = Path(item["manifest_ref"]["path"]); p.write_text(json.dumps(record)); item["manifest_ref"] = reference(p)
    with pytest.raises((ValueError, KeyError)): restore(rig)
    assert rig.service.counts == {"python_executions": 0, "model_tests": 0}
    assert rig.robot.calls == [] and rig.store.final_selected_ref is None
    assert not (rig.root / "child/g03-exact-continuation-restored.json").exists()


def copy_history(folder):
    for glob in ("service/requests/*/*.json", "service/allowance-events/*.json", "runs/counters-*.json"):
        for p in OLD.glob(glob):
            target = folder / p.relative_to(OLD)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
    return folder


def test_actual_five_requests_three_events_fourteen_increments_are_derived_from_zero():
    helper = staged("g03_exact_continuation")
    entries, cached, _ = cached_real_history()
    assert set(entries) == helper.REQUEST_IDS and len(cached) == 5
    assert helper._accounting(OLD, entries) == (helper.COUNTS, helper.COUNTERS, 14)
    row = entries["g03-test-02"]["receipt"]["result"]
    assert entries["g03-test-02"]["receipt"]["ok"] is True
    assert row["comparable"] is False and row["status"] == "pose_uncomparable" and row["goal_met"] is False


@pytest.mark.parametrize("fault", ["event_gap", "counter_gap", "refund", "wrong_increment", "duplicate_request", "missing_stop", "missing_receipt", "unfinished_receipt", "changed_body", "wrong_goal", "wrong_count", "counter_boolean"])
def test_copied_actual_history_rejects_omission_changed_bodies_refunds_and_counter_changes(tmp_path, fault):
    helper = staged("g03_exact_continuation")
    parent = copy_history(tmp_path / "history")
    if fault == "event_gap": (parent / "service/allowance-events/0002.json").unlink()
    elif fault == "counter_gap": (parent / "runs/counters-0014.json").unlink()
    elif fault == "duplicate_request": shutil.copytree(parent / "service/requests/g03-a1", parent / "service/requests/unapproved-duplicate")
    elif fault == "missing_stop": shutil.rmtree(parent / "service/requests/g03-stop-unknown-02")
    elif fault == "missing_receipt": (parent / "service/requests/g03-stop-unknown-02/result.json").unlink()
    elif fault == "unfinished_receipt": (parent / "service/requests/g03-stop-unknown-02/result.json").write_text(json.dumps({"ok": False, "status": "in_progress_no_replay"}))
    elif fault == "changed_body":
        p = parent / "service/requests/g03-a1/started.json"; data = read(p); data["request"]["arguments"]["code"] += "\nCHANGED=True"; p.write_text(json.dumps(data))
    else:
        p = parent / ("runs/counters-0014.json" if fault in {"wrong_increment", "counter_boolean"} else "service/allowance-events/0003.json")
        data = read(p)
        if fault == "refund": data["refund_allowed"] = True
        elif fault == "wrong_goal": data["goal_id"] = "G02"
        elif fault == "wrong_count": data["counts"]["model_tests"] = 1
        elif fault == "wrong_increment": data["joint_commands"] -= 5
        else: data["runs"] = True
        p.write_text(json.dumps(data))
    with pytest.raises((ValueError, FileNotFoundError)):
        entries, _ = helper._requests(parent)
        helper._accounting(parent, entries)


def real_history_config():
    helper = staged("g03_exact_continuation")
    config = read(ROOT / helper.PARENT_CONFIG)
    config["project_root"] = str(ROOT)
    closure = read(INCIDENT / "closure-and-preservation.json")
    config["recovery"] = {key: deepcopy(closure[key]) for key in ("parent_config_ref", "parent_ready_ref", "parent_inventory_ref", "parent_source_archive_ref", "parent_exit_lock_ref", "current_control_reconciliation_ref")}
    config["recovery"].update(parent_claim_ref=reference(ROOT / "logs/astra-goal-experiments/claims" / (helper.EXPERIMENT + ".json")), parent_startup_acceptance_ref=reference(ROOT / helper.PARENT_STARTUP_ACCEPTANCE))
    return config


def test_actual_entire_677_file_41_source_parent_and_consumed_ordinary_startup_authenticate():
    helper = staged("g03_exact_continuation")
    config = real_history_config()
    old, state = helper._history(config)
    inventory = read_reference(config["recovery"]["parent_inventory_ref"])
    archive = read_reference(config["recovery"]["parent_source_archive_ref"])
    assert inventory["file_count"] == len(inventory["files"]) == 677
    assert archive["source_count"] == len(archive["files"]) == 41
    assert state["counts"] == helper.COUNTS and state["counters"] == helper.COUNTERS and state["counter_sequence"] == 14
    assert len(state["requests"]) == 5 and len(state["results"]) == 2 and len(state["candidates"]) == 1
    assert state["reload_sequence"] == 1
    assert state["incoming_weight_version_ref"]["sha256"] == helper.INCOMING_SHA256
    assert state["selected_weight_version_ref"]["sha256"] == helper.SELECTED_SNAPSHOT_SHA256
    assert state["results"][0]["model_completed"] is True and state["results"][0]["goal_met"] is False
    assert state["results"][1]["comparable"] is False and state["results"][1]["final_view_refs"] == []
    incoming = {t["name"]: t for t in state["incoming_weight_snapshot"]["tensors"]}
    current = {t["name"]: t for t in state["selected_weight_snapshot"]["tensors"]}
    assert len(current) == 5 and sum(current[n]["effective_tensor_sha256"] != incoming[n]["effective_tensor_sha256"] for n in current) == 1
    assert read_reference(config["recovery"]["parent_claim_ref"])["no_refill"] is True


@pytest.mark.parametrize("fault", ["missing", "unbound", "not_approved", "wrong_kind", "wrong_authority", "changed_sources", "changed_guard", "new_headroom", "new_cap", "boolean", "missing_acceptance", "wrong_research", "wrong_numerical_ref"])
def test_unresolved_or_substituted_repair_fails_before_history_claim_lock_or_model(tmp_path, monkeypatch, fault):
    helper = staged("g03_exact_continuation")
    config, repair = synthetic_repair(tmp_path)
    if fault == "missing": config.pop("approved_physics_repair_ref")
    elif fault == "unbound": config["approved_physics_repair_ref"] = {"path": "UNBOUND", "sha256": "UNBOUND"}
    else:
        if fault == "not_approved": repair["approved"] = False
        elif fault == "wrong_kind": repair["kind"] = "G02_policy"
        elif fault == "wrong_authority": repair["source"] = "inferred_research_recommendation"
        elif fault == "changed_sources": repair["source_hashes"] = {"different": "unaccepted"}
        elif fault == "changed_guard": repair["guard_tolerance_radians_per_second"] = .01
        elif fault == "new_headroom": repair["native_headroom_radians_per_second"] = 1e-6
        elif fault == "new_cap": repair["configured_max_radians_per_second"] = .099
        elif fault == "boolean": repair["native_headroom_radians_per_second"] = False
        elif fault == "missing_acceptance": repair["source_cpu_acceptance_ref"] = {"path": "missing", "sha256": "0" * 64}
        elif fault == "wrong_research": repair["research_plan_ref"] = repair["source_cpu_acceptance_ref"]
        else: repair["numerical_policy_ref"] = repair["source_cpu_acceptance_ref"]
        config["approved_physics_repair_ref"] = write(tmp_path / "BAD-SYNTHETIC-repair.json", repair)
    with patch.object(helper, "_history", side_effect=AssertionError("Unresolved repair reached history")):
        with pytest.raises((ValueError, FileNotFoundError)):
            helper.verify_g03_exact_continuation(config, process_fn=lambda _: None, listeners_fn=lambda _: [])


def physics_fixture(tmp_path):
    f = second.policy_fixture(tmp_path / "numeric", tolerance=1e-6)
    config, repair = synthetic_repair(tmp_path / "repair")
    root = "/World/Robot"
    policy = {"kind": "tgs_external_forces_every_iteration_v1", "status": "verified", "enabled": True,
        "solver_type": "TGS", "scene_path": f.state["solver_order_policy"]["scene_path"],
        "attribute": "physxScene:enableExternalForcesEveryIteration", "initial_composed_value": False,
        **dict.fromkeys(["requested_value", "authored_value", "readback_value", "session_layer_override", "applied_before_first_reset", "condition_changed", "unchanged_settings_verified"], True),
        "native_cpp_flag_readback_verified": False, "last_failure": None,
        "readback_source": "USD composed PhysxSceneAPI boolean attribute; not a native C++ scene-flag getter",
        "gpu_dynamics_enabled": False, "gpu_dynamics_readback_source": "USD composed PhysxSceneAPI enableGPUDynamics attribute",
        "articulation_roots": [root], "articulation_root_count": 1,
        "position_solver_iterations": {root: 32}, "velocity_solver_iterations": {root: 4},
        "solver_iterations_readback_source": "USD composed PhysxArticulationAPI attributes; not native solver getters",
        "scene_iteration_clamps": {"minPositionIterationCount": 1, "maxPositionIterationCount": 255, "minVelocityIterationCount": 0, "maxVelocityIterationCount": 255},
        "physics_dt_seconds": 1 / 60, "physics_dt_readback_source": "World.get_physics_dt configuration getter"}
    f.state.update(robot_prim=root, cameras=["front", "wrist"], tgs_velocity_policy=deepcopy(policy))
    f.runtime["simulation"].update(tgs_velocity_policy=deepcopy(policy), physics_dt_seconds=1 / 60)
    f.helper, f.repair, f.config = staged("g03_exact_continuation"), repair, config
    f.policy = f.state["tgs_velocity_policy"]
    return f


def test_synthetic_new_tgs_policy_preserves_the_existing_numeric_contract(tmp_path):
    f = physics_fixture(tmp_path)
    f.runtime["simulation"]["solver_order_policy"]["verification_boundary"] = "after_camera_initialization"
    f.helper._physics(f.state, f.runtime, f.repair)
    assert f.state["physical_speed_policy"]["native_readback_limits"]["wrist_roll"] == float(np.float32(.1)) - float(np.spacing(np.float32(.1)))


@pytest.mark.parametrize("fault", ["missing_flag", "flag_false", "already_true", "not_changed", "PGS", "native_claim", "wrong_scene", "no_session", "wrong_gpu_type", "second_robot", "wrong_robot", "dt", "runtime_dt", "runtime_flag", "missing_map", "float_iterations", "position99", "velocity99", "readback_source", "clamp_type", "empty_clamps", "missing_clamp", "extra_clamp", "clamp_negative", "clamp_over_sdk", "clamp_position_zero", "clamp_position_order", "clamp_velocity_order", "solver_false", "guard", "native_speed"])
def test_actual_state_runtime_flags_settings_and_numeric_policy_must_agree(tmp_path, fault):
    f = physics_fixture(tmp_path)
    if fault == "missing_flag": f.state.pop("tgs_velocity_policy")
    elif fault == "flag_false": f.policy["readback_value"] = False
    elif fault == "already_true": f.policy["initial_composed_value"] = True
    elif fault == "not_changed": f.policy["condition_changed"] = False
    elif fault == "PGS": f.policy["solver_type"] = "PGS"
    elif fault == "native_claim": f.policy["native_cpp_flag_readback_verified"] = True
    elif fault == "wrong_scene": f.policy["scene_path"] = "/OtherScene"
    elif fault == "no_session": f.policy["session_layer_override"] = False
    elif fault == "wrong_gpu_type": f.policy["gpu_dynamics_enabled"] = 0
    elif fault == "second_robot": f.policy["articulation_roots"].append("/World/Other"); f.policy["articulation_root_count"] = 2
    elif fault == "wrong_robot": f.policy["articulation_roots"] = ["/World/Other"]
    elif fault == "dt": f.policy["physics_dt_seconds"] = 1 / 120
    elif fault == "runtime_dt": f.runtime["simulation"]["physics_dt_seconds"] = 1 / 120
    elif fault == "runtime_flag": f.runtime["simulation"]["tgs_velocity_policy"]["readback_value"] = False
    elif fault == "missing_map": f.policy["position_solver_iterations"] = {}
    elif fault == "float_iterations": f.policy["position_solver_iterations"]["/World/Robot"] = 32.
    elif fault == "position99": f.policy["position_solver_iterations"]["/World/Robot"] = 99
    elif fault == "velocity99": f.policy["velocity_solver_iterations"]["/World/Robot"] = 99
    elif fault == "readback_source": f.policy["readback_source"] = "native solver verified"
    elif fault == "clamp_type": f.policy["scene_iteration_clamps"]["maxPositionIterationCount"] = True
    elif fault == "empty_clamps": f.policy["scene_iteration_clamps"] = {}
    elif fault == "missing_clamp": f.policy["scene_iteration_clamps"].pop("maxPositionIterationCount")
    elif fault == "extra_clamp": f.policy["scene_iteration_clamps"]["unrecognizedClamp"] = 1
    elif fault == "clamp_negative": f.policy["scene_iteration_clamps"]["minVelocityIterationCount"] = -1
    elif fault == "clamp_over_sdk": f.policy["scene_iteration_clamps"]["maxVelocityIterationCount"] = 256
    elif fault == "clamp_position_zero": f.policy["scene_iteration_clamps"]["minPositionIterationCount"] = 0
    elif fault == "clamp_position_order": f.policy["scene_iteration_clamps"].update(minPositionIterationCount=50, maxPositionIterationCount=40)
    elif fault == "clamp_velocity_order": f.policy["scene_iteration_clamps"].update(minVelocityIterationCount=50, maxVelocityIterationCount=40)
    elif fault == "solver_false": f.state["solver_order_policy"]["readback_value"] = False
    elif fault == "guard": f.state["physical_speed_policy"]["guard_limit_radians_per_second"] = .2
    else: f.state["physical_speed_policy"]["native_readback_limits"]["wrist_roll"] = .2
    if fault != "runtime_flag": f.runtime["simulation"]["tgs_velocity_policy"] = deepcopy(f.state.get("tgs_velocity_policy"))
    with pytest.raises(ValueError): f.helper._physics(f.state, f.runtime, f.repair)


def save_preflight(f):
    p, report = f.first.folder, f.first.report
    before = deepcopy(f.state)
    before["solver_order_policy"]["verification_boundary"] = "after_camera_initialization"
    (p / report["starting_state_raw_ref"]).write_text(json.dumps(before))
    (p / report["ending_state_raw_ref"]).write_text(json.dumps(f.state))
    (p / report["raw_refs"][1]["response_raw_ref"]).write_text(json.dumps(f.runtime))
    f.files = [{"relative_path": q.relative_to(p).as_posix(), "ref": reference(q)} for q in p.rglob("*") if q.is_file()]
    return f


def test_six_get_inventory_and_attachment_allow_only_old_observational_boundary_change(tmp_path):
    f = save_preflight(physics_fixture(tmp_path))
    f.helper._preflight(tmp_path, f.first.report_ref, f.state, f.first.pid, f.repair, f.files)
    f.config.update(simulator={"worker": {"pid": f.first.pid}}, _g03_exact_continuation_state={"approved_physics_repair": f.repair, "reconciled_state": f.state})
    f.helper.verify_g03_exact_attachment(f.config, {"preflight_report": f.first.report_ref})


@pytest.mark.parametrize("fault", ["body", "route", "escape", "pose", "new_dynamic_bypass", "new_flag", "runtime_worker", "runtime_backend", "extra_file", "response_bytes", "state_bracket"])
def test_six_get_preflight_rejects_every_other_mutation_or_raw_evidence_change(tmp_path, fault):
    f = save_preflight(physics_fixture(tmp_path))
    p, report, ref, files = f.first.folder, deepcopy(f.first.report), f.first.report_ref, f.files
    if fault == "body": (p / report["raw_refs"][0]["request_raw_ref"]).write_text('{"reset":true}'); files = None
    elif fault in {"route", "escape", "state_bracket"}:
        if fault == "route": report["raw_refs"][3]["path"] = "/v1/commands"
        elif fault == "escape": report["raw_refs"][3]["response_raw_ref"] = "../outside.json"
        else: report["starting_state_raw_ref"] = report["raw_refs"][-1]["response_raw_ref"]
        (p / "report.json").write_text(json.dumps(report)); ref = reference(p / "report.json"); files = None
    elif fault in {"pose", "new_dynamic_bypass", "new_flag"}:
        state = read(p / report["ending_state_raw_ref"])
        if fault == "pose": state["joints"][0]["position"] += .1
        elif fault == "new_flag": state["tgs_velocity_policy"]["readback_value"] = False
        else: state["tgs_velocity_policy"]["verification_boundary"] = "DO_NOT_IGNORE_NEW_POLICY_FIELD"
        (p / report["ending_state_raw_ref"]).write_text(json.dumps(state)); files = None
    elif fault in {"runtime_worker", "runtime_backend"}:
        runtime = deepcopy(f.runtime)
        if fault == "runtime_worker": runtime["process"]["pid"] += 1
        else: runtime["backend"] = "mock"
        (p / report["raw_refs"][1]["response_raw_ref"]).write_text(json.dumps(runtime)); files = None
    elif fault == "extra_file": (p / "unlisted.png").write_bytes(b"unlisted")
    else: (p / report["raw_refs"][2]["response_raw_ref"]).write_text('{"tampered":true}')
    with pytest.raises(ValueError): f.helper._preflight(tmp_path, ref, f.state, f.first.pid, f.repair, files)


def transition_fixture(tmp_path):
    f = save_preflight(physics_fixture(tmp_path / "physics"))
    helper = f.helper
    sim = {"worker": {"pid": f.first.pid, "native_creation": "SYNTHETIC_NEW", "port": 8766},
           "api": {"pid": 222, "native_creation": "SYNTHETIC_RETAINED", "port": 8765}, "api_origin": "http://127.0.0.1:8765"}
    old = deepcopy(sim); old["worker"].update(pid=111, native_creation="SYNTHETIC_OLD")
    before_ref, after_ref = write(tmp_path / "control/before.json", f.state), write(tmp_path / "control/after.json", f.state)
    recording = write(tmp_path / "control/recording.json", {"status": "idle"})
    acquire = write(tmp_path / "control/acquire.json", {"lease_id": "SYNTHETIC_CPU_ONLY"})
    release = write(tmp_path / "control/release.json", {"released": True})
    control = {"simulator": sim, "current_control_acquired_once": True, "current_control_release_confirmed": True,
               "unchanged_paused_state": True, "recording_idle": True, "motor_reset_step_requests": 0, "qwen_requests": 0,
               "before_state": f.state, "after_state": f.state, "before_state_ref": before_ref,
               "after_state_ref": after_ref, "recording_ref": recording, "response_refs": [acquire, release]}
    control_ref = write(tmp_path / "control.json", control)
    stopped = write(tmp_path / helper.PARENT / "runner-stopped.json", {"SYNTHETIC_CPU_FIXTURE": True})
    old_control = write(tmp_path / "old-control.json", {"SYNTHETIC_CPU_FIXTURE": True})
    spec = write(tmp_path / "spec.json", {"robot_prim": "/World/Robot", "cameras": {"front": "/Camera/front", "wrist": "/Camera/wrist"}})
    config = deepcopy(f.config)
    config.update(project_root=str(tmp_path), simulator=sim, environment_spec=spec,
                  scene=write(tmp_path / "scene.json", {"SYNTHETIC_CPU_FIXTURE": True}),
                  movement_policy_ref=write(tmp_path / "movement.json", f.state["motion_policy"]))
    runtime = write(tmp_path / "runtime.json", f.runtime)
    launch = write(tmp_path / "launch.json", {"simulator": sim, "max_joint_speed": .1,
                   "worker_launch_count": 1, "no_explicit_robot_motion": True,
                   "approved_physics_repair_ref": config["approved_physics_repair_ref"]})
    transition = {"kind": helper.TRANSITION_KIND, "old_simulator": old, "new_simulator": sim,
        **{key: config[key] for key in ("environment_spec", "scene", "movement_policy_ref", "source_hashes", "approved_physics_repair_ref")},
        "robot_prim": "/World/Robot", "cameras": read_reference(spec)["cameras"],
        "old_runner_stopped_ref": stopped, "old_control_reconciliation_ref": old_control,
        "new_control_reconciliation_ref": control_ref, "new_runtime_ref": runtime, "new_simulator_receipt_ref": launch,
        "new_preflight_ref": f.first.report_ref, "new_preflight_files": f.files,
        "old_simulator_shutdown": {"worker": {"identity": {"pid": 111, "native_creation": "SYNTHETIC_OLD"}, "exact_process_absent": True}},
        **dict.fromkeys(["user_authorized", "no_explicit_robot_motion_during_transition", "old_partial_run_stays_uncomparable", "next_reset_is_normal_counted_rollout", "root_usd_unchanged"], True)}
    recovery = {"simulation_transition_ref": write(tmp_path / "transition.json", transition), "current_control_reconciliation_ref": old_control}
    config["recovery"] = recovery
    return SimpleNamespace(helper=helper, f=f, config=config, old={"simulator": old}, transition=transition,
                           control=control, repair=f.repair, root=tmp_path)


def test_synthetic_transition_replaces_only_exact_old_worker_keeps_api_and_partial_unknown(tmp_path):
    t = transition_fixture(tmp_path)
    result = t.helper._transition(t.config, t.old, {}, t.repair, lambda _: None)
    assert result == t.f.state and t.transition["old_partial_run_stays_uncomparable"] is True
    # An unrelated process reusing the old PID is not the old worker.
    assert t.helper._transition(t.config, t.old, {}, t.repair, lambda _: {"creation_time": "UNRELATED_REUSED_PID"}) == result


@pytest.mark.parametrize("fault", ["wrong_repair", "old_alive", "same_worker", "changed_api", "unknown_relabel", "root_usd_changed", "two_launches", "wrong_cap", "release_unconfirmed", "motion", "recording", "runtime_backend", "runtime_worker", "preflight_tamper", "old_identity", "missing_shutdown"])
def test_transition_rejects_unaccepted_repairs_process_control_backend_and_preflight_changes(tmp_path, fault):
    t = transition_fixture(tmp_path)
    process_fn = lambda _: None
    if fault == "wrong_repair": t.transition["approved_physics_repair_ref"] = {"path": "unapproved", "sha256": "0" * 64}
    elif fault == "old_alive": process_fn = lambda _: {"creation_time": "SYNTHETIC_OLD"}
    elif fault == "same_worker": t.config["simulator"]["worker"] = deepcopy(t.old["simulator"]["worker"]); t.transition["new_simulator"] = deepcopy(t.config["simulator"])
    elif fault == "changed_api": t.config["simulator"]["api"]["pid"] += 1; t.transition["new_simulator"] = deepcopy(t.config["simulator"])
    elif fault == "unknown_relabel": t.transition["old_partial_run_stays_uncomparable"] = False
    elif fault == "root_usd_changed": t.transition["root_usd_unchanged"] = False
    elif fault in {"two_launches", "wrong_cap"}:
        launch = read_reference(t.transition["new_simulator_receipt_ref"])
        launch["worker_launch_count" if fault == "two_launches" else "max_joint_speed"] = 2
        t.transition["new_simulator_receipt_ref"] = write(tmp_path / "bad-launch.json", launch)
    elif fault in {"release_unconfirmed", "motion", "recording"}:
        control = deepcopy(t.control)
        if fault == "release_unconfirmed": control["current_control_release_confirmed"] = False
        elif fault == "motion": control["motor_reset_step_requests"] = 1
        else: control["recording_idle"] = False
        t.transition["new_control_reconciliation_ref"] = write(tmp_path / "bad-control.json", control)
    elif fault in {"runtime_backend", "runtime_worker"}:
        runtime = read_reference(t.transition["new_runtime_ref"])
        if fault == "runtime_backend": runtime["backend"] = "mock"
        else: runtime["process"]["pid"] += 1
        t.transition["new_runtime_ref"] = write(tmp_path / "bad-runtime.json", runtime)
    elif fault == "preflight_tamper": (t.f.first.folder / t.f.first.report["raw_refs"][2]["response_raw_ref"]).write_text('{"tamper":true}')
    elif fault == "old_identity": t.transition["old_simulator_shutdown"]["worker"]["identity"]["native_creation"] = "wrong"
    else: t.transition["old_simulator_shutdown"] = {}
    t.config["recovery"]["simulation_transition_ref"] = write(tmp_path / "bad-transition.json", t.transition)
    with pytest.raises((ValueError, KeyError)): t.helper._transition(t.config, t.old, {}, t.repair, process_fn)


def test_entire_real_closed_chain_with_future_approval_transition_and_processes_explicitly_synthetic(monkeypatch):
    helper = staged("g03_exact_continuation")
    config = real_history_config()
    config.update(output_directory=str(ROOT / helper.OUTPUT), starting_version="baseline")
    config["simulator"]["worker"] = {"pid": 987654, "native_creation": "SYNTHETIC_CPU_NEW_WORKER", "port": 8766}
    sdk = ROOT.parent / "headless-isaac-sim-api"
    config["source_hashes"].update({"src/astra_loop/g03_exact_continuation.py": file_hash(STAGE / "g03_exact_continuation.py"),
        "src/astra_loop/goal_runner.py": file_hash(STAGE / "goal_runner.py"),
        str(sdk / "worker/tgs_velocity_policy.py"): "SYNTHETIC_FUTURE_SOURCE_PIN"})
    config["approved_physics_repair_ref"] = {"path": "SYNTHETIC_FUTURE_CALLBACK_ONLY", "sha256": "UNBOUND"}
    config["recovery"].update(kind=helper.KIND, attempt_id=helper.ATTEMPT, parent_experiment_id=helper.EXPERIMENT,
        parent_output_directory=str(ROOT / helper.PARENT), parent_closure_ref=reference(INCIDENT / "closure-and-preservation.json"),
        restore_counts=deepcopy(helper.COUNTS), restore_counters=deepcopy(helper.COUNTERS), counter_sequence=14,
        selected_version=helper.SELECTED, simulation_transition_ref={"path": "SYNTHETIC_FUTURE_CALLBACK_ONLY", "sha256": "UNBOUND"})
    synthetic = {"SYNTHETIC_CPU_CALLBACK_ONLY": True}
    monkeypatch.setattr(helper, "_approved_repair", lambda _: synthetic)
    monkeypatch.setattr(helper, "_transition", lambda *args: deepcopy(read(OLD / "service/stop-summary.json")["results"][-1]["final_state"]))
    processes = {p["pid"]: {"creation_time": p["native_creation"]} for p in config["simulator"].values() if isinstance(p, dict)}
    listeners = {p["port"]: [{"pid": p["pid"], "creation_time": p["native_creation"], "address": "127.0.0.1"}]
                 for p in config["simulator"].values() if isinstance(p, dict)}
    state = helper.verify_g03_exact_continuation(config, process_fn=lambda pid: processes.get(pid), listeners_fn=lambda port: listeners.get(port, []))
    assert state["counts"] == helper.COUNTS and state["counter_sequence"] == 14
    assert len(state["requests"]) == 5 and state["results"][1]["comparable"] is False
    assert state["incoming_weight_version_ref"]["sha256"] == helper.INCOMING_SHA256
    assert state["selected_weight_version_ref"]["sha256"] == helper.SELECTED_SNAPSHOT_SHA256


@pytest.mark.parametrize("fault", ["refund", "wrong_experiment", "wrong_goal", "reasoning_off", "wrong_incoming", "wrong_predecessor", "wrong_attempt", "wrong_kind", "output_fork", "existing_claim", "existing_output"])
def test_fixed_metadata_and_one_use_claim_reject_forks_before_parent_work(tmp_path, monkeypatch, fault):
    helper = staged("g03_exact_continuation")
    config = read(ROOT / helper.PARENT_CONFIG)
    config.update(project_root=str(tmp_path), output_directory=str(tmp_path / helper.OUTPUT),
                  recovery={"kind": helper.KIND, "attempt_id": helper.ATTEMPT, "parent_experiment_id": helper.EXPERIMENT,
                            "parent_output_directory": str(tmp_path / helper.PARENT)})
    if fault == "refund": config["allowances"]["model_tests"] = 51
    elif fault == "wrong_experiment": config["experiment_id"] = "fork"
    elif fault == "wrong_goal": config["goal"]["case_id"] = "G02"
    elif fault == "reasoning_off": config["reasoning_enabled"] = False
    elif fault == "wrong_incoming": config["incoming_weight_version_ref"]["sha256"] = "0" * 64
    elif fault == "wrong_predecessor": config["predecessor_final_judgment_ref"]["sha256"] = "0" * 64
    elif fault == "wrong_attempt": config["recovery"]["attempt_id"] = "fork"
    elif fault == "wrong_kind": config["recovery"]["kind"] = "G02_unrelated"
    elif fault == "output_fork": config["output_directory"] += "-fork"
    elif fault == "existing_claim": write(helper.continuation_claim_path(config), {"already_consumed": True})
    else: Path(config["output_directory"]).mkdir(parents=True)
    monkeypatch.setattr(helper, "_approved_repair", lambda _: {"SYNTHETIC_CALLBACK_ONLY": True})
    with patch.object(helper, "_history", side_effect=AssertionError("Bad fixed identity reached history")):
        with pytest.raises((ValueError, FileExistsError)):
            helper.verify_g03_exact_continuation(config, process_fn=lambda _: None, listeners_fn=lambda _: [])


def test_runner_dispatch_cannot_reach_claim_lock_attach_or_model_with_unresolved_repair(tmp_path, monkeypatch):
    goal = staged("goal_runner")
    config = {"project_root": str(tmp_path), "config_sha256": "SYNTHETIC", "source_hashes": {},
              "experiment_id": "large-G03-20261116-01", "recovery": {"kind": goal.G03_EXACT_CONTINUATION_KIND}}
    ready = {"schema_version": 1, "status": goal.READY_STATUS, "experiment_id": config["experiment_id"],
             "config_sha256": config["config_sha256"], "source_hashes": {}}
    ready_ref = write(tmp_path / "SYNTHETIC-root-ready.json", ready)
    monkeypatch.setattr(goal, "_verify_pins", lambda _: {"SYNTHETIC_PIN_CHECK_ALREADY_COMPLETE": True})
    with pytest.raises(ValueError, match="accepted physical repair"):
        goal.verify_startup(config, ready_ref["path"], ready_ref["sha256"])
    assert not (tmp_path / "logs").exists()


def test_real_pin_gate_preserves_legacy_rejection_and_accepts_only_explicit_continuation_kinds(tmp_path, monkeypatch):
    from tests import test_astra_goal_runner as retained
    goal = staged("goal_runner")
    monkeypatch.setattr(retained, "goal", goal)
    fixture = retained.Startup(tmp_path / "startup")
    fixture.config.update(incoming_weight_version_ref=write(tmp_path / "incoming.json", {"CPU_FIXTURE": True}),
                          predecessor_final_judgment_ref=write(tmp_path / "predecessor.json", {"CPU_FIXTURE": True}))
    for kind in ("unknown-generic-resume", goal.KNOWN_GOAL_CONTINUATION_KIND, goal.TURN_CANCEL_UPGRADE_KIND):
        fixture.config["recovery"] = {"kind": kind}
        fixture.repin()
        with pytest.raises(ValueError, match="first-goal exact recovery"):
            goal._verify_pins(goal.read_config(fixture.config_path))
    for kind in (goal.G03_EXACT_CONTINUATION_KIND, goal.G02_SECOND_CONTINUATION_KIND, goal.G02_EXACT_CONTINUATION_KIND):
        fixture.config["recovery"] = {"kind": kind}
        fixture.repin()
        assert goal._verify_pins(goal.read_config(fixture.config_path)) == fixture.spec


@pytest.mark.parametrize("fault", ["changed_immutable", "missing_old", "missing_new", "extra"])
def test_only_exact_continuation_and_accepted_physics_sources_can_change(tmp_path, fault):
    helper = staged("g03_exact_continuation")
    sdk = tmp_path.parent / "headless-isaac-sim-api"
    old = {"source_hashes": {"src/astra_loop/goal_runner.py": "old-runner", "src/astra_loop/g02_second_continuation.py": "fixed-helper",
            str(sdk / "worker/run_worker.py"): "old-worker", str(sdk / "scripts/start-worker.ps1"): "old-launcher"}}
    config = {"source_hashes": {**old["source_hashes"], "src/astra_loop/goal_runner.py": "new-runner",
            "src/astra_loop/g03_exact_continuation.py": "new-helper", str(sdk / "worker/tgs_velocity_policy.py"): "new-flag"}}
    helper._source_changes(tmp_path, config, old)
    if fault == "changed_immutable": config["source_hashes"]["src/astra_loop/g02_second_continuation.py"] = "changed"
    elif fault == "missing_old": config["source_hashes"].pop("src/astra_loop/g02_second_continuation.py")
    elif fault == "missing_new": config["source_hashes"].pop("src/astra_loop/g03_exact_continuation.py")
    else: config["source_hashes"]["src/astra_loop/unrelated.py"] = "unaccepted"
    with pytest.raises(ValueError): helper._source_changes(tmp_path, config, old)


def test_bit_identical_candidate_blob_cannot_claim_an_unapproved_origin(rig):
    tensors = deepcopy(rig.state["candidates"][0]["record"]["tensors"])
    expected_folder = rig.parent_manager.directory / "tensor-blobs"
    assert rig.helper.shared._tensor_map(rig.root, tensors, rig.manager.allowed, expected_folder)
    original = Path(tensors[0]["blob_ref"]["path"])
    outside = rig.root / "bit-identical-wrong-origin.npy"
    shutil.copyfile(original, outside)
    tensors[0]["blob_ref"] = reference(outside)
    assert tensors[0]["blob_ref"]["sha256"] == reference(original)["sha256"]
    with pytest.raises(ValueError): rig.helper.shared._tensor_map(rig.root, tensors, rig.manager.allowed, expected_folder)


@pytest.mark.parametrize("fault", ["changed", "missing", "extra", "escape", "duplicate"])
def test_parent_inventory_remains_exhaustive_with_no_added_or_changed_history(tmp_path, fault):
    helper = staged("g03_exact_continuation")
    parent = tmp_path / "parent"
    write(parent / "one.json", {"original": 1})
    write(parent / "two.json", {"original": 2})
    inventory = {"root": str(parent), "files": [{"relative_path": p.name, "ref": reference(p)} for p in sorted(parent.iterdir())]}
    if fault == "changed": (parent / "one.json").write_text('{"changed":1}')
    elif fault == "missing": (parent / "one.json").unlink()
    elif fault == "extra": write(parent / "unlisted.json", {})
    elif fault == "escape": inventory["files"].append({"relative_path": "../outside.json", "ref": write(tmp_path / "outside.json", {})})
    else: inventory["files"].append(deepcopy(inventory["files"][0]))
    inventory_ref = write(tmp_path / "inventory.json", inventory)
    with pytest.raises((ValueError, FileNotFoundError)): helper.shared._inventory(tmp_path, parent, inventory_ref)


@pytest.mark.parametrize("fault", ["missing_source", "duplicate", "wrong_old_hash", "wrong_config", "archive_escape", "changed_bytes"])
def test_source_archive_authenticates_exact_old_source_keyset_hashes_and_origins(tmp_path, fault):
    helper = staged("g03_exact_continuation")
    old_ref = write(tmp_path / "old-config.json", {"CPU_ONLY": True})
    folder = tmp_path / "archive"
    source_ref = write(folder / "source-archive/one.json", {"cpu_source": True})
    old = {"source_hashes": {"src/astra_loop/old.py": source_ref["sha256"]}}
    archive = {"configuration_ref": old_ref, "source_count": 1,
               "files": [{"source": "src/astra_loop/old.py", "expected_sha256": source_ref["sha256"], "archived_ref": source_ref}]}
    if fault == "missing_source": archive["files"] = []
    elif fault == "duplicate": archive["files"].append(deepcopy(archive["files"][0]))
    elif fault == "wrong_old_hash": archive["files"][0]["expected_sha256"] = "0" * 64
    elif fault == "wrong_config": archive["configuration_ref"] = source_ref
    elif fault == "archive_escape":
        p = tmp_path / "same-bytes-outside.json"; shutil.copyfile(source_ref["path"], p); archive["files"][0]["archived_ref"] = reference(p)
    else: Path(source_ref["path"]).write_text('{"tampered":true}')
    archive_ref = write(folder / "source-archive.json", archive)
    with pytest.raises(ValueError): helper._source_archive(tmp_path, archive_ref, old, old_ref)


@pytest.mark.parametrize("fault", ["comparable", "model_completed", "end_status", "goal_met", "final_views", "diagnostic_wrapper"])
def test_actual_unknown_row_cannot_be_relabelled_even_in_reauthenticated_memory(monkeypatch, fault):
    helper = staged("g03_exact_continuation")
    original_read = helper._read
    summary = read(OLD / "service/stop-summary.json")
    row = summary["results"][1]
    if fault == "comparable": row["comparable"] = True
    elif fault == "model_completed": row["model_completed"] = True
    elif fault == "end_status": row["end_status"] = "model_stopped"
    elif fault == "goal_met": row["goal_met"] = True
    elif fault == "final_views": row["final_view_refs"] = [{"fabricated": True}]
    else: row["diagnostic"] = {"fabricated": True}
    monkeypatch.setattr(helper, "_read", lambda path: deepcopy(summary) if Path(path).resolve() == (OLD / "service/stop-summary.json").resolve() else original_read(path))
    with pytest.raises(ValueError): helper._history(real_history_config())


RETAINED = [
    ("test_astra_text_scope_versions", "TextScopeVersionTests", name) for name in (
        "test_attention_norm_convolution_and_lora_edit_in_native_dtypes_without_new_model",
        "test_every_actual_text_block_is_editable_but_protected_families_and_fake25th_block_are_denied",
        "test_wrong_shape_nonfinite_and_protected_mixed_payloads_fail_before_manifest_or_weights",
        "test_complete_goal_overlay_omits_local_edits_but_selecting_baseline_restores_all_native_bits",
        "test_mixed_native_snapshot_roundtrip_is_bit_exact_and_keeps_incoming_edits",
        "test_explicit_reversal_removes_inherited_delta_without_losing_other_inherited_parameters",
        "test_failed_native_application_stays_unverified_and_blocks_following_selection",
        "test_snapshot_write_failure_blocks_further_saves_and_preserves_existing_refs",
        "test_new_tensor_api_is_available_only_inside_counted_analysis_and_cached_without_refill",
        "test_generic_tensor_edit_has_no2048_or_column_count_cap")
] + [
    ("test_astra_stop_priority_and_continuation", "StopPriorityTests", name) for name in (
        "test_stop_movement_wins_both_flags_motors_and_negative_return_without_motor_transport",
        "test_stop_turn_suppresses_motors_and_negative_return_then_next_decision_may_stop_movement",
        "test_all_nine_outputs_must_be_finite_even_when_stop_would_win",
        "test_legacy_conflicting_controls_and_nonstop_negative_return_remain_rejected",
        "test_current_stop_priority_rules_are_injected_into_actual_model_input",
        "test_eos_without_action_marker_stays_nonnatural_and_never_dispatches_motors")
] + [
    ("test_astra_turn_cancel", "TurnCancelTests", name) for name in (
        "test_pre_generation_cancel_preserves_empty_output_and_skips_generator_replay_head",
        "test_mid_generation_cancel_logs_exact_partial_ids_text_reason_without_head_or_replay",
        "test_cancellation_on_marker_wins_and_never_dispatches_a_head_action",
        "test_unchanged_non_cancelled_marker_and_eos_paths_still_complete",
        "test_whole_experiment_and_end_run_signals_keep_their_real_cancel_reason",
        "test_concurrent_cancel_turn_names_active_generation_and_consumes_no_extra_allowance",
        "test_old_cancel_receipt_or_stale_run_id_cannot_cancel_next_generation",
        "test_legacy_runtime_keeps_three_argument_decide_and_refuses_capability_claim")
] + [
    ("test_astra_goal_runner", "GoalRunnerTests", name) for name in (
        "test_counted_analysis_dedup_errors_busy_and_direct_save_admission",
        "test_all300_analysis_executions_are_durable_and_continuation_cannot_refill",
        "test_50_live_rollouts_count_once_each_allow_retakes_and_diagnostics_not_inner_decisions",
        "test_wrong_goal_or_instruction_replacement_and_busy_requests_do_not_consume",
        "test_active_test_blocks_edits_and_busy_analysis_before_counting",
        "test_unknown_flags_block_all_mutations_and_finish_but_allow_counted_diagnosis",
        "test_known_then_unknown_keeps_receipts_counts_and_never_replays_or_promotes",
        "test_unfinished_request_returns_no_replay_without_charge")
] + [
    ("test_astra_goal_lease_repair", "LeaseRepairTests", name) for name in (
        "test_keeper_requires_existing_ownership_and_never_acquires",
        "test_expired_changed_or_failed_renewal_is_sticky_and_never_retries_or_reacquires",
        "test_long_inference_and_rejection_then_real_fixture_motor_keeps_original_lease",
        "test_failed_renewal_during_inference_blocks_the_next_motor_without_retry")
]


def bind_retained(monkeypatch):
    from tests import test_astra_text_scope_versions as text
    from tests import test_astra_stop_priority_and_continuation as stop
    from tests import test_astra_turn_cancel as cancel
    from tests import test_astra_goal_runner as runner
    from tests import test_astra_goal_lease_repair as lease
    monkeypatch.setattr(text, "staged", staged)
    monkeypatch.setattr(stop, "staged", staged)
    monkeypatch.setattr(cancel, "ALIAS", ALIAS)
    monkeypatch.setattr(runner, "goal", staged("goal_runner"))
    monkeypatch.setattr(lease, "goal", staged("goal_runner"))
    for key, module in (("runtime_module", "model_runtime"), ("robot_module", "robot_runtime"),
                        ("goal_module", "goal_runner"), ("head_module", "head_observation"),
                        ("upgrade_module", "turn_cancel_upgrade")):
        monkeypatch.setattr(cancel, key, staged(module))


@pytest.mark.parametrize("module,cls,name", RETAINED, ids=[name for _, _, name in RETAINED])
def test_retained_native_weight_request_stop_cancel_and_lease_checks_use_exact_new_modules(monkeypatch, module, cls, name):
    bind_retained(monkeypatch)
    old = importlib.import_module("tests." + module)
    case = getattr(old, cls)(name)
    result = unittest.TestResult()
    case.run(result)
    assert result.testsRun == 1 and not result.failures and not result.errors and not result.skipped, result.failures + result.errors


@pytest.mark.parametrize("name", [
    "test_original_incoming_current_five_native_tensors_and_one_tensor_application_are_exact_in_place",
    "test_selecting_baseline_and_alternates_restores_incoming_values_without_dropping_inherited_native_tensors",
    "test_preserves_unknown_row_all_receipts_and_next_counted_requests_without_replay_or_refund",
    "test_robot_counter_sequence_resumes_at24_without_old_motion_or_reset",
])
def test_retained_first_g02_restore_uses_new_runner_and_unchanged_current_helper(tmp_path, monkeypatch, name):
    monkeypatch.setattr(support, "staged", staged)
    f = support.rig.__wrapped__(tmp_path, monkeypatch)
    getattr(support, name)(f)
