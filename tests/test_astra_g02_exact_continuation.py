"""Independent CPU checks of the fixed, incoming-weight G02 continuation.

Tiny real Torch tensors exercise the production native weight store/editor.
Historical metadata is read only. Network, model forwards and Isaac are absent.
"""
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from tests.test_astra_text_scope_versions import TextScopeRuntime, PREFIX
from tests.test_astra_goal_runner import FastRobot
from tests.test_astra_loop_robot import fixture_spec
from src.astra_loop.run_logs import canonical, read_reference, reference, write_new_json as _write_new_json


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "milestones/astra-large-goals-20261116/staged-G02-recovery/src/astra_loop"
ALIAS = "src.astra_loop._g02_exact_cpu"
TEMPLATE = ROOT / "milestones/astra-large-goals-20261116/configs/G02-solver-order-repair-v2.template.json"
DOWN = PREFIX + "23.mlp.down_proj.base_layer.weight"
GATE = PREFIX + "23.mlp.gate_proj.weight"
UP = PREFIX + "23.mlp.up_proj.weight"
LORA_A = PREFIX + "23.mlp.down_proj.lora_A.default.weight"
LORA_B = PREFIX + "23.mlp.down_proj.lora_B.default.weight"
NAMES = [DOWN, GATE, UP, LORA_A, LORA_B]


def staged(name):
    if ALIAS not in sys.modules:
        package = ModuleType(ALIAS)
        package.__package__ = ALIAS
        package.__path__ = [str(STAGE), str(ROOT / "src/astra_loop")]
        sys.modules[ALIAS] = package
    return importlib.import_module(ALIAS + "." + name)


def read(path):
    return json.loads(Path(path).read_bytes())


def write_new_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return _write_new_json(path, data)


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def tiny_runtime():
    value = TextScopeRuntime()
    mlp = value.model.backbone.base_model.model.model.language_model.layers[23].mlp
    mlp.gate_proj = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    mlp.up_proj = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    mlp.down_proj.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(4, 2, bias=False, dtype=torch.float32)})
    mlp.down_proj.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 4, bias=False, dtype=torch.float32)})
    with torch.no_grad():
        for parameter in value.model.parameters():
            parameter.fill_(1.)
            parameter.requires_grad_(False)
    value.reasoning_enabled = True
    return value


def history(parent):
    """Real service ledger format; old Python raises if it is ever replayed."""
    helper = staged("g02_exact_continuation")
    bodies = {f"old-analysis-{i}": {"operation": "analysis", "arguments": {"code": "raise AssertionError('OLD PYTHON REPLAYED')"}} for i in range(6)}
    bodies.update({f"old-run-{i}": {"operation": "run", "arguments": {"run_id": run_id, "version_id": version}}
                   for i, (run_id, version) in enumerate(zip(helper.RUN_IDS, ["baseline", "paired-approach-v1", helper.SELECTED]))})
    bodies.update({"old-select-1": {"operation": "select", "arguments": {"id": "paired-approach-v1"}},
                   "old-select-2": {"operation": "select", "arguments": {"id": helper.SELECTED}},
                   "old-cancel": {"operation": "cancel_turn", "arguments": {"run_id": helper.RUN_IDS[1]}},
                   "old-stop": {"operation": "stop", "arguments": {}}})
    entries, cached = {}, {}
    for request_id, body in bodies.items():
        started = {"request_id": request_id, "request": body, "sha256": hashlib.sha256(canonical(body).encode()).hexdigest()}
        receipt = {"ok": True, "result": {"historical_receipt": request_id}}
        directory = parent / "service/requests" / request_id
        write_new_json(directory / "started.json", started)
        write_new_json(directory / "result.json", receipt)
        entries[request_id] = {"started": started, "receipt": receipt}
        cached[request_id] = {"sha256": started["sha256"], "receipt": receipt}
    counts = {"python_executions": 0, "model_tests": 0}
    for sequence, request_id in enumerate([f"old-analysis-{i}" for i in range(6)] + [f"old-run-{i}" for i in range(3)], 1):
        kind = "python_executions" if "analysis" in request_id else "model_tests"
        counts[kind] += 1
        write_new_json(parent / f"service/allowance-events/{sequence:04d}.json", {
            "kind": kind, "request_id": request_id, "experiment_id": helper.EXPERIMENT,
            "goal_id": "G02", "counts": deepcopy(counts), "refund_allowed": False})
    increments = ["runs", "resets", "decisions", "motor_dispatches", "joint_commands", "decisions", "motor_dispatches",
                  "joint_commands", "decisions", "motor_dispatches", "joint_commands", "decisions", "runs", "resets",
                  "decisions", "runs", "resets", "decisions", "motor_dispatches", "joint_commands", "decisions",
                  "motor_dispatches", "joint_commands"]
    counters = dict.fromkeys(helper.COUNTERS, 0)
    for sequence, key in enumerate(increments, 1):
        counters[key] += 6 if key == "joint_commands" else 1
        write_new_json(parent / f"runs/counters-{sequence:04d}.json", counters)
    return bodies, entries, cached


@pytest.fixture(autouse=True)
def cpu_only():
    assert not torch.cuda.is_available() and not torch.cuda.is_initialized(), "CUDA_VISIBLE_DEVICES=-1 is required"
    guards = [patch(target, side_effect=AssertionError("No network or process starts in G02 recovery checks"))
              for target in ("socket.socket", "subprocess.Popen", "subprocess.run")]
    for guard in guards: guard.start()
    try:
        yield
    finally:
        for guard in reversed(guards): guard.stop()
    assert not torch.cuda.is_initialized()


@pytest.fixture
def rig(tmp_path, monkeypatch):
    helper, goal, versions = staged("g02_exact_continuation"), staged("goal_runner"), staged("weight_versions")
    def pair(folder, incoming=None):
        runtime = tiny_runtime()
        manager = goal.GoalCandidateManager(runtime, folder / "candidates", "FULL", analysis_admitted=lambda: True)
        store = versions.WeightVersionStore(runtime, manager, folder / "versions", original_checkpoint=runtime.identity["checkpoint"],
                                            experiment_id=helper.EXPERIMENT, incoming_ref=incoming)
        manager.weight_versions = store
        return runtime, manager, store
    original, im, ins = pair(tmp_path / "predecessor")
    inherited = {name: original.read_weight(name) + np.float32((i + 1) / 8.) for i, name in enumerate(NAMES)}
    im.propose_tensors("predecessor-final", inherited)
    im.apply("predecessor-final")
    incoming_ref = ins.snapshot("final-selected", "predecessor-final", final_selected=True)
    prior, pm, ps = pair(tmp_path / "parent", incoming_ref)
    pm.propose_tensors("paired-approach-v1", {name: prior.read_weight(name) + np.float32(.25) for name in [DOWN, GATE, UP]})
    pm.apply("paired-approach-v1")
    pm.propose_tensors(helper.SELECTED, {DOWN: pm.load_original(DOWN) + np.float32(.5)})
    pm.apply(helper.SELECTED)
    selected_ref = ps.snapshot("run-g02-trial-03", helper.SELECTED, run_id="g02-trial-03")
    snapshot = read_reference(selected_ref)
    current, manager, store = pair(tmp_path / "child", incoming_ref)
    config = read(ROOT / "milestones/astra-large-goals-20261116/configs/G02-continuous-reasoning-physical.json")
    config.update(project_root=str(tmp_path), checkpoint=current.identity["checkpoint"], incoming_weight_version_ref=incoming_ref)
    records = [{"record": {k: v for k, v in c.items() if k != "manifest_ref"}, "manifest_ref": c["manifest_ref"]}
               for c in pm.candidates.values()]
    bodies, entries, cached = history(tmp_path / "history")
    results = [{"run_id": run_id, "version_id": version, "case_id": "G02", "comparable": i < 2,
                "status": "pose_measured" if i < 2 else "pose_uncomparable", "goal_met": False,
                "model_completed": i == 0, "uncertainty_blocked": i == 2,
                "end_status": "model_stopped" if i == 0 else "cancelled" if i == 1 else "Movement result is unknown; allowance consumed, no replay"}
               for i, (run_id, version) in enumerate(zip(helper.RUN_IDS, ["baseline", "paired-approach-v1", helper.SELECTED]))]
    dummy = write_new_json(tmp_path / "fixture-parent-ref.json", {"disposable_cpu_fixture": True})
    state = dict(counts=deepcopy(helper.COUNTS), counters=deepcopy(helper.COUNTERS), counter_sequence=23,
                 results=results, used_run_ids=deepcopy(helper.RUN_IDS), requests=cached, candidates=records,
                 selected_version=helper.SELECTED, selected_weight_snapshot=snapshot, selected_weight_version_ref=selected_ref,
                 selected_tensor_hashes={t["name"]: t["effective_tensor_sha256"] for t in snapshot["tensors"]},
                 incoming_weight_snapshot=read_reference(incoming_ref), incoming_weight_version_ref=incoming_ref,
                 reload_sequence=2, parent_activation_hashes={}, parent_inventory_ref=dummy, parent_claim_ref=dummy,
                 simulation_transition_ref=dummy)
    config["_g02_exact_continuation_state"] = state
    spec = fixture_spec(tmp_path / "assets")
    robot = FastRobot(tmp_path / "child/runs", spec)
    service = goal.GoalService(config, current, robot, manager, tmp_path / "child/service")
    monkeypatch.setattr(helper, "INCOMING_SHA256", incoming_ref["sha256"])
    return SimpleNamespace(root=tmp_path, helper=helper, goal=goal, versions=versions, config=config, state=state, runtime=current,
                           manager=manager, store=store, robot=robot, service=service, prior=prior, parent_manager=pm,
                           incoming=inherited, incoming_ref=incoming_ref, bodies=bodies, entries=entries)


def restore(rig):
    return read_reference(rig.helper.restore_g02_exact_continuation(rig.config, rig.service, rig.robot, rig.manager, rig.root / "child"))


def test_staged_sources_are_the_modules_under_review():
    for name in ("goal_runner", "g02_exact_continuation"):
        assert Path(staged(name).__file__).resolve() == (STAGE / (name + ".py")).resolve()
    assert Path(staged("known_goal_continuation").__file__).resolve() == (ROOT / "src/astra_loop/known_goal_continuation.py").resolve()


def test_original_incoming_current_five_native_tensors_and_one_tensor_application_are_exact_in_place(rig):
    model = rig.runtime.model
    pointers = {n: p.data_ptr() for n, p in model.named_parameters()}
    report = restore(rig)
    assert rig.runtime.model is model and pointers == {n: p.data_ptr() for n, p in model.named_parameters()}
    for name, _ in model.named_parameters():
        np.testing.assert_array_equal(rig.runtime.read_weight(name), rig.prior.read_weight(name))
    assert set(report["selected_overlay_application"]["tensor_hashes"]) == {DOWN}
    assert len(read_reference(reference(rig.parent_manager.directory / "reload-0002.json"))["tensor_hashes"]) == 3
    assert len(report["complete_cumulative_tensor_hashes"]) == 5
    assert {t["dtype"] for t in rig.state["selected_weight_snapshot"]["tensors"]} == {"bfloat16", "float32"}
    assert rig.store.incoming_ref == rig.incoming_ref and rig.store.final_selected_ref is None
    assert report["ordinary_snapshot_used_as_goal_baseline"] is False
    for item in rig.state["candidates"]:
        actual = rig.manager.candidates[item["record"]["candidate_id"]]
        assert Path(actual["manifest_ref"]["path"]).read_bytes() == Path(item["manifest_ref"]["path"]).read_bytes()


def test_selecting_baseline_and_alternates_restores_incoming_values_without_dropping_inherited_native_tensors(rig):
    restore(rig)
    for version in ("paired-approach-v1", rig.helper.SELECTED, "baseline", rig.helper.SELECTED):
        rig.manager.apply(version)
        for name in NAMES:
            expected = rig.incoming[name].copy()
            if version == "paired-approach-v1" and name in (DOWN, GATE, UP): expected += np.float32(.25)
            if version == rig.helper.SELECTED and name == DOWN: expected += np.float32(.5)
            np.testing.assert_array_equal(rig.runtime.read_weight(name), expected)
    snapshot = read_reference(rig.store.snapshot("restored-run", rig.helper.SELECTED, run_id="restored-run"))
    assert snapshot["incoming_weight_version_ref"] == rig.incoming_ref
    assert {t["name"]: t["effective_tensor_sha256"] for t in snapshot["tensors"]} == rig.state["selected_tensor_hashes"]
    assert all(t["original_tensor_sha256"] == digest(np.ones(tuple(t["shape"]), dtype=np.float32)) for t in snapshot["tensors"])


def test_preserves_unknown_row_all_receipts_and_next_counted_requests_without_replay_or_refund(rig):
    report = restore(rig)
    before = deepcopy(rig.service.counts)
    for request_id, body in rig.bodies.items():
        assert rig.service.request(request_id, body["operation"], body["arguments"]) == rig.state["requests"][request_id]["receipt"]
    assert rig.service.counts == before == {"python_executions": 6, "model_tests": 3}
    assert not rig.service.stop.is_set() and rig.robot.calls == []
    assert rig.service.results == rig.state["results"] and rig.service.results[-1]["comparable"] is False
    with pytest.raises(ValueError, match="cannot be changed"):
        rig.service.request("old-stop", "analysis", {"code": "pass"})
    assert not rig.service.request("cannot-replay", "run", {"run_id": rig.helper.RUN_IDS[-1], "version_id": rig.helper.SELECTED})["ok"]
    assert not rig.service.request("cannot-finish-unknown", "finish", {"version_id": rig.helper.SELECTED, "explanation": "Cannot resolve old partial motion"})["ok"]
    assert rig.service.counts == before and not rig.service.finished
    assert rig.service.request("analysis-seven", "analysis", {"code": "new_variable = 7"})["ok"]
    assert rig.service.counts == {"python_executions": 7, "model_tests": 3}
    assert (rig.service.directory / "allowance-events/0010.json").is_file()
    assert rig.service.request("rollout-four", "run", {"run_id": "g02-new-trial-04", "version_id": rig.helper.SELECTED})["ok"]
    assert rig.service.counts == {"python_executions": 7, "model_tests": 4} and len(rig.robot.calls) == 1
    assert rig.service.results[2] == rig.state["results"][2]
    assert report["next_analysis_number"] == 7 and report["next_rollout_number"] == 4


def test_robot_counter_sequence_resumes_at24_without_old_motion_or_reset(rig):
    restore(rig)
    rig.robot.caps = {key: 1000 for key in rig.robot.counters}
    staged("robot_runtime").RobotExecutor._consume(rig.robot, "runs")
    assert rig.robot.counter_sequence == 24 and rig.robot.counters["runs"] == 4
    assert read(rig.robot.directory / "counters-0024.json")["joint_commands"] == 30
    assert rig.robot.calls == []


@pytest.mark.parametrize("fault", ["wrong_incoming", "reasoning_off", "current_as_baseline", "cached_baseline", "wrong_inherited_value", "wrong_selected_hash", "changed_candidate_blob"])
def test_wrong_weight_or_baseline_state_blocks_restoration_without_refund_or_replay(rig, fault):
    if fault == "wrong_incoming": rig.config["incoming_weight_version_ref"] = {"path": "wrong", "sha256": "0" * 64}
    elif fault == "reasoning_off": rig.runtime.reasoning_enabled = False
    elif fault == "current_as_baseline": rig.store.incoming_ref = rig.state["selected_weight_version_ref"]
    elif fault == "cached_baseline": rig.manager.load_original(DOWN)
    elif fault == "wrong_inherited_value":
        with torch.no_grad(): dict(rig.runtime.model.named_parameters())[LORA_A][0, 0] += 1
    elif fault == "wrong_selected_hash": rig.state["selected_tensor_hashes"][LORA_B] = "0" * 64
    else:
        path = Path(rig.state["candidates"][0]["record"]["tensors"][0]["blob_ref"]["path"])
        path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises(ValueError): restore(rig)
    assert rig.service.counts == {"python_executions": 0, "model_tests": 0}
    assert rig.robot.calls == [] and not rig.service.finished and rig.store.final_selected_ref is None


def test_exact_ledger_derivation_accepts_completed_unknown_receipt_and_rejects_missing_or_refunded_history(rig):
    parent = rig.root / "history"
    entries, cached = rig.helper._requests(rig.root, parent)
    assert len(entries) == len(cached) == 13
    assert rig.helper._accounting(parent, entries) == (rig.helper.COUNTS, rig.helper.COUNTERS, 23)
    event = parent / "service/allowance-events/0009.json"
    data = read(event); data["refund_allowed"] = True; event.write_text(json.dumps(data))
    with pytest.raises(ValueError): rig.helper._accounting(parent, entries)
    data["refund_allowed"] = False; event.write_text(json.dumps(data))
    counter = parent / "runs/counters-0023.json"; counter.unlink()
    with pytest.raises(ValueError): rig.helper._accounting(parent, entries)
    receipt = parent / "service/requests/old-stop/result.json"
    receipt.write_text(json.dumps({"ok": False, "status": "in_progress_no_replay"}))
    with pytest.raises(ValueError): rig.helper._requests(rig.root, parent)


def preflight_fixture(folder):
    helper = staged("g02_exact_continuation")
    base = ROOT / "docs/astra-trails/2026-11-16_G02/controller/preflight-02/simulator-attach/preflight"
    state = read(base / "raw/001-state-before.response.json")
    policy = {"kind": "articulation_contact_solver_order_v1", "status": "verified", "enabled": True,
              "attribute": "physxScene:solveArticulationContactLast", "scene_path": "/Simulation/ActualPhysicsScene",
              "requested_value": True, "session_layer_override": True, "authored_value": True,
              "readback_value": True, "applied_before_first_reset": True,
              "native_solver_flag_readback_verified": False, "last_failure": None,
              "verification_boundary": "after_camera_initialization"}
    state["solver_order_policy"] = deepcopy(policy)
    runtime = {"backend": "isaac", "process": {"pid": 987654}, "simulation": {
        "motion_policy": deepcopy(state["motion_policy"]), "physical_speed_policy": deepcopy(state["physical_speed_policy"]),
        "solver_order_policy": deepcopy(policy)}}
    after = deepcopy(state)
    after["solver_order_policy"]["verification_boundary"] = "after_snapshot_camera"
    paths = ["/v1/state", "/v1/runtime-info", "/v1/scene-manifest", "/v1/cameras/front", "/v1/cameras/wrist", "/v1/state"]
    raw_refs = []
    for index, (path, value) in enumerate(zip(paths, [state, runtime, {}, {}, {}, after]), 1):
        request, response = f"raw/{index:03d}.request.json", f"raw/{index:03d}.response.json"
        write_new_json(folder / response, value)
        (folder / request).write_bytes(b"")
        raw_refs.append({"path": path, "request_raw_ref": request, "response_raw_ref": response})
    report = {"ready": True, "unchanged_paused_state": True, "raw_refs": raw_refs,
              "starting_state_raw_ref": raw_refs[0]["response_raw_ref"], "ending_state_raw_ref": raw_refs[-1]["response_raw_ref"]}
    report_ref = write_new_json(folder / "report.json", report)
    files = [{"relative_path": p.relative_to(folder).as_posix(), "ref": reference(p)} for p in sorted(folder.rglob("*")) if p.is_file()]
    return SimpleNamespace(helper=helper, folder=folder, before=state, after=after, runtime=runtime,
                           report=report, report_ref=report_ref, files=files, pid=987654)


def test_legitimate_camera_boundary_change_passes_exact_six_get_preflight_and_attachment(tmp_path):
    f = preflight_fixture(tmp_path / "preflight")
    assert f.helper._preflight(tmp_path, f.report_ref, f.after, f.pid, f.files) == f.report
    config = {"project_root": str(tmp_path), "simulator": {"worker": {"pid": f.pid}},
              "_g02_exact_continuation_state": {"reconciled_state": f.after}}
    f.helper.verify_g02_exact_attachment(config, {"preflight_report": f.report_ref})


@pytest.mark.parametrize("fault", ["joint_pose", "solver_false", "solver_scene", "native_cap", "runtime_worker", "request_body", "response_tamper", "extra_file", "raw_route", "raw_escape"])
def test_preflight_never_ignores_real_state_policy_route_or_raw_hash_changes(tmp_path, fault):
    f = preflight_fixture(tmp_path / "preflight")
    if fault in ("joint_pose", "solver_false", "solver_scene", "native_cap"):
        state = read(f.folder / f.report["ending_state_raw_ref"])
        if fault == "joint_pose": state["joints"][0]["position"] += .1
        elif fault == "solver_false": state["solver_order_policy"]["readback_value"] = False
        elif fault == "solver_scene": state["solver_order_policy"]["scene_path"] = "/WrongPhysicsScene"
        else: state["physical_speed_policy"]["native_readback_limits"]["wrist_roll"] = .2
        (f.folder / f.report["ending_state_raw_ref"]).write_text(json.dumps(state))
        # Re-pin to isolate semantic rejection rather than only hash rejection.
        f.files = None
    elif fault == "runtime_worker":
        runtime = deepcopy(f.runtime); runtime["process"]["pid"] += 1
        (f.folder / f.report["raw_refs"][1]["response_raw_ref"]).write_text(json.dumps(runtime)); f.files = None
    elif fault == "request_body":
        (f.folder / f.report["raw_refs"][0]["request_raw_ref"]).write_text('{"operation":"reset"}'); f.files = None
    elif fault == "response_tamper": (f.folder / f.report["raw_refs"][2]["response_raw_ref"]).write_text('{"changed":true}')
    elif fault == "extra_file": (f.folder / "unlisted.png").write_bytes(b"unlisted")
    else:
        report = deepcopy(f.report)
        if fault == "raw_route": report["raw_refs"][3]["path"] = "/v1/commands"
        else: report["raw_refs"][3]["response_raw_ref"] = "../outside.json"
        (f.folder / "report.json").write_text(json.dumps(report)); f.report_ref = reference(f.folder / "report.json"); f.files = None
    with pytest.raises(ValueError): f.helper._preflight(tmp_path, f.report_ref, f.after, f.pid, f.files)


@pytest.mark.parametrize("fault", ["refund", "wrong_experiment", "wrong_goal", "reasoning_off", "wrong_incoming", "wrong_predecessor", "wrong_attempt", "output_fork", "existing_claim", "existing_output"])
def test_fixed_metadata_gate_rejects_fork_refill_and_reused_identity_before_readiness(tmp_path, monkeypatch, fault):
    helper = staged("g02_exact_continuation")
    config = read(TEMPLATE)
    config["project_root"] = str(tmp_path)
    config["output_directory"] = str(tmp_path / helper.OUTPUT)
    config["recovery"]["parent_output_directory"] = str(tmp_path / helper.PARENT)
    if fault == "refund": config["allowances"]["model_tests"] = 51
    elif fault == "wrong_experiment": config["experiment_id"] = "another-experiment"
    elif fault == "wrong_goal": config["goal"]["case_id"] = "G03"
    elif fault == "reasoning_off": config["reasoning_enabled"] = False
    elif fault == "wrong_incoming": config["incoming_weight_version_ref"]["sha256"] = "0" * 64
    elif fault == "wrong_predecessor": config["predecessor_final_judgment_ref"]["sha256"] = "0" * 64
    elif fault == "wrong_attempt": config["recovery"]["attempt_id"] = "fork"
    elif fault == "output_fork": config["output_directory"] += "-fork"
    elif fault == "existing_claim": write_new_json(helper.continuation_claim_path(config), {"already_used": True})
    else: Path(config["output_directory"]).mkdir(parents=True)
    # Getting as far as reading evidence would miss the early fixed identity gate.
    monkeypatch.setattr(helper, "_required_ref", lambda *a, **k: (_ for _ in ()).throw(AssertionError("No evidence read after invalid fixed identity")))
    with pytest.raises((ValueError, FileExistsError)):
        helper.verify_g02_exact_continuation(config, process_fn=lambda _: None, listeners_fn=lambda _: [])


def test_source_integration_allows_incoming_recovery_only_for_the_fixed_new_kind(tmp_path, monkeypatch):
    from tests import test_astra_goal_runner as retained
    goal = staged("goal_runner")
    monkeypatch.setattr(retained, "goal", goal)
    fixture = retained.Startup(tmp_path / "startup")
    incoming = write_new_json(tmp_path / "incoming.json", {"cpu_fixture": True})
    predecessor = write_new_json(tmp_path / "predecessor.json", {"cpu_fixture": True})
    fixture.config.update(incoming_weight_version_ref=incoming, predecessor_final_judgment_ref=predecessor)
    for kind in ("old-g01-kind", goal.KNOWN_GOAL_CONTINUATION_KIND, goal.TURN_CANCEL_UPGRADE_KIND):
        fixture.config["recovery"] = {"kind": kind}
        fixture.repin()
        with pytest.raises(ValueError, match="first-goal exact recovery"):
            goal._verify_pins(goal.read_config(fixture.config_path))
    fixture.config["recovery"] = {"kind": staged("g02_exact_continuation").KIND}
    fixture.repin()
    assert goal._verify_pins(goal.read_config(fixture.config_path)) == fixture.spec


def test_real_sealed_parent_has_exact_mixed_weights_receipts_counts_and_unknown_row(monkeypatch):
    """Real sealed parent; only not-yet-bound hardware transition is synthetic."""
    helper = staged("g02_exact_continuation")
    config = read(TEMPLATE)
    config["simulator"]["worker"] = {"pid": 987654, "native_creation": "CPU_NEW_WORKER", "port": 8766}
    processes = {p["pid"]: {"creation_time": p["native_creation"]} for p in config["simulator"].values() if isinstance(p, dict)}
    listeners = {p["port"]: [{"pid": p["pid"], "creation_time": p["native_creation"], "address": "127.0.0.1"}]
                 for p in config["simulator"].values() if isinstance(p, dict)}
    monkeypatch.setattr(helper, "_transition", lambda c, o, r, control, processes: (deepcopy(control["after_state"]), {"CPU_SYNTHETIC_TRANSITION_ONLY": True}))
    state = helper.verify_g02_exact_continuation(config, process_fn=lambda pid: processes.get(pid), listeners_fn=lambda port: listeners.get(port, []))
    assert state["counts"] == {"python_executions": 6, "model_tests": 3} and state["counter_sequence"] == 23
    assert len(state["requests"]) == 13 and len(state["candidates"]) == 2 and len(state["results"]) == 3
    assert state["results"][-1]["comparable"] is False and state["results"][-1]["goal_met"] is False
    assert len(state["selected_tensor_hashes"]) == 5
    assert state["incoming_weight_version_ref"]["sha256"] == "abb40137e49836302525fa1a2f77ca2be51bfa4f5b817e50b04837d110b7a4ec"
    assert state["selected_weight_version_ref"]["sha256"] == "eac193b30eb7d08e922f0ccd25b40094de41d84ca9df4f083a60d2fef9b45e2c"
    assert sorted(t["dtype"] for t in state["selected_weight_snapshot"]["tensors"]) == ["bfloat16"] * 3 + ["float32"] * 2


@pytest.mark.parametrize("fault", ["changed", "missing", "extra", "escape", "duplicate"])
def test_complete_parent_inventory_rejects_any_history_mutation(tmp_path, fault):
    helper = staged("g02_exact_continuation")
    parent = tmp_path / "closed-parent"
    write_new_json(parent / "one.json", {"original": 1})
    write_new_json(parent / "two.json", {"original": 2})
    inventory = {"root": str(parent), "files": [{"relative_path": p.name, "ref": reference(p)} for p in sorted(parent.iterdir())]}
    if fault == "changed": (parent / "one.json").write_text('{"changed":1}')
    elif fault == "missing": (parent / "one.json").unlink()
    elif fault == "extra": write_new_json(parent / "unlisted.json", {})
    elif fault == "escape":
        external = write_new_json(tmp_path / "external.json", {})
        inventory["files"].append({"relative_path": "../external.json", "ref": external})
    else: inventory["files"].append(deepcopy(inventory["files"][0]))
    inventory_ref = write_new_json(tmp_path / "inventory.json", inventory)
    with pytest.raises((ValueError, FileNotFoundError)):
        helper._inventory(tmp_path, parent, inventory_ref)


def test_explicit_historical_v1_bf16_fixture_loads_and_new_native_edits_remain_cumulative(tmp_path):
    goal, versions = staged("goal_runner"), staged("weight_versions")
    old = tiny_runtime()
    old_manager = goal.GoalCandidateManager(old, tmp_path / "old/candidates", "FULL", analysis_admitted=lambda: True)
    old_store = versions.WeightVersionStore(old, old_manager, tmp_path / "old/versions", original_checkpoint=old.identity["checkpoint"])
    old_manager.weight_versions = old_store
    old_manager.propose("historical", [{"name": DOWN, "column": 0, "rows": [0, 1], "deltas": [.25, .25]}])
    old_manager.apply("historical")
    # v1 BF16 uses the same exact uint16 native payload; author its historical
    # manifest format explicitly rather than ask the current writer to emit v1.
    historical = read_reference(old_store.snapshot("historical", "historical"))
    historical.update(kind="astra-complete-bf16-weight-version-v1", representation="complete_changed_bf16_tensors_over_original")
    legacy_ref = write_new_json(tmp_path / "historical-v1.json", historical)
    fresh = tiny_runtime()
    manager = goal.GoalCandidateManager(fresh, tmp_path / "new/candidates", "FULL", analysis_admitted=lambda: True)
    store = versions.WeightVersionStore(fresh, manager, tmp_path / "new/versions", original_checkpoint=fresh.identity["checkpoint"])
    manager.weight_versions = store
    store.restore_saved_version(legacy_ref)
    np.testing.assert_array_equal(fresh.read_weight(DOWN), old.read_weight(DOWN))
    manager.propose_tensors("new-fp32", {LORA_A: np.full((2, 4), 1.0001, dtype=np.float32)})
    manager.apply("new-fp32")
    np.testing.assert_array_equal(fresh.read_weight(DOWN), old.read_weight(DOWN))
    np.testing.assert_array_equal(fresh.read_weight(LORA_A), np.full((2, 4), 1.0001, dtype=np.float32))
    saved = read_reference(store.snapshot("new-native", "new-fp32"))
    assert saved["kind"] == "astra-complete-native-weight-version-v2"
    assert {t["name"] for t in saved["tensors"]} == {DOWN, LORA_A}


def transition_fixture(tmp_path):
    f = preflight_fixture(tmp_path / "new-preflight")
    helper = f.helper
    simulator = {"worker": {"pid": f.pid, "native_creation": "CPU_NEW", "port": 8766},
                 "api": {"pid": 222, "native_creation": "CPU_RETAINED", "port": 8765},
                 "api_origin": "http://127.0.0.1:8765"}
    old_simulator = deepcopy(simulator); old_simulator["worker"].update(pid=111, native_creation="CPU_OLD")
    state_before = write_new_json(tmp_path / "control/before.json", f.before)
    state_after = write_new_json(tmp_path / "control/after.json", f.after)
    recording = write_new_json(tmp_path / "control/recording.json", {"status": "idle"})
    acquired = write_new_json(tmp_path / "control/acquired.json", {"lease_id": "DISPOSABLE_CPU_FIXTURE"})
    released = write_new_json(tmp_path / "control/released.json", {"released": True})
    control = {"simulator": simulator, "current_control_acquired_once": True, "current_control_release_confirmed": True,
               "unchanged_paused_state": True, "recording_idle": True, "motor_reset_step_requests": 0, "qwen_requests": 0,
               "before_state": f.before, "after_state": f.after, "before_state_ref": state_before, "after_state_ref": state_after,
               "recording_ref": recording, "response_refs": [acquired, released]}
    control_ref = write_new_json(tmp_path / "new-control.json", control)
    old_control_ref = write_new_json(tmp_path / "old-control.json", {"preserved_historical_partial_state": True})
    old_stopped_ref = write_new_json(tmp_path / helper.PARENT / "runner-stopped.json", {"cpu_closed_parent": True})
    spec = write_new_json(tmp_path / "environment.json", {"robot_prim": "/World/Robot", "cameras": {"front": "/Camera/front", "wrist": "/Camera/wrist"}})
    scene = write_new_json(tmp_path / "frozen-scene.json", {"cpu_fixture": True})
    motion = write_new_json(tmp_path / "movement.json", f.after["motion_policy"])
    config = {"project_root": str(tmp_path), "simulator": simulator, "environment_spec": spec, "scene": scene,
              "movement_policy_ref": motion, "source_hashes": {"cpu_source": "fixed"}}
    launch = write_new_json(tmp_path / "launch.json", {"simulator": simulator, "max_joint_speed": .1,
                            "worker_launch_count": 1, "no_explicit_robot_motion": True})
    runtime = write_new_json(tmp_path / "runtime.json", f.runtime)
    transition = {"kind": helper.TRANSITION_KIND, "old_simulator": old_simulator, "new_simulator": simulator,
                  "environment_spec": spec, "scene": scene, "movement_policy_ref": motion, "source_hashes": config["source_hashes"],
                  "configured_max_joint_speed": .1, "robot_prim": "/World/Robot", "cameras": read_reference(spec)["cameras"],
                  "old_runner_stopped_ref": old_stopped_ref, "old_control_reconciliation_ref": old_control_ref,
                  "new_control_reconciliation_ref": control_ref, "new_runtime_ref": runtime, "new_simulator_receipt_ref": launch,
                  "new_preflight_ref": f.report_ref, "new_preflight_files": f.files,
                  "old_simulator_shutdown": {"worker": {"identity": {"pid": 111, "native_creation": "CPU_OLD"}, "exact_process_absent": True}},
                  "user_authorized": True, "no_explicit_robot_motion_during_transition": True, "old_partial_run_stays_uncomparable": True,
                  "next_reset_is_normal_counted_rollout": True, "root_usd_unchanged": True}
    transition_ref = write_new_json(tmp_path / "transition.json", transition)
    recovery = {"simulation_transition_ref": transition_ref, "current_control_reconciliation_ref": old_control_ref}
    return SimpleNamespace(f=f, helper=helper, config=config, old_config={"simulator": old_simulator}, recovery=recovery,
                           transition=transition, control=control)


def test_transition_accepts_new_reconciled_state_with_changed_camera_boundary_without_resolving_old_partial_motion(tmp_path):
    t = transition_fixture(tmp_path)
    state, transition = t.helper._transition(t.config, t.old_config, t.recovery, {}, lambda _: None)
    assert state == t.f.after and transition["old_partial_run_stays_uncomparable"] is True


@pytest.mark.parametrize("fault", ["old_alive", "source_changed", "speed_changed", "state_changed", "release_unconfirmed", "runtime_wrong_worker", "root_changed", "extra_launch", "missing_preflight_hash"])
def test_transition_refuses_changed_control_identity_physics_or_unsealed_readiness(tmp_path, fault):
    t = transition_fixture(tmp_path)
    process_fn = lambda _: None
    if fault == "old_alive": process_fn = lambda _: {"creation_time": "CPU_OLD"}
    elif fault == "source_changed": t.transition["source_hashes"] = {"cpu_source": "other"}
    elif fault == "speed_changed": t.transition["configured_max_joint_speed"] = .2
    elif fault in ("state_changed", "release_unconfirmed"):
        control = deepcopy(t.control)
        if fault == "state_changed": control["after_state"]["joints"][0]["position"] += .1
        else: control["current_control_release_confirmed"] = False
        t.transition["new_control_reconciliation_ref"] = write_new_json(tmp_path / "bad-control.json", control)
    elif fault == "runtime_wrong_worker":
        runtime = deepcopy(t.f.runtime); runtime["process"]["pid"] = 111
        t.transition["new_runtime_ref"] = write_new_json(tmp_path / "bad-runtime.json", runtime)
    elif fault == "root_changed": t.transition["root_usd_unchanged"] = False
    elif fault == "extra_launch":
        launch = read_reference(t.transition["new_simulator_receipt_ref"]); launch["worker_launch_count"] = 2
        t.transition["new_simulator_receipt_ref"] = write_new_json(tmp_path / "bad-launch.json", launch)
    else: t.transition["new_preflight_files"] = t.transition["new_preflight_files"][:-1]
    t.recovery["simulation_transition_ref"] = write_new_json(tmp_path / "altered-transition.json", t.transition)
    with pytest.raises(ValueError): t.helper._transition(t.config, t.old_config, t.recovery, {}, process_fn)


def relevant_regression_suite():
    """Explicitly bind current behavior to new goal code and active dependencies."""
    import unittest
    from tests import test_astra_text_scope_versions as weights
    from tests import test_astra_stop_priority_and_continuation as stop
    from tests import test_astra_goal_runner as goals
    weights.staged = staged
    weights.ALIAS = ALIAS
    stop.staged = staged
    stop.ALIAS = ALIAS
    goals.goal = staged("goal_runner")
    suite = unittest.TestSuite()
    for test in unittest.defaultTestLoader.loadTestsFromTestCase(weights.TextScopeVersionTests):
        if not test.id().endswith("test_legacy_v1_bf16_snapshot_loads_then_new_native_edits_remain_cumulative"):
            suite.addTest(test)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(stop.StopPriorityTests))
    suite.addTests(stop.relevant_regression_suite())
    for name in ("test_counted_analysis_dedup_errors_busy_and_direct_save_admission",
                 "test_all300_analysis_executions_are_durable_and_continuation_cannot_refill",
                 "test_50_live_rollouts_count_once_each_allow_retakes_and_diagnostics_not_inner_decisions",
                 "test_wrong_goal_or_instruction_replacement_and_busy_requests_do_not_consume",
                 "test_active_test_blocks_edits_and_busy_analysis_before_counting",
                 "test_unknown_flags_block_all_mutations_and_finish_but_allow_counted_diagnosis",
                 "test_known_then_unknown_keeps_receipts_counts_and_never_replays_or_promotes",
                 "test_unfinished_request_returns_no_replay_without_charge",
                 "test_baseline_best_and_final_degree_comparison_ties_keep_earlier"):
        suite.addTest(goals.GoalRunnerTests(name))
    return suite
