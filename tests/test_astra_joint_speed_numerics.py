"""Offline proposals only: raw native speed evidence must never be hidden.

Both nonzero settings here are synthetic CPU fixtures, not user approval.
"""
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from tests import test_astra_physical_speed_policy as retained


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "milestones/astra-large-goals-20261116/staged-G02-numeric-policy"
API = ROOT.parent / "headless-isaac-sim-api"
PACKAGE = "g02_numeric_proposals_cpu"
package = ModuleType(PACKAGE)
package.__path__ = [str(STAGE / "worker"), str(API / "worker")]
sys.modules[PACKAGE] = package
policy_module = importlib.import_module(PACKAGE + ".joint_velocity_policy")
worker = importlib.import_module(PACKAGE + ".run_worker")
Policy, PolicyError = policy_module.JointVelocityPolicy, policy_module.JointVelocityPolicyError
NAMES = retained.NAMES

# The retained pure physical cases use this staged implementation and matching
# exception class. Their three launcher subprocess cases are excluded by runner.
retained.worker, retained.Policy, retained.PolicyError = worker, Policy, PolicyError
retained.policy_module, retained.PACKAGE, retained.STAGE = policy_module, PACKAGE, STAGE


@pytest.fixture(autouse=True)
def no_live_operations():
    guards = [patch(name, side_effect=AssertionError("No network/process starts in numerical proposal checks"))
              for name in ("socket.socket", "subprocess.Popen", "subprocess.run")]
    for guard in guards: guard.start()
    try: yield
    finally:
        for guard in reversed(guards): guard.stop()


def policy(tmp_path, *, tolerance=0, headroom=0, robot=None):
    robot = robot or retained.Robot([])
    value = Policy(robot, .1, tmp_path, guard_tolerance=tolerance, native_headroom=headroom)
    value.apply_native_limits(set(NAMES))
    value.begin_trace("move_joints", {"targets": {"wrist_roll": 1.5}, "duration": "auto"}, 0.)
    return value, robot


def records(value):
    summary = retained.read_ref(value.last_summary_ref)
    path = Path(summary["trace_ref"]["path"])
    assert retained.read_ref(value.last_summary_ref)["trace_ref"]["sha256"] == retained.hashlib.sha256(path.read_bytes()).hexdigest()
    return summary, [json.loads(line) for line in path.read_text().splitlines()]


def sample(value, robot, values, sequence=1):
    robot.velocities = np.array(values, dtype=np.float64)
    return value.sample_after_step(sequence / 60.)


def test_actual_modules_are_the_staged_proposal_not_active_production():
    assert Path(policy_module.__file__).resolve() == (STAGE / "worker/joint_velocity_policy.py").resolve()
    assert Path(worker.__file__).resolve() == (STAGE / "worker/run_worker.py").resolve()


@pytest.mark.parametrize("label,relative", [
    ("first_wrist", "physical-speed-deployment-01/native-velocity-traces/worker-53592-a42f94f0553b476d92255505c26e22fa/trace-4d51651c95bd4c1e8294943ad718f5d0.jsonl"),
    ("second_elbow", "solver-order-repair-01/native-velocity-traces/worker-27728-8e9ead91d63445e3b1b57a2a991401d3/trace-1512f6f212cf46a8a2c62758013d4e17.jsonl")])
@pytest.mark.parametrize("tolerance,headroom", [(0, 0), (1e-6, 0), (0, 1e-6)])
def test_replays_saved_vectors_only_in_cpu_and_never_erases_incident_raw_values(tmp_path, label, relative, tolerance, headroom):
    old = ROOT / "docs/astra-trails/2026-11-16_G02/controller" / relative
    original_bytes = old.read_bytes()
    rows = [json.loads(line) for line in original_bytes.splitlines()]
    samples = [row for row in rows if row["type"] == "velocity_sample"]
    value, robot = policy(tmp_path, tolerance=tolerance, headroom=headroom)
    for index, row in enumerate(samples, 1):
        vector = [row["signed_joint_velocities_radians_per_second"][n] for n in NAMES]
        if index == len(samples) and tolerance == 0:
            with pytest.raises(PolicyError, match="physical_speed_violation"):
                sample(value, robot, vector, index)
        else: sample(value, robot, vector, index)
    if tolerance: value.finish_trace("completed")
    summary, replay = records(value)
    recorded = [row for row in replay if row["type"] == "velocity_sample"]
    assert len(recorded) == len(samples)
    for old_row, new_row in zip(samples, recorded):
        assert new_row["signed_joint_velocities_radians_per_second"] == old_row["signed_joint_velocities_radians_per_second"]
        assert new_row["strict_configured_limit_exceedances"] == old_row["strict_configured_limit_exceedances"]
    assert summary["strict_violating_samples"] == 1
    assert summary["guard_violating_samples"] == (0 if tolerance else 1)
    assert summary["within_tolerance_excess_samples"] == (1 if tolerance else 0)
    assert summary["status"] == ("completed" if tolerance else "physical_speed_violation")
    assert old.read_bytes() == original_bytes


@pytest.mark.parametrize("sign", [-1., 1.])
def test_guard_boundary_is_exact_and_raw_strict_excess_is_separately_retained(tmp_path, sign):
    value, robot = policy(tmp_path, tolerance=1e-6)
    vector = [0.] * 6; vector[4] = sign * value.guard_limit
    result = sample(value, robot, vector)
    assert result["strict_configured_limit_exceedances"] == {"wrist_roll": vector[4]}
    assert result["guard_limit_exceedances"] == {} and result["within_tolerance_excess_sample"] is True
    vector[4] = np.nextafter(vector[4], sign * np.inf)
    with pytest.raises(PolicyError): sample(value, robot, vector, 2)
    summary, _ = records(value)
    assert summary["strict_violating_samples"] == 2 and summary["guard_violating_samples"] == 1
    assert summary["within_tolerance_excess_samples"] == 1


def test_mixed_sample_counts_a_guard_failure_once_and_not_as_accepted_within_tolerance(tmp_path):
    value, robot = policy(tmp_path, tolerance=1e-6)
    vector = [0., 0., -.100002, 0., .1000000461935997, 0.]
    with pytest.raises(PolicyError): sample(value, robot, vector)
    summary, rows = records(value)
    saved = rows[1]
    assert saved["strict_configured_limit_exceedances"] == {"elbow_flex": vector[2], "wrist_roll": vector[4]}
    assert saved["guard_limit_exceedances"] == {"elbow_flex": vector[2]}
    assert saved["within_tolerance_excess_sample"] is False
    assert (summary["strict_violating_samples"], summary["guard_violating_samples"], summary["within_tolerance_excess_samples"]) == (1, 1, 0)


def test_headroom_is_real_native_floor_and_preserves_existing_stricter_limits(tmp_path):
    robot = retained.Robot([])
    robot._articulation_view.limits[0, 1] = np.float32(.03)
    value, _ = policy(tmp_path, headroom=1e-6, robot=robot)
    requested = .1 - 1e-6
    floor = np.float32(requested)
    if float(floor) > requested: floor = np.nextafter(floor, np.float32(0))
    applied = value.report()["native_readback_limits"]
    assert applied["wrist_roll"] == float(floor) <= requested
    assert float(np.nextafter(floor, np.float32(np.inf))) > requested
    assert applied["shoulder_lift"] == float(np.float32(.03))
    assert value.guard_limit == .1 and value.guard_tolerance == 0
    assert value.native_requested_limit == requested


@pytest.mark.parametrize("setting,value", [("guard_tolerance", -.1), ("native_headroom", -.1),
    ("guard_tolerance", float("nan")), ("native_headroom", float("nan")),
    ("guard_tolerance", float("inf")), ("native_headroom", float("inf")),
    ("guard_tolerance", True), ("native_headroom", True), ("native_headroom", .1), ("native_headroom", .2)])
def test_invalid_numerical_settings_fail_before_native_set_or_trace_directory(tmp_path, setting, value):
    robot = retained.Robot([])
    with pytest.raises(ValueError): Policy(robot, .1, tmp_path, **{setting: value})
    assert not robot._articulation_view.sets and not list(tmp_path.iterdir())


def test_conflicting_options_and_nonfinite_guard_sum_are_rejected(tmp_path):
    for maximum, tolerance, headroom in ((.1, 1e-6, 1e-6), (1.7e308, 1.7e308, 0)):
        with pytest.raises(ValueError): Policy(retained.Robot([]), maximum, tmp_path, guard_tolerance=tolerance, native_headroom=headroom)


@pytest.mark.parametrize("bad", [[0.] * 5, [[0.] * 6], [0., 0., float("nan"), 0., 0., 0.], [0., 0., 0., 0., float("inf"), 0.]])
def test_tolerance_never_accepts_missing_or_nonfinite_six_joint_measurements(tmp_path, bad):
    value, robot = policy(tmp_path, tolerance=1e-6)
    robot.velocities = np.array(bad)
    with pytest.raises(PolicyError, match="measurement_unavailable"): value.sample_after_step(1.)
    assert value.blocked and not robot.actions


@pytest.mark.parametrize("tolerance,headroom", [(0, 0), (1e-6, 0), (0, 1e-6)])
def test_reports_header_summary_and_sample_counts_show_both_numerical_meanings(tmp_path, tolerance, headroom):
    value, robot = policy(tmp_path, tolerance=tolerance, headroom=headroom)
    vector = [.02] * 6
    sample(value, robot, vector)
    value.finish_trace("completed")
    summary, rows = records(value)
    expected = value.numerical_policy()
    for saved in (value.report(), summary, rows[0], rows[-1]):
        assert all(saved[k] == v for k, v in expected.items())
    assert list(rows[1]["signed_joint_velocities_radians_per_second"]) == NAMES
    assert rows[1]["guard_limit_exceedances"] == rows[1]["strict_configured_limit_exceedances"] == {}
    assert rows[1]["within_tolerance_excess_sample"] is False


@pytest.mark.parametrize("tolerance,headroom", [(0, 0), (1e-6, 0), (0, 1e-6)])
def test_actual_staged_worker_preserves_large_targets_and_uses_advertised_native_headroom_only(tmp_path, tolerance, headroom):
    rig = retained.rig.__wrapped__(tmp_path / "base")
    rig.c.velocity_policy = rig.p = Policy(rig.r, .1, tmp_path / "proposal", guard_tolerance=tolerance, native_headroom=headroom)
    rig.p.apply_native_limits(set(NAMES))
    rig.w.velocity_samples = [[.02] * 6]
    targets = dict(zip(NAMES, [1.5, -1., 1., -.5, 2.5, .6]))
    result = rig.c.execute(retained.command("move_joints", {"targets": targets, "duration": "auto"}))
    assert result["motion"]["targets"] == result["motion"]["requested_targets"] == targets
    assert result["motion_policy"]["max_joint_speed"] == .1
    speeds = {j["name"]: j["max_command_speed"] for j in result["joints"]}
    if headroom: assert speeds == rig.p.applied
    else: assert set(speeds.values()) == {.1}
    assert result["motion"]["commanded_speed_caps"] == speeds
    summary = retained.read_ref(result["motion"]["physical_speed_trace_summary_ref"])
    assert summary["request"]["arguments"] == {"targets": targets, "duration": "auto"}
    assert summary["guard_violating_samples"] == summary["strict_violating_samples"] == 0
    assert rig.w.dt == .1


@pytest.mark.parametrize("argv", [["--joint-speed-guard-tolerance", "-1"], ["--native-joint-speed-headroom", "nan"],
                                  ["--joint-speed-guard-tolerance", "1e-6", "--native-joint-speed-headroom", "1e-6"]])
def test_cli_invalid_proposal_fails_before_sdk_or_server(argv, monkeypatch):
    sdk = ModuleType("isaacsim")
    sdk.SimulationApp = lambda *_: (_ for _ in ()).throw(AssertionError("SDK must not start"))
    monkeypatch.setitem(sys.modules, "isaacsim", sdk)
    monkeypatch.setenv("ISAAC_WORKER_TOKEN", "DISPOSABLE_CPU_FIXTURE_ONLY_" * 2)
    monkeypatch.setattr(sys, "argv", ["run_worker.py", "--max-joint-speed", ".1"] + argv)
    with pytest.raises(SystemExit) as error: worker.main()
    assert error.value.code == 2


def test_launcher_flags_are_explicit_default_zero_local_options():
    source = (STAGE / "scripts/start-worker.ps1").read_text()
    assert "[double]$JointSpeedGuardTolerance = 0" in source
    assert "[double]$NativeJointSpeedHeadroom = 0" in source
    assert "--joint-speed-guard-tolerance" in source and "--native-joint-speed-headroom" in source
