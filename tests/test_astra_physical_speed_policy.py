"""Independent CPU tests of the staged native physical-speed policy.

The real helper and worker methods run against disposable files and robot/world
fakes. No Isaac SDK, listener, model, GPU, or live simulator is started.
"""
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "milestones/astra-large-goals-20261116/staged-physical-speed"
API = ROOT.parent / "headless-isaac-sim-api"
PACKAGE = "physical_speed_cpu_stage"
package = ModuleType(PACKAGE)
package.__path__ = [str(STAGE / "worker"), str(API / "worker")]
sys.modules[PACKAGE] = package
policy_module = importlib.import_module(PACKAGE + ".joint_velocity_policy")
worker = importlib.import_module(PACKAGE + ".run_worker")
Policy = policy_module.JointVelocityPolicy
PolicyError = policy_module.JointVelocityPolicyError
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


class View:
    def __init__(self, events):
        self.events = events
        self.count = 1
        self.valid = True
        self.limits = np.full((1, 6), 10, dtype=np.float32)
        self.sets = []
        self.noop = False
        self.kinds = ["rotation"] * 6

    def is_physics_handle_valid(self):
        return self.valid

    def get_joint_max_velocities(self):
        return self.limits.copy() if self.limits is not None else None

    def get_dof_types(self):
        return self.kinds

    def set_max_joint_velocities(self, values, *, indices, joint_indices):
        self.events.append("native_set")
        self.sets.append((values.copy(), indices.copy(), joint_indices.copy()))
        if not self.noop:
            self.limits = values.copy()


class Robot:
    def __init__(self, events):
        self.events = events
        self.dof_names = list(NAMES)
        self._articulation_view = View(events)
        self.positions = np.zeros(6)
        self.velocities = np.zeros(6)
        self.actions = []
        self.dof_properties = {"lower": np.full(6, -4), "upper": np.full(6, 4),
                               "hasLimits": np.ones(6, dtype=bool), "maxVelocity": np.full(6, 10)}

    def get_dof_index(self, name):
        return self.dof_names.index(name)

    def get_joint_positions(self):
        return self.positions.copy()

    def get_joint_velocities(self):
        return self.velocities.copy()

    def apply_action(self, action):
        self.events.append("action")
        self.actions.append(action)
        indices = getattr(action, "joint_indices", None)
        self.positions[np.arange(6) if indices is None else indices] = action.joint_positions


class World:
    def __init__(self, robot, events):
        self.robot, self.events = robot, events
        self.current_time, self.playing, self.dt = 0.0, False, .1
        self.velocity_samples = []
        self.steps = 0
        self.render_hook = None
        self.scene = SimpleNamespace(add=lambda robot: robot)

    def pause(self):
        self.events.append("pause")
        self.playing = False

    def play(self):
        self.events.append("play")
        self.playing = True

    def is_playing(self):
        return self.playing

    def reset(self):
        self.events.append("reset")
        self.current_time = 0.0
        if self.robot is not None:
            self.robot._articulation_view.limits = np.full((1, 6), 10, dtype=np.float32)

    def render(self):
        self.events.append("render")
        if self.render_hook:
            self.render_hook()

    def get_physics_dt(self):
        return self.dt

    def step(self, render=True):
        self.events.append("step")
        self.steps += 1
        self.current_time += self.dt
        if self.robot is not None and self.velocity_samples:
            self.robot.velocities = np.array(self.velocity_samples.pop(0), dtype=float)


class Recording:
    active = False
    session_mode = False

    def __init__(self):
        self.finalized = []

    def finalize(self, status, **kwargs):
        self.finalized.append((status, kwargs))

    def expire(self):
        pass


@pytest.fixture
def rig(tmp_path):
    events = []
    robot = Robot(events)
    policy = Policy(robot, .1, tmp_path)
    policy.apply_native_limits(set(NAMES))
    controller = worker.IsaacController.__new__(worker.IsaacController)
    controller.np, controller.action_type = np, SimpleNamespace
    controller.robot, controller.world, controller.velocity_policy = robot, World(robot, events), policy
    controller.rotational, controller.max_joint_speed = set(NAMES), .1
    controller.robot_prim, controller.cameras = "/World/Robot", {}
    controller.commands, controller.recordings = worker.CommandQueue(), Recording()
    controller.recording_required = False
    return SimpleNamespace(c=controller, p=policy, r=robot, w=controller.world, events=events)


def command(operation, arguments=None):
    return worker.Command(operation, arguments or {}, time.time() + 60)


def read_ref(ref):
    path = Path(ref["path"])
    assert path.is_file()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ref["sha256"]
    return json.loads(path.read_text(encoding="utf-8"))


def test_native_fp32_floor_mapping_and_stricter_existing_limits(tmp_path):
    robot = Robot([])
    robot._articulation_view.limits[0, 2] = np.float32(.03)
    policy = Policy(robot, .1, tmp_path)
    policy.apply_native_limits(set(NAMES))
    values, indices, joint_indices = robot._articulation_view.sets[0]
    floor = np.nextafter(np.float32(.1), np.float32(0))
    assert values.dtype == np.float32 and values.shape == (1, 6)
    assert all(float(value) <= .1 for value in values[0])
    assert values[0, 0] == floor and values[0, 2] == np.float32(.03)
    np.testing.assert_array_equal(indices, np.array([0], dtype=np.int32))
    np.testing.assert_array_equal(joint_indices, np.arange(6, dtype=np.int32))
    report = policy.report()
    assert report["mapping"] == [{"name": name, "native_index": index, "unit": "radian/second"}
                                  for index, name in enumerate(NAMES)]
    assert report["native_readback_limits"] == report["applied_native_limits"]


@pytest.mark.parametrize("fault", ["invalid_handle", "missing_handle", "noop", "wrong_shape", "fp64", "nan", "zero", "bad_count", "bad_index", "nonrotation"])
def test_invalid_native_application_blocks_and_never_dispatches(tmp_path, fault):
    robot = Robot([])
    view = robot._articulation_view
    rotational = set(NAMES)
    if fault == "invalid_handle": view.valid = False
    elif fault == "missing_handle": robot._articulation_view = None
    elif fault == "noop": view.noop = True
    elif fault == "wrong_shape": view.limits = np.ones(6, dtype=np.float32)
    elif fault == "fp64": view.limits = view.limits.astype(np.float64)
    elif fault == "nan": view.limits[0, 0] = np.nan
    elif fault == "zero": view.limits[0, 0] = 0
    elif fault == "bad_count": view.count = 2
    elif fault == "bad_index": robot.get_dof_index = lambda name: 0
    elif fault == "nonrotation": rotational.remove("gripper")
    policy = Policy(robot, .1, tmp_path)
    with pytest.raises(PolicyError, match="native_limit_unavailable"):
        policy.apply_native_limits(rotational)
    with pytest.raises(PolicyError, match="blocked"):
        policy.require_ready()
    assert not robot.actions and policy.report()["status"] == "blocked"


@pytest.mark.parametrize("fault", ["readback", "handle"])
def test_changed_native_proof_blocks_before_actuation(rig, fault):
    if fault == "readback": rig.r._articulation_view.limits[0, 0] = 10
    else: rig.r._articulation_view.valid = False
    with pytest.raises(PolicyError):
        rig.c.execute(command("move_joints", {"targets": {"shoulder_pan": 1.5}, "duration": "auto"}))
    assert not rig.r.actions and rig.w.steps == 0 and not rig.w.playing


def test_trace_all_six_every_step_and_strict_signed_boundary(rig):
    rig.w.velocity_samples = [[.1, -.1, 0, .05, -.08, .1], [0] * 6, [.01] * 6]
    rig.c.execute(command("step", {"steps": 3}))
    report = rig.p.report()
    summary = read_ref(report["last_trace_summary_ref"])
    trace_path = Path(summary["trace_ref"]["path"])
    assert hashlib.sha256(trace_path.read_bytes()).hexdigest() == summary["trace_ref"]["sha256"]
    rows = [json.loads(line) for line in trace_path.read_text().splitlines()]
    samples = [row for row in rows if row["type"] == "velocity_sample"]
    assert len(rows) == 5 and len(samples) == 3
    assert [row["explicit_step_sequence"] for row in samples] == [1, 2, 3]
    assert [row["trace_sample_sequence"] for row in samples] == [1, 2, 3]
    assert all(set(row["signed_joint_velocities_radians_per_second"]) == set(NAMES) for row in samples)
    assert all(not row["strict_configured_limit_exceedances"] for row in samples)
    assert summary["samples"] == 3 and summary["strict_violating_samples"] == 0
    assert summary["all_six_joints_sampled_after_every_explicit_step"] is True
    assert report["coverage"]["explicit_physics_steps"] == report["coverage"]["complete_six_joint_samples"] == 3
    assert report["coverage"]["subsampling"] is False
    assert report["peak_absolute_velocities_radians_per_second"]["gripper"] == .1
    assert report["coverage"]["internal_reset_and_camera_steps_covered"] is False


@pytest.mark.parametrize("signed", [np.nextafter(.1, 1), np.nextafter(-.1, -1), -.11518])
def test_intermediate_uncommanded_joint_overspeed_stops_and_preserves_requested_targets(rig, signed):
    # Command shoulder only. An uncommanded gripper briefly exceeds the bound;
    # a later below-bound sample must never erase that violation.
    rig.w.velocity_samples = [[0] * 6, [0, 0, 0, 0, 0, signed], [0] * 6]
    targets = {"shoulder_pan": 1.5}
    with pytest.raises(PolicyError, match="physical_speed_violation"):
        rig.c.execute(command("move_joints", {"targets": targets, "duration": "auto"}))
    assert rig.w.steps == len(rig.r.actions) == 2
    assert len(rig.w.velocity_samples) == 1 and not rig.w.playing
    assert all(np.array_equal(action.joint_indices, [0]) for action in rig.r.actions)
    assert rig.p.failure["original_request"]["arguments"]["targets"] == targets
    assert rig.p.report()["strict_violating_samples"] == 1
    summary = read_ref(rig.p.last_summary_ref)
    assert summary["request"]["arguments"]["targets"] == targets
    assert summary["peak_absolute_velocities_radians_per_second"]["gripper"] == abs(signed)
    before = len(rig.r.actions)
    with pytest.raises(PolicyError): rig.c.execute(command("step", {"steps": 1}))
    assert len(rig.r.actions) == before and rig.w.steps == 2


def test_move_receipt_has_complete_trace_and_unchanged_commanded_policy(rig):
    rig.w.dt = 1
    targets = dict(zip(NAMES, [1.5, -1.5, .5, -.3, 3, .7]))
    result = rig.c.execute(command("move_joints", {"targets": targets, "duration": "auto"}))
    assert result["motion_policy"] == {"automatic_duration": "smoothstep_native_limits_v1", "max_joint_speed": .1,
                                       "trajectory": "cubic_smoothstep", "limit_applies_to": "commanded_trajectory"}
    assert result["motion"]["requested_targets"] == result["motion"]["targets"] == targets
    assert result["motion"]["computed_duration_seconds"] == 45
    assert result["motion"]["limit_applies_to"] == "commanded_trajectory"
    assert read_ref(result["motion"]["physical_speed_trace_summary_ref"])["samples"] == 45
    assert len(rig.r.actions) == 45
    np.testing.assert_array_equal(rig.r.actions[-1].joint_positions, list(targets.values()))


def test_hard_reset_reapplies_stricter_limits_after_reset_and_pauses(rig):
    rig.r._articulation_view.limits[0, 3] = np.float32(.02)
    # Establish the stricter current native limit before the hard rebuild.
    rig.p.applied["wrist_flex"] = float(np.float32(.02))
    rig.p.readback["wrist_flex"] = float(np.float32(.02))
    before = rig.p.generation
    rig.events.clear()
    rig.c.execute(command("reset"))
    assert rig.events[:3] == ["reset", "pause", "native_set"]
    assert rig.events.count("render") == 3 and "step" not in rig.events and "action" not in rig.events
    assert rig.p.generation == before + 1
    assert rig.p.readback["wrist_flex"] == float(np.float32(.02))
    assert all(value <= .1 for value in rig.p.readback.values())


def test_reset_rechecks_native_readback_after_internal_render(rig):
    rig.w.render_hook = lambda: rig.r._articulation_view.limits.fill(10)
    with pytest.raises(PolicyError, match="readback_changed"):
        rig.c.execute(command("reset"))
    assert rig.p.blocked and not rig.w.playing and rig.w.steps == 0 and not rig.r.actions


def test_hard_reset_setter_failure_blocks_before_next_motion(rig):
    rig.r._articulation_view.noop = True
    with pytest.raises(PolicyError, match="native_limit_unavailable"):
        rig.c.execute(command("reset"))
    assert rig.p.blocked and not rig.w.playing and not rig.r.actions
    with pytest.raises(PolicyError): rig.c.execute(command("play"))
    assert rig.w.steps == 0


@pytest.mark.parametrize("bad", [None, [0] * 5, [0, 0, float("nan"), 0, 0, 0]])
def test_missing_or_nonfinite_all_joint_measurement_blocks(rig, bad):
    rig.r.get_joint_velocities = lambda: bad
    with pytest.raises(PolicyError, match="measurement_unavailable"):
        rig.c.execute(command("step", {"steps": 2}))
    assert rig.w.steps == 1 and not rig.w.playing and rig.p.blocked
    assert rig.p.report()["coverage"]["all_explicit_steps_sampled"] is False


@pytest.mark.parametrize("failure_phase", ["sample", "trace_end", "summary"])
def test_trace_io_failure_pauses_blocks_closes_and_does_not_retry(rig, monkeypatch, failure_phase):
    original_append = rig.p._append
    streams = []
    def append(value):
        if rig.p.trace is not None:
            streams.append(rig.p.trace["stream"])
        if ((failure_phase == "sample" and value["type"] == "velocity_sample")
                or (failure_phase == "trace_end" and value["type"] == "trace_end")):
            raise OSError("synthetic trace disk failure")
        return original_append(value)
    monkeypatch.setattr(rig.p, "_append", append)
    if failure_phase == "summary":
        original_write = policy_module._write_new
        def write(path, value):
            if str(path).endswith(".summary.json"):
                raise OSError("synthetic summary disk failure")
            return original_write(path, value)
        monkeypatch.setattr(policy_module, "_write_new", write)
    with pytest.raises(PolicyError, match="trace_failure"):
        rig.c.execute(command("step", {"steps": 2}))
    assert rig.p.blocked and not rig.w.playing and rig.p.trace is None
    assert streams and all(stream.closed for stream in streams)
    expected_steps = 1 if failure_phase == "sample" else 2
    assert rig.w.steps == expected_steps
    with pytest.raises(PolicyError): rig.c.execute(command("step", {"steps": 1}))
    assert rig.w.steps == expected_steps and not rig.r.actions


def test_trace_finalization_failure_still_finalizes_action_recording(rig, monkeypatch):
    rig.c.recordings.active = True
    rig.c.recordings.begin = lambda *args: None
    rig.c.recordings.capture_frame = lambda *args: None
    original_append = rig.p._append
    def append(value):
        if value["type"] == "trace_end": raise OSError("synthetic finalization failure")
        return original_append(value)
    monkeypatch.setattr(rig.p, "_append", append)
    # Overspeed initiates trace finalization inside sample_after_step; its I/O
    # failure must still clean up the separately armed recording.
    rig.w.velocity_samples = [[.2, 0, 0, 0, 0, 0]]
    with pytest.raises(PolicyError):
        rig.c.execute(command("move_joints", {"targets": {"shoulder_pan": .1}, "duration": "auto"}))
    assert rig.c.recordings.finalized and rig.c.recordings.finalized[-1][0] == "error"
    assert not rig.w.playing and rig.p.trace is None


def test_trace_start_write_failure_prevents_first_motor_and_closes_file(rig, monkeypatch):
    streams = []
    def fail(value):
        streams.append(rig.p.trace["stream"])
        raise OSError("synthetic start write failure")
    monkeypatch.setattr(rig.p, "_append", fail)
    with pytest.raises(PolicyError, match="trace_failure"):
        rig.c.execute(command("move_joints", {"targets": {"shoulder_pan": 1.5}, "duration": "auto"}))
    assert rig.p.blocked and rig.p.trace is None and not rig.r.actions and rig.w.steps == 0
    assert not rig.w.playing and streams[0].closed


@pytest.mark.parametrize("operation", ["state", "health", "runtime_info", "scene_manifest"])
def test_observation_never_steps_or_sets_native_limits(rig, monkeypatch, operation):
    inspection = importlib.import_module(PACKAGE + ".inspection")
    monkeypatch.setattr(inspection, "collect_runtime_info", lambda c: {"simulation": {"inspection_advances_simulation": False}})
    monkeypatch.setattr(inspection, "collect_scene_manifest", lambda c: {"configured_robot": {"joint_max_velocities": c.robot._articulation_view.get_joint_max_velocities().tolist()}})
    rig.events.clear()
    before = len(rig.r._articulation_view.sets)
    result = rig.c.execute(command(operation))
    assert result and not rig.events and len(rig.r._articulation_view.sets) == before
    assert rig.p.explicit_steps == 0 and rig.p.trace is None
    if operation == "runtime_info": assert result["simulation"]["physical_speed_policy"]["status"] == "verified"


def test_background_steps_are_traced_without_a_move_command(rig):
    rig.c.execute(command("play"))
    rig.w.velocity_samples = [[.04] * 6, [-.03] * 6]
    rig.c.step_physics()
    rig.c.step_physics()
    rig.c.execute(command("pause"))
    summary = read_ref(rig.p.last_summary_ref)
    assert summary["request"] == {"operation": "play", "arguments": {}}
    assert summary["samples"] == 2 and rig.p.sample_count == rig.w.steps == 2
    assert not rig.r.actions and not rig.w.playing


def test_empty_world_lifecycle_does_not_require_robot_policy(rig):
    rig.c.robot, rig.c.velocity_policy = None, None
    rig.w.robot = None
    rig.c.execute(command("play"))
    rig.c.step_physics()
    rig.c.execute(command("pause"))
    rig.c.execute(command("reset"))
    rig.c.execute(command("step", {"steps": 2}))
    assert rig.w.steps == 3 and not rig.w.playing
    assert rig.c.state()["physical_speed_policy"]["status"] == "unavailable"
    with pytest.raises(ValueError, match="No robot"):
        rig.c.execute(command("move_joints", {"targets": {"shoulder_pan": 1}, "duration": "auto"}))


@pytest.mark.parametrize("operation,arguments", [("state", {"joint_velocity_trace_dir": "C:/bad"}),
    ("move_joints", {"targets": {"shoulder_pan": 0}, "duration": "auto", "trace_path": "C:/bad"})])
def test_network_command_cannot_choose_trace_directory(operation, arguments):
    with pytest.raises(ValueError, match="arguments"):
        worker.parse_command({"operation": operation, "arguments": arguments, "deadline": time.time() + 10})


@pytest.mark.parametrize("path", ["relative/path", "\\\\server\\share\\trace", "//server/share/trace"])
def test_trace_root_rejects_remote_or_relative_path(path):
    with pytest.raises(ValueError, match="trusted absolute local"):
        Policy(Robot([]), .1, path)


def install_constructor_stubs(monkeypatch, world, robot):
    """Call the actual constructor without importing or starting the SDK."""
    stage = SimpleNamespace(GetPrimAtPath=lambda path: SimpleNamespace(IsValid=lambda: True))
    modules = {
        "omni": {}, "omni.usd": {"get_context": lambda: SimpleNamespace(get_stage=lambda: stage)},
        "omni.physics": {}, "omni.physics.tensors": {"DofType": SimpleNamespace(Rotation="rotation")},
        "isaacsim": {}, "isaacsim.core": {}, "isaacsim.core.api": {"World": lambda **kwargs: world},
        "isaacsim.core.prims": {"SingleArticulation": lambda **kwargs: robot},
        "isaacsim.core.utils": {}, "isaacsim.core.utils.stage": {"open_stage": lambda path: True, "is_stage_loading": lambda: False},
        "isaacsim.core.utils.types": {"ArticulationAction": SimpleNamespace}, "pxr": {"UsdGeom": SimpleNamespace()},
    }
    for name, values in modules.items():
        module = ModuleType(name)
        module.__dict__.update(values)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["omni"].usd = sys.modules["omni.usd"]
    monkeypatch.setattr(worker, "RecordingManager", lambda *args, **kwargs: Recording())


@pytest.mark.parametrize("with_robot", [True, False])
def test_actual_constructor_applies_after_startup_reset_without_changing_empty_world(tmp_path, monkeypatch, with_robot):
    events = []
    robot = Robot(events) if with_robot else None
    world = World(robot, events)
    install_constructor_stubs(monkeypatch, world, robot)
    config = SimpleNamespace(robot_prim="/World/Robot" if with_robot else None, stage=None, max_joint_speed=.1,
                             joint_velocity_trace_dir=str(tmp_path), camera=[], recording_dir=str(tmp_path))
    controller = worker.IsaacController(SimpleNamespace(update=lambda: None), config, worker.CommandQueue())
    assert events[:2] == ["reset", "pause"] and world.steps == 0 and not world.playing
    if with_robot:
        assert events[2] == "native_set" and controller.velocity_policy.generation == 1
        assert set(controller.rotational) == set(NAMES) and not robot.actions
    else:
        assert events == ["reset", "pause"] and controller.velocity_policy is None


@pytest.mark.parametrize("failure", ["overspeed", "write", "finalize"])
def test_actual_main_background_loop_fault_cleanup_without_network_or_sdk(rig, monkeypatch, failure):
    app = SimpleNamespace(close=lambda: rig.events.append("app_close"))
    iterations = iter([True, False])
    app.is_running = lambda: next(iterations)
    sdk = ModuleType("isaacsim")
    sdk.SimulationApp = lambda options: app
    monkeypatch.setitem(sys.modules, "isaacsim", sdk)
    rig.w.playing = True
    rig.w.velocity_samples = [[0, 0, .12 if failure == "overspeed" else .02, 0, 0, 0]]
    original_append = rig.p._append
    def append(value):
        if ((failure == "write" and value["type"] == "velocity_sample")
                or (failure == "finalize" and value["type"] == "trace_end")):
            raise OSError("synthetic background trace failure")
        return original_append(value)
    monkeypatch.setattr(rig.p, "_append", append)
    server = SimpleNamespace(serve_forever=lambda: None, shutdown=lambda: rig.events.append("server_shutdown"),
                             server_close=lambda: rig.events.append("server_close"))
    monkeypatch.setattr(worker, "IsaacController", lambda *args: rig.c)
    monkeypatch.setattr(worker, "BoundedHTTPServer", lambda *args: server)
    monkeypatch.setattr(worker.threading, "Thread", lambda **kwargs: SimpleNamespace(start=lambda: None))
    monkeypatch.setenv("ISAAC_WORKER_TOKEN", "fake-disposable-cpu-token-" * 2)
    monkeypatch.setattr(sys, "argv", ["run_worker.py"])
    worker.main()
    assert rig.w.steps == 1 and rig.p.blocked and not rig.w.playing
    assert not rig.r.actions
    assert rig.events[-3:] == ["server_shutdown", "server_close", "app_close"]
    assert rig.c.recordings.finalized[-1][0] == "shutdown"


def test_actual_manifest_native_limit_readout_is_passive_and_all_six_rotational(rig, monkeypatch):
    inspection = importlib.import_module(PACKAGE + ".inspection")
    monkeypatch.setitem(sys.modules, "omni.physics.tensors", SimpleNamespace(DofType=SimpleNamespace(Rotation="rotation", Translation="translation")))
    monkeypatch.setattr(inspection, "native_dof_paths", lambda robot: (["/World/Robot/" + name for name in NAMES], "fake native view"))
    monkeypatch.setattr(inspection, "live_root_info", lambda robot: {"status": "unavailable"})
    monkeypatch.setattr(inspection, "native_shape_metadata", lambda robot: {"status": "unavailable"})
    monkeypatch.setattr(inspection, "native_kinematics", lambda robot: {"status": "unavailable"})
    monkeypatch.setattr(inspection, "native_drive_targets", lambda robot, joints: {"status": "unavailable"})
    rig.events.clear()
    result = inspection.configured_robot_info(rig.c)
    assert not rig.events
    assert [row["runtime_name"] for row in result["runtime_joints"]] == NAMES
    assert all(row["native_dof_type"] == "rotation" and row["velocity_unit"] == "radian/second"
               for row in result["runtime_joints"])
    observed = result["live_actuator"]["joint_max_velocities"]
    assert observed["status"] == "available"
    np.testing.assert_array_equal(observed["value"], rig.r._articulation_view.limits)
    assert all(value <= .1 for value in observed["value"][0])


@pytest.mark.parametrize("path_mode", ["local", "remote", "missing"])
def test_actual_powershell_launcher_forwards_only_trusted_local_trace_path(tmp_path, path_mode):
    # A disposable python.bat captures its arguments and exits. It never runs
    # the worker path passed to it; no Isaac installation or credentials used.
    scripts, install = tmp_path / "scripts", tmp_path / "fake-isaac"
    scripts.mkdir()
    install.mkdir()
    script = scripts / "start-worker.ps1"
    shutil.copyfile(STAGE / "scripts/start-worker.ps1", script)
    escaped_root = str(tmp_path).replace("'", "''")
    (scripts / "secrets.ps1").write_text("$projectRoot = '" + escaped_root + "'\n", encoding="utf-8")
    captured = tmp_path / "captured.json"
    capture_script = tmp_path / "capture.py"
    capture_script.write_text("import json,sys\nfrom pathlib import Path\nPath(" + repr(str(captured)) + ").write_text(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    (install / "python.bat").write_text('@echo off\r\n"' + sys.executable + '" -B "' + str(capture_script) + '" %*\r\nexit /b %errorlevel%\r\n', encoding="utf-8")
    args = ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(script), "-IsaacRoot", str(install),
            "-RobotPrim", "/World/Robot", "-MaxJointSpeed", "0.1"]
    trace = tmp_path / "velocity-traces"
    if path_mode != "missing":
        args += ["-JointVelocityTraceDir", str(trace) if path_mode == "local" else "\\\\server\\share\\trace"]
    result = subprocess.run(args, capture_output=True, text=True, timeout=20)
    if path_mode == "local":
        assert result.returncode == 0, result.stderr
        forwarded = json.loads(captured.read_text())
        assert forwarded == [str(tmp_path / "worker/run_worker.py"), "--max-joint-speed", "0.1",
                             "--joint-velocity-trace-dir", str(trace), "--robot-prim", "/World/Robot"]
    else:
        assert result.returncode != 0 and not captured.exists()
        assert "trusted local" in result.stderr or "absolute local" in result.stderr

