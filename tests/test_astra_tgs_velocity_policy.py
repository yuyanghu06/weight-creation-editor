"""Independent CPU fixtures for the staged G03 TGS setting.

All USD/robot/world objects are fakes. Only the two named launcher tests may
start a disposable argument-capture process; no Isaac, service or network starts.
"""
import ast
from copy import deepcopy
import importlib
import importlib.util
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "milestones/astra-large-goals-20261116/staged-G03-physics"
API = ROOT.parent / "headless-isaac-sim-api"
PACKAGE = "g03_tgs_independent_cpu"
package = ModuleType(PACKAGE)
package.__path__ = [str(STAGE / "worker"), str(API / "worker")]
sys.modules[PACKAGE] = package


def staged(name):
    return importlib.import_module(PACKAGE + "." + name)


worker = staged("run_worker")
module = staged("tgs_velocity_policy")
Error = module.TgsVelocityPolicyError
FLAG = "physxScene:enableExternalForcesEveryIteration"

# Independent copy of retained fixtures; its global bindings explicitly select
# this staged worker and the current unchanged numerical velocity helper.
spec = importlib.util.spec_from_file_location("_g03_tgs_physical_fixture", ROOT / "tests/test_astra_physical_speed_policy.py")
physical = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = physical
spec.loader.exec_module(physical)
physical.worker = worker
physical.policy_module = staged("joint_velocity_policy")
physical.Policy = physical.policy_module.JointVelocityPolicy
physical.PolicyError = physical.policy_module.JointVelocityPolicyError
physical.PACKAGE, physical.STAGE = PACKAGE, STAGE


@pytest.fixture(autouse=True)
def no_live_io(monkeypatch, request):
    def forbidden(*args, **kwargs):
        raise AssertionError("No live network or process is allowed in these CPU fixtures")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    if not request.node.name.startswith("test_disposable_launcher_"):
        class ForbiddenPopen(subprocess.Popen):
            def __init__(self, *args, **kwargs): forbidden()
        monkeypatch.setattr(subprocess, "Popen", ForbiddenPopen)


class Scene: pass
class RootAPI: pass


class Layer:
    def __init__(self, name):
        self.identifier, self.specs = name, {}

    def GetAttributeAtPath(self, path): return self.specs.get(str(path))
    def ExportToString(self): return repr(sorted((k, v.default, v.typeName) for k, v in self.specs.items()))


class Attr:
    def __init__(self, stage, path, value, dtype):
        self.stage, self.path, self.default, self.dtype = stage, path, value, dtype
        self.valid = True

    def IsValid(self): return self.valid
    def GetPath(self): return self.path
    def GetTypeName(self): return self.dtype
    def Get(self):
        self.stage.events.append("read:" + self.path)
        spec = self.stage.session.specs.get(self.path)
        return spec.default if spec is not None else self.default

    def Set(self, value):
        self.stage.events.append("write:" + self.path)
        if self.stage.noop: return True
        layer = self.stage.target
        layer.specs[self.path] = NS(default=value, typeName=self.dtype, layer=layer)
        return self.stage.setter_result


class Prim:
    def __init__(self, stage, path, *, scene=False, root=False):
        self.stage, self.path, self.scene, self.root = stage, path, scene, root
        self.valid, self.has_physx = True, True
        self.attrs = {}

    def IsValid(self): return self.valid
    def IsA(self, kind): return self.scene and kind is Scene
    def GetPath(self): return self.path
    def HasAPI(self, kind):
        if kind is RootAPI: return self.root
        if kind is SceneAPI: return self.scene and self.has_physx
        if kind is ArticulationAPI: return self.root and self.has_physx
        return False


class Stage:
    def __init__(self, *, initial=False, gpu=False):
        self.root, self.session = Layer("immutable.usda"), Layer("anon:session")
        self.target = self.root
        self.events, self.noop, self.setter_result = [], False, True
        self.selected = "/Simulation/ActualPhysicsScene"
        self.prims = {self.selected: Prim(self, self.selected, scene=True),
                      "/UnusedScene": Prim(self, "/UnusedScene", scene=True),
                      "/RobotA/base": Prim(self, "/RobotA/base", root=True),
                      "/RobotB": Prim(self, "/RobotB", root=True)}
        for prim in self.prims.values():
            if prim.scene:
                values = {"EnableExternalForcesEveryIteration": (FLAG, initial, "bool"),
                          "SolverType": ("physxScene:solverType", "TGS", "token"),
                          "EnableGPUDynamics": ("physxScene:enableGPUDynamics", gpu, "bool")}
                for name, value in (("MinPosition", 1), ("MaxPosition", 255), ("MinVelocity", 0), ("MaxVelocity", 255)):
                    suffix = name[0].lower() + name[1:] + "IterationCount"
                    values[name + "IterationCount"] = ("physxScene:" + suffix, value, "uint")
            else:
                values = {"SolverPositionIterationCount": ("physxArticulation:solverPositionIterationCount", 32 if prim.path.endswith("base") else 64, "int"),
                          "SolverVelocityIterationCount": ("physxArticulation:solverVelocityIterationCount", 4 if prim.path.endswith("base") else 8, "int")}
            prim.attrs = {name: Attr(self, prim.path + "." + suffix, value, dtype)
                          for name, (suffix, value, dtype) in values.items()}

    def GetRootLayer(self): return self.root
    def GetSessionLayer(self): return self.session
    def GetEditTarget(self): return NS(GetLayer=lambda: self.target)
    def GetPrimAtPath(self, path): return self.prims.get(str(path))
    def Traverse(self): return iter(self.prims.values())


class EditContext:
    def __init__(self, stage, layer): self.stage, self.layer = stage, layer
    def __enter__(self):
        self.old = self.stage.target
        if not getattr(self.stage, "wrong_edit_target", False): self.stage.target = self.layer
    def __exit__(self, *args): self.stage.target = self.old


class SceneAPI:
    def __init__(self, prim): self.prim = prim
    def __getattr__(self, name):
        if name.startswith("Get") and name.endswith("Attr"):
            return lambda: self.prim.attrs[name[3:-4]]
        raise AttributeError(name)
    def CreateEnableExternalForcesEveryIterationAttr(self, value):
        self.prim.stage.events.append("create:" + FLAG)
        attr = self.prim.attrs["EnableExternalForcesEveryIteration"]
        attr.Set(value)  # USD's default-value authoring, followed by explicit Set.
        return attr


class ArticulationAPI(SceneAPI): pass


def modules():
    return dict(usd_module=NS(EditContext=EditContext), usd_physics_module=NS(Scene=Scene, ArticulationRootAPI=RootAPI),
                physx_schema_module=NS(PhysxSceneAPI=SceneAPI, PhysxArticulationAPI=ArticulationAPI),
                sdf_module=NS(ValueTypeNames=NS(Bool="bool", Token="token", UInt="uint", Int="int")))


def world_for(stage):
    return NS(is_playing=lambda: False, get_physics_context=lambda: NS(prim_path=stage.selected), get_physics_dt=lambda: 1 / 60)


def policy(stage=None, world=None, **overrides):
    stage = stage or Stage()
    return module.TgsVelocityPolicy(stage, world or world_for(stage), **{**modules(), **overrides}), stage


def flag(stage): return stage.prims[stage.selected].attrs["EnableExternalForcesEveryIteration"]


def test_actual_staged_sources_and_unchanged_current_velocity_and_solver_modules():
    assert Path(worker.__file__).resolve() == (STAGE / "worker/run_worker.py").resolve()
    assert Path(module.__file__).resolve() == (STAGE / "worker/tgs_velocity_policy.py").resolve()
    assert Path(staged("joint_velocity_policy").__file__).resolve() == (API / "worker/joint_velocity_policy.py").resolve()
    assert Path(staged("solver_order_policy").__file__).resolve() == (API / "worker/solver_order_policy.py").resolve()


@pytest.mark.parametrize("initial,gpu", [(False, False), (True, False), (False, True)])
def test_one_distinct_flag_session_only_actual_scene_maps_and_honest_readbacks(initial, gpu):
    stage = Stage(initial=initial, gpu=gpu)
    original = stage.root.ExportToString()
    before = {p.path: {n: a.default for n, a in p.attrs.items()} for p in stage.Traverse()}
    p, _ = policy(stage)
    report = p.report()
    assert stage.root.ExportToString() == original and stage.target is stage.root
    assert set(stage.session.specs) == {stage.selected + "." + FLAG}
    assert all(v == before[prim.path][name] for prim in stage.Traverse() for name, v in ((n, a.default) for n, a in prim.attrs.items()))
    assert report["initial_composed_value"] is initial and report["condition_changed"] is (not initial)
    assert report["gpu_dynamics_enabled"] is gpu and report["solver_type"] == "TGS"
    assert report["articulation_roots"] == ["/RobotA/base", "/RobotB"] and report["articulation_root_count"] == 2
    assert report["position_solver_iterations"] == {"/RobotA/base": 32, "/RobotB": 64}
    assert report["velocity_solver_iterations"] == {"/RobotA/base": 4, "/RobotB": 8}
    assert report["physics_dt_seconds"] == 1 / 60 and report["unchanged_settings_verified"]
    assert report["native_cpp_flag_readback_verified"] is False and report["effect_on_speed_limit"] == "unproven_until_normal_counted_rollout"
    assert report["readback_value"] and report["session_layer_override"] and report["applied_before_first_reset"]
    writes = [v for v in stage.events if v.startswith("write:")]
    assert set(writes) == {"write:" + flag(stage).path}


@pytest.mark.parametrize("fault", ["playing", "missing_scene", "wrong_scene", "wrong_path", "no_physx", "root_session", "no_session", "wrong_edit", "noop", "setter_false", "flag_dtype", "flag_value", "flag_path", "PGS", "solver_dtype", "gpu_value", "gpu_dtype", "clamp_dtype", "clamp_bool", "root_no_physx", "root_iter_dtype", "root_iter_bool", "dt_zero", "dt_nan", "dt_bool", "missing_getter", "missing_creator"])
def test_invalid_or_unsupported_configuration_blocks_without_root_write(fault):
    stage = Stage(); world = world_for(stage); attrs = stage.prims[stage.selected].attrs; mods = {}
    if fault == "playing": world.is_playing = lambda: True
    elif fault == "missing_scene": stage.prims[stage.selected].valid = False
    elif fault == "wrong_scene": stage.prims[stage.selected].scene = False
    elif fault == "wrong_path": world.get_physics_context = lambda: NS(prim_path="/")
    elif fault == "no_physx": stage.prims[stage.selected].has_physx = False
    elif fault == "root_session": stage.session = stage.root
    elif fault == "no_session": stage.GetSessionLayer = lambda: None
    elif fault == "wrong_edit": stage.wrong_edit_target = True
    elif fault == "noop": stage.noop = True
    elif fault == "setter_false": stage.setter_result = False
    elif fault == "flag_dtype": flag(stage).dtype = "float"
    elif fault == "flag_value": flag(stage).default = 1
    elif fault == "flag_path": flag(stage).path = "/UnusedScene." + FLAG
    elif fault == "PGS": attrs["SolverType"].default = "PGS"
    elif fault == "solver_dtype": attrs["SolverType"].dtype = "string"
    elif fault == "gpu_value": attrs["EnableGPUDynamics"].default = 0
    elif fault == "gpu_dtype": attrs["EnableGPUDynamics"].dtype = "token"
    elif fault == "clamp_dtype": attrs["MaxPositionIterationCount"].dtype = "int"
    elif fault == "clamp_bool": attrs["MaxPositionIterationCount"].default = True
    elif fault == "root_no_physx": stage.prims["/RobotB"].has_physx = False
    elif fault == "root_iter_dtype": stage.prims["/RobotB"].attrs["SolverPositionIterationCount"].dtype = "uint"
    elif fault == "root_iter_bool": stage.prims["/RobotB"].attrs["SolverVelocityIterationCount"].default = False
    elif fault.startswith("dt_"): world.get_physics_dt = lambda: {"dt_zero": 0, "dt_nan": float("nan"), "dt_bool": True}[fault]
    elif fault == "missing_getter":
        class Missing(SceneAPI): GetEnableExternalForcesEveryIterationAttr = None
        mods["physx_schema_module"] = NS(PhysxSceneAPI=Missing, PhysxArticulationAPI=ArticulationAPI)
        stage.prims[stage.selected].HasAPI = lambda kind: kind is Missing
    elif fault == "missing_creator":
        class Missing(SceneAPI): CreateEnableExternalForcesEveryIterationAttr = None
        mods["physx_schema_module"] = NS(PhysxSceneAPI=Missing, PhysxArticulationAPI=ArticulationAPI)
        stage.prims[stage.selected].HasAPI = lambda kind: kind is Missing
    with pytest.raises(Error, match="tgs_velocity_policy_blocked"):
        policy(stage, world, **mods)
    assert not stage.root.specs


@pytest.mark.parametrize("fault", ["false", "session_lost", "session_changed", "scene_changed", "solver_changed", "gpu_changed", "iteration_changed", "clamp_changed", "root_added", "dt_changed"])
def test_later_change_is_sticky_and_never_repaired(fault):
    p, stage = policy(); attr = flag(stage)
    if fault == "false": stage.session.specs[attr.path].default = False
    elif fault == "session_lost": stage.session.specs.clear()
    elif fault == "session_changed": stage.session = Layer("replacement")
    elif fault == "scene_changed": stage.selected = "/UnusedScene"
    elif fault == "solver_changed": stage.prims[stage.selected].attrs["SolverType"].default = "PGS"
    elif fault == "gpu_changed": stage.prims[stage.selected].attrs["EnableGPUDynamics"].default = True
    elif fault == "iteration_changed": stage.prims["/RobotA/base"].attrs["SolverVelocityIterationCount"].default = 5
    elif fault == "clamp_changed": stage.prims[stage.selected].attrs["MaxVelocityIterationCount"].default = 99
    elif fault == "root_added": stage.prims["/RobotC"] = Prim(stage, "/RobotC", root=True)
    elif fault == "dt_changed": p.world.get_physics_dt = lambda: 1 / 120
    writes = len([v for v in stage.events if v.startswith("write:")])
    with pytest.raises(Error): p.verify("after_reset")
    if fault == "false": stage.session.specs[attr.path].default = True
    with pytest.raises(Error): p.verify("next_mutation")
    assert p.report()["status"] == "blocked" and p.report()["readback_value"] is None
    assert len([v for v in stage.events if v.startswith("write:")]) == writes


def test_report_and_successful_verify_are_observational_and_receipt_stable():
    p, stage = policy(); before = p.report(); writes = stage.events.count("write:" + flag(stage).path)
    p.verify("after_camera"); assert p.report() == before
    assert stage.events.count("write:" + flag(stage).path) == writes
    stage.session.specs[flag(stage).path].default = False
    assert p.report()["status"] == "blocked" and flag(stage).Get() is False


@pytest.fixture
def enabled_rig(tmp_path):
    rig = physical.rig.__wrapped__(tmp_path)
    rig.stage = Stage(); rig.stage.events = rig.events
    rig.w.dt = 1 / 60
    rig.w.get_physics_context = lambda: NS(prim_path=rig.stage.selected)
    rig.c.tgs_velocity_update, _ = policy(rig.stage, rig.w)
    rig.boundaries = []
    original = rig.c.tgs_velocity_update.verify
    rig.c.tgs_velocity_update.verify = lambda boundary: (rig.boundaries.append(boundary), original(boundary))[-1]
    return rig


def test_actual_constructor_authors_before_first_reset_and_preserves_32_4_dt(tmp_path, monkeypatch):
    events = []; robot = physical.Robot(events); world = physical.World(robot, events); world.dt = 1 / 60
    stage = Stage(); stage.events = events; stage.prims["/World/Robot"] = Prim(stage, "/World/Robot")
    world.get_physics_context = lambda: NS(prim_path=stage.selected)
    physical.install_constructor_stubs(monkeypatch, world, robot)
    monkeypatch.setattr(sys.modules["omni.usd"], "get_context", lambda: NS(get_stage=lambda: stage))
    boundaries = []; constructor_kwargs = []
    def make_world(**kwargs): constructor_kwargs.append(kwargs); return world
    monkeypatch.setattr(sys.modules["isaacsim.core.api"], "World", make_world)
    def construct(s, w):
        p, _ = policy(s, w); original = p.verify
        p.verify = lambda boundary: (boundaries.append(boundary), original(boundary))[-1]
        return p
    monkeypatch.setattr(worker, "TgsVelocityPolicy", construct)
    config = NS(robot_prim="/World/Robot", stage=None, max_joint_speed=.1, joint_speed_guard_tolerance=1e-6,
                native_joint_speed_headroom=0, joint_velocity_trace_dir=str(tmp_path), camera=[], recording_dir=str(tmp_path),
                enable_external_forces_every_iteration=True)
    c = worker.IsaacController(NS(update=lambda: None), config, worker.CommandQueue())
    assert events.index("write:" + flag(stage).path) < events.index("reset") < events.index("native_set")
    assert constructor_kwargs == [{"physics_dt": 1 / 60, "rendering_dt": 1 / 60, "backend": "numpy"}]
    assert boundaries == ["after_initial_reset", "after_camera_initialization"] and world.steps == 0
    assert c.state()["tgs_velocity_policy"]["position_solver_iterations"]["/RobotA/base"] == 32
    assert c.state()["tgs_velocity_policy"]["velocity_solver_iterations"]["/RobotA/base"] == 4
    assert c.velocity_policy.guard_tolerance == 1e-6 and c.velocity_policy.native_headroom == 0 and not robot.actions


def test_reset_keeps_session_and_native_limits_without_extra_steps(enabled_rig):
    rig = enabled_rig; writes = len(rig.stage.events); generation = rig.p.generation
    result = rig.c.execute(physical.command("reset"))
    assert result["tgs_velocity_policy"]["readback_value"] and rig.p.generation == generation + 1
    assert rig.w.steps == 0 and not rig.r.actions and rig.events.count("render") == 3
    assert set(rig.boundaries) == {"before_reset", "after_hard_reset", "after_reset_renders"}
    assert all(not v.startswith("write:") for v in rig.events[writes:]) and not rig.w.playing


@pytest.mark.parametrize("boundary", ["before_reset", "after_reset", "after_render", "before_move", "after_play", "after_target", "after_step"])
def test_boundary_failure_pauses_without_hold_or_extra_target(enabled_rig, boundary):
    rig = enabled_rig
    def corrupt(): rig.stage.session.specs[flag(rig.stage).path].default = False
    if boundary in {"before_reset", "before_move"}: corrupt()
    elif boundary == "after_reset":
        old = rig.w.reset; rig.w.reset = lambda: (old(), corrupt())
    elif boundary == "after_render": rig.w.render_hook = corrupt
    elif boundary == "after_play":
        old = rig.w.play; rig.w.play = lambda: (old(), corrupt())
    elif boundary == "after_target":
        old = rig.r.apply_action; rig.r.apply_action = lambda action: (old(action), corrupt())
    elif boundary == "after_step":
        old = rig.w.step; rig.w.step = lambda **kwargs: (old(**kwargs), corrupt())
    op = "reset" if "reset" in boundary or boundary == "after_render" else "move_joints"
    with pytest.raises(Error):
        rig.c.execute(physical.command(op, {"targets": {"shoulder_pan": .1}, "duration": "auto"} if op == "move_joints" else {}))
    assert not rig.w.playing and rig.c.tgs_velocity_update.blocked
    assert rig.w.steps == (1 if boundary == "after_step" else 0)
    assert len(rig.r.actions) == (1 if boundary in {"after_step", "after_target"} else 0)
    # One already admitted trajectory target remains; no synthetic hold action.
    if rig.r.actions: assert rig.r.actions[0].joint_indices.tolist() == [0]


def test_each_normal_explicit_step_has_pre_and_post_checks_and_all6_samples(enabled_rig):
    rig = enabled_rig
    rig.c.execute(physical.command("step", {"steps": 3}))
    assert rig.boundaries.count("before_explicit_step") == rig.boundaries.count("after_explicit_step") == 3
    summary = physical.read_ref(rig.p.last_summary_ref)
    assert summary["samples"] == 3 and summary["all_six_joints_sampled_after_every_explicit_step"]
    assert rig.w.steps == 3 and not rig.r.actions and not rig.w.playing


def test_state_runtime_metadata_are_observational_equal_and_do_not_step(enabled_rig, monkeypatch):
    rig = enabled_rig; inspection = staged("inspection")
    monkeypatch.setattr(inspection, "collect_runtime_info", lambda _: {"simulation": {}})
    monkeypatch.setattr(inspection, "collect_scene_manifest", lambda _: {"source": "cpu_fake"})
    rig.events.clear()
    a = rig.c.execute(physical.command("state"))["tgs_velocity_policy"]
    b = rig.c.execute(physical.command("runtime_info"))["simulation"]["tgs_velocity_policy"]
    assert a == b and a["native_cpp_flag_readback_verified"] is False
    rig.c.execute(physical.command("scene_manifest"))
    assert not set(rig.events) & {"step", "pause", "play", "reset", "native_set", "action", "render"}
    assert not any(v.startswith("write:") for v in rig.events)


def test_snapshot_camera_rechecks_after_capture(enabled_rig, monkeypatch):
    rig = enabled_rig
    def capture(**kwargs): rig.stage.session.specs[flag(rig.stage).path].default = False
    rep = ModuleType("omni.replicator.core"); rep.orchestrator = NS(step=capture)
    omni = ModuleType("omni"); omni.__path__ = []; replicator = ModuleType("omni.replicator"); replicator.__path__ = []
    omni.replicator = replicator; replicator.core = rep
    for name, value in [("omni", omni), ("omni.replicator", replicator), ("omni.replicator.core", rep)]: monkeypatch.setitem(sys.modules, name, value)
    rig.c.cameras = {"front": (None, NS(get_data=lambda: np.zeros((2, 2, 4), dtype=np.uint8)))}
    with pytest.raises(Error): rig.c.execute(physical.command("camera", {"name": "front"}))
    assert rig.w.steps == 0 and not rig.w.playing and not rig.r.actions
    assert rig.boundaries[-1] == "after_snapshot_camera"


def test_raw_all6_trace_keeps_targets_and_both_numerical_counts(enabled_rig):
    rig = enabled_rig
    rig.c.velocity_policy = physical.Policy(rig.r, .1, rig.p.directory.parent / "numeric", guard_tolerance=1e-6)
    rig.p = rig.c.velocity_policy; rig.p.apply_native_limits(set(physical.NAMES))
    rig.w.velocity_samples = [[.1, -.1, .1 + 5e-7, 0, 0, 0], [0, 0, .10222367942333221, .10032052546739578, 0, 0]]
    targets = {"shoulder_pan": .1}
    with pytest.raises(physical.PolicyError, match="physical_speed_violation"):
        rig.c.execute(physical.command("move_joints", {"targets": targets, "duration": "auto"}))
    summary = physical.read_ref(rig.p.last_summary_ref)
    rows = [json.loads(v) for v in Path(summary["trace_ref"]["path"]).read_text().splitlines()]
    samples = [v for v in rows if v["type"] == "velocity_sample"]
    assert summary["strict_violating_samples"] == 2 and summary["guard_violating_samples"] == 1 and summary["within_tolerance_excess_samples"] == 1
    assert len(samples) == 2 and all(list(v["signed_joint_velocities_radians_per_second"]) == physical.NAMES for v in samples)
    assert samples[1]["guard_limit_exceedances"] == {"elbow_flex": .10222367942333221, "wrist_flex": .10032052546739578}
    assert summary["request"]["arguments"]["targets"] == targets and rig.w.steps == len(rig.r.actions) == 2
    assert all(v == .09999999403953552 for v in summary["native_applied_limits"].values())
    assert not rig.w.playing and not rig.c.tgs_velocity_update.blocked


def test_actual_background_loop_tgs_failure_pauses_without_hold_and_still_cleans_up(enabled_rig, monkeypatch):
    rig = enabled_rig
    app = NS(close=lambda: rig.events.append("app_close"))
    iterations = iter([True, False]); app.is_running = lambda: next(iterations)
    sdk = ModuleType("isaacsim"); sdk.SimulationApp = lambda options: app
    monkeypatch.setitem(sys.modules, "isaacsim", sdk)
    old = rig.w.step
    def step(**kwargs):
        old(**kwargs)
        rig.stage.session.specs[flag(rig.stage).path].default = False
    rig.w.step = step; rig.w.playing = True
    server = NS(serve_forever=lambda: None, shutdown=lambda: rig.events.append("server_shutdown"),
                server_close=lambda: rig.events.append("server_close"))
    monkeypatch.setattr(worker, "IsaacController", lambda *args: rig.c)
    monkeypatch.setattr(worker, "BoundedHTTPServer", lambda *args: server)
    monkeypatch.setattr(worker.threading, "Thread", lambda **kwargs: NS(start=lambda: None))
    monkeypatch.setenv("ISAAC_WORKER_TOKEN", "dummy-temporary-cpu-token-" * 2)
    monkeypatch.setattr(sys, "argv", ["run_worker.py"])
    worker.main()
    assert rig.w.steps == 1 and not rig.w.playing and not rig.r.actions
    assert rig.c.tgs_velocity_update.blocked and rig.p.trace is None
    assert rig.events[-3:] == ["server_shutdown", "server_close", "app_close"]


def test_cli_default_off_only_one_explicit_world_step_and_only_new_flag_in_diff():
    tree = ast.parse((STAGE / "worker/run_worker.py").read_text())
    steps = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "step" and ast.unparse(n.func.value) == "self.world"]
    assert len(steps) == 1
    flags = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument" and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == "--enable-external-forces-every-iteration"]
    assert len(flags) == 1 and {k.arg: ast.literal_eval(k.value) for k in flags[0].keywords}["action"] == "store_true"
    assert not any(k.arg == "default" and ast.literal_eval(k.value) for k in flags[0].keywords)


@pytest.mark.parametrize("enabled", [False, True])
def test_disposable_launcher_forwards_tgs_opt_in_without_other_changes(tmp_path, enabled):
    scripts, install = tmp_path / "scripts", tmp_path / "fake-isaac"
    scripts.mkdir(); install.mkdir(); script = scripts / "start-worker.ps1"
    shutil.copyfile(STAGE / "scripts/start-worker.ps1", script)
    (scripts / "secrets.ps1").write_text("$projectRoot = '" + str(tmp_path).replace("'", "''") + "'\n", encoding="utf-8")
    capture = tmp_path / "args.json"; py = tmp_path / "capture.py"
    py.write_text("import json,sys\nfrom pathlib import Path\nPath(" + repr(str(capture)) + ").write_text(json.dumps(sys.argv[1:]))\n")
    (install / "python.bat").write_text('@echo off\r\n"' + sys.executable + '" -B "' + str(py) + '" %*\r\nexit /b %errorlevel%\r\n')
    trace = tmp_path / "trace"
    args = ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(script), "-IsaacRoot", str(install), "-RobotPrim", "/World/Robot", "-MaxJointSpeed", ".1", "-JointVelocityTraceDir", str(trace), "-JointSpeedGuardTolerance", ".000001", "-SolveArticulationContactLast"]
    if enabled: args += ["-EnableExternalForcesEveryIteration"]
    result = subprocess.run(args, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    forwarded = json.loads(capture.read_text())
    expected = [str(tmp_path / "worker/run_worker.py"), "--max-joint-speed", "0.1", "--joint-velocity-trace-dir", str(trace), "--robot-prim", "/World/Robot", "--solve-articulation-contact-last"]
    if enabled: expected += ["--enable-external-forces-every-iteration"]
    expected += ["--joint-speed-guard-tolerance", "1E-06"]
    assert forwarded == expected


def test_http_and_mcp_registered_handlers_preserve_policy_and_serialization(enabled_rig):
    # Direct registered handlers and actual serializers. A Windows asyncio
    # event loop creates a loopback wakeup socket, so do not start one here.
    from fastapi.encoders import jsonable_encoder
    from headless_isaac.app import create_app
    from headless_isaac.backends import MockBackend
    from headless_isaac.service import Service
    rig = enabled_rig; report = rig.c.state()["tgs_velocity_policy"]
    class Backend(MockBackend):
        async def execute(self, operation, arguments):
            result = await super().execute(operation, arguments)
            if operation == "state": result["tgs_velocity_policy"] = deepcopy(report)
            if operation == "runtime_info": result["simulation"]["tgs_velocity_policy"] = deepcopy(report)
            return result
    def complete(coro):
        try:
            while True:
                try:
                    yielded = coro.send(None)
                except StopIteration as result:
                    return result.value
                # MockBackend uses sleep(0), which yields None without I/O.
                assert yielded is None, "The CPU fixture requested real asynchronous I/O"
        finally:
            coro.close()
    app = create_app(Service(Backend()))
    for tool, path, key in [("get_state", "/v1/state", None), ("get_runtime_info", "/v1/runtime-info", "simulation")]:
        endpoint = next(r.endpoint for r in app.routes if getattr(r, "path", None) == path)
        registered_tool = complete(app.state.mcp.local_provider._get_tool(tool))
        a = jsonable_encoder(complete(registered_tool.fn()))
        b = jsonable_encoder(complete(endpoint()))
        assert (a if key is None else a[key])["tgs_velocity_policy"] == (b if key is None else b[key])["tgs_velocity_policy"] == report
    assert app.state.service.lease is None
