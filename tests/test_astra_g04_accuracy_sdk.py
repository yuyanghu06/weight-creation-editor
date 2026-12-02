"""Independent staged SDK checks with disposable CPU worlds and robots only.

No Isaac installation, service, API, GPU or model is started. The explicitly
named launcher fixtures execute only a local argument-capture script.
"""
import ast
from copy import deepcopy
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "milestones/astra-large-goals-20261116/staged-G04-accuracy/sdk"
API = ROOT.parent / "headless-isaac-sim-api"
PACKAGE = "g04_accuracy_independent_cpu_sdk"
package = ModuleType(PACKAGE)
package.__path__ = [str(STAGE / "worker"), str(API / "worker")]
sys.modules[PACKAGE] = package
worker = importlib.import_module(PACKAGE + ".run_worker")
accuracy = importlib.import_module(PACKAGE + ".simulation_accuracy_policy")
velocity = importlib.import_module(PACKAGE + ".joint_velocity_policy")
Error = accuracy.SimulationAccuracyPolicyError
spec = importlib.util.spec_from_file_location("_g04_accuracy_physical_fixture", ROOT / "tests/test_astra_physical_speed_policy.py")
physical = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = physical
spec.loader.exec_module(physical)
NAMES = physical.NAMES
H = 2.4512410163879395e-6


@pytest.fixture(autouse=True)
def no_live_io(monkeypatch, request):
    def forbidden(*args, **kwargs):
        raise AssertionError("No live network or process permitted in staged CPU fixtures")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    if not request.node.name.startswith("test_disposable_launcher_"):
        class ForbiddenPopen(subprocess.Popen):
            def __init__(self, *args, **kwargs): forbidden()
        monkeypatch.setattr(subprocess, "Popen", ForbiddenPopen)


class World(physical.World):
    def __init__(self, robot, events, dt=1 / 120):
        super().__init__(robot, events)
        self.dt = self.render_dt = dt
        self.current_time_step_index = 0
        self.index_increment = 1
        self.time_increment = None
        self.step_hook = None
        self.reset_hook = None

    def get_rendering_dt(self): return self.render_dt

    def reset(self):
        super().reset()
        self.current_time_step_index = 0
        if self.reset_hook: self.reset_hook()

    def step(self, render=True):
        assert render is True
        old = self.current_time
        super().step(render=render)
        self.current_time_step_index += self.index_increment
        if self.time_increment is not None: self.current_time = old + self.time_increment
        if self.step_hook: self.step_hook()


def make_rig(tmp_path, dt=1 / 120):
    events = []
    robot = physical.Robot(events)
    world = World(robot, events, dt)
    p = velocity.JointVelocityPolicy(robot, .1, tmp_path, guard_tolerance=1e-6, native_headroom=H)
    p.apply_native_limits(set(NAMES))
    c = worker.IsaacController.__new__(worker.IsaacController)
    c.np, c.action_type = np, NS
    c.robot, c.world, c.velocity_policy = robot, world, p
    c.rotational, c.max_joint_speed = set(NAMES), .1
    c.robot_prim, c.cameras = "/World/Robot", {}
    c.commands, c.recordings = worker.CommandQueue(), physical.Recording()
    c.recording_required = False
    c.accuracy_policy = accuracy.SimulationAccuracyPolicy(world, dt)
    return NS(c=c, p=p, r=robot, w=world, events=events, a=c.accuracy_policy)


@pytest.fixture
def rig(tmp_path): return make_rig(tmp_path)


def records(p):
    summary = physical.read_ref(p.last_summary_ref)
    path = Path(summary["trace_ref"]["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == summary["trace_ref"]["sha256"]
    return summary, [json.loads(line) for line in path.read_bytes().splitlines()]


def test_exact_frozen_sources_and_unchanged_native_solver_helpers():
    expected = {
        STAGE / "worker/run_worker.py": "e42a4f647495dea4280643ba0dcc7e71a427b1584a3aac710623a40de249f993",
        STAGE / "scripts/start-worker.ps1": "75ccb573d292dfc548f9f26d23925c6bcef2e998d4491607645d46c0cd2c096a",
        STAGE / "worker/simulation_accuracy_policy.py": "54b0f65d69cbf0efc489bdf0215e6062c366a4eb31ebcbb51150480b6525c7b3",
        API / "worker/joint_velocity_policy.py": "e7dc82513e32115f8922db717bde5dc6d75b2b8da16c347018b890d66c394d46",
        API / "worker/tgs_velocity_policy.py": "a789782881091eb2eb78d0f969596df1d283eca9e41e1e6c82c34c337d6dfbac",
        API / "worker/solver_order_policy.py": "9ed2e0daf9af7ea98a1c1e7927d0603d1011c65ac9983d065774a9a4490ee091",
    }
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in expected.items())
    assert Path(worker.__file__).resolve() == (STAGE / "worker/run_worker.py").resolve()
    assert Path(velocity.__file__).resolve() == (API / "worker/joint_velocity_policy.py").resolve()


@pytest.mark.parametrize("dt", [1 / 60, 1 / 120])
def test_actual_constructor_equal_periods_before_reset_legacy_default_and_selected(tmp_path, monkeypatch, dt):
    events = []; robot = physical.Robot(events); world = World(robot, events, dt)
    monkeypatch.setattr(physical, "worker", worker)
    physical.install_constructor_stubs(monkeypatch, world, robot)
    kwargs_seen = []
    def make_world(**kwargs): kwargs_seen.append(kwargs); return world
    monkeypatch.setattr(sys.modules["isaacsim.core.api"], "World", make_world)
    base = dict(robot_prim="/World/Robot", stage=None, max_joint_speed=.1,
        joint_speed_guard_tolerance=1e-6, native_joint_speed_headroom=H,
        joint_velocity_trace_dir=str(tmp_path), camera=[], recording_dir=str(tmp_path))
    if dt == 1 / 120: base["physics_dt_seconds"] = dt
    c = worker.IsaacController(NS(update=lambda: None), NS(**base), worker.CommandQueue())
    assert kwargs_seen == [{"physics_dt": dt, "rendering_dt": dt, "backend": "numpy"}]
    report = c.state()["simulation_accuracy_policy"]
    assert report["physics_dt_seconds"] == report["rendering_dt_seconds"] == dt
    assert report["coverage"] == {"explicit_step_calls": 0, "verified_single_native_steps": 0, "internal_reset_and_camera_steps_covered": False}
    assert report["configured_before_first_reset"] and report["physical_speed_guarantee"] is False
    assert events == ["reset", "pause", "native_set"] and not robot.actions
    assert all(v == .09999754279851913 for v in c.velocity_policy.readback.values())


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True, "0.0083"])
def test_invalid_selected_period_rejected_without_world_mutation(value):
    with pytest.raises(ValueError): accuracy.validate_physics_dt(value)


@pytest.mark.parametrize("fault", ["render", "physics", "missing_render", "nonfinite"])
def test_missing_drifted_or_invalid_getter_is_sticky(rig, fault):
    if fault == "render": rig.w.render_dt = 1 / 60
    elif fault == "physics": rig.w.dt = 1 / 60
    elif fault == "missing_render": rig.w.get_rendering_dt = None
    else: rig.w.dt = float("nan")
    with pytest.raises(Error): rig.c.execute(physical.command("move_joints", {"targets": {"shoulder_pan": 1.8}, "duration": "auto"}))
    assert rig.a.blocked and not rig.w.playing and not rig.r.actions and rig.w.steps == 0
    rig.w.dt = rig.w.render_dt = 1 / 120
    rig.w.get_rendering_dt = lambda: rig.w.render_dt
    with pytest.raises(Error): rig.c.execute(physical.command("step", {"steps": 1}))
    assert rig.w.steps == 0


def test_every_explicit_native_index_has_paired_all6_unmodified_sample(rig):
    vectors = [[.02, -.03, .1000005, -.04, .05, -.06], [-.01, .02, -.03, .04, -.05, .06]]
    rig.w.velocity_samples = deepcopy(vectors)
    rig.c.execute(physical.command("step", {"steps": 2}))
    summary, rows = records(rig.p)
    middle = rows[1:-1]
    assert [r["type"] for r in middle] == ["physics_step_boundary", "velocity_sample"] * 2
    for i in range(2):
        boundary, sample = middle[2*i:2*i+2]
        assert boundary["explicit_step_sequence"] == sample["explicit_step_sequence"] == i+1
        assert boundary["trace_sample_sequence"] == sample["trace_sample_sequence"] == i+1
        assert boundary["native_before"]["native_physics_step_index"] == i
        assert boundary["native_after"]["native_physics_step_index"] == i+1
        assert boundary["native_physics_step_delta"] == 1 and boundary["single_native_step_observed"]
        assert boundary["native_after"]["simulation_time_seconds"] == sample["simulation_time_seconds"]
        assert list(sample["signed_joint_velocities_radians_per_second"].values()) == vectors[i]
    assert summary["strict_violating_samples"] == summary["within_tolerance_excess_samples"] == 1
    assert summary["guard_violating_samples"] == 0 and summary["samples"] == rig.w.steps == 2
    assert rig.a.report()["coverage"]["verified_single_native_steps"] == 2


@pytest.mark.parametrize("index_increment,time_increment", [(0, None), (2, None), (1, 0), (1, -.01)])
def test_invalid_native_progress_still_retains_raw_end_sample_then_blocks(rig, index_increment, time_increment):
    vector = [-.02, .03, -.04, .05, -.06, .07]
    rig.w.index_increment, rig.w.time_increment = index_increment, time_increment
    rig.w.velocity_samples = [vector]
    with pytest.raises(Error): rig.c.execute(physical.command("step", {"steps": 3}))
    summary, rows = records(rig.p)
    assert [r["type"] for r in rows] == ["trace_start", "physics_step_boundary", "velocity_sample", "trace_end"]
    boundary, sample = rows[1:3]
    assert not boundary["single_native_step_observed"]
    assert list(sample["signed_joint_velocities_radians_per_second"].values()) == vector
    assert summary["samples"] == 1 and rig.w.steps == 1 and rig.a.blocked and not rig.w.playing
    assert not rig.r.actions and rig.p.trace is None
    with pytest.raises(Error): rig.c.execute(physical.command("step", {"steps": 1}))
    assert rig.w.steps == 1


def test_actual_incident_vector_still_fails_existing_guard_without_masking(rig):
    vector = [0., 0., 0., 0., .10024525225162506, .09999951720237732]
    rig.w.velocity_samples = [vector]
    with pytest.raises(velocity.JointVelocityPolicyError, match="physical_speed_violation"):
        rig.c.execute(physical.command("step", {"steps": 2}))
    summary, rows = records(rig.p)
    sample = next(r for r in rows if r["type"] == "velocity_sample")
    assert list(sample["signed_joint_velocities_radians_per_second"].values()) == vector
    assert sample["guard_limit_exceedances"] == {"wrist_roll": vector[4]}
    assert summary["guard_limit_radians_per_second"] == .100001
    assert summary["native_headroom_radians_per_second"] == H
    assert summary["guard_violating_samples"] == 1 and rig.p.blocked and rig.w.steps == 1
    assert not rig.w.playing and not rig.r.actions


def test_large_all6_target_and_duration_unchanged_when_step_resolution_doubles(tmp_path):
    targets = dict(zip(NAMES, [1.8, -1.2, 1.1, -.8, 1.5, .36]))
    measured = []
    for name, dt in (("legacy60", 1/60), ("selected120", 1/120)):
        r = make_rig(tmp_path / name, dt)
        result = r.c.execute(physical.command("move_joints", {"targets": targets, "duration": "auto"}))
        assert result["motion"]["requested_targets"] == targets
        np.testing.assert_array_equal(r.r.actions[-1].joint_positions, list(targets.values()))
        assert r.w.steps == math.ceil(result["motion"]["computed_duration_seconds"] / dt)
        assert r.p.sample_count == r.w.steps == len(r.r.actions)
        assert all(a.joint_indices.tolist() == list(range(6)) for a in r.r.actions)
        assert all(v == .09999754279851913 for v in r.p.readback.values())
        assert not r.w.playing
        # Each distinct disposable run correctly has its own immutable trace.
        motion = {k: v for k, v in result["motion"].items() if k != "physical_speed_trace_summary_ref"}
        measured.append((motion, r.w.steps))
    assert measured[0][0] == measured[1][0]
    assert measured[1][1] in (2 * measured[0][1], 2 * measured[0][1] - 1)


@pytest.mark.parametrize("boundary", ["after_reset", "after_render", "after_play", "after_target", "after_step"])
def test_period_drift_at_actual_boundaries_pauses_without_extra_hold_target(rig, boundary):
    def corrupt(): rig.w.render_dt = 1/60
    if boundary == "after_reset": rig.w.reset_hook = corrupt
    elif boundary == "after_render": rig.w.render_hook = corrupt
    elif boundary == "after_play":
        old=rig.w.play; rig.w.play=lambda: (old(), corrupt())
    elif boundary == "after_target":
        old=rig.r.apply_action; rig.r.apply_action=lambda action: (old(action), corrupt())
    else: rig.w.step_hook=corrupt
    operation = "reset" if boundary in {"after_reset", "after_render"} else "move_joints"
    arguments = {"targets": {"shoulder_pan": 1.8}, "duration": "auto"} if operation == "move_joints" else {}
    with pytest.raises(Error): rig.c.execute(physical.command(operation, arguments))
    assert rig.a.blocked and not rig.w.playing
    assert rig.w.steps == (1 if boundary == "after_step" else 0)
    assert len(rig.r.actions) == (1 if boundary in {"after_target", "after_step"} else 0)
    if rig.r.actions: assert rig.r.actions[0].joint_indices.tolist() == [0]


def test_normal_hard_reset_checks_periods_and_reapplies_same_native_caps(rig):
    old = rig.p.generation
    result=rig.c.execute(physical.command("reset"))
    assert rig.p.generation == old + 1 and rig.w.steps == 0 and not rig.r.actions
    assert rig.events.count("render") == 3 and not rig.w.playing
    assert result["simulation_accuracy_policy"]["status"] == "verified"
    assert all(v == .09999754279851913 for v in rig.p.readback.values())


def test_camera_rechecks_periods_after_actual_capture_boundary(rig, monkeypatch):
    def capture(**kwargs): rig.w.render_dt = 1/60
    rep=ModuleType("omni.replicator.core"); rep.orchestrator=NS(step=capture)
    omni=ModuleType("omni"); omni.__path__=[]
    replicator=ModuleType("omni.replicator"); replicator.__path__=[]
    omni.replicator=replicator; replicator.core=rep
    for name, value in (("omni",omni),("omni.replicator",replicator),("omni.replicator.core",rep)):
        monkeypatch.setitem(sys.modules,name,value)
    rig.c.cameras={"front":(None,NS(get_data=lambda: np.zeros((2,2,4),dtype=np.uint8)))}
    with pytest.raises(Error): rig.c.execute(physical.command("camera",{"name":"front"}))
    assert rig.a.blocked and not rig.w.playing and not rig.r.actions and rig.w.steps == 0


def test_state_runtime_accuracy_metadata_equal_and_reads_do_not_advance(rig, monkeypatch):
    inspection=importlib.import_module(PACKAGE+".inspection")
    monkeypatch.setattr(inspection,"collect_runtime_info",lambda _: {"simulation":{}})
    monkeypatch.setattr(inspection,"collect_scene_manifest",lambda _: {"source":"cpu_fake"})
    rig.events.clear()
    a=rig.c.execute(physical.command("state"))["simulation_accuracy_policy"]
    b=rig.c.execute(physical.command("runtime_info"))["simulation"]["simulation_accuracy_policy"]
    assert a == b and a["physical_speed_guarantee"] is False
    rig.c.execute(physical.command("scene_manifest"))
    assert not rig.events and rig.w.steps == 0 and not rig.r.actions


@pytest.mark.parametrize("dt", [None, 1/120])
def test_disposable_launcher_roundtrips_selected_and_legacy_period(tmp_path, dt):
    scripts, install=tmp_path/"scripts",tmp_path/"fake-isaac"
    scripts.mkdir(); install.mkdir()
    script=scripts/"start-worker.ps1"; shutil.copyfile(STAGE/"scripts/start-worker.ps1",script)
    (scripts/"secrets.ps1").write_text("$projectRoot = '"+str(tmp_path).replace("'","''")+"'\n",encoding="utf-8")
    capture=tmp_path/"args.json"; py=tmp_path/"capture.py"
    py.write_text("import json,sys\nfrom pathlib import Path\nPath("+repr(str(capture))+").write_text(json.dumps(sys.argv[1:]))\n")
    (install/"python.bat").write_text('@echo off\r\n"'+sys.executable+'" -B "'+str(py)+'" %*\r\nexit /b %errorlevel%\r\n')
    args=["powershell.exe","-NoProfile","-NonInteractive","-File",str(script),"-IsaacRoot",str(install),
        "-RobotPrim","/World/Robot","-MaxJointSpeed",".1","-JointVelocityTraceDir",str(tmp_path/"trace"),
        "-JointSpeedGuardTolerance",".000001","-NativeJointSpeedHeadroom",str(H),
        "-SolveArticulationContactLast","-EnableExternalForcesEveryIteration"]
    if dt is not None: args += ["-PhysicsDtSeconds",repr(dt)]
    reply=subprocess.run(args,capture_output=True,text=True,timeout=20)
    assert reply.returncode == 0, reply.stderr
    seen=json.loads(capture.read_bytes())
    assert float(seen[seen.index("--physics-dt-seconds")+1]) == (1/60 if dt is None else dt)
    assert float(seen[seen.index("--native-joint-speed-headroom")+1]) == H
    assert seen.count("--physics-dt-seconds") == 1
    assert {"--solve-articulation-contact-last","--enable-external-forces-every-iteration"}.issubset(seen)


def test_cli_default_and_single_explicit_world_step_route():
    tree=ast.parse((STAGE/"worker/run_worker.py").read_text())
    steps=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
        and n.func.attr=="step" and ast.unparse(n.func.value)=="self.world"]
    assert len(steps)==1
    flags=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
        and n.func.attr=="add_argument" and n.args and isinstance(n.args[0],ast.Constant)
        and n.args[0].value=="--physics-dt-seconds"]
    assert len(flags)==1
    default=next(k.value for k in flags[0].keywords if k.arg=="default")
    assert ast.unparse(default)=="1 / 60"


def test_registered_http_and_mcp_serializers_preserve_accuracy_receipt(rig):
    # Drive the registered in-memory handlers without a server or event loop.
    # A Windows event loop would create a real loopback wakeup socket.
    sys.path.insert(0, str(API / "src"))
    from fastapi.encoders import jsonable_encoder
    from headless_isaac.app import create_app
    from headless_isaac.backends import MockBackend
    from headless_isaac.service import Service
    report=rig.c.state()["simulation_accuracy_policy"]
    class Backend(MockBackend):
        async def execute(self,operation,arguments):
            result=await super().execute(operation,arguments)
            if operation=="state": result["simulation_accuracy_policy"]=deepcopy(report)
            if operation=="runtime_info": result["simulation"]["simulation_accuracy_policy"]=deepcopy(report)
            return result
    def complete(coro):
        try:
            while True:
                try: yielded=coro.send(None)
                except StopIteration as result: return result.value
                assert yielded is None, "In-memory handler requested asynchronous I/O"
        finally: coro.close()
    app=create_app(Service(Backend()))
    for tool,path,key in (("get_state","/v1/state",None),("get_runtime_info","/v1/runtime-info","simulation")):
        endpoint=next(r.endpoint for r in app.routes if getattr(r,"path",None)==path)
        registered=complete(app.state.mcp.local_provider._get_tool(tool))
        a=jsonable_encoder(complete(registered.fn()))
        b=jsonable_encoder(complete(endpoint()))
        assert (a if key is None else a[key])["simulation_accuracy_policy"] == (b if key is None else b[key])["simulation_accuracy_policy"] == report
    assert app.state.service.lease is None and rig.w.steps==0
