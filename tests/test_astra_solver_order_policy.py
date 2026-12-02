"""Independent CPU-only checks of the G02 session-layer solver-order repair.

No Isaac modules, service, native physics, GPU or live control are started.
"""
from copy import deepcopy
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "milestones/astra-large-goals-20261116/staged-G02-solver-order"
API = ROOT.parent / "headless-isaac-sim-api"
PACKAGE = "g02_solver_order_cpu"


def staged(name):
    if PACKAGE not in sys.modules:
        package = ModuleType(PACKAGE)
        package.__path__ = [str(STAGE / "worker"), str(API / "worker")]
        sys.modules[PACKAGE] = package
    return importlib.import_module(PACKAGE + "." + name)


class Layer:
    def __init__(self, name):
        self.identifier = name
        self.specs = {}

    def GetAttributeAtPath(self, path):
        return self.specs.get(str(path))

    def ExportToString(self):
        return repr(sorted((k, v.default, v.typeName) for k, v in self.specs.items()))


class Attribute:
    def __init__(self, stage, prim):
        self.stage, self.prim = stage, prim
        self.path = prim.path + ".physxScene:solveArticulationContactLast"
        self.valid, self.type_name, self.default = True, "bool", False

    def __bool__(self):
        return self.valid

    def IsValid(self):
        return self.valid

    def GetTypeName(self):
        return self.type_name

    def GetPath(self):
        return self.path

    def Get(self):
        self.stage.events.append("read_solver")
        spec = self.stage.session.specs.get(self.path)
        return spec.default if spec is not None else self.default

    def Set(self, value):
        self.stage.events.append("write_solver")
        if self.stage.noop:
            return True
        layer = self.stage.target
        layer.specs[self.path] = SimpleNamespace(default=value, typeName=self.type_name, layer=layer)
        return True


class Prim:
    def __init__(self, stage, path):
        self.stage, self.path = stage, path
        self.valid, self.scene, self.applied = True, True, False
        self.attribute = Attribute(stage, self)

    def IsValid(self):
        return self.valid

    def IsA(self, schema):
        return self.scene and schema is Scene

    def HasAPI(self, schema):
        return self.applied

    def GetPath(self):
        return self.path


class Scene:
    pass


class Stage:
    def __init__(self):
        self.events, self.noop = [], False
        self.root, self.session = Layer("immutable-root.usda"), Layer("anon:session")
        self.target = self.root
        self.selected = "/Simulation/ActualPhysicsScene"
        self.prims = {self.selected: Prim(self, self.selected), "/World/UnusedScene": Prim(self, "/World/UnusedScene")}

    def GetPrimAtPath(self, path):
        self.events.append("scene:" + str(path))
        return self.prims.get(str(path))

    def GetRootLayer(self):
        return self.root

    def GetSessionLayer(self):
        return self.session

    def GetEditTarget(self):
        return SimpleNamespace(GetLayer=lambda: self.target)


class EditContext:
    def __init__(self, stage, layer):
        self.stage, self.layer = stage, layer

    def __enter__(self):
        self.old = self.stage.target
        self.stage.target = self.layer
        return self

    def __exit__(self, *args):
        self.stage.target = self.old


class SceneAPI:
    def __init__(self, prim):
        self.prim = prim

    @classmethod
    def Apply(cls, prim):
        prim.applied = True
        prim.stage.events.append("apply_schema")
        return cls(prim)

    def __bool__(self):
        return True

    def GetSolveArticulationContactLastAttr(self):
        return self.prim.attribute

    def CreateSolveArticulationContactLastAttr(self, value):
        self.prim.attribute.Set(value)
        return self.prim.attribute


def modules():
    return dict(usd_module=SimpleNamespace(EditContext=EditContext),
                usd_physics_module=SimpleNamespace(Scene=Scene),
                physx_schema_module=SimpleNamespace(PhysxSceneAPI=SceneAPI),
                sdf_module=SimpleNamespace(ValueTypeNames=SimpleNamespace(Bool="bool")))


def make_policy(stage=None, **overrides):
    stage = stage or Stage()
    world = SimpleNamespace(get_physics_context=lambda: SimpleNamespace(prim_path=stage.selected), is_playing=lambda: False)
    return staged("solver_order_policy").SolverOrderPolicy(stage, world, **{**modules(), **overrides}), stage


def test_uses_staged_repair_source():
    assert Path(staged("solver_order_policy").__file__).resolve() == (STAGE / "worker/solver_order_policy.py").resolve()
    assert Path(staged("run_worker").__file__).resolve() == (STAGE / "worker/run_worker.py").resolve()


def test_authors_only_actual_selected_scene_session_layer_and_restores_edit_target():
    stage = Stage()
    original = stage.root.ExportToString()
    policy, stage = make_policy(stage)
    attr = stage.prims[stage.selected].attribute
    assert attr.Get() is True
    assert stage.session.GetAttributeAtPath(attr.GetPath()).default is True
    assert stage.root.ExportToString() == original
    assert stage.target is stage.root
    assert not stage.prims["/World/UnusedScene"].applied
    assert stage.prims["/World/UnusedScene"].attribute.Get() is False
    policy.verify("independent_cpu_readback")


@pytest.mark.parametrize("fault", ["missing_scene", "wrong_scene_type", "no_session", "same_as_root", "noop", "wrong_type", "missing_method"])
def test_invalid_application_cannot_claim_ready(fault):
    stage = Stage()
    mods = {}
    if fault == "missing_scene": stage.prims[stage.selected].valid = False
    elif fault == "wrong_scene_type": stage.prims[stage.selected].scene = False
    elif fault == "no_session": stage.GetSessionLayer = lambda: None
    elif fault == "same_as_root": stage.session = stage.root
    elif fault == "noop": stage.noop = True
    elif fault == "wrong_type": stage.prims[stage.selected].attribute.type_name = "float"
    elif fault == "missing_method": mods["physx_schema_module"] = SimpleNamespace(PhysxSceneAPI=SimpleNamespace(Apply=lambda _: object()))
    with pytest.raises(staged("solver_order_policy").SolverOrderPolicyError):
        make_policy(stage, **mods)
    assert not stage.root.specs


def test_changed_setting_or_removed_session_opinion_blocks_and_cannot_self_repair():
    for fault in ("false", "removed", "wrong_type"):
        policy, stage = make_policy()
        attr = stage.prims[stage.selected].attribute
        if fault == "false": stage.session.specs[attr.path].default = False
        elif fault == "removed": stage.session.specs.clear()
        else: stage.session.specs[attr.path].typeName = "float"
        writes = stage.events.count("write_solver")
        with pytest.raises(staged("solver_order_policy").SolverOrderPolicyError): policy.verify("after_reset")
        assert stage.events.count("write_solver") == writes
        # Putting the attribute back does not clear a known failure.
        stage.session.specs[attr.path] = SimpleNamespace(default=True, typeName="bool", layer=stage.session)
        with pytest.raises(staged("solver_order_policy").SolverOrderPolicyError): policy.verify("next_mutation")


def test_report_is_observational_and_does_not_repair_false_setting():
    policy, stage = make_policy()
    snapshot = deepcopy(stage.root.specs)
    attr = stage.prims[stage.selected].attribute
    stage.session.specs[attr.path].default = False
    before = stage.events.count("write_solver")
    report = policy.report()
    assert stage.events.count("write_solver") == before
    assert attr.Get() is False and stage.root.specs == snapshot
    assert report["status"] == "blocked" and report["readback_value"] is None
    assert report["native_solver_flag_readback_verified"] is False


# The retained physical-speed tests execute the new staged worker, including
# its default-off compatibility path. The unchanged strict velocity helper
# comes from the active API source; its pinned hash is recorded in evidence.
from tests import test_astra_physical_speed_policy as physical
physical.worker = staged("run_worker")
physical.policy_module = staged("joint_velocity_policy")
physical.Policy = physical.policy_module.JointVelocityPolicy
physical.PolicyError = physical.policy_module.JointVelocityPolicyError
physical.PACKAGE = PACKAGE
physical.STAGE = STAGE

# Preserve the existing API contract tests while selecting the worker under
# review. Their module-level loader otherwise selects the installed old file.
contract_spec = importlib.util.spec_from_file_location("test_worker_contract", API / "tests/test_worker_contract.py")
contract_module = importlib.util.module_from_spec(contract_spec)
sys.modules[contract_spec.name] = contract_module
contract_spec.loader.exec_module(contract_module)
contract_module.worker = physical.worker


@pytest.fixture
def enabled_rig(tmp_path):
    rig = physical.rig.__wrapped__(tmp_path)
    stage = Stage()
    stage.events = rig.events
    rig.w.get_physics_context = lambda: SimpleNamespace(prim_path=stage.selected)
    rig.c.contact_solver_order = staged("solver_order_policy").SolverOrderPolicy(stage, rig.w, **modules())
    rig.stage = stage
    return rig


def test_actual_constructor_sets_session_option_before_first_reset_and_checks_startup_boundaries(tmp_path, monkeypatch):
    events = []
    robot = physical.Robot(events)
    world = physical.World(robot, events)
    stage = Stage()
    stage.events = events
    stage.prims["/World/Robot"] = Prim(stage, "/World/Robot")
    world.get_physics_context = lambda: SimpleNamespace(prim_path=stage.selected)
    physical.install_constructor_stubs(monkeypatch, world, robot)
    monkeypatch.setattr(sys.modules["omni.usd"], "get_context", lambda: SimpleNamespace(get_stage=lambda: stage))
    policy_type = staged("solver_order_policy").SolverOrderPolicy
    boundaries = []
    def construct(s, w):
        value = policy_type(s, w, **modules())
        original = value.verify
        value.verify = lambda boundary: (boundaries.append(boundary), original(boundary))[-1]
        return value
    monkeypatch.setattr(physical.worker, "SolverOrderPolicy", construct)
    config = SimpleNamespace(robot_prim="/World/Robot", stage=None, max_joint_speed=.1,
                             joint_velocity_trace_dir=str(tmp_path), camera=[], recording_dir=str(tmp_path),
                             solve_articulation_contact_last=True)
    original_root = stage.root.ExportToString()
    controller = physical.worker.IsaacController(SimpleNamespace(update=lambda: None), config, physical.worker.CommandQueue())
    assert events.index("write_solver") < events.index("reset") < events.index("native_set")
    assert boundaries == ["after_initial_reset", "after_camera_initialization"]
    assert not world.playing and world.steps == 0 and not robot.actions
    assert stage.root.ExportToString() == original_root
    assert controller.state()["solver_order_policy"]["applied_before_first_reset"] is True


def test_enabled_hard_reset_retains_true_and_native_caps_without_extra_explicit_step(enabled_rig):
    rig = enabled_rig
    rig.events.clear()
    before = rig.c.velocity_policy.generation
    result = rig.c.execute(physical.command("reset"))
    assert rig.w.steps == 0 and not rig.w.playing and not rig.r.actions
    assert rig.events.count("reset") == 1 and rig.events.count("render") == 3
    assert "write_solver" not in rig.events
    assert rig.c.velocity_policy.generation == before + 1
    assert result["solver_order_policy"]["verification_boundary"] == "after_reset_renders"
    assert all(v <= .1 for v in result["physical_speed_policy"]["native_readback_limits"].values())


@pytest.mark.parametrize("boundary", ["before_reset", "after_reset", "after_render", "before_move"])
def test_setting_failure_prevents_following_physics_and_never_repairs_or_replaces_targets(enabled_rig, boundary):
    rig = enabled_rig
    attr = rig.stage.prims[rig.stage.selected].attribute
    def corrupt(): rig.stage.session.specs[attr.path].default = False
    if boundary in ("before_reset", "before_move"): corrupt()
    elif boundary == "after_reset":
        original = rig.w.reset
        rig.w.reset = lambda: (original(), corrupt())
    else: rig.w.render_hook = corrupt
    rig.events.clear()
    operation = "move_joints" if boundary == "before_move" else "reset"
    arguments = {"targets": {"wrist_roll": 1.5}, "duration": "auto"} if operation == "move_joints" else {}
    with pytest.raises(staged("solver_order_policy").SolverOrderPolicyError):
        rig.c.execute(physical.command(operation, arguments))
    assert not rig.r.actions and rig.w.steps == 0 and not rig.w.playing
    assert "write_solver" not in rig.events
    assert rig.c.contact_solver_order.blocked


def test_snapshot_camera_rechecks_after_sdk_capture_without_extra_explicit_physics(enabled_rig, monkeypatch):
    rig = enabled_rig
    attr = rig.stage.prims[rig.stage.selected].attribute
    def capture(**kwargs):
        rig.events.append("snapshot_capture")
        rig.stage.session.specs[attr.path].default = False
    rep = ModuleType("omni.replicator.core")
    rep.orchestrator = SimpleNamespace(step=capture)
    omni = ModuleType("omni"); omni.__path__ = []
    replicator = ModuleType("omni.replicator"); replicator.__path__ = []
    omni.replicator = replicator; replicator.core = rep
    for name, value in (("omni", omni), ("omni.replicator", replicator), ("omni.replicator.core", rep)):
        monkeypatch.setitem(sys.modules, name, value)
    rig.c.cameras = {"front": (None, SimpleNamespace(get_data=lambda: np.zeros((2, 2, 4), dtype=np.uint8)))}
    rig.events.clear()
    with pytest.raises(staged("solver_order_policy").SolverOrderPolicyError):
        rig.c.execute(physical.command("camera", {"name": "front"}))
    assert rig.w.steps == 0 and not rig.w.playing and not rig.r.actions
    assert "write_solver" not in rig.events and rig.events.count("snapshot_capture") == 1


def test_enabled_state_and_runtime_gets_only_read_policy(enabled_rig, monkeypatch):
    rig = enabled_rig
    inspection = importlib.import_module(PACKAGE + ".inspection")
    monkeypatch.setattr(inspection, "collect_runtime_info", lambda _: {"simulation": {}})
    monkeypatch.setattr(inspection, "collect_scene_manifest", lambda _: {"manifest": "cpu"})
    rig.events.clear()
    assert rig.c.execute(physical.command("state"))["solver_order_policy"]["readback_value"] is True
    assert rig.c.execute(physical.command("runtime_info"))["simulation"]["solver_order_policy"]["readback_value"] is True
    assert rig.c.execute(physical.command("scene_manifest")) == {"manifest": "cpu"}
    assert not set(rig.events) & {"write_solver", "step", "reset", "play", "pause", "native_set", "action", "render"}


def test_enabled_normal_move_keeps_targets_duration_speed_and_strict_measured_failure(enabled_rig):
    rig = enabled_rig
    targets = {"shoulder_pan": 1.5, "wrist_roll": -2.5}
    # This exact incident magnitude still fails. The solver option must not
    # create a tolerance, lower the cap or round away an observed violation.
    rig.w.velocity_samples = [[0., 0., 0., 0., 0.1000000461935997, 0.]]
    rig.events.clear()
    with pytest.raises(physical.PolicyError, match="physical_speed_violation"):
        rig.c.execute(physical.command("move_joints", {"targets": targets, "duration": "auto"}))
    summary = physical.read_ref(rig.p.last_summary_ref)
    assert summary["request"]["arguments"]["targets"] == targets
    assert summary["strict_violating_samples"] == 1 and rig.w.steps == 1
    assert len(rig.r.actions) == 1 and not rig.w.playing
    assert rig.c.max_joint_speed == .1 and rig.w.dt == .1
    assert "write_solver" not in rig.events
