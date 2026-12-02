"""CPU fixtures for the actual G01 lease-expiry repair and bounded continuation.

No test loads model weights, creates a listener, contacts Isaac or changes the
original G01 evidence. Time, control replies and decisions are fixtures.
"""
from copy import deepcopy
import asyncio
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.tools import RobotSession
from src.astra_loop.lease_keeper import LeaseKeeper
from src.astra_loop import goal_runner as goal
from src.astra_loop import goal_recovery as recovery
from src.astra_loop.simulator_speed_session import MOVEMENT_POLICY, CURRENT_RULES, SimulatorSpeedSession, SimulatorSpeedTransport, verify_auto_capability
from src.astra_loop.robot_runtime import decode_proposal
from src.astra_loop.run_logs import canonical, read_reference, reference
from tests.test_astra_combined_runner import write_json
from tests.test_astra_goal_runner import ServiceFixture, Startup
from tests.test_astra_loop_robot import ConsistentTransport, Clock, head, fixture_spec
from tests.test_astra_pose_trial import FreshStateFixture, ModelRuntime


API_ROOT = Path("C:/Users/Yuyang Hu/Documents/headless-isaac-sim-api")
REAL_SOCKET = socket.socket


def api_worker_module():
    """Same import-only pattern as the API project's worker contract checks."""
    module_name = "astra_speed_worker_cpu_fixture"
    if module_name not in sys.modules:
        dependency_directory = API_ROOT / ".venv/Lib/site-packages"
        if dependency_directory.is_dir() and str(dependency_directory) not in sys.path:
            sys.path.append(str(dependency_directory))
        for directory in (API_ROOT, API_ROOT / "src", API_ROOT / "worker"):
            if str(directory) not in sys.path:
                sys.path.insert(0, str(directory))
        spec = importlib.util.spec_from_file_location(module_name, API_ROOT / "worker/run_worker.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return sys.modules[module_name]


class WorkerRobotFixture:
    def __init__(self, joint_state):
        self.dof_names = list(joint_state)
        self.positions = np.array([joint_state[n]["position"] for n in self.dof_names])
        self.dof_properties = {"lower": [joint_state[n]["lower"] for n in self.dof_names],
                               "upper": [joint_state[n]["upper"] for n in self.dof_names],
                               "hasLimits": [True] * len(self.dof_names), "maxVelocity": [10.] * len(self.dof_names)}
        self.actions = []

    def get_joint_positions(self):
        return self.positions.copy()

    def get_joint_velocities(self):
        return np.zeros(len(self.positions))

    def get_dof_index(self, name):
        return self.dof_names.index(name)

    def apply_action(self, action):
        before = self.positions.copy()
        self.positions[action.joint_indices] = action.joint_positions
        self.actions.append((before, self.positions.copy()))


class WorkerWorldFixture:
    def __init__(self):
        self.running, self.current_time, self.play_count = False, 0., 0

    def is_playing(self):
        return self.running

    def play(self):
        self.running = True
        self.play_count += 1

    def pause(self):
        self.running = False

    def get_physics_dt(self):
        return .1

    def step(self, render):
        self.current_time += self.get_physics_dt()


class WallClock:
    def __init__(self):
        self.value = 1000.

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class ExpiringLeaseFixture(FreshStateFixture):
    """Enforces elapsed time so a missing renewal really causes HTTP409."""
    def __init__(self, spec, clock):
        super().__init__(spec)
        self.clock = clock
        self.expires = 0.
        self.order = []
        self.bad_renewal = None
        self.renew_entered, self.allow_renew = threading.Event(), threading.Event()
        self.block_renewal = False

    def handle(self, method, path, payload=None):
        if method in {"PATCH", "DELETE"} and path.startswith("/v1/lease/"):
            self.order.append(method + ":start")
            if method == "PATCH" and self.block_renewal:
                self.renew_entered.set()
                if not self.allow_renew.wait(3.):
                    raise AssertionError("CPU fixture renewal was not released")
            if self.clock() >= self.expires:
                self.calls.append((method, path, deepcopy(payload)))
                return 409, {"error": "CPU fixture lease expired"}
        status, value = super().handle(method, path, payload)
        if method == "POST" and path == "/v1/lease":
            self.expires = self.clock() + value["expires_in"]
        elif method == "PATCH" and path.startswith("/v1/lease/"):
            if self.bad_renewal == "changed-id":
                value["lease_id"] = "different-lease"
            elif self.bad_renewal == "bad-expiry":
                value["expires_in"] = 0.
            self.expires = self.clock() + value.get("expires_in", 0.)
            self.order.append("PATCH:done")
        elif method == "DELETE" and path.startswith("/v1/lease/"):
            self.order.append("DELETE:done")
        return status, value


class BlockingMutationFixture(ExpiringLeaseFixture):
    def __init__(self, spec, clock):
        super().__init__(spec, clock)
        self.block_operation = None
        self.mutation_entered, self.allow_mutation = threading.Event(), threading.Event()

    def handle(self, method, path, payload=None):
        operation = payload.get("operation") if isinstance(payload, dict) else None
        blocked = (method, path) == ("POST", "/v1/commands") and operation == self.block_operation
        if blocked:
            self.order.append("POST-" + operation + ":start")
            self.mutation_entered.set()
            if not self.allow_mutation.wait(3.):
                raise AssertionError("CPU fixture mutation was not released")
        result = super().handle(method, path, payload)
        if blocked:
            self.order.append("POST-" + operation + ":done")
        return result


class AutoSpeedFixture(ExpiringLeaseFixture):
    def __init__(self, spec, clock):
        actual = json.loads((Path(__file__).resolve().parents[1] / "milestones/phase2-collection/pinned/environments/phase2-push-target-008.json").read_bytes())
        spec["joint_limits"] = deepcopy(actual["joint_limits"])
        super().__init__(spec, clock)
        self.bad_receipt = None
        for state in (self.state, self.initial):
            state["motion_policy"] = {"automatic_duration": "smoothstep_native_limits_v1", "max_joint_speed": .1,
                                      "trajectory": "cubic_smoothstep", "limit_applies_to": "commanded_trajectory"}
            for joint in state["joints"]:
                joint.update(spec["joint_limits"][joint["name"]], max_command_speed=.1)
        for joint in self.manifest["configured_robot"]["runtime_joints"]:
            joint["limits"].update(spec["joint_limits"][joint["runtime_name"]])

    def handle(self, method, path, payload=None):
        if ((method, path) == ("POST", "/v1/commands") and payload["operation"] == "move_joints"
                and payload["arguments"]["duration"] == "auto"):
            self.calls.append((method, path, deepcopy(payload)))
            targets = payload["arguments"]["targets"]
            previous = {j["name"]: deepcopy(j) for j in self.state["joints"]}
            duration, caps = api_worker_module().automatic_move_duration(previous, targets)
            for joint in self.state["joints"]:
                if joint["name"] in targets:
                    joint["position"] = targets[joint["name"]]
            self.state["simulation_time"] += duration
            result = deepcopy(self.state)
            result["motion"] = {"status": "trajectory_commanded", "targets": deepcopy(targets),
                "residual_radians": dict.fromkeys(targets, 0.), "within_position_tolerance": True,
                "position_tolerance_radians": .02, "requested_duration_seconds": "auto",
                "duration_mode": "auto", "computed_duration_seconds": duration,
                "requested_targets": deepcopy(targets), "commanded_speed_caps": caps,
                "limit_applies_to": "commanded_trajectory"}
            if self.bad_receipt == "changed-target":
                result["motion"]["requested_targets"][next(iter(targets))] += .01
            elif self.bad_receipt == "missing-speed":
                result["motion"].pop("commanded_speed_caps")
            elif self.bad_receipt == "wrong-policy":
                result["motion_policy"]["max_joint_speed"] = 1.
            return 200, result
        status, value = super().handle(method, path, payload)
        if (method, path) == ("GET", "/v1/runtime-info"):
            value.setdefault("simulation", {})["motion_policy"] = deepcopy(self.state["motion_policy"])
        return status, value


class RecoveryFixture:
    """Small closed parent with the same required failure shape; never real G01."""
    def __init__(self, root):
        self.f = Startup(root)
        self.root = self.f.root
        self.parent = self.root / "docs/astra-trails" / recovery.EXPERIMENT
        self.parent.mkdir(parents=True)
        (self.parent / "candidates").mkdir()
        self.config = self.f.config
        self.config["experiment_id"] = recovery.EXPERIMENT
        self.config["goal"]["case_id"] = "G01"
        self.config["starting_weight_lineage"] = {"checkpoint": "accepted_original_phase2_best_epoch7_update35", "carried_edits": []}
        self.config["goal_definition_ref"] = write_json(self.root / "metadata/defined-G01.json", {"cases": [self.config["goal"]]})
        old_config = deepcopy(self.config)
        old_config["output_directory"] = str(self.parent)
        old_config_ref = write_json(self.root / "metadata/old-config.json", old_config)
        identity = {"pid": 12345, "native_creation": "old-native-identity", "instance_id": "fixture-only"}
        claim_ref = write_json(self.root / "logs/astra-goal-experiments/claims" / (recovery.EXPERIMENT + ".json"), {
            "experiment_id": recovery.EXPERIMENT, "goal_id": "G01", "identity": identity,
            "output_directory": str(self.parent), "config_sha256": old_config_ref["sha256"],
            "allowances": deepcopy(self.config["allowances"]), "no_refill": True})
        ready_ref = write_json(self.root / "metadata/old-ready.json", {
            "status": "ROOT_READY_ASTRA_JOINT_GOAL_RUNNER", "experiment_id": recovery.EXPERIMENT,
            "config_sha256": old_config_ref["sha256"], "source_hashes": deepcopy(old_config["source_hashes"])})
        loaded_ref = write_json(self.parent / "loaded-checkpoint.json", {
            "checkpoint": deepcopy(self.config["checkpoint"]), "weight_only": True,
            "training_state_deserialized": False, "learned_weights": {
                "learned_tensors": 377, "optimizer_updates": 35, "portable_canonical_exact_match": True}})
        ended_ref = write_json(self.parent / "service/ended.json", {
            "status": "stopped", "handlers_drained": True, "listener_closed": True,
            "active": False, "serial_idle": True, "weights_verified": True,
            "counters": deepcopy(recovery.COUNTERS)})
        stopped_ref = write_json(self.parent / "runner-stopped.json", {
            "identity": identity, "lock_released": True, "model_resources_released": True})
        self.result = {"run_id": "g01-original", "version_id": "baseline", "case_id": "G01",
            "comparable": False, "uncertainty_blocked": True, "end_status": "lease_cleanup_uncertain",
            "model_completed": False, "motor_dispatches": 0, "decisions": 13,
            "counters": deepcopy(recovery.COUNTERS)}
        result_ref = write_json(self.parent / "runs/g01-original/goal-result.json", self.result)
        counters_ref = write_json(self.parent / "runs/counters-0015.json", recovery.COUNTERS)
        write_json(self.parent / "service/allowance-events/0001.json", {"counts": deepcopy(recovery.COUNTS)})
        self.old_args = {"run_id": "g01-original", "version_id": "baseline"}
        self.receipts = {}
        receipt_refs = []
        for rid, operation, args, receipt in [
            ("g01-run-001", "run", self.old_args, {"ok": True, "result": {**self.result, "result_ref": result_ref}}),
            ("g01-stop-lease-expiry", "stop", {}, {"ok": True, "result": {"cooperative_stop_requested": True}})]:
            payload = {"operation": operation, "arguments": deepcopy(args)}
            write_json(self.parent / f"service/requests/{rid}/started.json", {
                "request_id": rid, "sha256": hashlib.sha256(canonical(payload).encode()).hexdigest(), "request": payload})
            receipt_refs.append(write_json(self.parent / f"service/requests/{rid}/result.json", receipt))
            self.receipts[rid] = receipt
        self.state = {"backend": "isaac", "running": False, "simulation_time": .033333335,
            "robot_prim": "/World/Robot", "frame": "joint-local", "cameras": ["front", "wrist"],
            "joints": [{"name": name, "position": value, "velocity": 0.,
                        "lower": -1., "upper": 1., "unit": "radian", "controllable": True,
                        "max_command_speed": 1.} for name, value in self.config["goal"]["start"]["positions"].items()],
            "units": {"time": "second", "command_joint_position": "radian"}}
        reconcile = {"status": "CURRENT_CONTROL_AND_PHYSICAL_STATE_RECONCILED_AFTER_EXPIRED_ZERO_MOTOR_G01",
            "previous_runner_identity": {k: identity[k] for k in ("pid", "native_creation")},
            "motor_reset_step_requests": 0, "qwen_requests": 0, "before_state": deepcopy(self.state),
            "after_state": deepcopy(self.state), "response_refs": []}
        for key in ("previous_exact_process_absent", "port8767_closed", "os_lock_free", "current_control_acquired_once",
                    "current_control_release_confirmed", "unchanged_paused_state", "old_rollout_stays_uncomparable", "old_cleanup_409_not_relabelled"):
            reconcile[key] = True
        reconcile_ref = write_json(self.root / "metadata/reconcile.json", reconcile)
        self.array = self.parent / "runs/g01-original/decision-001/fixture-activation.npy"
        self.array.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.array, np.arange(6, dtype=np.float32), allow_pickle=False)
        self.config["output_directory"] = str(self.root / "docs/astra-trails/2026-11-16_G01/runner-repair-01")
        self.config["recovery"] = {"kind": recovery.KIND, "parent_experiment_id": recovery.EXPERIMENT,
            "attempt_id": recovery.ATTEMPT, "parent_output_directory": str(self.parent),
            "parent_claim_ref": claim_ref, "parent_config_ref": old_config_ref, "parent_ready_ref": ready_ref,
            "parent_loaded_checkpoint_ref": loaded_ref, "parent_ended_ref": ended_ref,
            "parent_runner_stopped_ref": stopped_ref, "parent_run_result_ref": result_ref,
            "parent_request_receipt_refs": receipt_refs, "parent_last_counters_ref": counters_ref,
            "control_reconciliation_ref": reconcile_ref, "restore_counts": deepcopy(recovery.COUNTS),
            "restore_counters": deepcopy(recovery.COUNTERS)}
        self.pin_inventory()
        self.f.repin()

    def pin_inventory(self):
        files = {p.relative_to(self.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in self.parent.rglob("*") if p.is_file()}
        self.config["recovery"]["inventory_ref"] = write_json(self.root / "metadata/inventory.json", {"root": str(self.parent), "files": files})

    def verify(self, **extra):
        return recovery.verify_recovery(self.config, process_fn=extra.pop("process_fn", lambda pid: None),
            listeners_fn=extra.pop("listeners_fn", lambda port: []), **extra)


class LeaseRepairTests(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(torch.cuda.is_available(), "Run with CUDA_VISIBLE_DEVICES=-1")
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(prefix="astra-lease-repair-cpu-")
        self.addCleanup(self.temp.cleanup)
        self.root, self.index = Path(self.temp.name), 0
        for target in ("socket.socket", "subprocess.run", "subprocess.Popen"):
            guard = patch(target, side_effect=AssertionError("No HTTP or process starts in lease CPU fixtures"))
            guard.start()
            self.addCleanup(guard.stop)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def session(self, *, wait=None):
        self.index += 1
        directory = self.root / f"session-{self.index}"
        spec = fixture_spec(directory / "assets")
        clock = WallClock()
        fixture = ExpiringLeaseFixture(spec, clock)
        events = []
        session = RobotSession({"example_id": "lease-fixture", "attempt_id": "one",
            "owner": "CPU-ONLY-LEASE-TEST"}, ConsistentTransport(fixture), spec,
            lambda event, raw, snapshot: events.append((deepcopy(event), deepcopy(raw), deepcopy(snapshot))))
        keeper = LeaseKeeper(session, directory / "heartbeat", clock=clock, wait=wait)
        self.addCleanup(keeper.stop)
        return session, fixture, keeper, clock, events

    def executor(self, heads, *, keeper_factory=None, name=None, fixture_class=ExpiringLeaseFixture, auto=False):
        self.index += 1
        directory = self.root / (name or f"executor-{self.index}")
        spec = fixture_spec(directory / "assets")
        if auto:
            spec["movement_policy"] = deepcopy(MOVEMENT_POLICY)
            spec["movement_policy_ref"] = write_json(directory / "movement-policy.json", MOVEMENT_POLICY)
        clock = WallClock()
        fixture = fixture_class(spec, clock)
        start = {joint["name"]: joint["position"] for joint in fixture.initial["joints"]}
        spec["phase2_setup"] = {"arm_start_radians": deepcopy(start)}
        case = {"case_id": "G01", "role": "evaluation", "kind": "joint_target",
                "instruction": "CPU fixture: reach the bound joint target.",
                "start": {"positions": deepcopy(start), "velocities": dict.fromkeys(start, 0.),
                          "position_tolerance": .002, "velocity_tolerance": .002},
                "targets": {**start, "shoulder_pan": .2},
                "success_criteria": {"max_absolute_error_degrees": 2., "require_model_stop": True}}
        runtime = ModelRuntime(heads)
        keepers = []
        def factory(session, output):
            keeper = (keeper_factory(session, output, clock, fixture) if keeper_factory
                      else LeaseKeeper(session, output, clock=clock))
            keepers.append(keeper)
            self.addCleanup(keeper.stop)
            return keeper
        per = {"motor_dispatches": 160, "decisions": 256, "wall_seconds": 3600}
        caps = {"runs": 50, "resets": 50, "motor_dispatches": 8000,
                "decisions": 12800, "joint_commands": 24000}
        options = {"session_factory": SimulatorSpeedSession} if auto else {}
        executor = goal.GoalExecutor(runtime, ConsistentTransport(fixture), spec, spec["manual_refs"],
            directory / "runs", caps, per, clock=Clock(), lease_keeper_factory=factory, **options)
        return executor, fixture, runtime, case, clock, keepers

    def threaded(self, function):
        result, errors = [], []
        def work():
            try:
                result.append(function())
            except BaseException as error:
                errors.append(error)
        thread = threading.Thread(target=work, name="CPU-fixture-worker", daemon=False)
        thread.start()
        return thread, result, errors

    def run_async(self, coroutine):
        # Windows creates a private socketpair for event-loop wakeups. Create
        # only that loop before reinstating the external-network fixture guard.
        with patch("socket.socket", REAL_SOCKET):
            loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coroutine)
        finally:
            loop.close()

    def recovery_fixture(self):
        self.index += 1
        return RecoveryFixture(self.root / f"recovery-{self.index}")

    def worker_fixture(self):
        module = api_worker_module()
        spec = json.loads((Path(__file__).resolve().parents[1] / "milestones/phase2-collection/pinned/environments/phase2-push-target-008.json").read_bytes())
        joints = {name: {"name": name, "position": spec["phase2_setup"]["arm_start_radians"][name],
                         "lower": limits["lower"], "upper": limits["upper"], "max_command_speed": .1}
                  for name, limits in spec["joint_limits"].items()}
        joints["wrist_roll"]["position"] = joints["wrist_roll"]["lower"]
        controller = object.__new__(module.IsaacController)
        controller.robot = WorkerRobotFixture(joints)
        controller.world = WorkerWorldFixture()
        controller.max_joint_speed = .1
        controller.rotational = set(joints)
        controller.cameras = {"front": None, "wrist": None}
        controller.robot_prim = "/World/Robot"
        controller.commands = module.CommandQueue()
        controller.np, controller.action_type = np, SimpleNamespace
        return module, controller, joints

    def test_keeper_requires_existing_ownership_and_never_acquires(self):
        session, fixture, keeper, _, _ = self.session()
        with self.assertRaises(ValueError):
            keeper.start()
        self.assertEqual(fixture.calls, [])
        self.assertFalse(keeper.directory.exists())
        self.assertIsNone(session.state["lease_id"])

    def test_exact_lease_renews_past_three_hundred_seconds_without_session_event_race(self):
        session, fixture, keeper, clock, events = self.session()
        with patch("src.tools._session.time.time", clock):
            session._lease(allow_acquire=True)
            keeper.start()
            before_events = len(events)
            for _ in range(11):
                clock.advance(30.)
                self.assertTrue(keeper.renew_once())
            self.assertGreater(clock(), 1300.)
            self.assertEqual(len(events), before_events, "Heartbeat owns a separate raw ledger")
            self.assertGreater(session.state["lease_expires_at"], clock())
            keeper.check()
            keeper.stop()
        requests = [c for c in fixture.calls if c[0] == "PATCH"]
        self.assertEqual(len(requests), 11)
        self.assertTrue(all(path == "/v1/lease/fixture-lease" and payload == {"ttl": 300} for _, path, payload in requests))
        self.assertEqual(sum(method == "POST" and path == "/v1/lease" for method, path, _ in fixture.calls), 1)
        self.assertEqual(len(list(keeper.directory.glob("*.result.json"))), 11)
        self.assertEqual(len(list(keeper.directory.glob("*.response.raw"))), 11)
        self.assertFalse(keeper.thread.is_alive())
        self.assertTrue(json.loads((keeper.directory / "stopped.json").read_bytes())["thread_joined"])

    def test_expired_changed_or_failed_renewal_is_sticky_and_never_retries_or_reacquires(self):
        for failure in ("expired", "http409", "changed-id", "bad-expiry"):
            with self.subTest(failure=failure):
                session, fixture, keeper, clock, _ = self.session()
                with patch("src.tools._session.time.time", clock):
                    session._lease(allow_acquire=True)
                    keeper.start()
                    if failure == "expired":
                        clock.advance(301.)
                    elif failure == "http409":
                        fixture.fail_renew = True
                    else:
                        fixture.bad_renewal = failure
                    self.assertFalse(keeper.renew_once())
                    calls = len(fixture.calls)
                    for operation in (keeper.check, keeper.renew_once, lambda: session._lease(allow_acquire=True)):
                        with self.assertRaises(RuntimeError):
                            operation()
                    self.assertEqual(len(fixture.calls), calls)
                    self.assertFalse(session.state["known_state"])
                    self.assertEqual(sum(m == "POST" and p == "/v1/lease" for m, p, _ in fixture.calls), 1)
                    keeper.stop()
                self.assertFalse(keeper.thread.is_alive())
                attempts = sorted(keeper.directory.glob("*.result.json"))
                self.assertEqual(len(attempts), 1)
                self.assertFalse(json.loads(attempts[0].read_bytes())["renewed"])

    def test_foreground_lease_failure_is_sticky_and_cannot_reacquire_at_expiry_boundary(self):
        for failure in ("renewal", "expiry-between-checks"):
            with self.subTest(failure=failure):
                session, fixture, keeper, clock, _ = self.session()
                with patch("src.tools._session.time.time", clock):
                    session._lease(allow_acquire=True)
                    keeper.start()
                    before = len(fixture.calls)
                    if failure == "renewal":
                        fixture.fail_renew = True
                        with self.assertRaises(Exception):
                            session._lease(allow_acquire=True)
                    else:
                        keeper.clock = lambda: session.state["lease_expires_at"] - 1.
                        with patch("src.tools._session.time.time", return_value=session.state["lease_expires_at"] + 1.):
                            with self.assertRaises(Exception):
                                session._lease(allow_acquire=True)
                    self.assertIsNotNone(keeper.failure)
                    calls = len(fixture.calls)
                    with self.assertRaises(RuntimeError):
                        keeper.renew_once()
                    self.assertEqual(len(fixture.calls), calls)
                    self.assertFalse(any(m == "POST" and p == "/v1/lease" for m, p, _ in fixture.calls[before:]))
                    keeper.stop()

    def test_long_inference_and_rejection_then_real_fixture_motor_keeps_original_lease(self):
        executor, fixture, runtime, case, clock, keepers = self.executor([
            head([3., 0, 0, 0, 0, 0]), head([.02, 0, 0, 0, 0, 0]), head(stops=(-1., 1.))])
        def during(index):
            if index == 0:
                for _ in range(11):
                    clock.advance(30.)
                    self.assertTrue(keepers[0].renew_once())
        runtime.after = during
        with patch("src.tools._session.time.time", clock):
            result = executor.run_case("over-five-minutes", case, "baseline", threading.Event())
        self.assertTrue(result["comparable"], result)
        self.assertEqual(result["end_status"], "model_stopped")
        self.assertEqual(result["motor_dispatches"], 1)
        self.assertEqual(result["decisions"], 3)
        self.assertEqual(executor.counters["resets"], 1)
        self.assertGreater(clock(), 1300.)
        self.assertEqual(sum(m == "POST" and p == "/v1/lease" for m, p, _ in fixture.calls), 1)
        self.assertEqual(sum(m == "DELETE" for m, _, _ in fixture.calls), 1)
        self.assertFalse(keepers[0].thread.is_alive())
        self.assertTrue((keepers[0].directory / "stopped.json").exists())

    def test_failed_renewal_during_inference_blocks_the_next_motor_without_retry(self):
        executor, fixture, runtime, case, clock, keepers = self.executor([
            head([.02, 0, 0, 0, 0, 0]), head(stops=(-1., 1.))])
        initial_patches = []
        def during(index):
            if index == 0:
                initial_patches.append(sum(m == "PATCH" for m, _, _ in fixture.calls))
                clock.advance(30.)
                fixture.fail_renew = True
                self.assertFalse(keepers[0].renew_once())
        runtime.after = during
        with patch("src.tools._session.time.time", clock):
            result = executor.run_case("renewal-lost", case, "baseline", threading.Event())
        self.assertFalse(result["comparable"])
        self.assertTrue(executor.blocked)
        self.assertFalse(result["goal_met"])
        self.assertEqual(result["motor_dispatches"], 0)
        self.assertEqual(len(runtime.inputs), 1)
        self.assertEqual(sum(m == "PATCH" for m, _, _ in fixture.calls), initial_patches[0] + 1)
        self.assertEqual(sum(m == "POST" and p == "/v1/lease" for m, p, _ in fixture.calls), 1)
        self.assertFalse(keepers[0].thread.is_alive())
        count = len(fixture.calls)
        with self.assertRaises(Exception):
            executor.run_case("no-replay", case, "baseline", threading.Event())
        self.assertEqual(len(fixture.calls), count)

    def test_background_renewal_finishes_and_joins_before_model_stop_releases_control(self):
        trigger = threading.Event()
        holder = {}
        def factory(session, output, clock, fixture):
            first = [True]
            def wait(seconds):
                if first[0]:
                    first[0] = False
                    if not trigger.wait(3.):
                        return True
                    clock.advance(30.)
                    return False
                return holder["keeper"].stopped.wait(seconds)
            keeper = LeaseKeeper(session, output, clock=clock, wait=wait)
            holder["keeper"] = keeper
            return keeper
        executor, fixture, runtime, case, clock, keepers = self.executor([head(stops=(-1., 1.))], keeper_factory=factory)
        fixture.block_renewal = True
        def during(index):
            trigger.set()
            if not fixture.renew_entered.wait(3.):
                raise AssertionError("Background keeper did not start its renewal")
        runtime.after = during
        with patch("src.tools._session.time.time", clock):
            worker, results, errors = self.threaded(lambda: executor.run_case("release-race", case, "baseline", threading.Event()))
            try:
                self.assertTrue(fixture.renew_entered.wait(3.))
                self.assertFalse(any(m == "DELETE" for m, _, _ in fixture.calls))
                self.assertTrue(worker.is_alive())
            finally:
                fixture.allow_renew.set()
                trigger.set()
                worker.join(3.)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(results[0]["comparable"], results)
        self.assertLess(fixture.order.index("PATCH:done"), fixture.order.index("DELETE:start"))
        self.assertFalse(keepers[0].thread.is_alive())
        self.assertIsNone(fixture.lease)

    def test_shared_lock_serializes_foreground_lease_control_with_keeper_renewal(self):
        session, fixture, keeper, clock, _ = self.session()
        with patch("src.tools._session.time.time", clock):
            session._lease(allow_acquire=True)
            keeper.start()
            fixture.block_renewal = True
            foreground, _, errors_a = self.threaded(lambda: session._lease(allow_acquire=False))
            self.assertTrue(fixture.renew_entered.wait(3.))
            background, results, errors_b = self.threaded(keeper.renew_once)
            try:
                self.assertEqual(fixture.order.count("PATCH:start"), 1)
                self.assertTrue(foreground.is_alive())
                self.assertTrue(background.is_alive())
            finally:
                fixture.allow_renew.set()
                foreground.join(3.)
                background.join(3.)
                keeper.stop()
        self.assertFalse(foreground.is_alive() or background.is_alive())
        self.assertEqual(errors_a + errors_b, [])
        self.assertEqual(results, [True])
        self.assertEqual(fixture.order[:4], ["PATCH:start", "PATCH:done", "PATCH:start", "PATCH:done"])

    def test_admitted_motor_or_reset_may_finish_but_failed_renewal_blocks_next_command(self):
        for operation in ("reset", "move_joints"):
            with self.subTest(operation=operation):
                executor, fixture, runtime, case, clock, keepers = self.executor(
                    [head([.02, 0, 0, 0, 0, 0]), head([.02, 0, 0, 0, 0, 0])],
                    fixture_class=BlockingMutationFixture)
                fixture.block_operation = operation
                renewal_done = threading.Event()
                def during(index):
                    if (operation == "reset" and index == 0) or index == 1:
                        if not renewal_done.wait(3.):
                            raise AssertionError("CPU renewal did not complete")
                runtime.after = during
                with patch("src.tools._session.time.time", clock):
                    worker, results, errors = self.threaded(lambda: executor.run_case("dispatch-race", case, "baseline", threading.Event()))
                    renewal = None
                    try:
                        self.assertTrue(fixture.mutation_entered.wait(3.))
                        fixture.fail_renew = True
                        fixture.block_renewal = True
                        fixture.allow_renew.set()
                        fixture.renew_entered.clear()
                        attempted = threading.Event()
                        def renew():
                            attempted.set()
                            try:
                                return keepers[0].renew_once()
                            finally:
                                renewal_done.set()
                        renewal, renewed, renew_errors = self.threaded(renew)
                        self.assertTrue(attempted.wait(3.))
                        self.assertTrue(fixture.renew_entered.wait(3.),
                            "Heartbeat must remain available while an admitted physical command is waiting")
                        renewal.join(3.)
                        self.assertFalse(renewal.is_alive())
                        self.assertTrue(worker.is_alive())
                        self.assertIsNotNone(keepers[0].failure)
                    finally:
                        fixture.allow_mutation.set()
                        fixture.allow_renew.set()
                        if renewal is not None:
                            renewal.join(3.)
                        renewal_done.set()
                        worker.join(3.)
                self.assertFalse(worker.is_alive() or renewal.is_alive())
                self.assertEqual(errors + renew_errors, [])
                self.assertEqual(renewed, [False])
                self.assertLess(fixture.order.index("PATCH:start", fixture.order.index("POST-" + operation + ":start")),
                                fixture.order.index("POST-" + operation + ":done"))
                self.assertFalse(results[0]["comparable"])
                self.assertTrue(executor.blocked)
                movements = [p for m, route, p in fixture.calls if (m, route) == ("POST", "/v1/commands") and p["operation"] == "move_joints"]
                self.assertEqual(len(movements), 1 if operation == "move_joints" else 0)

    def test_heartbeat_renews_over_three_hundred_wall_seconds_inside_one_admitted_motor(self):
        executor, fixture, _, case, clock, keepers = self.executor(
            [head([.02, 0, 0, 0, 0, 0]), head(stops=(-1., 1.))], fixture_class=BlockingMutationFixture)
        fixture.block_operation = "move_joints"
        with patch("src.tools._session.time.time", clock):
            worker, results, errors = self.threaded(lambda: executor.run_case("long-motor", case, "baseline", threading.Event()))
            try:
                self.assertTrue(fixture.mutation_entered.wait(3.))
                for _ in range(11):
                    clock.advance(30.)
                    self.assertTrue(keepers[0].renew_once())
                self.assertGreater(clock(), 1300.)
                self.assertGreater(keepers[0].session.state["lease_expires_at"], clock())
                self.assertTrue(worker.is_alive())
            finally:
                fixture.allow_mutation.set()
                worker.join(3.)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(results[0]["comparable"], results)
        self.assertTrue(results[0]["model_completed"])
        self.assertEqual(results[0]["motor_dispatches"], 1)
        start, finish = fixture.order.index("POST-move_joints:start"), fixture.order.index("POST-move_joints:done")
        self.assertEqual(fixture.order[start:finish].count("PATCH:done"), 11)
        self.assertEqual(sum(m == "POST" and p == "/v1/lease" for m, p, _ in fixture.calls), 1)
        self.assertFalse(keepers[0].thread.is_alive())

    def test_end_run_works_while_inference_is_busy_and_never_stops_the_next_run(self):
        executor, _, runtime, case, clock, _ = self.executor([
            head([.02, 0, 0, 0, 0, 0]), head(stops=(-1., 1.))])
        config = {"experiment_id": "CPU-only-end-run", "goal": case,
                  "manual_refs": executor.spec["manual_refs"],
                  "allowances": {"python_executions": 300, "model_tests": 50},
                  "per_test_caps": executor.per_run_caps}
        manager = goal.GoalCandidateManager(runtime, executor.directory.parent / "candidates", "FULL")
        service = goal.GoalService(config, runtime, executor, manager, executor.directory.parent / "service")
        entered = [threading.Event(), threading.Event()]
        resume = [threading.Event(), threading.Event()]
        def during(index):
            entered[index].set()
            if not resume[index].wait(3.):
                raise AssertionError("CPU fixture inference was not released")
        runtime.after = during
        with patch("src.tools._session.time.time", clock):
            worker, results, errors = self.threaded(lambda: service.request("run-1", "run", {"run_id": "active-first", "version_id": "baseline"}))
            try:
                self.assertTrue(entered[0].wait(3.))
                self.assertTrue(service.serial.locked())
                wrong = service.request("wrong-target", "end_run", {"run_id": "not-active"})
                self.assertFalse(wrong["ok"])
                self.assertFalse(executor.end_run_event.is_set())
                ended = service.request("end-first", "end_run", {"run_id": "active-first"})
                self.assertTrue(ended["ok"], ended)
                self.assertTrue(ended["result"]["cooperative_end_run_requested"])
                self.assertFalse(ended["result"]["whole_experiment_stopped"])
                self.assertEqual(service.counts, {"python_executions": 0, "model_tests": 1})
                self.assertTrue(worker.is_alive(), "End is cooperative at the next model boundary")
            finally:
                resume[0].set()
                worker.join(3.)
            self.assertEqual(errors, [])
            self.assertFalse(worker.is_alive())
            result = results[0]["result"]
            self.assertTrue(results[0]["ok"], results)
            self.assertTrue(result["comparable"], result)
            self.assertEqual(result["end_status"], "native_ended_rollout")
            self.assertFalse(result["model_completed"])
            self.assertFalse(result["goal_met"])
            self.assertEqual(result["motor_dispatches"], 0)
            self.assertFalse(service.stop.is_set())
            self.assertFalse(service.blocked or executor.blocked)
            second, next_results, next_errors = self.threaded(lambda: service.request("run-2", "run", {"run_id": "active-second", "version_id": "baseline"}))
            try:
                self.assertTrue(entered[1].wait(3.))
                self.assertEqual(service.request("end-first", "end_run", {"run_id": "active-first"}), ended)
                self.assertFalse(executor.end_run_event.is_set(), "Duplicate old receipt cannot stop a new run")
                self.assertFalse(service.request("stale-id", "end_run", {"run_id": "active-first"})["ok"])
                self.assertFalse(executor.end_run_event.is_set())
                self.assertEqual(executor.active_run_id, "active-second")
            finally:
                resume[1].set()
                second.join(3.)
        self.assertFalse(second.is_alive())
        self.assertEqual(next_errors, [])
        self.assertTrue(next_results[0]["ok"], next_results)
        self.assertTrue(next_results[0]["result"]["model_completed"])
        self.assertEqual(next_results[0]["result"]["end_status"], "model_stopped")
        self.assertEqual(service.counts, {"python_executions": 0, "model_tests": 2})
        self.assertIsNone(executor.active_run_id)
        self.assertFalse(service.stop.is_set())

    def test_recovery_preserves_failed_parent_complete_inventory_and_exact_used_counts(self):
        fixture = self.recovery_fixture()
        before = {p.relative_to(fixture.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in fixture.parent.rglob("*") if p.is_file()}
        state = fixture.verify()
        self.assertEqual(state["counts"], {"python_executions": 0, "model_tests": 1})
        self.assertEqual(state["counters"], {"runs": 1, "motor_dispatches": 0, "decisions": 13, "resets": 1, "joint_commands": 0})
        self.assertEqual(state["counter_sequence"], 15)
        self.assertEqual(state["used_run_ids"], ["g01-original"])
        self.assertFalse(state["parent_result"]["comparable"])
        self.assertEqual(state["parent_result"]["end_status"], "lease_cleanup_uncertain")
        self.assertEqual(state["requests"]["g01-run-001"]["receipt"], fixture.receipts["g01-run-001"])
        self.assertEqual(state["parent_activation_hashes"][str(fixture.array.resolve())], hashlib.sha256(fixture.array.read_bytes()).hexdigest())
        self.assertEqual(before, {p.relative_to(fixture.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in fixture.parent.rglob("*") if p.is_file()})

    def test_recovery_rejects_alive_old_runner_busy_port_wrong_goal_or_refunded_counts(self):
        for failure in ("alive", "port", "other-goal", "refill", "bad-decisions", "other-attempt", "other-output"):
            with self.subTest(failure=failure):
                fixture = self.recovery_fixture()
                extra = {}
                if failure == "alive":
                    extra["process_fn"] = lambda pid: {"pid": pid, "creation_time": "old-native-identity"}
                elif failure == "port":
                    extra["listeners_fn"] = lambda port: [{"pid": 12345}]
                elif failure == "other-goal":
                    fixture.config["goal"]["case_id"] = "G02"
                elif failure == "refill":
                    fixture.config["recovery"]["restore_counts"]["model_tests"] = 0
                elif failure == "bad-decisions":
                    fixture.config["recovery"]["restore_counters"]["decisions"] = 0
                elif failure == "other-attempt":
                    fixture.config["recovery"]["attempt_id"] = "second-repair"
                else:
                    fixture.config["output_directory"] = str(fixture.parent.with_name("different-output"))
                with self.assertRaises(ValueError):
                    fixture.verify(**extra)

    def test_recovery_rejects_changed_parent_extra_files_edits_or_invalid_baseline_proof(self):
        for failure in ("changed", "extra", "candidate", "movement", "loaded-proof", "request-digest"):
            with self.subTest(failure=failure):
                fixture = self.recovery_fixture()
                if failure == "changed":
                    (fixture.parent / "service/ended.json").write_bytes(b"changed")
                elif failure == "extra":
                    (fixture.parent / "unrecorded.txt").write_bytes(b"extra")
                elif failure == "candidate":
                    (fixture.parent / "candidates/not-original.json").write_bytes(b"candidate")
                    fixture.pin_inventory()
                elif failure == "movement":
                    fixture.config["recovery"]["restore_counters"]["motor_dispatches"] = 1
                elif failure == "loaded-proof":
                    path = fixture.parent / "loaded-checkpoint.json"
                    value = json.loads(path.read_bytes())
                    value["learned_weights"]["optimizer_updates"] = 40
                    fixture.config["recovery"]["parent_loaded_checkpoint_ref"] = write_json(path, value)
                    fixture.pin_inventory()
                else:
                    path = fixture.parent / "service/requests/g01-run-001/started.json"
                    value = json.loads(path.read_bytes())
                    value["sha256"] = "0" * 64
                    write_json(path, value)
                    fixture.pin_inventory()
                with self.assertRaises((ValueError, KeyError)):
                    fixture.verify()

    def test_recovery_uses_one_fixed_child_claim_without_changing_original_claim(self):
        fixture = self.recovery_fixture()
        parent_claim = Path(fixture.config["recovery"]["parent_claim_ref"]["path"])
        parent_digest = hashlib.sha256(parent_claim.read_bytes()).hexdigest()
        read_config = goal.read_config(fixture.f.config_path)
        verifier = lambda config: recovery.verify_recovery(config, process_fn=lambda pid: None, listeners_fn=lambda port: [])
        with patch.object(goal, "verify_recovery", side_effect=verifier):
            goal.verify_startup(read_config, fixture.f.ready_path, fixture.f.ready_sha)
            self.assertEqual(read_config["_recovery_state"]["counts"]["model_tests"], 1)
            child_claim = recovery.child_claim_path(read_config)
            self.assertEqual(child_claim.name, recovery.EXPERIMENT + ".lease-repair-once.json")
            write_json(child_claim, {"already_claimed": True})
            with self.assertRaises(FileExistsError):
                goal.verify_startup(goal.read_config(fixture.f.config_path), fixture.f.ready_path, fixture.f.ready_sha)
        self.assertEqual(hashlib.sha256(parent_claim.read_bytes()).hexdigest(), parent_digest)

    def test_restored_receipts_and_run_ids_never_redispatch_or_refill_allowances(self):
        fixture = self.recovery_fixture()
        state = fixture.verify()
        service_fixture = ServiceFixture(self.root / "restored-service")
        service_fixture.service.config = deepcopy(fixture.config)
        service_fixture.service.config["_recovery_state"] = state
        recovery.restore_service(service_fixture.service.config, service_fixture.service,
                                 service_fixture.robot, service_fixture.root)
        service = service_fixture.service
        self.assertEqual(service.counts, recovery.COUNTS)
        self.assertEqual(service.robot.counters, recovery.COUNTERS)
        self.assertEqual(service.robot.counter_sequence, 15)
        self.assertFalse(service.blocked)
        self.assertEqual(len(service.results), 1)
        self.assertFalse(service.results[0]["comparable"])
        before_counts = deepcopy(service.counts)
        self.assertEqual(service.request("g01-run-001", "run", fixture.old_args), fixture.receipts["g01-run-001"])
        self.assertEqual(service.request("g01-stop-lease-expiry", "stop", {}), fixture.receipts["g01-stop-lease-expiry"])
        self.assertFalse(service.stop.is_set(), "Returning an old stop receipt must not stop the continuation")
        self.assertEqual(service.robot.calls, [])
        self.assertEqual(service.counts, before_counts)
        with self.assertRaises(ValueError):
            service.request("g01-run-001", "run", {**fixture.old_args, "run_id": "different"})
        self.assertFalse(service.request("new-request-old-run", "run", fixture.old_args)["ok"])
        self.assertEqual(service.counts, before_counts)
        new = service.request("new-rollout", "run", {"run_id": "g01-fresh-after-repair", "version_id": "baseline"})
        self.assertTrue(new["ok"], new)
        self.assertEqual(service.counts["model_tests"], 2)
        self.assertEqual(service.robot.counters["decisions"], 16)
        self.assertEqual(service.robot.counters["resets"], 2)
        self.assertFalse(service.results[0]["comparable"])
        self.assertFalse(json.loads((service_fixture.root / "continuation-restored.json").read_bytes())["counts_refilled"])

    def test_parent_activations_are_copy_only_exact_pinned_files(self):
        fixture = self.recovery_fixture()
        state = fixture.verify()
        service_fixture = ServiceFixture(self.root / "restored-arrays")
        service_fixture.service.config = deepcopy(fixture.config)
        service_fixture.service.config["_recovery_state"] = state
        recovery.restore_service(service_fixture.service.config, service_fixture.service,
                                 service_fixture.robot, service_fixture.root)
        service = service_fixture.service
        value = service._load(str(fixture.array))
        value[:] = 99
        self.assertTrue(np.array_equal(np.load(fixture.array, allow_pickle=False), np.arange(6, dtype=np.float32)))
        unlisted = fixture.parent / "runs/unlisted.npy"
        np.save(unlisted, np.zeros(2), allow_pickle=False)
        with self.assertRaises(ValueError):
            service._load(str(unlisted))
        fixture.array.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            service._load(str(fixture.array))
        fixture.array.unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            service._load(str(fixture.array))

    def test_recovery_fresh_attachment_must_equal_reconciled_state(self):
        fixture = self.recovery_fixture()
        fixture.config["_recovery_state"] = fixture.verify()
        output = fixture.root / "attachment"
        write_json(output / "before.json", fixture.state)
        write_json(output / "after.json", fixture.state)
        report_ref = write_json(output / "report.json", {"starting_state_raw_ref": "before.json", "ending_state_raw_ref": "after.json"})
        recovery.verify_recovery_attachment(fixture.config, {"preflight_report": report_ref})
        wrong = deepcopy(fixture.state)
        wrong["simulation_time"] += .1
        write_json(output / "after.json", wrong)
        with self.assertRaisesRegex(ValueError, "differs"):
            recovery.verify_recovery_attachment(fixture.config, {"preflight_report": report_ref})

    def test_real_worker_auto_six_joint_full_wrist_motion_has_exact_targets_and_speed_cap(self):
        module, controller, joints = self.worker_fixture()
        targets = {"shoulder_pan": 1.5, "shoulder_lift": -1.2, "elbow_flex": 1.2,
                   "wrist_flex": -.8, "wrist_roll": joints["wrist_roll"]["upper"], "gripper": 1.0}
        command = module.parse_command({"operation": "move_joints", "arguments": {"targets": targets, "duration": "auto"},
                                        "deadline": time.time() + 590.})
        result = controller.execute(command)
        motion = result["motion"]
        self.assertEqual(motion["duration_mode"], "auto")
        self.assertEqual(motion["targets"], targets)
        self.assertEqual(motion["requested_targets"], targets)
        self.assertEqual(motion["commanded_speed_caps"], dict.fromkeys(targets, .1))
        expected = 1.5 * (joints["wrist_roll"]["upper"] - joints["wrist_roll"]["lower"]) / .1
        self.assertAlmostEqual(motion["computed_duration_seconds"], expected)
        self.assertGreater(motion["computed_duration_seconds"], 83.)
        self.assertEqual(motion["limit_applies_to"], "commanded_trajectory")
        self.assertFalse(result["running"])
        self.assertEqual({j["name"]: j["position"] for j in result["joints"]}, targets)
        self.assertGreater(len(controller.robot.actions), 800)
        peak = max(float(np.max(np.abs(after-before))) / controller.world.get_physics_dt()
                   for before, after in controller.robot.actions)
        self.assertLessEqual(peak, .1 + 1e-8)
        self.assertEqual(result["motion_policy"], {"automatic_duration": "smoothstep_native_limits_v1",
            "max_joint_speed": .1, "trajectory": "cubic_smoothstep", "limit_applies_to": "commanded_trajectory"})

    def test_real_worker_rejects_invalid_targets_whole_before_any_motion_without_clamping(self):
        for bad in ("unknown", "out-of-range", "nonfinite", "non-revolute"):
            with self.subTest(bad=bad):
                module, controller, joints = self.worker_fixture()
                targets = {"shoulder_pan": .8, "wrist_roll": joints["wrist_roll"]["upper"]}
                if bad == "unknown":
                    targets["not_a_joint"] = 0.
                elif bad == "out-of-range":
                    targets["shoulder_pan"] = joints["shoulder_pan"]["upper"] + .01
                elif bad == "nonfinite":
                    targets["shoulder_pan"] = float("nan")
                else:
                    controller.rotational.remove("shoulder_pan")
                before = controller.robot.positions.copy()
                with self.assertRaises(ValueError):
                    command = module.parse_command({"operation": "move_joints", "arguments": {"targets": targets, "duration": "auto"},
                                                    "deadline": time.time() + 590.})
                    controller.execute(command)
                self.assertEqual(controller.world.play_count, 0)
                self.assertEqual(controller.robot.actions, [])
                self.assertTrue(np.array_equal(controller.robot.positions, before))

    def test_worker_uses_the_lower_native_speed_and_has_extended_auto_deadline_only(self):
        module, _, joints = self.worker_fixture()
        joints["shoulder_pan"]["max_command_speed"] = .04
        duration, caps = module.automatic_move_duration(joints, {"shoulder_pan": 1.5})
        self.assertAlmostEqual(duration, 1.5 * 1.5 / .04)
        self.assertEqual(caps, {"shoulder_pan": .04})
        with patch.object(module.time, "time", return_value=1000.):
            module.parse_command({"operation": "move_joints", "arguments": {"targets": {"shoulder_pan": 1.5}, "duration": "auto"}, "deadline": 1599.})
            for operation, args in (("move_joints", {"targets": {"shoulder_pan": 1.5}, "duration": 1.}), ("reset", {})):
                with self.assertRaises(ValueError):
                    module.parse_command({"operation": operation, "arguments": args, "deadline": 1599.})
            with self.assertRaises(ValueError):
                module.parse_command({"operation": "move_joints", "arguments": {"targets": {"shoulder_pan": 1.5}, "duration": "auto"}, "deadline": 1601.})

    def test_worker_backend_uses_long_timeout_and_submits_exact_auto_targets_once(self):
        api_worker_module()
        from headless_isaac import backends
        captured = []
        targets = {name: .9 for name in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}
        class Client:
            def __init__(self, **options):
                captured.append(options)
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                pass
            async def post(self, url, **options):
                captured.append({"url": url, "payload": options["json"]})
                return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"ok": True, "result": {"fixture": True}})
        with patch.object(backends.httpx, "AsyncClient", Client), patch.object(backends.time, "time", return_value=1000.):
            result = self.run_async(backends.WorkerBackend("CPU-ONLY-FAKE-TOKEN").execute("move_joints", {"targets": targets, "duration": "auto"}))
        self.assertEqual(result, {"fixture": True})
        self.assertEqual(captured[0], {"timeout": 605, "trust_env": False})
        self.assertEqual(captured[1]["payload"], {"operation": "move_joints", "arguments": {"targets": targets, "duration": "auto"}, "deadline": 1600.})
        self.assertEqual(len(captured), 2)

    def test_new_decoder_preserves_all_six_large_and_tiny_commands_without_clipping(self):
        _, fixture, _, _, _, _ = self.executor([], fixture_class=AutoSpeedFixture, auto=True)
        spec = fixture.spec
        values = [1., -1., 1., -.8, 2., .00001]
        proposal = decode_proposal(head(values), fixture.initial, spec)
        self.assertEqual(proposal["kind"], "motor")
        self.assertEqual(proposal["effective_motors"], values)
        self.assertEqual([c["delta_radians"] for c in proposal["calls"]], values)
        self.assertEqual(proposal["joint_commands"], 6)
        self.assertEqual(proposal["duration_seconds"], "auto")
        for raw in (head([3., 0, 0, 0, 0, 0]), head([float("nan"), 0, 0, 0, 0, 0]),
                    head(values, stops=(1., -1.)), head(stops=(1., 1.))):
            with self.assertRaises(ValueError):
                decode_proposal(raw, fixture.initial, spec)
        self.assertEqual(fixture.calls, [])

    def test_auto_session_sends_six_exact_targets_and_counts_six_joint_commands(self):
        values = [1., -1., 1., -.8, 2., .00001]
        executor, fixture, runtime, case, clock, _ = self.executor(
            [head(values), head(stops=(-1., 1.))], fixture_class=AutoSpeedFixture, auto=True)
        with patch("src.tools._session.time.time", clock):
            result = executor.run_case("six-large", case, "baseline", threading.Event())
        self.assertTrue(result["comparable"], result)
        self.assertTrue(result["model_completed"])
        self.assertEqual(executor.counters["joint_commands"], 6)
        self.assertEqual(executor.counters["motor_dispatches"], 1)
        movements = [p for m, route, p in fixture.calls if (m, route) == ("POST", "/v1/commands") and p["operation"] == "move_joints"]
        self.assertEqual(len(movements), 1)
        expected = {j["name"]: j["position"] + delta for j, delta in zip(fixture.initial["joints"], values)}
        self.assertEqual(movements[0]["arguments"], {"targets": expected, "duration": "auto"})
        self.assertEqual(result["actual_radians"], expected)
        self.assertIn(CURRENT_RULES, str(runtime.inputs[0]["messages"]))
        self.assertEqual(runtime.inputs[0]["provenance"]["movement_policy"], MOVEMENT_POLICY)
        self.assertTrue(result["final_views_fresh"])

    def test_auto_session_refuses_changed_target_missing_caps_or_wrong_advertised_policy(self):
        for problem in ("changed-target", "missing-speed", "wrong-policy"):
            with self.subTest(problem=problem):
                executor, fixture, _, case, clock, _ = self.executor(
                    [head([.8, -.8, .8, -.5, 1., .1]), head(stops=(-1., 1.))], fixture_class=AutoSpeedFixture, auto=True)
                fixture.bad_receipt = problem
                with patch("src.tools._session.time.time", clock):
                    result = executor.run_case("bad-auto-proof", case, "baseline", threading.Event())
                self.assertFalse(result["comparable"])
                self.assertTrue(executor.blocked)
                self.assertFalse(result["goal_met"])
                self.assertEqual(executor.counters["motor_dispatches"], 1)

    def test_automatic_capability_requires_actual_server_point_one_policy(self):
        _, fixture, _, _, _, _ = self.executor([], fixture_class=AutoSpeedFixture, auto=True)
        state = deepcopy(fixture.state)
        verify_auto_capability(state, {"simulation": {"motion_policy": deepcopy(state["motion_policy"])}})
        for problem in ("missing", "higher-policy", "higher-joint", "runtime-mismatch"):
            value, runtime = deepcopy(state), {"simulation": {"motion_policy": deepcopy(state["motion_policy"])}}
            if problem == "missing":
                value.pop("motion_policy")
            elif problem == "higher-policy":
                value["motion_policy"]["max_joint_speed"] = 1.
            elif problem == "higher-joint":
                value["joints"][0]["max_command_speed"] = 1.
            else:
                runtime["simulation"]["motion_policy"]["trajectory"] = "unverified"
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                verify_auto_capability(value, runtime)

    def test_changed_simulator_identity_requires_explicit_authorized_transition(self):
        fixture = self.recovery_fixture()
        fixture.config["simulator"]["worker"]["pid"] = 99999
        with self.assertRaisesRegex(ValueError, "transition"):
            fixture.verify()

    def test_only_auto_movement_uses_long_timeout_while_lease_and_reads_keep_sixty_seconds(self):
        calls = []
        def fake_request(transport, method, path, payload=None):
            calls.append((transport.timeout_seconds, method, path, deepcopy(payload)))
            return SimpleNamespace(data={"fixture": True})
        transport = SimulatorSpeedTransport("http://127.0.0.1:8765")
        with patch("src.tools._transport.CurlTransport.request", fake_request):
            transport.request("GET", "/v1/state")
            transport.request("POST", "/v1/commands", {"operation": "move_joints", "arguments": {"targets": {"wrist_roll": 2.7}, "duration": "auto"}})
            transport.request("PATCH", "/v1/lease/fixture", {"ttl": 300})
            transport.request("DELETE", "/v1/lease/fixture")
            transport.request("POST", "/v1/commands", {"operation": "reset", "arguments": {}})
            transport.request("POST", "/v1/commands", {"operation": "move_joints", "arguments": {"targets": {"wrist_roll": .01}, "duration": 1.}})
        self.assertEqual([c[0] for c in calls], [60, 610, 60, 60, 60, 60])
        self.assertEqual(transport.timeout_seconds, 60)

    def test_gateway_can_renew_lease_during_a_long_inflight_auto_command(self):
        api_worker_module()
        from headless_isaac.service import Service
        async def scenario():
            entered, finish = asyncio.Event(), asyncio.Event()
            class Backend:
                async def execute(self, operation, arguments):
                    entered.set()
                    await finish.wait()
                    return {"fixture": True}
            clock = WallClock()
            service = Service(Backend(), clock=clock)
            lease = await service.acquire("CPU-only-long-command", 300)
            task = asyncio.create_task(service.command("move_joints", {"targets": {"wrist_roll": 2.7}, "duration": "auto"}, lease["lease_id"]))
            await entered.wait()
            for _ in range(11):
                clock.advance(30.)
                renewed = await service.renew(lease["lease_id"], 300)
                self.assertEqual(renewed["lease_id"], lease["lease_id"])
                self.assertTrue(service.busy)
            self.assertGreater(clock(), 1300.)
            finish.set()
            self.assertEqual(await task, {"fixture": True})
            self.assertEqual(await service.release(lease["lease_id"]), {"released": True})
        self.run_async(scenario())


if __name__ == "__main__":
    unittest.main()
