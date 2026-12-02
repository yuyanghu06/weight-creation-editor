"""Manifest-bounded accounting and ownership for one authorized collection batch."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

from . import records
from . import phase2_policy


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".pending")
    with pending.open("wb") as stream:
        stream.write(records._bytes(value))
        stream.flush()
        import os
        os.fsync(stream.fileno())
    _replace_pending(pending, path)


def _replace_pending(pending: Path, path: Path) -> None:
    """Retry only a completed file's rename; never repeat its core operation."""
    for attempt in range(5):
        try:
            pending.replace(path)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 4:
                raise
            time.sleep(0.025 * (attempt + 1))


class BatchError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class BatchLock:
    """Hold an OS file lock for the complete worker lifetime."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open("a+b")
        self.stream.seek(0, 2)
        if self.stream.tell() == 0:
            self.stream.write(b"0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            import os
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError):
            self.stream.close()
            raise BatchError("WORKER_ALREADY_RUNNING", "Another worker holds this batch's lifetime lock") from None

    def close(self):
        if self.stream.closed:
            return
        import os
        self.stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        self.stream.close()


class Batch:
    def __init__(self, config: dict, runtime_directory: Path):
        self.config = config
        self.root = Path(config["project_root"]).resolve()
        self.data_root = self.path(config["data_root"])
        self.manifest_path = self.path(config["batch_manifest_path"])
        self.manifest_sha = config["batch_manifest_sha256"]
        self.budget = config["budget"]
        self.goal_mode = config.get("phase2_execution_mode") == phase2_policy.MODE
        if self.goal_mode:
            phase2_policy.validate_goal_budget(config)
        self.goal_policies = {}
        self.bindings_path = runtime_directory / "controller-bindings.json"
        self.bindings = records.read_json(self.bindings_path) if self.bindings_path.exists() else {}
        self.accounting_path = runtime_directory / "batch-accounting.json"
        self.accounting = records.read_json(self.accounting_path) if self.accounting_path.exists() else {
            "manifest_sha256": self.manifest_sha, "examples": 0, "motor_dispatches": 0}
        if self.accounting.get("manifest_sha256") != self.manifest_sha:
            raise BatchError("BATCH_MISMATCH", "Runtime accounting belongs to a different pinned manifest")
        self.assert_manifest()
        manifest = records.read_json(self.manifest_path)
        self.items = {}
        self._requests = {}
        self._examples = {}
        self._closed = {}
        for item in manifest["examples"]:
            example_id = records._id(item["example_id"])
            if example_id in self.items:
                raise BatchError("INVALID_MANIFEST", "A batch example identifier is repeated")
            self.items[example_id] = item
            _, request = self.request(item)
            self._examples[example_id] = self.data_root / request["phase"] / example_id
            if self.goal_mode:
                self.goal_policies[example_id] = phase2_policy.validate_goal_item(item, request)
            else:
                if phase2_policy.goal_policy(request) is not None:
                    raise BatchError("GOAL_MODE_NOT_ENABLED", "Goal requests require the explicit Phase 2 goal worker")
                for step in item["steps"]:
                    normalize_step(step)
        dispatch_bound = sum(self.dispatch_limit(example_id) for example_id in self.items)
        if len(self.items) > self.budget["max_examples"] or dispatch_bound > self.budget["max_motor_dispatches"]:
            raise BatchError("INVALID_MANIFEST", "The pinned manifest exceeds its approved example or dispatch budget")

    def dispatch_limit(self, example_id: str) -> int:
        if self.goal_mode:
            return self.goal_policies[example_id]["max_motor_dispatches"]
        return len(self.items[example_id]["steps"])

    def path(self, value: str | Path) -> Path:
        path = Path(value)
        return (path if path.is_absolute() else self.root / path).resolve()

    def assert_manifest(self):
        if sha256(self.manifest_path) != self.manifest_sha:
            raise BatchError("MANIFEST_CHANGED", "The approved batch manifest has changed")

    def item(self, example_id: str) -> dict:
        self.assert_manifest()
        if example_id not in self.items:
            raise BatchError("EXAMPLE_NOT_AUTHORIZED", "This example is absent from the pinned batch manifest")
        return self.items[example_id]

    def request(self, item: dict) -> tuple[Path, dict]:
        path = self.path(item["request_path"])
        if sha256(path) != item["request_sha256"]:
            raise BatchError("REQUEST_CHANGED", "The pinned instructor request has changed")
        request = records.read_json(path)
        if request.get("example_id") != item["example_id"] or request.get("phase") not in ("phase_1", "phase_2"):
            raise BatchError("INVALID_MANIFEST", "A manifest request has different example identity or phase")
        self._requests[item["example_id"]] = (path, request)
        return path, request

    def example(self, example_id: str) -> Path:
        self.item(example_id)
        return self._examples[example_id]

    @staticmethod
    def _fingerprint(example: Path) -> tuple:
        """Detect changed/deleted evidence without re-reading immutable JSON bodies."""
        return tuple(sorted((str(path.relative_to(example)), stat.st_size, stat.st_mtime_ns,
                             stat.st_ctime_ns)
                            for path in example.rglob("*") if path.is_file()
                            for stat in (path.stat(),)))

    def bind(self, controller_id: str, example_id: str, attempt_id: str):
        records._id(controller_id)
        desired = {"example_id": example_id, "attempt_id": attempt_id}
        if controller_id in self.bindings and self.bindings[controller_id] != desired:
            raise BatchError("CONTROLLER_REUSED", "A controller identity cannot be reused for another example or attempt")
        self.bindings[controller_id] = desired
        atomic_json(self.bindings_path, self.bindings)

    def verify_binding(self, controller_id: str, example_id: str, attempt_id: str):
        if self.bindings.get(controller_id) != {"example_id": example_id, "attempt_id": attempt_id}:
            raise BatchError("CONTROLLER_NOT_BOUND", "This controller is not bound to this example and attempt")

    def reconcile(self, *, active_attempt: str | None = None, check_records: bool = False) -> dict:
        self.assert_manifest()
        counts = {"examples": 0, "motor_dispatches": 0, "motor_joint_actions": 0,
                  "finalized": 0, "successful": 0}
        examples = []
        blockers = []
        active = []
        for example_id, item in self.items.items():
            # Manifest was checked once above; do not hash it once per example.
            example = self._examples[example_id]
            if not example.exists():
                self._closed.pop(example_id, None)
                continue
            counts["examples"] += 1
            fingerprint = self._fingerprint(example)
            pinned_stat = self._requests[example_id][0].stat()
            fingerprint += (("__pinned_request__", pinned_stat.st_size,
                             pinned_stat.st_mtime_ns, pinned_stat.st_ctime_ns),)
            cached = self._closed.get(example_id)
            if not check_records and cached and cached["fingerprint"] == fingerprint:
                summary = dict(cached["summary"])
                examples.append(summary)
                counts["motor_dispatches"] += summary["motor_dispatches"]
                counts["motor_joint_actions"] += summary["motor_joint_actions"]
                counts["finalized"] += 1
                counts["successful"] += summary["outcome"] == "successful"
                continue
            blocker_start = len(blockers)
            pinned_request, _ = self.request(item)
            if not (example / "request.json").is_file() or sha256(example / "request.json") != sha256(pinned_request):
                blockers.append(f"Saved request differs from pinned request: {example_id}")
            attempts = sorted((example / "raw").glob("*/session.json"))
            if len(attempts) > self.budget["max_attempts_per_example"]:
                blockers.append(f"Attempt budget exceeded: {example_id}")
            item_count = 0
            joint_count = 0
            for checkpoint in attempts:
                attempt = checkpoint.parent
                try:
                    saved = records.read_json(checkpoint)
                    events = records._events(attempt)
                    if (saved.get("event_sequence") != len(events)
                            or saved.get("example_id") != example_id
                            or saved.get("attempt_id") != attempt.name):
                        blockers.append(f"Interrupted or mismatched checkpoint: {example_id}/{attempt.name}")
                    pending = set()
                    for event in events:
                        if event.get("kind") == "dispatch_started":
                            item_count += 1
                            members = event.get("arguments", {}).get("calls")
                            joint_count += len(members) if isinstance(members, list) else 1
                            pending.add(event.get("request_raw_ref"))
                        elif event.get("kind") == "issued" and event.get("status") == "issued":
                            pending.discard(event.get("request_raw_ref"))
                        elif event.get("kind") == "uncertain":
                            blockers.append(f"Uncertain command is retained without replay: {example_id}/{attempt.name}")
                    if pending:
                        blockers.append(f"Unresolved dispatch: {example_id}/{attempt.name}")
                    if self.goal_mode and (saved.get("active") is False or any(
                            event.get("kind") == "control" and event.get("status") == "issued"
                            and event.get("tool") == "stop_movement" for event in events)):
                        try:
                            records.require_goal_closure(attempt, session=saved, events=events)
                        except (OSError, ValueError, KeyError, TypeError) as error:
                            blockers.append(f"Unresolved final stop or lease release: {example_id}/{attempt.name}: {error}")
                    if saved.get("active"):
                        active.append(str(attempt.resolve()))
                        if str(attempt.resolve()) != active_attempt:
                            blockers.append(f"An earlier worker left an active attempt: {example_id}/{attempt.name}")
                    if not (attempt / "input.json").exists():
                        blockers.append(f"Incomplete starting capture: {example_id}/{attempt.name}")
                except (OSError, ValueError, KeyError, TypeError) as error:
                    blockers.append(f"Unreadable checkpoint {example_id}/{attempt.name}: {error}")
            counts["motor_dispatches"] += item_count
            counts["motor_joint_actions"] += joint_count
            if item_count > self.dispatch_limit(example_id):
                blockers.append(f"Example dispatch budget exceeded: {example_id}")
            judgments_path = example / "evaluation/judgments.jsonl"
            judgments = records._judgments(example) if judgments_path.exists() else []
            if len(judgments) > self.budget["max_judgments_per_example"]:
                blockers.append(f"Judging budget exceeded: {example_id}")
            final_path = example / "final/record.json"
            finalized = final_path.exists()
            outcome = None
            if finalized:
                final = records.read_json(final_path)
                counts["finalized"] += 1
                outcome = final.get("outcome")
                counts["successful"] += outcome == "successful"
            # A new/changed finalized fingerprint must pass the complete raw and
            # target checks before it can enter the immutable-summary cache.
            if check_records or finalized:
                try:
                    records.check_example(example)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    blockers.append(f"Saved record check failed for {example_id}: {error}")
            summary = {"example_id": example_id, "path": str(example), "attempts": len(attempts),
                             "motor_dispatches": item_count, "judging_turns": len(judgments),
                             "motor_joint_actions": joint_count,
                             "finalized": finalized, "outcome": outcome}
            examples.append(summary)
            if finalized and len(blockers) == blocker_start and not any(
                    str(path.parent.resolve()) in active for path in attempts):
                self._closed[example_id] = {"fingerprint": fingerprint, "summary": summary}
            else:
                self._closed.pop(example_id, None)
        if len(active) > 1:
            blockers.append("More than one active attempt exists")
        if counts["examples"] > self.budget["max_examples"] or counts["motor_dispatches"] > self.budget["max_motor_dispatches"]:
            blockers.append("The approved batch budget has been exceeded")
        for name in ("examples", "motor_dispatches"):
            if counts[name] < self.accounting[name]:
                blockers.append(f"Saved {name} count regressed below durable batch accounting")
        consumed_counts = {name: max(counts[name], self.accounting[name])
                           for name in ("examples", "motor_dispatches")}
        return {"manifest_sha256": self.manifest_sha, "budget": self.budget, "counts": counts,
                "consumed_counts": consumed_counts,
                "remaining_examples": max(0, self.budget["max_examples"] - consumed_counts["examples"]),
                "remaining_motor_dispatches": max(0, self.budget["max_motor_dispatches"] - consumed_counts["motor_dispatches"]),
                "examples": examples, "active_attempts": active, "blockers": list(dict.fromkeys(blockers)),
                "completed": counts["finalized"] == len(self.items)}

    def commit_accounting(self, state: dict):
        self.accounting = {"manifest_sha256": self.manifest_sha,
            **{name: max(self.accounting[name], state["counts"][name]) for name in ("examples", "motor_dispatches")}}
        atomic_json(self.accounting_path, self.accounting)

    def require_prepare(self, example_id: str, state: dict):
        self.item(example_id)
        if state["blockers"]:
            raise BatchError("STATE_BLOCKED", "; ".join(state["blockers"]))
        if state["completed"] or state["remaining_examples"] == 0 or state["remaining_motor_dispatches"] == 0:
            raise BatchError("BUDGET_EXHAUSTED", "The approved batch is already complete or its budget is consumed")
        if state["active_attempts"]:
            raise BatchError("ATTEMPT_ACTIVE", "Finish the current example before preparing another")
        if self.goal_mode and any(not entry["finalized"] for entry in state["examples"]):
            raise BatchError("JUDGMENT_REQUIRED", "The previous goal requires Astra judgment and finalization before another is prepared")
        if self.example(example_id).exists():
            raise BatchError("EXAMPLE_EXISTS", "This example already has saved evidence; it will not be restarted or replayed")

    def require_motor(self, example_id: str, tool: str, delta, duration, state: dict):
        return self.require_step(example_id, {"tool": tool, "delta_radians": delta,
                                              "duration_seconds": duration}, state)

    def require_step(self, example_id: str, step: dict, state: dict):
        item = self.item(example_id)
        if state["blockers"]:
            raise BatchError("STATE_BLOCKED", "; ".join(state["blockers"]))
        if state["completed"] or state["remaining_motor_dispatches"] == 0:
            raise BatchError("BUDGET_EXHAUSTED", "No approved motor dispatches remain")
        info = next((entry for entry in state["examples"] if entry["example_id"] == example_id), None)
        if not info or info["finalized"]:
            raise BatchError("EXAMPLE_FROZEN", "This example is absent or finalized")
        index = info["motor_dispatches"]
        if index >= self.dispatch_limit(example_id):
            raise BatchError("BUDGET_EXHAUSTED", "This example has used its approved motor steps")
        if self.goal_mode:
            normalize_step(step)
            return self.goal_policies[example_id]
        if normalize_step(step) != normalize_step(item["steps"][index]):
            raise BatchError("STEP_NOT_AUTHORIZED", "The proposed motor call differs from the next pinned batch step")


def normalize_step(step: dict) -> dict:
    """Validate an explicit motor step; grouping does not add another robot tool."""
    motors = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    if not isinstance(step, dict):
        raise BatchError("INVALID_STEP", "A movement step must be an object")
    grouped = "calls" in step
    expected = {"calls", "duration_seconds"} if grouped else {"tool", "delta_radians", "duration_seconds"}
    if set(step) != expected:
        raise BatchError("INVALID_STEP", "A step must contain either named motor values or a motor group, never controls or both")
    duration = step["duration_seconds"]
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
        raise BatchError("INVALID_STEP", "A step duration must be a positive finite number")
    calls = step["calls"] if grouped else [{"tool": step["tool"], "delta_radians": step["delta_radians"]}]
    if not isinstance(calls, list) or (grouped and not 2 <= len(calls) <= 3):
        raise BatchError("INVALID_STEP", "A movement group needs two or three named motors")
    names = set()
    for call in calls:
        if not isinstance(call, dict) or set(call) != {"tool", "delta_radians"} or call["tool"] not in motors:
            raise BatchError("INVALID_STEP", "Movement members must name only standard motors and relative radians")
        delta = call["delta_radians"]
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta):
            raise BatchError("INVALID_STEP", "Motor changes must be finite numbers")
        if call["tool"] in names:
            raise BatchError("INVALID_STEP", "A motor cannot occur twice in one movement step")
        names.add(call["tool"])
    return step
