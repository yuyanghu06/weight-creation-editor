"""One serialized local collection worker. Models remain native Codex agents."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import uuid

from . import records
from . import phase2_policy
from .batch import Batch, BatchError, BatchLock, atomic_json, normalize_step, sha256


def _creation_time() -> str:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        values = [wintypes.FILETIME() for _ in range(4)]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        if not kernel.GetProcessTimes(kernel.GetCurrentProcess(), *(ctypes.byref(value) for value in values)):
            raise OSError("Cannot identify this worker process creation time")
        return str((values[0].dwHighDateTime << 32) | values[0].dwLowDateTime)
    return Path(f"/proc/{os.getpid()}/stat").read_text().split()[21]


class Worker:
    def __init__(self, config_path: str | Path, *, ensure_runtime=None, journal_factory=None,
                 timer_factory=None, record_api=None, task_setup=None,
                 prepare_continuation_file=None, prepare_continuation_sha256=None):
        self.config_path = Path(config_path).resolve()
        self.config = records.read_json(self.config_path)
        if self.config.get("schema_version") != 1:
            raise ValueError("Unsupported worker configuration schema")
        self.phase1_execution_mode = self.config.get("phase1_execution_mode", "astra_controller")
        if self.phase1_execution_mode not in ("astra_controller", "python_pinned"):
            raise ValueError("Unsupported Phase 1 execution mode")
        self.phase2_execution_mode = self.config.get("phase2_execution_mode")
        if self.phase2_execution_mode not in (None, phase2_policy.MODE):
            raise ValueError("Unsupported Phase 2 execution mode")
        self.goal_mode = self.phase2_execution_mode == phase2_policy.MODE
        if (prepare_continuation_file is None) != (prepare_continuation_sha256 is None):
            raise ValueError("Continuation file and SHA256 must be supplied together")
        if prepare_continuation_file is not None and not self.goal_mode:
            raise ValueError("First-prepare continuation is restricted to the explicit Phase 2 goal worker")
        self.prepare_continuation_file = prepare_continuation_file
        self.prepare_continuation_sha256 = prepare_continuation_sha256
        self._preserve_continuation_windows = False
        if self.goal_mode:
            phase2_policy.validate_goal_budget(self.config)
            if self.phase1_execution_mode != "astra_controller":
                raise ValueError("A Phase 2 goal worker cannot also enable Python Phase 1 execution")
        self.execution_sources = ({name: Path(__file__).with_name(name).read_bytes()
            for name in ("executor.py", "worker.py", "records.py", "batch.py")}
            if self.phase1_execution_mode == "python_pinned" else None)
        self.root = Path(self.config["project_root"]).resolve()
        self.runtime_directory = self.path(self.config["runtime_directory"])
        self.milestone_directory = self.path(self.config["milestone_directory"])
        self.spec_path = self.path(self.config["environment_spec_path"])
        self.instance_id = uuid.uuid4().hex
        self.creation_time = _creation_time()
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.ensure_runtime = ensure_runtime
        self.task_setup = task_setup
        self.journal_factory = journal_factory
        self.timer_factory = timer_factory
        self.records = record_api or records
        self.lock = None
        self.batch = None
        self.runtime = None
        self.active_attempt = None
        self._executing_attempt = None
        self.windows = {}
        self.interrupted_windows = []
        self._request_timings = []
        self._active_request_id = None
        self.descriptor = None
        self.closed = False
        self._receipt_index = {}
        self._receipt_directory_stamp = None
        self._receipt_names = set()

    def path(self, value) -> Path:
        path = Path(value)
        return (path if path.is_absolute() else self.root / path).resolve()

    def bootstrap(self):
        from .runtime import ensure_isaac
        from .journal import JournalWriter
        from .timing import PhaseTimer
        if self.prepare_continuation_file is not None:
            from .phase2_prepare_continuation import AlreadyCompleted, verify_completed
            continuation_directory = self.runtime_directory / "first-prepare-continuation"
            if (continuation_directory / "completed.json").exists():
                # A new process may verify an old completion, never adopt its
                # active attempt or publish itself as another ready collector.
                raise AlreadyCompleted(verify_completed(self.config_path,
                    self.prepare_continuation_file, self.prepare_continuation_sha256))
        self.runtime_directory.mkdir(parents=True, exist_ok=True)
        self.lock = BatchLock(self.runtime_directory / "batch.lock")
        try:
            self.batch = Batch(self.config, self.runtime_directory)
            if self.prepare_continuation_file is not None:
                from .phase2_prepare_continuation import continue_first_prepare
                return continue_first_prepare(self, self.prepare_continuation_file,
                                              self.prepare_continuation_sha256)
            self.journal = (self.journal_factory or JournalWriter)(self.root, self.milestone_directory, self.instance_id)
            self.timer = (self.timer_factory or PhaseTimer)(self.milestone_directory / "timings.jsonl", self.instance_id)
            windows_file = self.runtime_directory / "phase-windows.json"
            if windows_file.exists():
                saved_windows = records.read_json(windows_file)
                self.interrupted_windows = list(saved_windows.get("active", {}).values())
                if self.goal_mode:
                    self.interrupted_windows.extend(saved_windows.get("interrupted_previous_windows", []))
            if not self._preserve_continuation_windows:
                self._save_windows()
            evidence = self.runtime_directory / self.instance_id / "startup"
            if self.goal_mode:
                if self.task_setup is None:
                    from .phase2_setup import SceneSetup, require_old_worker_absent, verify_phase1_data
                    require_old_worker_absent(self.config)
                    self._timed("checking", lambda: verify_phase1_data(self.config))
                    self.task_setup = SceneSetup(self.config)
                # Production Phase 2 startup checks the handed-off services only.
                # A missing API must not be silently launched by ensure_isaac.
                self.runtime = self._timed("startup", lambda: self.ensure_runtime(
                    self.spec_path, self.config["simulator"], evidence) if self.ensure_runtime
                    else self.task_setup.bootstrap(evidence))
            else:
                self.runtime = self._timed("startup", lambda: (self.ensure_runtime or ensure_isaac)(
                    self.spec_path, self.config["simulator"], evidence))
            if self.runtime.get("ready") is not True:
                raise BatchError("RUNTIME_NOT_READY", "Isaac startup/preflight did not establish the intended setup")
            batch_state = self._timed("checking", lambda: self.batch.reconcile(check_records=True))
            self.batch.commit_accounting(batch_state)
            self._journal("startup", "complete", {"runtime": self.runtime, "batch": batch_state,
                          "interrupted_phase_windows": self.interrupted_windows})
            return self.status()
        except BaseException:
            self.close()
            raise

    def _timed(self, phase, function, **identifiers):
        timing_id = self.timer.start(phase, **{key: identifiers.get(key) for key in (
            "example_id", "attempt_id", "controller_id", "request_id")})
        try:
            result = function()
        except BaseException as error:
            timing = self.timer.finish(timing_id, status="error", details={"error": str(error)})
            self._request_timings.append(timing)
            raise
        timing = self.timer.finish(timing_id, status="complete")
        self._request_timings.append(timing)
        return result

    def _journal(self, phase, status, details=None, **identifiers):
        timing_id = self.timer.start("journal", **{key: identifiers.get(key) for key in (
            "example_id", "attempt_id", "controller_id", "request_id")})
        try:
            result = self.journal.record_phase({"phase": phase, "status": status,
                "details": details or {}, "instance_id": self.instance_id, **identifiers})
        except BaseException as error:
            self._request_timings.append(self.timer.finish(timing_id, status="error", details={"error": str(error)}))
            raise
        self._request_timings.append(self.timer.finish(timing_id, status="complete", details=result))
        return result

    def _save_windows(self):
        atomic_json(self.runtime_directory / "phase-windows.json", {
            "schema_version": 1, "instance_id": self.instance_id, "active": self.windows,
            "interrupted_previous_windows": self.interrupted_windows})

    def _receipt_blockers(self):
        directory = self.runtime_directory / "receipts"
        stamp = directory.stat().st_mtime_ns if directory.exists() else 0
        # Directory timestamps can lag a newly created receipt on Windows.
        # Check identities too, without re-reading unchanged completed JSON.
        names = {entry.name for entry in os.scandir(directory)
                 if entry.is_file() and entry.name.endswith(".json")} if directory.exists() else set()
        if stamp != self._receipt_directory_stamp or names != self._receipt_names:
            self._receipt_index = {}
            for name in names:
                path = directory / name
                value = records.read_json(path)
                if value.get("status") != "complete":
                    self._receipt_index[value.get("request_id", path.stem)] = str(path)
            self._receipt_directory_stamp = stamp
            self._receipt_names = names
        return [request_id for request_id in self._receipt_index
                if request_id != self._active_request_id]

    def _save_receipt(self, path, receipt):
        atomic_json(path, receipt)
        if receipt["status"] == "complete":
            self._receipt_index.pop(receipt["request_id"], None)
        else:
            self._receipt_index[receipt["request_id"]] = str(path)
        # Only this receipt was written/verified here; unseen siblings must
        # still trigger the identity scan before another mutation is allowed.
        self._receipt_names.add(path.name)
        self._receipt_directory_stamp = path.parent.stat().st_mtime_ns

    def status(self):
        state = self.batch.reconcile(active_attempt=self.active_attempt)
        state["blockers"].extend(self._python_blockers(state))
        if self.goal_mode:
            if self.interrupted_windows:
                state["blockers"].append("An earlier Phase 2 model phase was interrupted; inspect its saved evidence")
            for entry in state["examples"]:
                if entry["finalized"]:
                    continue
                clock_path = Path(entry["path"]) / "raw/attempt-001/goal-clock.json"
                if clock_path.exists():
                    try:
                        entry["goal_allowance"] = phase2_policy.clock_allowance(records.read_json(clock_path),
                            self.batch.goal_policies[entry["example_id"]], instance_id=self.instance_id)
                    except (ValueError, KeyError, TypeError) as error:
                        state["blockers"].append(f"Interrupted or invalid goal clock {entry['example_id']}: {error}")
        incomplete = self._receipt_blockers()
        if incomplete:
            state["blockers"].append("Incomplete mutation receipts: " + ", ".join(incomplete))
        allowed = not state["blockers"] and state["remaining_motor_dispatches"] > 0 and not state["completed"]
        if self.goal_mode:
            for entry in state["examples"]:
                if not entry["finalized"]:
                    allowance = entry.get("goal_allowance")
                    if (entry["motor_dispatches"] >= self.batch.dispatch_limit(entry["example_id"])
                            or (allowance is not None and allowance["remaining_seconds"] <= 0)):
                        allowed = False
        return {"ok": True, "schema_version": 1, "instance_id": self.instance_id,
                "pid": os.getpid(), "creation_time": self.creation_time, "status": "ready",
                "project_root": str(self.root), "batch": state, "runtime": self.runtime,
                "movement_allowed": allowed, "phase_windows": list(self.windows.values()),
                "interrupted_phase_windows": self.interrupted_windows}

    def _python_blockers(self, state):
        """A handled failure must not become replayable through a new RPC ID."""
        from .executor import verify_execution
        blockers = []
        for entry in state["examples"]:
            if entry["finalized"]:
                continue
            example = Path(entry["path"])
            try:
                _, metadata, _ = records._load_example(example)
            except (OSError, ValueError, KeyError, TypeError) as error:
                blockers.append(f"Prepared example evidence is incomplete {entry['example_id']}: {error}")
                continue
            if metadata.get("executor") != "python":
                continue
            for attempt in (example / "raw").glob("*"):
                if not attempt.is_dir() or str(attempt.resolve()) == self._executing_attempt:
                    continue
                if ((attempt / "execution-start.json").exists()
                        or (attempt / "execution-start.json.pending").exists()
                        or (attempt / "execution-result.json").exists()):
                    try:
                        verify_execution(attempt, metadata)
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        blockers.append(f"Unfinished Python execution {entry['example_id']}/{attempt.name}: {error}")
        return blockers

    def _require_python_finalization(self, state):
        for entry in state["examples"]:
            if (not entry["finalized"]
                    and records.read_json(Path(entry["path"]) / "example.json").get("executor") == "python"):
                raise BatchError("JUDGMENT_REQUIRED", "The previous Python example needs Astra judgment and finalization before another is prepared")

    def _error(self, request_id, code, message):
        return {"ok": False, "instance_id": self.instance_id, "request_id": request_id,
                "error": {"code": code, "message": str(message), "movement_allowed": False}}

    def _assert_unblocked(self):
        pending = self._receipt_blockers()
        if pending:
            raise BatchError("INCOMPLETE_REQUEST", "An earlier mutation has no completed receipt: " + ", ".join(pending))

    def rpc(self, body: dict) -> dict:
        request_id = body.get("request_id") if isinstance(body, dict) else None
        try:
            if not isinstance(body, dict) or body.get("schema_version") != 1:
                raise BatchError("INVALID_REQUEST", "RPC schema_version must be 1")
            if body.get("instance_id") != self.instance_id:
                raise BatchError("INSTANCE_MISMATCH", "The request targets a different worker instance")
            records._id(request_id)
            actor, operation, arguments = body.get("actor"), body.get("operation"), body.get("arguments")
            if actor not in ("instructor", "controller") or not isinstance(arguments, dict):
                raise BatchError("INVALID_REQUEST", "An instructor/controller actor and arguments object are required")
            allowed = {"instructor": {"status", "adopt", "prepare", "execute_phase1", "judge", "finalize", "check", "controller_phase", "phase"},
                       "controller": {"tool", "explain"}}
            if operation not in allowed[actor]:
                raise BatchError("ROLE_FORBIDDEN", "This actor cannot perform that operation")
            semantic = {key: body[key] for key in ("schema_version", "request_id", "actor", "operation", "arguments")}
            body_hash = hashlib.sha256(json.dumps(semantic, sort_keys=True, separators=(",", ":"),
                                                 ensure_ascii=False, allow_nan=False).encode()).hexdigest()
            receipt_path = self.runtime_directory / "receipts" / (hashlib.sha256(request_id.encode()).hexdigest() + ".json")
            if receipt_path.exists():
                receipt = records.read_json(receipt_path)
                if receipt.get("body_sha256") != body_hash:
                    raise BatchError("REQUEST_REUSED", "This request ID was already used for different arguments or actor")
                if receipt.get("status") != "complete":
                    raise BatchError("INCOMPLETE_REQUEST", "The earlier request started without a completed receipt; it cannot be replayed")
                response = deepcopy(receipt["response"])
                response.update(instance_id=self.instance_id, request_id=request_id, replayed=True)
                return response
            receipt = {"schema_version": 1, "request_id": request_id, "instance_id": self.instance_id,
                       "body_sha256": body_hash, "body": semantic, "status": "started",
                       "started_at_utc": datetime.now(timezone.utc).isoformat()}
            # Initialize any prior interrupted receipts before adding our own.
            self._receipt_blockers()
            self._save_receipt(receipt_path, receipt)
            self._active_request_id = request_id
            self._request_timings = []
            try:
                result, observation = self._operate(operation, arguments, request_id)
                if operation != "status":
                    self._timed("saving", lambda: self.batch.commit_accounting(
                        self.batch.reconcile(active_attempt=self.active_attempt)),
                        **self._identifiers(arguments, request_id))
                if operation != "status":
                    self._journal(operation, "complete", {"result": result}, **self._identifiers(arguments, request_id))
                response = {"ok": True, "instance_id": self.instance_id, "request_id": request_id,
                            "result": result, "observations": observation,
                            "timing": {"phases": deepcopy(self._request_timings)}}
            except (BatchError, ValueError, KeyError, TypeError) as error:
                self.batch.commit_accounting(self.batch.reconcile(active_attempt=self.active_attempt))
                response = self._error(request_id, getattr(error, "code", "INVALID_ARGUMENTS"), error)
                if hasattr(error, "tool_result"):
                    response["result"] = deepcopy(error.tool_result)
                    response["observations"] = getattr(error, "observations", None)
                response["timing"] = {"phases": deepcopy(self._request_timings)}
                self._journal(operation, "error", {"error": response["error"]}, **self._identifiers(arguments, request_id))
            receipt.update(status="complete", response=response, finished_at_utc=datetime.now(timezone.utc).isoformat())
            self._save_receipt(receipt_path, receipt)
            return response
        except (BatchError, ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
            return self._error(request_id, getattr(error, "code", "WORKER_ERROR"), error)
        finally:
            self._active_request_id = None

    def _identifiers(self, args, request_id):
        attempt_id = args.get("attempt_id") or args.get("selected_attempt")
        if not attempt_id and isinstance(args.get("judgment"), dict):
            attempt_id = args["judgment"].get("attempt_id")
        return {"example_id": args.get("example_id"), "attempt_id": attempt_id,
                "controller_id": args.get("controller_id"), "request_id": request_id}

    def _observations(self, attempt: Path):
        saved = records.read_json(attempt / "session.json")
        latest = saved.get("last_observation")
        if not latest:
            return None
        images = [{**image, "path": str((attempt / image["path"]).resolve()),
                   "raw_response_ref": str((attempt / image["raw_response_ref"]).resolve())}
                  for image in latest["image_refs"]]
        measured_ref = saved.get("measured_state_raw_ref")
        return {"state": saved.get("measured_state"), "state_confirmed": saved.get("known_state"),
                "measured_state_raw_ref": str((attempt / measured_ref).resolve()) if measured_ref else None,
                "image_refs": images, "images_turn_id": latest["turn_id"],
                "image_simulation_time": latest["state"]["simulation_time"],
                "instruction": "View the supplied original PNGs in Codex; JSON paths alone do not display images."}

    def _window(self, phase, args, request_id):
        example_id, attempt_id = args["example_id"], args["attempt_id"]
        self.batch.example(example_id)
        key = phase + ":" + example_id + ":" + attempt_id
        if args["action"] == "start":
            if key in self.windows:
                raise BatchError("PHASE_ACTIVE", "This model phase window is already open")
            if phase == "controller":
                self.batch.verify_binding(args["controller_id"], example_id, attempt_id)
            if self.goal_mode:
                self._assert_unblocked()
                attempt = self.batch.example(example_id) / "raw" / records._id(attempt_id)
                session = records.read_json(attempt / "session.json")
                if phase == "controller":
                    if self.active_attempt != str(attempt.resolve()) or not session.get("active"):
                        raise BatchError("ATTEMPT_NOT_ACTIVE", "Start the teacher only for this worker's active goal attempt")
                    clock_path = attempt / "goal-clock.json"
                    if clock_path.exists() or clock_path.with_name(clock_path.name + ".pending").exists():
                        raise BatchError("GOAL_CLOCK_STARTED", "The original whole-task clock cannot be restarted or replenished")
                    atomic_json(clock_path, phase2_policy.new_clock(example_id, attempt_id,
                        self.instance_id, self.batch.goal_policies[example_id]))
                elif session.get("active") or "controller:" + example_id + ":" + attempt_id in self.windows:
                    raise BatchError("ATTEMPT_ACTIVE", "End the run and close its controller window before judging the whole task")
            timing_id = self.timer.start(phase, **self._identifiers(args, request_id))
            self.windows[key] = {"phase": phase, "example_id": example_id, "attempt_id": attempt_id,
                                 "controller_id": args.get("controller_id"), "timing_id": timing_id,
                                 "instance_id": self.instance_id, "request_id": request_id}
            if self.goal_mode and phase == "controller":
                self.windows[key].update(goal_clock_ref=records._reference(clock_path),
                    goal_allowance=phase2_policy.clock_allowance(records.read_json(clock_path),
                        self.batch.goal_policies[example_id], instance_id=self.instance_id))
            self._save_windows()
            return deepcopy(self.windows[key])
        if args["action"] != "finish" or key not in self.windows:
            raise BatchError("PHASE_NOT_ACTIVE", "A matching model phase window must be started first")
        window = self.windows[key]
        if args.get("timing_id") and args["timing_id"] != window["timing_id"]:
            raise BatchError("PHASE_MISMATCH", "This timing ID does not identify the active phase window")
        timing = self.timer.finish(window["timing_id"], status=args.get("status", "complete"), details=args.get("details"))
        self._request_timings.append(timing)
        del self.windows[key]
        self._save_windows()
        return timing

    def _operate(self, operation, args, request_id):
        identifiers = self._identifiers(args, request_id)
        if operation == "status":
            return self.status(), None
        if operation == "adopt":
            return self._timed("checking", lambda: self.batch.reconcile(active_attempt=self.active_attempt,
                               check_records=True), **identifiers), None
        if operation == "prepare":
            self._assert_unblocked()
            state = self.status()["batch"]
            example_id = args["example_id"]
            self.batch.require_prepare(example_id, state)
            self._require_python_finalization(state)
            request_path, pinned = self.batch.request(self.batch.item(example_id))
            python_execution = self.phase1_execution_mode == "python_pinned" and pinned["phase"] == "phase_1"
            if python_execution and set(args) != {"example_id"}:
                raise BatchError("INVALID_ARGUMENTS", "Python Phase 1 preparation takes only example_id, without a controller")
            if "request" in args and args["request"] != pinned:
                raise BatchError("REQUEST_CHANGED", "Preparation cannot replace the pinned instructor request")
            attempt_id = "attempt-001"
            if not python_execution:
                controller_id = args["controller_id"]
                self.batch.bind(controller_id, example_id, attempt_id)
            provenance = {"executor": "python", "mode": "python_pinned",
                "manifest_ref": records._reference(self.batch.manifest_path),
                "implementation_sources": self.execution_sources} if python_execution else None
            def prepare():
                setup = None
                spec_path, preflight_report = self.spec_path, self.runtime["preflight_report"]
                if self.goal_mode:
                    setup = self._timed("setup", lambda: self.task_setup(request_path, pinned,
                        self.runtime_directory / self.instance_id / "setup" / example_id), **identifiers)
                    if setup.get("ready") is not True:
                        raise BatchError("RUNTIME_NOT_READY", "This goal's scene and original input are not ready")
                    spec_path = Path(setup["environment_spec_path"]).resolve()
                    preflight_report = setup["preflight_report"]
                    if setup.get("runtime"):
                        self.runtime = setup["runtime"]
                    self.spec_path = spec_path
                created = self._timed("saving", lambda: self.records.create_example(request_path,
                    self.batch.data_root, spec_path, preflight_report,
                    **({"executor": provenance} if python_execution else {}),
                    **({"setup_ref": setup["setup_ref"]} if setup is not None else {})), **identifiers)
                result = self._timed("observation", lambda: self.records.start_attempt(created["example"], attempt_id),
                                     **(identifiers | {"attempt_id": attempt_id}))
                self.active_attempt = str(Path(result["attempt"]).resolve())
                prepared = {"example_id": example_id, "attempt_id": attempt_id,
                        "example": created["example"], "attempt": result["attempt"], "input": result["input"],
                        "request_ref": created["request_ref"], "manual_refs": created["manual_refs"]}
                prepared.update({"executor": "python", "executor_ref": created["executor_ref"]}
                                if python_execution else {"controller_id": controller_id})
                if setup is not None:
                    prepared.update(setup_ref=setup["setup_ref"], execution_policy=pinned["execution_policy"],
                                    task_family=pinned["task_family"], object_count=pinned["object_count"])
                return prepared
            result = self._timed("preparation", prepare, **(identifiers | {"attempt_id": attempt_id}))
            return result, self._observations(Path(result["attempt"]))
        if operation in ("controller_phase", "phase"):
            phase = "controller" if operation == "controller_phase" else args["phase"]
            if phase not in ("controller", "judging"):
                raise BatchError("INVALID_PHASE", "Only external controller and judging windows may be marked")
            if phase == "controller" and records.read_json(self.batch.example(args["example_id"]) / "example.json").get("executor") == "python":
                raise BatchError("EXECUTOR_NOT_ALLOWED", "Python execution has no Astra controller window")
            return self._window(phase, args, request_id), None
        example_id = args["example_id"]
        example = self.batch.example(example_id)
        if operation == "execute_phase1":
            if set(args) != {"example_id", "attempt_id"}:
                raise BatchError("INVALID_ARGUMENTS", "Pinned execution takes only example_id and attempt_id")
            if self.phase1_execution_mode != "python_pinned":
                raise BatchError("EXECUTOR_NOT_ALLOWED", "Python Phase 1 execution is not enabled for this batch")
            self._assert_unblocked()
            state = self.status()["batch"]
            if state["blockers"]:
                raise BatchError("STATE_BLOCKED", "; ".join(state["blockers"]))
            attempt = example / "raw" / records._id(args["attempt_id"])
            if self.active_attempt != str(attempt.resolve()):
                raise BatchError("ATTEMPT_NOT_ACTIVE", "This worker did not prepare the active Python attempt")
            from . import executor
            steps = executor.frozen_steps(self.batch, example_id, example)
            _, metadata, _ = records._load_example(example)
            self._executing_attempt = str(attempt.resolve())
            try:
                result = self._timed("program_execution", lambda: executor.execute(
                    attempt, metadata, steps, request_id=request_id, instance_id=self.instance_id,
                    dispatch=lambda call: self._dispatch_tool(example_id, attempt, call, identifiers),
                    check=lambda: self.records.check_example(example)), **identifiers)
                return result, self._observations(attempt)
            finally:
                self._executing_attempt = None
        if operation == "check":
            return self._timed("checking", lambda: self.records.check_example(example), **identifiers), None
        if operation == "judge":
            judgment = args["judgment"]
            attempt_id = judgment["attempt_id"]
            key = "judging:" + example_id + ":" + attempt_id
            if key not in self.windows:
                raise BatchError("PHASE_NOT_ACTIVE", "Start the judging window before the instructor evaluates the example")
            if self.goal_mode and records.read_json(example / "raw" / records._id(attempt_id) / "session.json").get("active"):
                raise BatchError("ATTEMPT_ACTIVE", "Astra must judge the ended whole-task attempt")
            if len(records._judgments(example)) >= self.config["budget"]["max_judgments_per_example"]:
                raise BatchError("BUDGET_EXHAUSTED", "This example has used its approved judging turns")
            source = self.runtime_directory / self.instance_id / "judgments" / (request_id + ".json")
            records._write_new(source, records._bytes(judgment))
            result = self._timed("saving", lambda: self.records.judge(example, source),
                                 **(identifiers | {"attempt_id": attempt_id}))
            self._window("judging", {"action": "finish", "example_id": example_id,
                         "attempt_id": attempt_id}, request_id)
            return result, None
        if operation == "finalize":
            if self.goal_mode:
                self._assert_unblocked()
            def phase(name, function):
                return self._timed(name, function, **identifiers)
            result = self.records.finalize(example, args["selected_attempt"], phase=phase)
            checked = self._timed("checking", lambda: self.records.check_example(example), **identifiers)
            return {"record": result, "check": checked}, None
        attempt_id, controller_id = args["attempt_id"], args["controller_id"]
        if records.read_json(example / "example.json").get("executor") == "python":
            raise BatchError("EXECUTOR_NOT_ALLOWED", "A Python example does not accept Astra controller operations")
        records._id(attempt_id)
        self.batch.verify_binding(controller_id, example_id, attempt_id)
        attempt = example / "raw" / attempt_id
        if self.active_attempt != str(attempt.resolve()):
            raise BatchError("ATTEMPT_NOT_ACTIVE", "This worker did not prepare the requested active attempt")
        if "controller:" + example_id + ":" + attempt_id not in self.windows:
            raise BatchError("PHASE_NOT_ACTIVE", "Start the controller window before launching the controller")
        if operation == "explain":
            result = self._timed("saving", lambda: self.records.explain(attempt, args["text"]), **identifiers)
            return result, self._observations(attempt)
        return self._dispatch_tool(example_id, attempt,
            {key: value for key, value in args.items() if key not in {"controller_id", "example_id", "attempt_id"}}, identifiers)

    def _dispatch_tool(self, example_id, attempt, args, identifiers):
        """One checked standard-tool path shared by Astra and pinned Python execution."""
        if self.goal_mode:
            return self._dispatch_goal_tool(example_id, attempt, args, identifiers)
        from tools import TOOL_ORDER
        shape = {"calls", "duration_seconds"} if "calls" in args else {"tool", "delta_radians", "duration_seconds"}
        if set(args) - shape:
            raise BatchError("INVALID_STEP", "Tool arguments cannot contain explanation, markers or additional controls")
        if "calls" in args:
            if any(key in args for key in ("tool", "delta_radians", "stop_turn", "stop_movement")):
                raise BatchError("INVALID_STEP", "Grouped movement and standalone tool/control arguments cannot be mixed")
            step = normalize_step({"calls": args["calls"], "duration_seconds": args.get("duration_seconds")})
            self._assert_unblocked()
            self.batch.require_step(example_id, step, self.status()["batch"])
            result = self._timed("movement", lambda: self.records.call_group(
                attempt, step["calls"], step["duration_seconds"]), **identifiers)
            return result, self._observations(attempt)
        tool = args["tool"]
        if tool not in TOOL_ORDER:
            raise BatchError("TOOL_NOT_ALLOWED", "The controller may call only the eight standard robot tools")
        delta, duration = args.get("delta_radians"), args.get("duration_seconds")
        if tool in TOOL_ORDER[:6]:
            self._assert_unblocked()
            self.batch.require_motor(example_id, tool, delta, duration, self.status()["batch"])
        result = self._timed("observation" if tool == "stop_turn" else "movement" if tool in TOOL_ORDER[:6] else "saving",
            lambda: self.records.call_tool(attempt, tool, delta, duration), **identifiers)
        observation = self._observations(attempt)
        if tool == "stop_movement" and records.read_json(attempt / "session.json").get("active") is False:
            self.active_attempt = None
        return result, observation

    def _dispatch_goal_tool(self, example_id, attempt, args, identifiers):
        """Teacher selection within a frozen goal, with one explanation per call."""
        from tools import TOOL_ORDER
        self._assert_unblocked()
        if "calls" in args:
            tool, arguments = "motor_group", deepcopy(args)
        else:
            tool = args.get("tool")
            if tool not in TOOL_ORDER:
                raise BatchError("TOOL_NOT_ALLOWED", "The controller may call only the eight standard robot tools")
            arguments = {key: deepcopy(value) for key, value in args.items() if key != "tool"}
        session = records.read_json(attempt / "session.json")
        if not session.get("active"):
            raise BatchError("ATTEMPT_NOT_ACTIVE", "The whole-task run has ended")
        # A bound standard-tool attempt consumes its explanation even when its
        # argument shape or numbers are rejected. Never hide that failed attempt
        # and accidentally reuse the earlier text for a corrected command.
        intent = self.records.request_action(attempt, tool, arguments)
        try:
            if tool == "motor_group" or tool in TOOL_ORDER[:6]:
                step = normalize_step(args)
                duration = step["duration_seconds"]
                state = self.status()["batch"]
                self.batch.require_step(example_id, step, state)
                info = next(entry for entry in state["examples"] if entry["example_id"] == example_id)
                clock_path = attempt / "goal-clock.json"
                if not clock_path.exists():
                    raise BatchError("GOAL_CLOCK_REQUIRED", "Start the whole-task controller clock before movement")
                phase2_policy.require_motor_allowance(self.batch.goal_policies[example_id],
                    info["motor_dispatches"], records.read_json(clock_path),
                    instance_id=self.instance_id, duration_seconds=duration)
            else:
                if set(args) != {"tool"}:
                    raise BatchError("INVALID_STEP", "A stop control is separate and takes no motor or marker arguments")
                step, duration = None, None
        except (BatchError, phase2_policy.Phase2PolicyError) as error:
            rejected = self.records.reject_action(attempt, tool, arguments, str(error))
            self.records.record_action_return(attempt, intent["sequence"], rejected)
            raise
        phase = "observation" if tool == "stop_turn" else "saving" if tool == "stop_movement" else "movement"
        result = self._timed(phase, lambda: self.records.call_group(attempt, step["calls"], duration)
            if tool == "motor_group" else self.records.call_tool(attempt, tool,
                arguments.get("delta_radians"), arguments.get("duration_seconds")), **identifiers)
        self.records.record_action_return(attempt, intent["sequence"], result)
        observation = self._observations(attempt)
        if tool == "stop_movement" and records.read_json(attempt / "session.json").get("active") is False:
            self.active_attempt = None
            try:
                self.records.require_goal_closure(attempt)
            except (ValueError, KeyError, TypeError, OSError) as error:
                failure = BatchError("LEASE_RELEASE_UNCONFIRMED", result.get("feedback") or str(error))
                failure.tool_result, failure.observations = result, observation
                raise failure from error
        return result, observation

    def publish(self, host, port):
        self.descriptor = {"schema_version": 1, "instance_id": self.instance_id, "pid": os.getpid(),
            "creation_time": self.creation_time, "host": host, "port": port,
            "base_url": f"http://{host}:{port}", "project_root": str(self.root),
            "config_path": str(self.config_path), "config_sha256": sha256(self.config_path),
            "manifest_sha256": self.config["batch_manifest_sha256"], "status": "ready",
            "started_at_utc": self.started_at}
        atomic_json(self.runtime_directory / "current.json", self.descriptor)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if hasattr(self, "timer"):
            for window in list(self.windows.values()):
                self.timer.finish(window["timing_id"], status="interrupted", details={"reason": "worker closed"})
            self.windows.clear()
            if not self._preserve_continuation_windows:
                self._save_windows()
        if self.descriptor:
            self.descriptor["status"] = "stopped"
            atomic_json(self.runtime_directory / "current.json", self.descriptor)
        if self.lock:
            self.lock.close()


class CollectionServer(HTTPServer):
    def server_close(self):
        try:
            super().server_close()
        finally:
            if getattr(self, "worker", None):
                self.worker.close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def _send(self, value, status=200):
        content = records._bytes(value)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path != "/status":
            self._send({"error": "Unknown route"}, 404)
            return
        try:
            self._send(self.server.worker.status())
        except (OSError, ValueError, KeyError, TypeError) as error:
            self._send(self.server.worker._error(None, "STATE_BLOCKED", error))

    def do_POST(self):
        if self.path != "/rpc":
            self._send({"error": "Unknown route"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("RPC body must be between 1 byte and 1 MiB")
            body = json.loads(self.rfile.read(length))
        except (ValueError, TypeError) as error:
            self._send(self.server.worker._error(None, "INVALID_REQUEST", error), 400)
            return
        self._send(self.server.worker.rpc(body))


def create_server(config_path, *, host="127.0.0.1", port=0, ensure_runtime=None,
                  journal_factory=None, timer_factory=None, record_api=None, task_setup=None,
                  prepare_continuation_file=None, prepare_continuation_sha256=None):
    """Inject dependencies for isolated tests; production has no fake-runtime flag."""
    if host != "127.0.0.1":
        raise ValueError("The collection worker binds only to IPv4 loopback")
    worker = Worker(config_path, ensure_runtime=ensure_runtime, journal_factory=journal_factory,
                    timer_factory=timer_factory, record_api=record_api, task_setup=task_setup,
                    prepare_continuation_file=prepare_continuation_file,
                    prepare_continuation_sha256=prepare_continuation_sha256)
    worker.bootstrap()
    try:
        server = CollectionServer((host, port), Handler)
        server.worker = worker
        worker.publish(host, server.server_port)
        return server
    except BaseException:
        worker.close()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--prepare-continuation-file")
    parser.add_argument("--prepare-continuation-sha256")
    args = parser.parse_args(argv)
    from .phase2_prepare_continuation import AlreadyCompleted
    try:
        server = create_server(args.config, port=args.port,
            prepare_continuation_file=args.prepare_continuation_file,
            prepare_continuation_sha256=args.prepare_continuation_sha256)
    except AlreadyCompleted as completed:
        print(json.dumps(completed.result), flush=True)
        return 0
    print(json.dumps(server.worker.descriptor), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
