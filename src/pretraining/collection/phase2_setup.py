"""Checked Phase 2 scene changes through the unchanged Isaac launcher.

The simulator is reused when the pinned scene is unchanged. A new pinned start
may replace only the transferred worker between ended attempts, retaining the
original API. This module sends no motor/reset command and edits no service code.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

from . import records, runtime
from .batch import atomic_json, sha256


PROTECTED_EXPORTS = {
    "data/training/phase1-pilot/vectors.jsonl",
    "milestones/phase-1-pilot/export-input-index.json",
}
UNCHANGED_SPEC_FIELDS = (
    "base_url", "robot_prim", "joint_order", "joint_limits", "cameras",
    "units", "actuator", "policy", "manual_refs",
)


def checked_handoff(config: dict) -> dict:
    """Require the completed-1000 release, never the cancelled 500 release."""
    reference = config.get("phase1_handoff_ref")
    if not reference:
        raise ValueError("Phase 1 has not supplied a pinned ownership release")
    handoff = records.read_json(records._verify_reference(reference))
    if (handoff.get("simulator_ownership_released") is not True
            or handoff.get("active_attempts") != 0
            or handoff.get("open_or_interrupted_windows") != 0
            or handoff.get("blockers")
            or handoff.get("no_scope_transfer_to_phase2") is not True):
        raise ValueError("Phase 1 has not released a checked closed-example boundary")
    root = Path(config["project_root"]).resolve()
    original = handoff["phase1_worker"]
    if (Path(original["project_root"]).resolve() != root
            or sha256(Path(original["config_path"])) != original["config_sha256"]):
        raise ValueError("The protected Phase 1 project/configuration changed")
    original_config = records.read_json(original["config_path"])
    manifest = Path(original_config["batch_manifest_path"])
    if not manifest.is_absolute():
        manifest = root / manifest
    if sha256(manifest) != original["manifest_sha256"]:
        raise ValueError("The protected Phase 1 manifest changed")
    parser = root / "src/data-parser/parser.py"
    if sha256(parser) != handoff["accepted_core_source_hashes"]["src/data-parser/parser.py"]:
        raise ValueError("The parser pinned by Phase 1 changed")
    baseline = records.read_json(records._verify_reference(handoff["all1000_data_baseline_ref"]))
    if (baseline.get("example_count") != 1000
            or baseline.get("file_count") != len(baseline["files"])):
        raise ValueError("The ownership release must protect the complete 1000-example inventory")
    status = records.read_json(records._verify_reference(handoff["worker_status_ref"]))
    batch = status["batch"]
    counts = batch["counts"]
    if (counts.get("examples") != 1000 or counts.get("finalized") != 1000
            or counts != handoff.get("counts")
            or batch.get("completed") is not True
            or batch.get("remaining_examples") != 0
            or batch.get("remaining_motor_dispatches") != 0
            or batch.get("active_attempts") or batch.get("blockers")
            or status.get("phase_windows") or status.get("interrupted_phase_windows")
            or status.get("movement_allowed") is not False
            or status.get("pid") != original["pid"]
            or str(status.get("creation_time")) != str(original["creation_time"])
            or status.get("instance_id") != original["instance_id"]):
        raise ValueError("The saved ownership boundary is not the completed idle Phase 1 worker")
    session = records.read_json(records._verify_reference(handoff["lease_evidence"]["last_saved_session_ref"]))
    if session.get("active") is not False or session.get("lease_id"):
        raise ValueError("The handed-off Phase 1 run has not ended/released control")
    preflight = records.read_json(records._verify_reference(handoff["preflight_ref"]))
    original_spec_path = Path(original_config["environment_spec_path"])
    if not original_spec_path.is_absolute():
        original_spec_path = root / original_spec_path
    original_spec = records.read_json(original_spec_path)
    spec_sha = hashlib.sha256(json.dumps(original_spec, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    if preflight.get("ready") is not True or preflight.get("environment_spec_sha256") != spec_sha:
        raise ValueError("The released Phase 1 environment no longer matches its checked preflight")
    return handoff


def verify_phase1_data(config: dict) -> dict:
    """Read every protected file once at transition/audit; never repair it."""
    handoff = checked_handoff(config)
    baseline = records.read_json(handoff["all1000_data_baseline_ref"]["path"])
    root = Path(config["project_root"]).resolve()
    originals = root / "data/phase_1"
    expected, original_paths, extra_paths = set(), set(), set()
    for item in baseline["files"]:
        path = (root / item["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("A protected Phase 1 path escapes the project")
        relative = path.relative_to(root).as_posix()
        if relative in expected:
            raise ValueError("The protected Phase 1 inventory contains a duplicate")
        expected.add(relative)
        if path.is_relative_to(originals):
            original_paths.add(relative)
        elif relative in PROTECTED_EXPORTS:
            extra_paths.add(relative)
        else:
            raise ValueError("The Phase 1 baseline contains an unapproved extra path")
        if sha256(path) != item["sha256"]:
            raise ValueError("Protected Phase 1 evidence changed: " + item["path"])
    actual = {str(path.relative_to(root)).replace("\\", "/")
              for path in (root / "data/phase_1").rglob("*") if path.is_file()}
    examples = {path.name for path in originals.iterdir() if path.is_dir()}
    if (actual != original_paths or len(examples) != 1000
            or extra_paths != PROTECTED_EXPORTS
            or baseline.get("phase1_files") != len(original_paths)):
        raise ValueError("The complete Phase 1 original/export inventory changed")
    return {"unchanged": True, "file_count": len(expected), "phase1_files": len(original_paths),
            "export_files": len(extra_paths), "example_count": len(examples), "counts": handoff["counts"]}


def _identity(actual, expected):
    return (actual is not None and int(actual["pid"]) == int(expected["pid"])
            and str(actual["creation_time"]) == str(expected["creation_time"]))


def require_old_worker_absent(config: dict) -> dict:
    handoff = checked_handoff(config)
    old = handoff["phase1_worker"]
    if _identity(runtime._process_info(old["pid"]), old):
        raise ValueError("The released but still-live Phase 1 project worker must be checked/stopped before Phase 2 startup")
    return handoff


def _stop_exact_worker(identity: dict, port: int):
    """Check its creation identity AND listener immediately before stopping."""
    pid = int(identity["pid"])
    creation = str(int(identity["creation_time"]))
    runtime._powershell_json(
        f"$taskProcess=Get-Process -Id {pid} -ErrorAction Stop; "
        f"if ($taskProcess.StartTime.ToUniversalTime().ToFileTimeUtc().ToString() -ne '{creation}') "
        "{ throw 'Isaac worker identity changed; nothing stopped' }; "
        f"$taskListeners=@(Get-NetTCPConnection -State Listen -LocalPort {int(port)} -ErrorAction SilentlyContinue); "
        f"if ($taskListeners.Count -ne 1 -or $taskListeners[0].OwningProcess -ne {pid}) "
        "{ throw 'Isaac worker listener changed; nothing stopped' }; "
        f"Stop-Process -Id {pid} -ErrorAction Stop; "
        "[pscustomobject]@{stopped=$true}|ConvertTo-Json -Compress")


class SceneSetup:
    """Single-writer setup callback. All process boundaries are fakeable in tests."""

    def __init__(self, config: dict):
        self.config = config
        self.root = Path(config["project_root"]).resolve()
        self.directory = self.path(config["runtime_directory"])
        self.state_path = self.directory / "scene-state.json"
        self.transition_path = self.directory / "scene-transition.json"
        self.handoff = checked_handoff(config)
        saved = records.read_json(self.handoff["worker_status_ref"]["path"])
        identities = saved["runtime"]["reused_processes"] + saved["runtime"]["owned_processes"]
        self.initial_worker = next(item for item in identities if item["role"] == "isaac_worker_listener")
        self.api = next(item for item in identities if item["role"] == "isaac_api_listener")

    def path(self, value):
        path = Path(value)
        return (path if path.is_absolute() else self.root / path).resolve()

    def _api_unchanged(self):
        listeners = runtime._listeners(self.config["simulator"]["api_port"])
        if (not _identity(runtime._process_info(self.api["pid"]), self.api)
                or len(listeners) != 1 or not _identity(listeners[0], self.api)
                or listeners[0]["address"] not in {"127.0.0.1", "::1"}):
            raise ValueError("The transferred API process/listener changed; it will not be replaced")
        return listeners[0]

    def _current(self):
        if self.state_path.exists():
            current = records.read_json(self.state_path)
            setup = records.read_json(records._verify_reference(current["setup_ref"]))
            spec_path = records._verify_reference(setup["environment_spec_ref"])
            if (spec_path != self.path(current["environment_spec_path"])
                    or not _identity(current["worker"], setup["worker"])
                    or current["example_id"] != setup["example_id"]):
                raise ValueError("The saved current scene differs from its completed setup evidence")
            return current
        return {"environment_spec_path": str(self.path(self.config["environment_spec_path"])),
                "worker": self.initial_worker}

    def _known_worker(self, identity):
        listeners = runtime._listeners(self.config["simulator"]["worker_port"])
        if (len(listeners) != 1 or not _identity(listeners[0], identity)
                or not _identity(runtime._process_info(identity["pid"]), identity)
                or listeners[0]["address"] not in {"127.0.0.1", "::1"}):
            raise ValueError("The Isaac worker listener does not match transferred ownership")
        return listeners[0]

    def _no_unfinished_transition(self):
        pending = self.transition_path.with_name(self.transition_path.name + ".pending")
        if pending.exists():
            raise ValueError("A scene transition has unfinished pending bytes; they will not be promoted or repeated automatically")
        if self.transition_path.exists() and records.read_json(self.transition_path).get("status") != "complete":
            raise ValueError("An earlier scene transition is unfinished; it will not be repeated automatically")

    def _previous_ended(self, current, next_id):
        previous = current.get("example_id")
        if previous is None:
            return
        if previous == next_id:
            raise ValueError("This task's start was already initialized; it will not be repeated")
        example = self.path(self.config["data_root"]) / "phase_2" / records._id(previous)
        if not (example / "final/record.json").is_file():
            raise ValueError("The previous task must be judged, finalized and checked before scene replacement")
        records.check_example(example)
        record = records.read_json(example / "final/record.json")
        session = records.read_json(example / "raw" / record["selected_attempt"] / "session.json")
        if session.get("active") is not False or session.get("lease_id"):
            raise ValueError("The previous task still has an active run/control lease")

    def _request_spec(self, request_path, request):
        request_path = Path(request_path).resolve()
        if records.read_json(request_path) != request:
            raise ValueError("The supplied setup request differs from its frozen bytes")
        manifest_path = self.path(self.config["batch_manifest_path"])
        if sha256(manifest_path) != self.config["batch_manifest_sha256"]:
            raise ValueError("The pinned Phase 2 manifest changed")
        items = [item for item in records.read_json(manifest_path)["examples"]
                 if item["example_id"] == request["example_id"]]
        if (len(items) != 1 or self.path(items[0]["request_path"]) != request_path
                or sha256(request_path) != items[0]["request_sha256"]):
            raise ValueError("The task setup is not the exact pinned Phase 2 request")
        start = request["start_configuration"]
        spec_path = records._verify_reference(start["environment_spec_ref"])
        spec = records.read_json(spec_path)
        base = records.read_json(self.path(self.config["environment_spec_path"]))
        assets = list(base["assets"])
        if base["stage"] not in assets:
            assets.append(base["stage"])
        if (not spec_path.is_relative_to(self.root)
                or any(spec[key] != base[key] for key in UNCHANGED_SPEC_FIELDS)
                or spec["assets"] != assets or spec["stage"] != start["stage"]):
            raise ValueError("The candidate changes the protected robot, cameras, policy or source assets")
        stage = records._verify_reference(spec["stage"])
        if not stage.is_relative_to(self.root):
            raise ValueError("Phase 2 stage candidates must remain project-owned")
        for reference in (*spec["assets"], *spec["manual_refs"]):
            records._verify_reference(reference)
        metadata = spec["phase2_setup"]
        if (metadata["example_id"] != request["example_id"]
                or metadata["task_family"] != request["task_family"]
                or any(metadata[key] != start[key] for key in ("objects", "targets", "arm_start_radians"))
                or len(start["objects"]) != request["object_count"]
                or set(start["arm_start_radians"]) != set(spec["joint_order"])):
            raise ValueError("The candidate scene metadata differs from the frozen task start")
        for name, angle in start["arm_start_radians"].items():
            if (isinstance(angle, bool) or not isinstance(angle, (int, float)) or not math.isfinite(angle)
                    or not spec["joint_limits"][name]["lower"] <= angle <= spec["joint_limits"][name]["upper"]):
                raise ValueError("The authored arm start exceeds a protected native limit")
        return spec_path, spec

    def _runtime(self, spec_path, worker, evidence, *, replace):
        """Bootstrap only the worker. There is deliberately no API-launch path."""
        spec = records.read_json(spec_path)
        evidence.mkdir(parents=True, exist_ok=False)
        receipt_path = evidence / "isaac-processes.json"
        result = {"ready": False, "environment_spec_path": str(spec_path),
                  "preflight_report": str(evidence / "preflight/report.json"),
                  "process_receipt": str(receipt_path), "owned_processes": [],
                  "reused_processes": [], "api_replacement_allowed": False}

        def save():
            atomic_json(receipt_path, result)

        try:
            result["reused_processes"].append({**self._api_unchanged(), "role": "isaac_api_listener"})
            save()
            if replace:
                if runtime._listeners(self.config["simulator"]["worker_port"]):
                    raise ValueError("A worker appeared before launch; no competing worker was started")
                self._api_unchanged()
                launcher = runtime._spawn_component("worker", spec, self.config["simulator"], evidence)
                result["owned_processes"].append(launcher)
                save()
                deadline = time.monotonic() + self.config["simulator"]["startup_timeout_seconds"]
                while True:
                    self._api_unchanged()
                    listeners = runtime._listeners(self.config["simulator"]["worker_port"])
                    if listeners:
                        if len(listeners) != 1 or not runtime._owned_listener(listeners[0], launcher):
                            raise ValueError("The new worker listener does not belong to its one saved launcher")
                        if runtime._probe_ready(spec):
                            worker = listeners[0]
                            break
                    if not _identity(runtime._process_info(launcher["pid"]), launcher):
                        raise ValueError("The one worker launcher exited; it will not be relaunched")
                    if time.monotonic() >= deadline:
                        raise ValueError("Worker startup timed out; it will not be repeated automatically")
                    time.sleep(0.5)
                result["owned_processes"].append({**worker, "role": "isaac_worker_listener"})
            else:
                worker = self._known_worker(worker)
                result["reused_processes"].append({**worker, "role": "isaac_worker_listener"})
            save()
            self._api_unchanged()
            self._known_worker(worker)
            report = runtime._preflight(spec, evidence / "preflight")
            if report.get("ready") is not True:
                raise ValueError("The loaded candidate failed its actual read-only preflight: "
                                 + "; ".join(report.get("errors", ["preflight failed"])))
            self._api_unchanged()
            self._known_worker(worker)
            result["ready"] = True
            save()
            return result, worker
        except Exception as error:
            result["error"] = str(error)
            save()
            raise

    def bootstrap(self, evidence_directory):
        """Read-only startup/adoption of the transferred current scene."""
        checked_handoff(self.config)
        self._no_unfinished_transition()
        current = self._current()
        result, _ = self._runtime(self.path(current["environment_spec_path"]), current["worker"],
                                  Path(evidence_directory).resolve(), replace=False)
        return result

    def continue_first_prepare(self, request_path, request, evidence_directory, *,
                               continuation_ref, archived_transition_ref, original_transition):
        """Finish only the certified first setup; never replay its old stop/prepare.

        The caller holds the worker's lifetime lock and has validated/archived
        the exact original request, zero state and fresh process absence before
        creating the immutable continuation marker. Ordinary setup stays blocked.
        """
        mode = "phase2_first_prepare_continuation"
        if (self.config.get("live_collection_ready") is not True
                or self.config.get("scene_transition_authorized") is not True):
            raise ValueError("Phase 2 live scene support has not passed its release checks")
        checked_handoff(self.config)
        marker_path = records._verify_reference(continuation_ref).resolve()
        marker = records.read_json(marker_path)
        certificate = records.read_json(records._verify_reference(marker["certificate_ref"]))
        directory = self.path(certificate["continuation_directory"])
        evidence = Path(evidence_directory).resolve()
        if (marker.get("schema_version") != 1 or marker.get("mode") != mode
                or marker.get("status") != "started" or certificate.get("schema_version") != 1
                or certificate.get("mode") != mode
                or directory != self.directory / "first-prepare-continuation"
                or marker_path != directory / "started.json"
                or self.path(marker["continuation_directory"]) != directory
                or evidence != self.path(marker["scene_evidence_directory"])
                or evidence != directory / "scene"
                or self.path(certificate["project_root"]) != self.root):
            raise ValueError("This is not the fixed first-prepare continuation and scene directory")
        original_request = certificate["original_request"]
        if marker["original_receipt_ref"] != original_request["receipt_ref"]:
            raise ValueError("Continuation names a different original preparation receipt")
        records._verify_reference(marker["original_receipt_ref"])
        records._verify_reference(marker["archive_index_ref"])
        expected_arguments = {"example_id": "phase2-lift-hold-001",
                              "controller_id": "teacher-lift-hold-001"}
        if (original_request["request_id"] != "p2-prepare-lift-001"
                or original_request["body_sha256"] != "65acc95de1eba2ff922bb29e09a1fbb7fb3d997f43080e28b8bc02fa2f3540b6"
                or original_request["body"]["actor"] != "instructor"
                or original_request["body"]["operation"] != "prepare"
                or original_request["body"]["arguments"] != expected_arguments
                or marker.get("request_id") != original_request["request_id"]
                or marker.get("example_id") != expected_arguments["example_id"]
                or marker.get("controller_id") != expected_arguments["controller_id"]
                or marker.get("attempt_id") != "attempt-001"
                or request.get("example_id") != expected_arguments["example_id"]
                or request.get("phase") != "phase_2"
                or request.get("task_family") != "lift_hold" or request.get("object_count") != 1):
            raise ValueError("Continuation cannot initialize a different request, controller or attempt")
        sources = marker["source_hashes"]
        if sources != certificate["source_hashes"]:
            raise ValueError("Continuation source identities differ from the reviewed certificate")
        for relative, source_path in (("src/pretraining/collection/runtime.py", Path(runtime.__file__)),
                                      ("src/pretraining/collection/phase2_setup.py", Path(__file__))):
            if sha256(source_path) != sources[relative]:
                raise ValueError("A continuation implementation source changed: " + relative)
        if sources["src/pretraining/collection/runtime.py"] != "a741252d979bc79427e765ef2810be36df30821c2124bbd59915c7b7f7b17670":
            raise ValueError("Continuation requires the independently checked launcher implementation")
        records._verify_reference(certificate["config_ref"])
        if records._verify_reference(certificate["manifest_ref"]).resolve() != self.path(self.config["batch_manifest_path"]):
            raise ValueError("Continuation names a different pinned manifest")
        if marker["failed_launcher"] != certificate["failed_launcher"]:
            raise ValueError("Continuation changed the unknown historical launcher evidence")
        failed = marker["failed_launcher"]
        if (failed.get("pid") is not None or failed.get("exit_code") is not None
                or failed.get("identity_recorded") is not False):
            raise ValueError("The original failed launcher identity and exit must remain unknown")
        archived_path = records._verify_reference(archived_transition_ref).resolve()
        current_ref = records._reference(self.transition_path)
        if (marker["archived_transition_ref"] != archived_transition_ref
                or marker["original_transition_ref"] != certificate["original_transition_ref"]
                or current_ref != certificate["original_transition_ref"]
                or archived_path == self.transition_path.resolve()
                or archived_path.read_bytes() != self.transition_path.read_bytes()
                or records.read_json(archived_path) != original_transition
                or original_transition.get("status") != "started"
                or original_transition.get("scene_changed") is not True
                or original_transition.get("example_id") != request["example_id"]
                or not _identity(original_transition["old_worker"], self.initial_worker)):
            raise ValueError("The original unfinished scene transition or its immutable archive changed")
        pending_transition = self.transition_path.with_name(self.transition_path.name + ".pending")
        pending_state = self.state_path.with_name(self.state_path.name + ".pending")
        if pending_transition.exists() or self.state_path.exists() or pending_state.exists():
            raise ValueError("First-prepare continuation cannot bypass pending or previously initialized scene state")
        spec_path, _ = self._request_spec(request_path, request)
        if (marker["request_ref"] != original_transition["request_ref"]
                or records._reference(Path(request_path)) != original_transition["request_ref"]
                or request["start_configuration"]["environment_spec_ref"] != original_transition["environment_spec_ref"]):
            raise ValueError("Continuation changed the exact original request or environment bytes")
        retained_api = marker["retained_api"]
        if (retained_api != certificate["retained_api"] or not _identity(retained_api, self.api)
                or retained_api["port"] != self.config["simulator"]["api_port"]
                or retained_api["address"] not in {"127.0.0.1", "::1"}):
            raise ValueError("Continuation must retain the exact original API")
        self._api_unchanged()
        if runtime._process_info(self.initial_worker["pid"]) is not None:
            raise ValueError("The old worker PID is present; continuation will not stop or replace it")
        if runtime._listeners(self.config["simulator"]["worker_port"]):
            raise ValueError("A worker listener is present; continuation will not replay a launch")
        # The immutable marker binds this one directory. A failed/partial call
        # leaves it present and cannot obtain another launch with a fresh path.
        evidence.mkdir(parents=True, exist_ok=False)
        ready, worker = self._runtime(spec_path, self.initial_worker, evidence / "runtime", replace=True)
        report = records.read_json(ready["preflight_report"])
        state = records.read_json(Path(ready["preflight_report"]).parent / report["starting_state_raw_ref"])
        joints = {item["name"]: item["position"] for item in state["joints"]}
        start = request["start_configuration"]
        for name, expected in start["arm_start_radians"].items():
            actual = joints[name]
            if (isinstance(actual, bool) or not isinstance(actual, (int, float))
                    or not math.isfinite(actual)
                    or abs(actual - expected) > start["arm_start_tolerance_radians"]):
                raise ValueError("Actual continued startup arm position differs: " + name)
        setup = {**original_transition, "status": "complete", "worker": worker, "api": self.api,
                 "completion_mode": mode, "original_setup_status": "error",
                 "continuation_ref": dict(continuation_ref),
                 "archived_transition_ref": dict(archived_transition_ref),
                 "failed_launcher": dict(failed), "old_worker_stop_repeated": False,
                 "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                 "preflight_ref": records._reference(Path(ready["preflight_report"])),
                 "runtime_receipt_ref": records._reference(Path(ready["process_receipt"])),
                 "starting_state": state, "restarted": True, "motor_commands": 0,
                 "setup_physics": "Only the remaining new-start initialization; no repeated old stop, motor or explicit reset/step command.",
                 "object_pose_limit": "Object poses are authored setup, not measured dynamic transforms; inspect actual saved images"}
        setup_path = evidence / "setup.json"
        records._write_new(setup_path, records._bytes(setup))
        atomic_json(self.state_path, {"environment_spec_path": str(spec_path), "worker": worker,
                                     "example_id": request["example_id"],
                                     "setup_ref": records._reference(setup_path)})
        atomic_json(self.transition_path, setup)
        return {"ready": True, "environment_spec_path": str(spec_path),
                "preflight_report": ready["preflight_report"],
                "setup_ref": records._reference(setup_path), "runtime": ready}

    def __call__(self, request_path, request, evidence_directory):
        if (self.config.get("live_collection_ready") is not True
                or self.config.get("scene_transition_authorized") is not True):
            raise ValueError("Phase 2 live scene support has not passed its release checks")
        require_old_worker_absent(self.config)
        self._no_unfinished_transition()
        spec_path, spec = self._request_spec(request_path, request)
        current = self._current()
        self._previous_ended(current, request["example_id"])
        self._api_unchanged()
        self._known_worker(current["worker"])
        evidence = Path(evidence_directory).resolve()
        evidence.mkdir(parents=True, exist_ok=False)
        previous = records.read_json(self.path(current["environment_spec_path"]))
        changed_scene = (spec["stage"]["sha256"] != previous["stage"]["sha256"]
                         or Path(spec["stage"]["path"]).resolve() != Path(previous["stage"]["path"]).resolve())
        transition = {"schema_version": 1, "status": "started", "example_id": request["example_id"],
                      "old_worker": current["worker"], "scene_changed": changed_scene,
                      "started_at_utc": datetime.now(timezone.utc).isoformat(),
                      "environment_spec_ref": dict(request["start_configuration"]["environment_spec_ref"]),
                      "request_ref": records._reference(Path(request_path)),
                      "reason": "A distinct pinned new start requires loading through the unchanged launcher" if changed_scene else "Reuse unchanged scene"}
        atomic_json(self.transition_path, transition)
        if changed_scene:
            self._api_unchanged()
            _stop_exact_worker(current["worker"], self.config["simulator"]["worker_port"])
            deadline = time.monotonic() + 30
            while runtime._listeners(self.config["simulator"]["worker_port"]):
                if time.monotonic() >= deadline:
                    raise ValueError("The transferred Isaac worker listener did not close; no replacement launched")
                self._api_unchanged()
                time.sleep(0.1)
        ready, worker = self._runtime(spec_path, current["worker"], evidence / "runtime", replace=changed_scene)
        report = records.read_json(ready["preflight_report"])
        state = records.read_json(Path(ready["preflight_report"]).parent / report["starting_state_raw_ref"])
        joints = {item["name"]: item["position"] for item in state["joints"]}
        start = request["start_configuration"]
        for name, expected in start["arm_start_radians"].items():
            if abs(joints[name] - expected) > start["arm_start_tolerance_radians"]:
                raise ValueError("Actual startup arm position differs: " + name)
        setup = {**transition, "status": "complete", "worker": worker,
                 "api": self.api, "preflight_ref": records._reference(Path(ready["preflight_report"])),
                 "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                 "runtime_receipt_ref": records._reference(Path(ready["process_receipt"])),
                 "starting_state": state, "restarted": changed_scene,
                 "motor_commands": 0,
                 "setup_physics": "Unchanged launcher/worker startup initialization for a new start; actual initial state and simulation time are captured. Project setup sends no motor or explicit reset/step command.",
                 "object_pose_limit": "Object poses are authored setup, not measured dynamic transforms; inspect actual saved images"}
        setup_path = evidence / "setup.json"
        records._write_new(setup_path, records._bytes(setup))
        atomic_json(self.state_path, {"environment_spec_path": str(spec_path), "worker": worker,
                                     "example_id": request["example_id"],
                                     "setup_ref": records._reference(setup_path)})
        atomic_json(self.transition_path, setup)
        return {"ready": True, "environment_spec_path": str(spec_path),
                "preflight_report": ready["preflight_report"], "setup_ref": records._reference(setup_path),
                "runtime": ready}
