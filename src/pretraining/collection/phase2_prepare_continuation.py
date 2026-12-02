"""One certified continuation of the first, never-captured Phase 2 prepare.

This is deliberately not general recovery. Changed saved identities, partial evidence,
or a started continuation require inspection; this module never retries or kills.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

from . import records, runtime
from .batch import atomic_json, sha256


MODE = "phase2_first_prepare_continuation"
CODE_ROOT = Path(__file__).resolve().parents[3]
ACTUAL_CONFIG_SHA = "a4e670e3ad1d7a9bb5721accbed0a40d89f9b232dc189b3e7fa80c6ac8e15fc5"
ACTUAL_MANIFEST_SHA = "a09e50892fddce7a9f092e781874ffb22a0007609750ecf8082022cb231d534b"
REQUEST_ID = "p2-prepare-lift-001"
EXAMPLE_ID = "phase2-lift-hold-001"
CONTROLLER_ID = "teacher-lift-hold-001"
ATTEMPT_ID = "attempt-001"
BODY = {"schema_version": 1, "request_id": REQUEST_ID, "actor": "instructor",
        "operation": "prepare", "arguments": {"example_id": EXAMPLE_ID, "controller_id": CONTROLLER_ID}}
BODY_SHA = "65acc95de1eba2ff922bb29e09a1fbb7fb3d997f43080e28b8bc02fa2f3540b6"
UNKNOWN_LAUNCHER = {"pid": None, "exit_code": None, "identity_recorded": False,
                    "reason": "Historical launcher PID and exit were not recorded; outcome unknown"}
REQUIRED_SOURCES = {
    *("src/pretraining/collection/" + name for name in (
        "phase2_prepare_continuation.py", "worker.py", "batch.py", "records.py", "runtime.py",
        "phase2_setup.py", "phase2_policy.py", "phase2_export.py")),
    "src/data-parser/parser.py", "src/data-parser/parser_v1_0.py", "src/data-parser/phase2.py",
    "scripts/start-dataset-worker.ps1",
}
CERTIFICATE_KEYS = {
    "schema_version", "mode", "project_root", "config_ref", "manifest_ref", "source_hashes",
    "original_worker", "retained_api", "original_request", "original_transition_ref",
    "original_runtime_receipt_ref", "launch_spec_ref", "log_refs", "timings_ref", "error_timing_ids",
    "binding_ref", "accounting_ref", "phase_windows_ref", "pinned_files", "activation_ref",
    "baseline_ref", "release_ref", "failed_launcher", "continuation_directory",
}


class AlreadyCompleted(ValueError):
    """A duplicate startup may report verified evidence but cannot be a collector."""

    def __init__(self, result):
        super().__init__("The first preparation continuation is already complete; saved evidence only")
        self.result = result


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _inside(root, path):
    value = Path(path)
    value = (value if value.is_absolute() else root / value).resolve()
    _require(value.is_relative_to(root), "A continuation artifact escapes the project")
    return value


def _ref(root, reference, *, expected=None):
    _require(isinstance(reference, dict) and set(reference) == {"path", "sha256"}, "Invalid artifact reference")
    path = _inside(root, reference["path"])
    _require(expected is None or path == Path(expected).resolve(), "Artifact reference has a different path")
    _require(sha256(path) == reference["sha256"], "Continuation evidence changed: " + str(path))
    return path


def _new(path, value):
    """Exclusive, flushed creation. Existing or pending bytes are never promoted."""
    path = Path(path)
    with path.open("xb") as stream:
        stream.write(records._bytes(value))
        stream.flush()
        os.fsync(stream.fileno())
    return records._reference(path)


def _identity(actual, expected):
    return (isinstance(actual, dict) and int(actual["pid"]) == int(expected["pid"])
            and str(actual["creation_time"]) == str(expected["creation_time"]))


def process_snapshot():
    """Read-only complete inventory; command lines stay in memory, never in reports."""
    own_pid = int(os.getpid())
    return runtime._powershell_json(
        f"$ErrorActionPreference='Stop'; $taskOwnProcessId={own_pid}; "
        "$taskRows=@(Get-CimInstance Win32_Process -ErrorAction Stop | "
        "ForEach-Object { [pscustomobject]@{pid=[int]$_.ProcessId;parent_pid=[int]$_.ParentProcessId;"
        "name=$_.Name;executable_path=$_.ExecutablePath;command_line=$_.CommandLine;"
        "creation_time=if ([int]$_.ProcessId -eq $taskOwnProcessId) {"
        "$taskOwnProcess=Get-Process -Id $taskOwnProcessId -ErrorAction Stop; "
        "if ($null -eq $taskOwnProcess -or $taskOwnProcess.Id -ne $taskOwnProcessId) "
        "{throw 'Own process identity lookup did not return the requested PID'}; "
        "$taskOwnProcess.StartTime.ToUniversalTime().ToFileTimeUtc().ToString()"
        "} elseif ($null -ne $_.CreationDate) {$_.CreationDate.ToUniversalTime().ToFileTimeUtc().ToString()} else {$null}} }); "
        "[pscustomobject]@{complete=$true;processes=$taskRows}|ConvertTo-Json -Depth 5 -Compress")


def require_absence(worker, cert, launch_spec):
    """Check the saved processes and service ports before the one launch marker."""
    own = {"pid": os.getpid(), "creation_time": worker.creation_time}
    _require(_identity(runtime._process_info(own["pid"]), own), "Cannot verify the new project process")
    api = cert["retained_api"]
    listeners = runtime._listeners(worker.config["simulator"]["api_port"])
    _require(_identity(runtime._process_info(api["pid"]), api) and len(listeners) == 1
             and _identity(listeners[0], api) and listeners[0]["address"] == api["address"],
             "The original API identity/listener changed")
    _require(not runtime._listeners(worker.config["simulator"]["worker_port"]), "An Isaac worker listener remains")
    transition = records.read_json(_ref(worker.root, cert["original_transition_ref"]))
    forbidden = {int(cert["original_worker"]["pid"]), int(transition["old_worker"]["pid"])}
    from .phase2_setup import checked_handoff
    forbidden.add(int(checked_handoff(worker.config)["phase1_worker"]["pid"]))
    for pid in forbidden:
        _require(runtime._process_info(pid) is None, "An original project/Isaac PID is still present")
    return {"same_api": dict(api), "original_processes_absent": True,
            "worker_listener_absent": True, "global_process_scan_performed": False,
            "checked_at_utc": datetime.now(timezone.utc).isoformat()}


def _certificate(config_path, certificate_file, certificate_sha256):
    config_path, certificate_file = Path(config_path).resolve(), Path(certificate_file).resolve()
    _require(isinstance(certificate_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", certificate_sha256)
             and sha256(certificate_file) == certificate_sha256, "Continuation file SHA256 differs")
    cert = records.read_json(certificate_file)
    _require(set(cert) == CERTIFICATE_KEYS and cert["schema_version"] == 1 and cert["mode"] == MODE,
             "Unsupported first-prepare continuation certificate")
    config = records.read_json(config_path)
    root = Path(config["project_root"]).resolve()
    _require(_inside(root, certificate_file) == certificate_file and Path(cert["project_root"]).resolve() == root,
             "Continuation certificate belongs to another project")
    _ref(root, cert["config_ref"], expected=config_path)
    manifest_path = _inside(root, config["batch_manifest_path"])
    _ref(root, cert["manifest_ref"], expected=manifest_path)
    _require(cert["config_ref"]["sha256"] == ACTUAL_CONFIG_SHA
             and cert["manifest_ref"]["sha256"] == ACTUAL_MANIFEST_SHA
             and config["batch_manifest_sha256"] == ACTUAL_MANIFEST_SHA,
             "Continuation is restricted to the approved active config and manifest")
    _require(config.get("phase2_execution_mode") == "astra_goal" and config.get("live_collection_ready") is True
             and config.get("scene_transition_authorized") is True
             and config["budget"] == {"max_examples": 100, "max_motor_dispatches": 10000,
                 "max_attempts_per_example": 1, "max_judgments_per_example": 3}, "Phase 2 scope changed")
    sources = cert["source_hashes"]
    _require(isinstance(sources, dict) and REQUIRED_SOURCES.issubset(sources), "Accepted source hashes are incomplete")
    for relative, digest in sources.items():
        source = _inside(CODE_ROOT, relative)
        _require(not Path(relative).is_absolute() and source.is_file() and sha256(source) == digest,
                 "Accepted implementation changed: " + str(relative))
    _require(sources["src/pretraining/collection/runtime.py"] == "a741252d979bc79427e765ef2810be36df30821c2124bbd59915c7b7f7b17670"
             and sources["src/data-parser/parser.py"] == "a362128bf6ee8ec91ffb8ab434ae6b3b7de81fe360275adb5a3f234b9ff97407"
             and sources["src/data-parser/parser_v1_0.py"] == "3b45ca996864cc2a57bf9f36bd5d8d95b74e23ec3f64e7600a4ad3aae35870b5",
             "The checked runtime or protected parser changed")
    _require(cert["failed_launcher"] == UNKNOWN_LAUNCHER, "Historical launcher identity/exit must remain explicitly unknown")
    directory = _inside(root, cert["continuation_directory"])
    runtime_dir = _inside(root, config["runtime_directory"])
    _require(directory == runtime_dir / "first-prepare-continuation", "Not the fixed continuation directory")
    original = cert["original_request"]
    _require(set(original) == {"request_id", "body", "body_sha256", "receipt_ref"}
             and original["request_id"] == REQUEST_ID and original["body"] == BODY
             and original["body_sha256"] == BODY_SHA, "Only the original first preparation may continue")
    manifest = records.read_json(manifest_path)
    _require(len(manifest["examples"]) == 100, "The original 100-task manifest changed")
    expected_pins = {config_path, manifest_path, manifest_path.parent / "geometry-source.json"}
    first_path = None
    for item in manifest["examples"]:
        request_path = _inside(root, item["request_path"])
        _require(sha256(request_path) == item["request_sha256"], "A pinned request changed")
        request = records.read_json(request_path)
        spec_path = _ref(root, request["start_configuration"]["environment_spec_ref"])
        spec = records.read_json(spec_path)
        stage = _ref(root, spec["stage"])
        expected_pins.update((request_path, spec_path, stage))
        if item["example_id"] == EXAMPLE_ID:
            first_path = request_path
    actual_pins = [_ref(root, ref) for ref in cert["pinned_files"]]
    _require(len(actual_pins) == 303 and len(set(actual_pins)) == 303
             and set(actual_pins) == expected_pins and first_path is not None, "The exact 303-file pin inventory changed")
    activation = records.read_json(_ref(root, cert["activation_ref"]))
    _require(activation["candidate_files_checked_before_activation"] == 303
             and activation["immutable_files_unchanged_after_config_activation"] == 302
             and activation["materialization_result"]["files_written"] == 303
             and activation["manifest_sha256"] == ACTUAL_MANIFEST_SHA
             and activation["active_config_sha256"] == ACTUAL_CONFIG_SHA
             and set(activation["only_config_changes"]) == {"phase1_handoff_ref", "live_collection_ready", "scene_transition_authorized", "scope"}
             and activation["real_process_scene_or_motor_actions"] == 0,
             "The authorized config activation proof changed")
    _require(cert["release_ref"] == config["phase1_handoff_ref"], "Phase 1 release changed")
    release = records.read_json(_ref(root, cert["release_ref"]))
    _require(cert["baseline_ref"] == release["all1000_data_baseline_ref"], "The complete Phase 1 baseline changed")
    _ref(root, cert["baseline_ref"])
    from .phase2_setup import verify_phase1_data
    verify_phase1_data(config)
    return config, root, runtime_dir, directory, cert, first_path


def _initial_state(worker, cert, request_path):
    root, directory = worker.root, worker.runtime_directory
    _require(not any(directory.rglob("*.pending")), "Pending runtime bytes require inspection")
    refs = {key: _ref(root, cert[key]) for key in (
        "original_transition_ref", "original_runtime_receipt_ref", "launch_spec_ref", "timings_ref",
        "binding_ref", "accounting_ref", "phase_windows_ref")}
    _require(refs["original_transition_ref"] == directory / "scene-transition.json"
             and refs["binding_ref"] == directory / "controller-bindings.json"
             and refs["accounting_ref"] == directory / "batch-accounting.json"
             and refs["phase_windows_ref"] == directory / "phase-windows.json"
             and refs["timings_ref"] == worker.milestone_directory / "timings.jsonl", "Original artifact path differs")
    old = cert["original_worker"]
    _require(set(old) == {"pid", "creation_time", "instance_id", "descriptor_ref"}
             and old["instance_id"] == "74366296271543cda59d4923ebd8f466", "Not the original failed worker instance")
    descriptor_path = _ref(root, old["descriptor_ref"], expected=directory / "current.json")
    descriptor = records.read_json(descriptor_path)
    _require(_identity(descriptor, old) and descriptor["instance_id"] == old["instance_id"]
             and descriptor["config_sha256"] == ACTUAL_CONFIG_SHA
             and descriptor["manifest_sha256"] == ACTUAL_MANIFEST_SHA
             and Path(descriptor["project_root"]).resolve() == root, "Original project descriptor changed")
    receipt_path = _ref(root, cert["original_request"]["receipt_ref"], expected=directory / "receipts" /
                        (hashlib.sha256(REQUEST_ID.encode()).hexdigest() + ".json"))
    receipt = records.read_json(receipt_path)
    _require(receipt.get("schema_version") == 1 and receipt.get("status") == "started"
             and receipt.get("request_id") == REQUEST_ID and receipt.get("instance_id") == old["instance_id"]
             and receipt.get("body") == BODY and receipt.get("body_sha256") == BODY_SHA
             and set(receipt) == {"schema_version", "request_id", "instance_id", "body_sha256", "body", "status", "started_at_utc"},
             "The original preparation receipt is no longer exclusively started")
    for path in (directory / "receipts").glob("*.json"):
        _require(path == receipt_path or records.read_json(path).get("status") == "complete",
                 "Another unfinished mutation request exists")
    _require(records.read_json(refs["binding_ref"]) == {CONTROLLER_ID: {"example_id": EXAMPLE_ID, "attempt_id": ATTEMPT_ID}},
             "The existing controller binding differs")
    _require(records.read_json(refs["accounting_ref"]) == {"manifest_sha256": ACTUAL_MANIFEST_SHA, "examples": 0, "motor_dispatches": 0},
             "The failed prepare no longer has zero consumed accounting")
    windows = records.read_json(refs["phase_windows_ref"])
    _require(windows.get("schema_version") == 1 and windows.get("instance_id") == old["instance_id"]
             and windows.get("active") == {} and windows.get("interrupted_previous_windows") == [],
             "A model window already exists")
    _require(not (directory / "scene-state.json").exists(), "A scene was already initialized")
    _require(not any(worker.batch.example(item).exists() for item in worker.batch.items),
             "A Phase 2 example or partial capture already exists")
    phase2_directory = worker.batch.data_root / "phase_2"
    _require(not phase2_directory.exists() or not any(path.is_dir() for path in phase2_directory.iterdir()),
             "An unexpected Phase 2 example or partial capture already exists")
    state = worker.batch.reconcile(check_records=True)
    _require(not state["blockers"] and not state["active_attempts"]
             and all(state["counts"][key] == 0 for key in ("examples", "motor_dispatches", "finalized")),
             "Actual Phase 2 evidence is no longer empty")
    transition = records.read_json(refs["original_transition_ref"])
    request = records.read_json(request_path)
    _require(transition.get("status") == "started" and transition.get("example_id") == EXAMPLE_ID
             and transition.get("scene_changed") is True and transition["request_ref"] == records._reference(request_path)
             and transition["environment_spec_ref"] == request["start_configuration"]["environment_spec_ref"],
             "The unfinished first scene transition changed")
    from .phase2_setup import checked_handoff
    handoff = checked_handoff(worker.config)
    saved = records.read_json(handoff["worker_status_ref"]["path"])
    services = saved["runtime"]["reused_processes"] + saved["runtime"]["owned_processes"]
    old_isaac = next(row for row in services if row["role"] == "isaac_worker_listener")
    api = next(row for row in services if row["role"] == "isaac_api_listener")
    _require(_identity(transition["old_worker"], old_isaac) and _identity(cert["retained_api"], api)
             and cert["retained_api"]["address"] in {"127.0.0.1", "::1"}
             and cert["retained_api"]["port"] == worker.config["simulator"]["api_port"], "Transferred service identities changed")
    failed_runtime = records.read_json(refs["original_runtime_receipt_ref"])
    failed_dir = directory / old["instance_id"] / "setup" / EXAMPLE_ID / "runtime"
    _require(refs["original_runtime_receipt_ref"] == failed_dir / "isaac-processes.json"
             and refs["launch_spec_ref"] == failed_dir / "launch-isaac-worker.json"
             and failed_runtime.get("ready") is False and failed_runtime.get("owned_processes") == []
             and failed_runtime.get("api_replacement_allowed") is False
             and len(failed_runtime["reused_processes"]) == 1
             and _identity(failed_runtime["reused_processes"][0], api)
             and "exited before its process identity could be saved" in failed_runtime.get("error", "")
             and not Path(failed_runtime["preflight_report"]).exists(), "Original failed runtime evidence differs")
    launch_spec = records.read_json(refs["launch_spec_ref"])
    spec = records.read_json(_ref(root, transition["environment_spec_ref"]))
    simulator = worker.config["simulator"]
    _require(Path(launch_spec["script"]).resolve() == Path(simulator["worker_script"]).resolve()
             and Path(launch_spec["isaac_root"]).resolve() == Path(simulator["isaac_root"]).resolve()
             and Path(launch_spec["api_project"]).resolve() == Path(simulator["api_project"]).resolve()
             and Path(launch_spec["stage"]).resolve() == Path(spec["stage"]["path"]).resolve()
             and launch_spec["robot_prim"] == spec["robot_prim"]
             and launch_spec["cameras"] == [f"{name}={spec['cameras'][name]['prim_path']}" for name in ("front", "wrist")],
             "The original launch specification differs from the pinned scene")
    _require(set(cert["log_refs"]) == {"stdout", "stderr"}, "Original launcher log references are incomplete")
    for kind, reference in cert["log_refs"].items():
        path = _ref(root, reference, expected=failed_dir / ("isaac-worker." + kind + ".log"))
        _require(path.stat().st_size == 0, "The original empty launcher log changed")
    _require(not (failed_dir / "isaac-worker-launcher.json").exists()
             and not (failed_dir / "isaac-worker-launch-diagnostic.json").exists()
             and not (failed_dir / "launch-isaac-worker-diagnostic.json").exists(), "Historical launcher identity is not unknown")
    timings = [json.loads(line) for line in refs["timings_ref"].read_text(encoding="utf-8").splitlines() if line.strip()]
    matching = [row for row in timings if row.get("request_id") == REQUEST_ID]
    _require(len(matching) == 2 and {row["timing_id"] for row in matching} == set(cert["error_timing_ids"])
             and {row["phase"] for row in matching} == {"setup", "preparation"}
             and all(row["status"] == "error" and row["instance_id"] == old["instance_id"]
                     and row["example_id"] == EXAMPLE_ID and row["controller_id"] == CONTROLLER_ID for row in matching),
             "Original setup/preparation ERROR timings changed")
    return transition, receipt_path, receipt, launch_spec


def _archive(worker, certificate_file, cert, directory):
    """Copy original bytes first; a partial archive itself forbids another attempt."""
    directory.mkdir(exist_ok=False)
    archive = directory / "archive"
    archive.mkdir()
    paths = {Path(certificate_file).resolve()}
    def visit(value):
        if isinstance(value, dict):
            if set(value) == {"path", "sha256"}:
                paths.add(_ref(worker.root, value))
            else:
                for child in value.values():
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    visit(cert)
    paths.update(path for path in (worker.runtime_directory / cert["original_worker"]["instance_id"]).rglob("*") if path.is_file())
    paths.update((worker.runtime_directory / "receipts").glob("*.json"))
    paths.update(_inside(CODE_ROOT, relative) for relative in cert["source_hashes"])
    entries = []
    for number, path in enumerate(sorted(paths, key=str)):
        content = path.read_bytes()
        target = archive / (f"{number:04d}-" + path.name)
        with target.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        entries.append({"original_path": str(path), "original_sha256": hashlib.sha256(content).hexdigest(),
                        "archive_ref": records._reference(target)})
    index_ref = _new(directory / "archive-index.json", {"schema_version": 1, "files": entries})
    transition = next(row["archive_ref"] for row in entries if Path(row["original_path"]) == worker.runtime_directory / "scene-transition.json")
    return index_ref, transition


def _certificate_references(value):
    if isinstance(value, dict):
        if set(value) == {"path", "sha256"}:
            yield value
        else:
            for child in value.values():
                yield from _certificate_references(child)
    elif isinstance(value, list):
        for child in value:
            yield from _certificate_references(child)


def _prepared_check(worker, prepared):
    example, attempt = Path(prepared["example"]), Path(prepared["attempt"])
    _require(example.resolve() == worker.batch.example(EXAMPLE_ID) and attempt.resolve() == example.resolve() / "raw" / ATTEMPT_ID
             and Path(prepared["input"]).resolve() == attempt.resolve() / "input.json", "Prepared capture path differs")
    check = worker.records.check_example(example)
    _require(check["valid"] is True and check["finalized"] is False and check["judging_turns"] == 0
             and len(check["attempts"]) == 1 and check["attempts"][0]["attempt_id"] == ATTEMPT_ID
             and check["attempts"][0].get("incomplete_capture") is not True
             and check["attempts"][0]["action_count"] == 0 and check["attempts"][0]["active"] is True,
             "The captured first attempt is incomplete or already contains actions/judgment")
    _require(not (attempt / "goal-clock.json").exists() and not worker.windows, "No controller clock/window may start during prepare")
    return check


def verify_completed(config_path, certificate_file, certificate_sha256):
    """Verify saved completion only. Never opens a collector or adopts its attempt."""
    config, root, runtime_dir, directory, cert, request_path = _certificate(config_path, certificate_file, certificate_sha256)
    _require(not any(directory.rglob("*.pending")), "Continuation has pending bytes")
    marker = records.read_json(directory / "started.json")
    completed = records.read_json(directory / "completed.json")
    _require(marker["certificate_ref"] == records._reference(Path(certificate_file).resolve())
             and marker["schema_version"] == 1 and marker["status"] == "started" and marker["mode"] == MODE
             and marker["request_id"] == REQUEST_ID and marker["example_id"] == EXAMPLE_ID
             and marker["controller_id"] == CONTROLLER_ID and marker["attempt_id"] == ATTEMPT_ID
             and marker["request_ref"] == records._reference(request_path)
             and marker["original_receipt_ref"] == cert["original_request"]["receipt_ref"]
             and marker["original_transition_ref"] == cert["original_transition_ref"]
             and marker["source_hashes"] == cert["source_hashes"] and marker["failed_launcher"] == UNKNOWN_LAUNCHER
             and marker["retained_api"] == cert["retained_api"]
             and Path(marker["continuation_directory"]).resolve() == directory
             and Path(marker["scene_evidence_directory"]).resolve() == directory / "scene"
             and completed["schema_version"] == 1 and completed["status"] == "complete" and completed["mode"] == MODE
             and completed["continuation_ref"] == records._reference(directory / "started.json")
             and completed["new_worker"] == marker["new_worker"], "Continuation completion identity differs")
    index = records.read_json(_ref(root, marker["archive_index_ref"], expected=directory / "archive-index.json"))
    _require(index["schema_version"] == 1, "Original archive has an unsupported schema")
    expected = {Path(certificate_file).resolve(): certificate_sha256}
    for reference in _certificate_references(cert):
        path = _inside(root, reference["path"])
        _require(path not in expected or expected[path] == reference["sha256"], "Certificate has conflicting original hashes")
        expected[path] = reference["sha256"]
    for relative, digest in cert["source_hashes"].items():
        expected[_inside(CODE_ROOT, relative)] = digest
    archived = {}
    for row in index["files"]:
        original_path = Path(row["original_path"]).resolve()
        _require(original_path not in archived, "Original archive contains a duplicate source path")
        _require(_ref(root, row["archive_ref"]).is_relative_to(directory / "archive")
                 and row["archive_ref"]["sha256"] == row["original_sha256"], "An original archive changed")
        if original_path in expected:
            _require(row["original_sha256"] == expected[original_path], "Archived original differs from the pinned certificate")
        else:
            _require(original_path.is_relative_to(root) and sha256(original_path) == row["original_sha256"],
                     "An extra archived original differs from its preserved source")
        archived[original_path] = row["archive_ref"]
    _require(set(expected).issubset(archived), "The original archive omits a certificate-pinned source")
    _require(marker["archived_transition_ref"] == archived[_inside(root, cert["original_transition_ref"]["path"])],
             "The archived transition is not the original certificate-pinned transition")
    prepared = completed["prepared"]
    example_path = _inside(root, config["data_root"]) / "phase_2" / EXAMPLE_ID
    attempt_path = example_path / "raw" / ATTEMPT_ID
    _require(prepared["example_id"] == EXAMPLE_ID and prepared["attempt_id"] == ATTEMPT_ID
             and prepared["controller_id"] == CONTROLLER_ID
             and Path(prepared["example"]).resolve() == example_path
             and Path(prepared["attempt"]).resolve() == attempt_path
             and Path(prepared["input"]).resolve() == attempt_path / "input.json"
             and completed["request_ref"] == prepared["request_ref"]
             and prepared["request_ref"]["sha256"] == records._reference(request_path)["sha256"]
             and completed["setup_ref"] == prepared["setup_ref"], "Saved preparation identity differs")
    for key, path in {"receipt_ref": _inside(root, cert["original_request"]["receipt_ref"]["path"]),
                      "input_ref": attempt_path / "input.json", "setup_ref": directory / "scene/setup.json",
                      "request_ref": example_path / "request.json", "prepared_check_ref": directory / "prepared-check.json",
                      "accounting_ref": runtime_dir / "batch-accounting.json",
                      "phase_windows_ref": runtime_dir / "phase-windows.json"}.items():
        _ref(root, completed[key], expected=path)
    receipt = records.read_json(completed["receipt_ref"]["path"])
    _require(receipt["status"] == "complete" and receipt["body"] == BODY and receipt["body_sha256"] == BODY_SHA
             and receipt["continuation_ref"] == completed["continuation_ref"]
             and receipt["continued_by_instance_id"] == marker["new_worker"]["instance_id"]
             and receipt["response"]["result"] == completed["prepared"], "Completed original receipt differs")
    check = records.check_example(completed["prepared"]["example"])
    _require(check["valid"] is True, "Saved completed example no longer checks")
    # No runtime/adoption, timer, accounting, active-attempt or descriptor mutation here.
    return {"ok": True, "ready": False, "verification_only": True, "mode": MODE,
            "continuation_ref": completed["continuation_ref"], "completion_ref": records._reference(directory / "completed.json"),
            "prepared": completed["prepared"], "new_worker": completed["new_worker"]}


def continue_first_prepare(worker, certificate_file, certificate_sha256):
    config, root, runtime_dir, directory, cert, request_path = _certificate(
        worker.config_path, certificate_file, certificate_sha256)
    _require(worker.goal_mode and worker.lock is not None and worker.root == root
             and worker.runtime_directory == runtime_dir, "Continuation needs the goal worker's lifetime lock")
    if (directory / "completed.json").exists():
        raise AlreadyCompleted(verify_completed(worker.config_path, certificate_file, certificate_sha256))
    _require(not directory.exists(), "A started/partial continuation cannot be replayed")
    transition, receipt_path, original_receipt, launch_spec = _initial_state(worker, cert, request_path)
    archive_index_ref, archived_transition_ref = _archive(worker, certificate_file, cert, directory)
    # The last operation before this durable one-launch marker is a fresh guard.
    absence = require_absence(worker, cert, launch_spec)
    marker = {"schema_version": 1, "mode": MODE, "status": "started",
        "certificate_ref": records._reference(Path(certificate_file).resolve()),
        "request_ref": records._reference(request_path), "request_id": REQUEST_ID,
        "example_id": EXAMPLE_ID, "attempt_id": ATTEMPT_ID, "controller_id": CONTROLLER_ID,
        "new_worker": {"pid": os.getpid(), "creation_time": worker.creation_time, "instance_id": worker.instance_id},
        "retained_api": cert["retained_api"], "continuation_directory": str(directory),
        "scene_evidence_directory": str(directory / "scene"), "archive_index_ref": archive_index_ref,
        "archived_transition_ref": archived_transition_ref, "original_transition_ref": cert["original_transition_ref"],
        "original_receipt_ref": cert["original_request"]["receipt_ref"], "source_hashes": cert["source_hashes"],
        "failed_launcher": cert["failed_launcher"], "absence_check": absence,
        "started_at_utc": datetime.now(timezone.utc).isoformat()}
    continuation_ref = _new(directory / "started.json", marker)
    from .journal import JournalWriter
    from .timing import PhaseTimer
    from .phase2_setup import SceneSetup
    worker.journal = (worker.journal_factory or JournalWriter)(root, worker.milestone_directory, worker.instance_id)
    worker.timer = (worker.timer_factory or PhaseTimer)(worker.milestone_directory / "timings.jsonl", worker.instance_id)
    worker._preserve_continuation_windows = True
    worker._active_request_id = REQUEST_ID
    worker._request_timings = []
    identifiers = {"example_id": EXAMPLE_ID, "attempt_id": ATTEMPT_ID,
                   "controller_id": CONTROLLER_ID, "request_id": REQUEST_ID}
    request = records.read_json(request_path)
    worker.task_setup = worker.task_setup or SceneSetup(config)
    def capture():
        setup = worker._timed("setup", lambda: worker.task_setup.continue_first_prepare(
            request_path, request, directory / "scene", continuation_ref=continuation_ref,
            archived_transition_ref=archived_transition_ref, original_transition=transition), **identifiers)
        _require(setup.get("ready") is True and setup.get("runtime", {}).get("ready") is True,
                 "Actual continued scene startup is not ready")
        worker.runtime, worker.spec_path = setup["runtime"], Path(setup["environment_spec_path"]).resolve()
        created = worker._timed("saving", lambda: worker.records.create_example(request_path,
            worker.batch.data_root, worker.spec_path, setup["preflight_report"], setup_ref=setup["setup_ref"]), **identifiers)
        started = worker._timed("observation", lambda: worker.records.start_attempt(created["example"], ATTEMPT_ID), **identifiers)
        worker.active_attempt = str(Path(started["attempt"]).resolve())
        return {"example_id": EXAMPLE_ID, "attempt_id": ATTEMPT_ID, "controller_id": CONTROLLER_ID,
                "example": created["example"], "attempt": started["attempt"], "input": started["input"],
                "request_ref": created["request_ref"], "manual_refs": created["manual_refs"],
                "setup_ref": setup["setup_ref"], "execution_policy": request["execution_policy"],
                "task_family": request["task_family"], "object_count": request["object_count"]}
    try:
        prepared = worker._timed("prepare_continuation", lambda: worker._timed("preparation", capture, **identifiers), **identifiers)
        check = _prepared_check(worker, prepared)
        state = worker.batch.reconcile(active_attempt=worker.active_attempt, check_records=True)
        _require(not state["blockers"] and state["counts"]["examples"] == 1
                 and state["counts"]["motor_dispatches"] == 0, "Prepared accounting is not one example/zero motors")
        worker.batch.commit_accounting(state)
        _require(records._reference(worker.batch.bindings_path) == cert["binding_ref"], "Existing controller binding bytes changed")
        check_ref = _new(directory / "prepared-check.json", check)
        worker._save_windows()
        response = {"ok": True, "instance_id": worker.instance_id, "request_id": REQUEST_ID,
                    "result": prepared, "observations": worker._observations(Path(prepared["attempt"])),
                    "timing": {"phases": list(worker._request_timings)}, "continuation_ref": continuation_ref,
                    "original_setup_status": "error", "original_instance_id": original_receipt["instance_id"]}
        receipt = {**original_receipt, "status": "complete", "response": response,
                   "finished_at_utc": datetime.now(timezone.utc).isoformat(), "continuation_ref": continuation_ref,
                   "continued_by_instance_id": worker.instance_id, "original_setup_status": "error"}
        worker._save_receipt(receipt_path, receipt)
        completed = {"schema_version": 1, "mode": MODE, "status": "complete", "continuation_ref": continuation_ref,
            "new_worker": marker["new_worker"], "prepared": prepared, "receipt_ref": records._reference(receipt_path),
            "input_ref": records._reference(Path(prepared["input"])), "setup_ref": prepared["setup_ref"],
            "request_ref": prepared["request_ref"], "prepared_check_ref": check_ref,
            "accounting_ref": records._reference(worker.batch.accounting_path),
            "phase_windows_ref": records._reference(runtime_dir / "phase-windows.json"),
            "finished_at_utc": datetime.now(timezone.utc).isoformat()}
        _new(directory / "completed.json", completed)
        worker._preserve_continuation_windows = False
        return worker.status()
    finally:
        # An actual partial create/capture consumes its slot, even if its saved
        # evidence is incomplete. Never restore the historical zero snapshot.
        present = sum(worker.batch.example(item).exists() for item in worker.batch.items)
        if present:
            try:
                worker.batch.commit_accounting(worker.batch.reconcile(active_attempt=worker.active_attempt))
            except (ValueError, KeyError, TypeError, OSError):
                accounting = dict(worker.batch.accounting)
                accounting["examples"] = max(accounting["examples"], present)
                atomic_json(worker.batch.accounting_path, accounting)
                worker.batch.accounting = accounting
        worker._active_request_id = None
