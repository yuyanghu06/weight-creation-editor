"""Offline proof-based repair of one saved final-stop checkpoint rename failure.

This never repeats a motor or stop control. Its sole HTTP operation is one DELETE
of the exact saved lease token, after an immutable release-attempt marker.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import uuid

from . import records
from .batch import Batch, BatchLock, _replace_pending, atomic_json, sha256


LEASE_NOT_CURRENT = "A current exclusive control lease is required"
KIND = "final_stop_checkpoint_and_lease_only"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _path(root, value):
    value = Path(value)
    return (value if value.is_absolute() else root / value).resolve()


def _hash_body(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _process_identity(pid):
    """Read a local identity; access failure is not proof that a worker stopped."""
    if os.name != "nt":
        path = Path(f"/proc/{int(pid)}/stat")
        try:
            return {"pid": int(pid), "creation_time": path.read_text().split()[21]}
        except FileNotFoundError:
            return None
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if not handle:
        _require(ctypes.get_last_error() == 87, "Cannot prove the old worker process is absent")
        return None
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        _require(kernel.GetProcessTimes(handle, *(ctypes.byref(value) for value in times)),
                 "Cannot inspect the old worker process creation identity")
        return {"pid": int(pid), "creation_time": str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)}
    finally:
        kernel.CloseHandle(handle)


def _archive(path, content):
    if path.exists():
        _require(path.read_bytes() == content, "An immutable recovery archive already differs")
    else:
        records._write_new(path, content)
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(content).hexdigest()}


def _json_lines(content):
    return [json.loads(line) for line in content.splitlines() if line.strip()]


def _baseline(root, data_root, baseline_path):
    baseline = records.read_json(baseline_path)
    _require(baseline.get("schema_version") == 1 and isinstance(baseline.get("files"), list)
             and baseline.get("file_count") == len(baseline["files"]), "Invalid frozen all-data baseline")
    expected = {}
    for row in baseline["files"]:
        path = _path(root, row["path"])
        _require(path.is_relative_to(data_root) and path not in expected, "Baseline contains an outside or repeated file")
        expected[path] = row["sha256"]
    actual = {path.resolve(): sha256(path) for path in data_root.rglob("*") if path.is_file()}
    _require(actual == expected, "Saved data differs from the frozen pre-repair baseline")
    return expected


def _preserved_data(root, data_root, baseline, attempt, *, entire_dataset):
    """Check the narrow data exception list; completed records are never exceptions."""
    old = {_path(root, row["path"]): row["sha256"] for row in baseline["files"]}
    session, pending, events = (attempt / name for name in ("session.json", "session.pending.json", "events.jsonl"))
    for path, digest in old.items():
        if not entire_dataset and not path.is_relative_to(attempt.parent.parent):
            continue
        if path in (session, pending, events):
            continue
        _require(path.is_file() and sha256(path) == digest, "An original saved data file changed during recovery: " + str(path))
    _require(not pending.exists(), "The promoted original pending checkpoint still exists")
    new = {attempt / "execution-recovery.json", attempt / "raw/000026-lease-release.request.json",
           attempt / "raw/000026-lease-release.response.json"}
    if entire_dataset:
        actual = {path.resolve() for path in data_root.rglob("*") if path.is_file()}
        _require(actual == (set(old) - {pending}) | new, "Recovery added or removed data beyond its exact control evidence")
    else:
        actual = {path.resolve() for path in attempt.rglob("*") if path.is_file()}
        expected = {path for path in old if path.is_relative_to(attempt)} - {pending}
        _require(actual == expected | new, "Recovered attempt contains additional or missing evidence files")


def _error_and_prefix(attempt, metadata, current, pending, error, start, prefix):
    """Prove the single known final-control failure from exact saved evidence."""
    from .executor import _calls, _event_call
    from .batch import normalize_step
    events = _json_lines(prefix)
    _require(len(events) == 25 and [event.get("sequence") for event in events] == list(range(1, 26)),
             "Only the exact 25-event final-stop checkpoint case can be repaired")
    _require(all(event.get("example_id") == metadata["example_id"] and event.get("attempt_id") == attempt.name
                 for event in events), "The saved event prefix belongs to another attempt")
    _require(not any(event.get("kind") in ("uncertain", "rejected", "explanation") or event.get("method") == "DELETE"
                     for event in events), "An uncertain, rejected, reasoning or prior release event prevents this repair")
    expected_shapes = [("observation", "captured"), ("observation", "lease_confirmed"),
        ("observation", "captured"), ("observation", "captured"), ("observation", "image_saved"),
        ("observation", "captured"), ("observation", "image_saved"), ("observation", "captured"),
        ("observation", "confirmed"), ("proposal", "proposed"), ("observation", "captured"),
        ("observation", "lease_confirmed"), ("dispatch_started", "unknown"), ("issued", "issued"),
        ("control", "issued"), ("observation", "captured"), ("observation", "lease_confirmed"),
        ("observation", "captured"), ("observation", "captured"), ("observation", "image_saved"),
        ("observation", "captured"), ("observation", "image_saved"), ("observation", "captured"),
        ("observation", "confirmed"), ("control", "issued")]
    _require([(e.get("kind"), e.get("status")) for e in events] == expected_shapes,
             "The saved prefix is not one confirmed movement, complete stop_turn and final stop control")
    request = records.read_json(attempt.parent.parent / "request.json")
    steps = [normalize_step(step) for step in request["steps"]]
    _require(len(steps) == 1 and "tool" in steps[0], "This repair supports exactly one prescribed single-motor step")
    expected = list(_calls(steps))
    issued = [e for e in events if e.get("kind") in ("issued", "control") and e.get("status") == "issued"]
    _require([_event_call(e) for e in issued] == expected and issued[-1]["sequence"] == 25,
             "The original issued program differs from its pinned movement and separate controls")
    changed = {key for key in set(current) | set(pending) if current.get(key) != pending.get(key)}
    _require(changed == {"event_sequence", "active", "known_state"}
             and current.get("event_sequence") == 24 and pending.get("event_sequence") == 25
             and current.get("active") is True and pending.get("active") is False
             and current.get("known_state") is True and pending.get("known_state") is False,
             "The pending checkpoint differs beyond the already-recorded final stop")
    _require(current.get("example_id") == metadata["example_id"] and current.get("attempt_id") == attempt.name
             and isinstance(current.get("lease_id"), str) and current["lease_id"], "The original checkpoint has no exact saved lease")
    observation = current.get("last_observation", {})
    _require(observation.get("status") == "confirmed" and observation.get("turn_id") == 2
             and current.get("turn_id") == 2 and current.get("measured_state_raw_ref") == events[23].get("acquisition_order", [{}])[-1].get("path")
             and all(observation.get(key) == events[23].get(key) for key in
                     ("starting_state_raw_ref", "image_refs", "acquisition_order", "state")),
             "The final stop does not follow its full fresh measured-state/image observation")
    _require(start.get("status") == "started" and start.get("executor") == "python"
             and start.get("executor_ref") == metadata["executor_ref"]
             and error.get("status") == "error" and error.get("executor") == "python"
             and error.get("executor_ref") == metadata["executor_ref"]
             and error.get("example_id") == start.get("example_id") == metadata["example_id"]
             and error.get("attempt_id") == start.get("attempt_id") == attempt.name
             and error.get("request_id") == start.get("request_id")
             and records._verify_reference(error["start_ref"]) == attempt / "execution-start.json",
             "The original Python error/start identity differs")
    message = error.get("error", "")
    _require(isinstance(message, str) and "[WinError 5]" in message and "session.pending.json" in message
             and "session.json" in message, "The original error is not the confirmed Windows final-checkpoint rename failure")
    calls = error.get("calls", [])
    _require(len(calls) == 2, "The original error must retain exactly the two returned calls, without a fabricated final reply")
    for call, event, planned in zip(calls, issued[:2], expected[:2]):
        returned, saved = dict(call["result"]), dict(event)
        returned.pop("observation", None)
        saved.pop("raw_hashes", None)
        _require(call.get("arguments") == planned and returned == saved,
                 "An original returned call differs from its actual saved event")
    parsed = records._parse(attempt)
    _require(parsed.get("action_count") == 3 and parsed.get("has_uncertain_execution") is False
             and not parsed.get("unresolved_dispatch_refs"), "The saved issued movement/control evidence is uncertain or incomplete")
    return events, message


def _timing_proof(content, request_id, example_id, attempt_id, instance_id, original_error):
    selected = [row for row in _json_lines(content) if row.get("request_id") == request_id]
    _require([(row.get("phase"), row.get("status")) for row in selected] ==
             [("movement", "complete"), ("observation", "complete"), ("saving", "error"), ("program_execution", "error")],
             "Original timings do not prove failure only while saving the final stop checkpoint")
    _require(len({row.get("timing_id") for row in selected}) == 4 and all(
        row.get("example_id") == example_id and row.get("attempt_id") == attempt_id
        and row.get("instance_id") == instance_id and row.get("controller_id") is None for row in selected),
        "Original timing identity differs")
    _require(all(row.get("details", {}).get("error") == original_error for row in selected[-2:]),
             "Original saving/program error timings differ from the retained execution error")
    return selected


def _verify_release(attempt, prefix, pending, release, appended):
    token = pending["lease_id"]
    _require(len(appended) == 2 and [e.get("sequence") for e in appended] == [26, 27],
             "Recovery must append only the raw lease reply and one truthful lease-status event")
    first, last = appended
    _require(first.get("kind") == last.get("kind") == "observation"
             and first.get("method") == "DELETE" and first.get("path") == "/v1/lease/" + token
             and last.get("tool") is None and last.get("arguments") == {},
             "Recovery contains an action other than the sole saved-token lease DELETE")
    request_path = records._inside(attempt, first["request_raw_ref"])
    response_path = records._inside(attempt, first["response_raw_ref"])
    _require(request_path.read_bytes() == b"" and release.get("request_ref") == records._reference(request_path)
             and release.get("response_ref") == records._reference(response_path)
             and release.get("curl_returncode") == 0, "The raw lease request/reply or transport confirmation differs")
    data = records.read_json(response_path)
    if release.get("outcome") == "released":
        _require(release.get("http_status") == 200 and isinstance(data, dict)
                 and set(data) == {"released"} and data["released"] is True
                 and first.get("status") == "captured" and last.get("status") == "lease_released",
                 "The lease release is not confirmed by its exact actual HTTP reply")
    else:
        _require(release.get("outcome") == "saved_token_not_current" and release.get("http_status") == 409
                 and data == {"detail": LEASE_NOT_CURRENT} and first.get("status") == "uncertain"
                 and last.get("status") == "lease_not_current" and last.get("http_status") == 409,
                 "An expired/not-current token requires the exact pinned HTTP409 contract, not a guessed release")
    _require(not any(e.get("kind") in ("issued", "control", "dispatch_started", "uncertain", "rejected") for e in appended),
             "Recovery must not add a movement, control or uncertain motor event")
    session = records.read_json(attempt / "session.json")
    expected = {**pending, "event_sequence": 27, "lease_id": None, "lease_expires_at": 0}
    if release["outcome"] == "saved_token_not_current":
        expected["lease_release_status"] = "saved_token_not_current"
    _require(session == expected, "The repaired checkpoint differs beyond exact pending promotion and proven lease status")
    events_bytes = (attempt / "events.jsonl").read_bytes()
    _require(events_bytes.startswith(prefix) and _json_lines(events_bytes[len(prefix):]) == appended,
             "Original event bytes changed or unexpected events were appended")


def verify_recovery(attempt: Path, metadata: dict) -> dict:
    """Read-only certificate verifier used by normal execution/final-record checks."""
    recovery_path = attempt / "execution-recovery.json"
    recovery = records.read_json(recovery_path)
    _require(recovery.get("schema_version") == 1 and recovery.get("kind") == KIND
             and recovery.get("executor") == "python" and recovery.get("example_id") == metadata["example_id"]
             and recovery.get("attempt_id") == attempt.name and recovery.get("executor_ref") == metadata["executor_ref"],
             "Recovery pointer has another identity or executor")
    certificate_path = records._verify_reference(recovery["certificate_ref"])
    certificate = records.read_json(certificate_path)
    archives = certificate["archives"]
    for reference in archives.values():
        path = records._verify_reference(reference)
        _require(path.parent == certificate_path.parent, "Recovery archive leaves its certificate directory")
    config = records.read_json(archives["config.json"]["path"])
    root = Path(config["project_root"]).resolve()
    expected_dir = _path(root, config["runtime_directory"]) / "stop-checkpoint-recovery" / hashlib.sha256(recovery["original_request_id"].encode()).hexdigest()
    _require(certificate_path == expected_dir / "certificate.json"
             and attempt == _path(root, config["data_root"]) / "phase_1" / metadata["example_id"] / "raw" / attempt.name,
             "Recovery certificate/runtime or attempt path differs")
    _require(certificate.get("schema_version") == 1 and certificate.get("kind") == KIND
             and certificate.get("example_id") == metadata["example_id"] and certificate.get("attempt_id") == attempt.name
             and certificate.get("original_request_id") == recovery["original_request_id"]
             and certificate.get("original_instance_id") == recovery["original_instance_id"],
             "Recovery certificate identity differs")
    guards = certificate["guard_arguments"]
    _require(archives["config.json"]["sha256"] == guards["expected_config_sha256"]
             and archives["manifest.json"]["sha256"] == guards["expected_manifest_sha256"]
             and config["batch_manifest_sha256"] == guards["expected_manifest_sha256"]
             and archives["session-before.json"]["sha256"] == guards["expected_session_sha256"]
             and archives["session-pending.json"]["sha256"] == guards["expected_pending_sha256"]
             and certificate.get("expected_counts") == guards["expected_counts"],
             "Certificate guard hashes, pinned manifest or counters differ from the archived proof")
    descriptor = records.read_json(archives["descriptor.json"]["path"])
    _require(descriptor.get("schema_version") == 1
             and descriptor.get("pid") == guards["expected_pid"]
             and descriptor.get("creation_time") == guards["expected_creation_time"]
             and descriptor.get("instance_id") == guards["instance_id"] == recovery["original_instance_id"]
             and descriptor.get("config_sha256") == guards["expected_config_sha256"]
             and descriptor.get("manifest_sha256") == guards["expected_manifest_sha256"]
             and _path(root, descriptor["project_root"]) == root
             and _path(root, descriptor["config_path"]) == _path(root, guards["config_path"])
             and guards.get("request_id") == recovery["original_request_id"]
             and guards.get("example_id") == metadata["example_id"] and guards.get("attempt_id") == attempt.name
             and archives["provenance.json"]["sha256"] == metadata["executor_ref"]["sha256"]
             and archives["request.json"]["sha256"] == metadata["request_ref"]["sha256"],
             "Archived worker identity, guard identity or original request/provenance bindings differ")
    original_receipt = records.read_json(archives["original-started-receipt.json"]["path"])
    body = {"schema_version": 1, "request_id": recovery["original_request_id"], "actor": "instructor",
            "operation": "execute_phase1", "arguments": {"example_id": metadata["example_id"], "attempt_id": attempt.name}}
    _require(original_receipt.get("status") == "started" and original_receipt.get("body") == body
             and original_receipt.get("instance_id") == recovery["original_instance_id"]
             and original_receipt.get("body_sha256") == guards["body_sha256"] == _hash_body(body),
             "The archived original started request/body proof differs")
    original_sources = {name: archives["original-" + name]["sha256"]
                        for name in ("executor.py", "worker.py", "records.py", "batch.py")}
    _require(original_sources == guards["expected_implementation_sha256"],
             "Captured original executor implementation hashes differ from the explicit proof")
    provenance = records._verify_executor(attempt.parent.parent, metadata)
    _require({Path(ref["path"]).name: ref["sha256"] for ref in provenance["implementation_refs"]} == original_sources,
             "The affected original implementation provenance differs from the certificate")
    api_sources = []
    for name, digest in guards["expected_api_source_sha256"].items():
        source = Path(name).resolve()
        _require(source.is_relative_to(Path(config["simulator"]["api_project"]).resolve())
                 and archives["lease-api-" + source.name]["sha256"] == digest,
                 "The pinned lease API semantics source differs from its captured proof")
        api_sources.append(Path(archives["lease-api-" + source.name]["path"]).read_bytes())
    _require(api_sources and any(LEASE_NOT_CURRENT.encode() in content for content in api_sources),
             "The recovery lacks the exact pinned lease-not-current contract")
    _require(all(name in archives for name in ("recovery-implementation.py", "recovery-records.py",
             "recovery-executor.py", "robot-session.py", "robot-transport.py")),
             "Captured repair implementation provenance is incomplete")
    error_path = records._verify_reference(recovery["original_execution_ref"])
    _require(error_path == attempt / "execution-result.json"
             and error_path.read_bytes() == Path(archives["execution-error.json"]["path"]).read_bytes()
             and (attempt / "execution-start.json").read_bytes() == Path(archives["execution-start.json"]["path"]).read_bytes(),
             "The original execution error/start bytes were rewritten")
    current = records.read_json(archives["session-before.json"]["path"])
    pending = records.read_json(archives["session-pending.json"]["path"])
    prefix = Path(archives["events-prefix.jsonl"]["path"]).read_bytes()
    error, start = records.read_json(error_path), records.read_json(attempt / "execution-start.json")
    _require(start.get("instance_id") == recovery["original_instance_id"]
             and certificate.get("original_operation_status") == "error"
             and certificate.get("original_error") == error.get("error"),
             "The retained original execution must remain the same failed operation")
    _, message = _error_and_prefix(attempt, metadata, current, pending, error, start, prefix)
    timing_prefix = Path(archives["timings-original.jsonl"]["path"]).read_bytes()
    _timing_proof(timing_prefix, recovery["original_request_id"], metadata["example_id"], attempt.name,
                  recovery["original_instance_id"], message)
    timing_path = _path(root, config["milestone_directory"]) / "timings.jsonl"
    _require(timing_path.read_bytes().startswith(timing_prefix), "Original program ERROR timings were changed")
    repair_timing = certificate["control_recovery_timing"]
    _require(repair_timing.get("phase") == "control_recovery" and repair_timing.get("status") == "complete"
             and repair_timing.get("controller_id") is None and repair_timing.get("instance_id") == certificate["repair_instance_id"]
             and repair_timing.get("details", {}).get("repair_pid") == certificate.get("repair_pid")
             and repair_timing.get("details", {}).get("repair_creation_time") == certificate.get("repair_creation_time")
             and [row for row in _json_lines(timing_path.read_bytes()) if row.get("timing_id") == repair_timing.get("timing_id")] == [repair_timing],
             "The separate actual Python control-recovery timing is missing or changed")
    _require(certificate["pending_promotion_sha256"] == archives["session-pending.json"]["sha256"]
             and not (attempt / "session.pending.json").exists(), "The exact pending checkpoint promotion is not proven")
    _verify_release(attempt, prefix, pending, certificate["release"], certificate["appended_events"])
    _require(certificate["final_session_ref"] == records._reference(attempt / "session.json"),
             "The repaired final checkpoint bytes changed")
    release_marker = records.read_json(archives["release-attempt.json"]["path"])
    _require(release_marker.get("method") == "DELETE" and release_marker.get("path") == "/v1/lease/" + pending["lease_id"]
             and release_marker.get("original_request_id") == recovery["original_request_id"]
             and release_marker.get("repair_instance_id") == certificate["repair_instance_id"]
             and certificate["repair_instance_id"] != recovery["original_instance_id"]
             and type(certificate.get("repair_pid")) is int and certificate["repair_pid"] > 0
             and release_marker.get("repair_pid") == certificate["repair_pid"]
             and release_marker.get("repair_creation_time") == certificate.get("repair_creation_time"),
             "The sole durable saved-token release-attempt marker differs")
    _preserved_data(root, _path(root, config["data_root"]), records.read_json(archives["baseline.json"]["path"]),
                    attempt, entire_dataset=False)
    return certificate


def recover_stop_checkpoint(config_path, *, request_id, example_id, attempt_id, instance_id, body_sha256,
        expected_pid, expected_creation_time, expected_config_sha256, expected_manifest_sha256,
        expected_session_sha256, expected_pending_sha256, expected_counts, baseline_path,
        expected_implementation_sha256, expected_api_source_sha256):
    """Perform the one approved offline checkpoint/lease repair, never replaying actions."""
    for value in (request_id, example_id, attempt_id, instance_id):
        records._id(value)
    config_path = Path(config_path).resolve()
    _require(sha256(config_path) == expected_config_sha256, "Pinned configuration hash differs")
    config = records.read_json(config_path)
    _require(config.get("phase1_execution_mode") == "python_pinned"
             and config.get("batch_manifest_sha256") == expected_manifest_sha256, "Wrong execution mode or pinned manifest")
    root = Path(config["project_root"]).resolve()
    runtime, milestone = _path(root, config["runtime_directory"]), _path(root, config["milestone_directory"])
    _require(runtime.is_relative_to(root / "milestones") and milestone.is_relative_to(root / "milestones"),
             "Recovery paths must remain in the project milestone folders")
    baseline_path = _path(root, baseline_path)
    archive = runtime / "stop-checkpoint-recovery" / hashlib.sha256(request_id.encode()).hexdigest()
    certificate_path = archive / "certificate.json"
    release_marker_path = archive / "release-attempt.json"
    receipt_path = runtime / "receipts" / (hashlib.sha256(request_id.encode()).hexdigest() + ".json")
    guard_arguments = {"config_path": str(config_path), "request_id": request_id, "example_id": example_id, "attempt_id": attempt_id,
        "instance_id": instance_id, "body_sha256": body_sha256, "expected_pid": expected_pid,
        "expected_creation_time": expected_creation_time, "expected_config_sha256": expected_config_sha256,
        "expected_manifest_sha256": expected_manifest_sha256, "expected_session_sha256": expected_session_sha256,
        "expected_pending_sha256": expected_pending_sha256, "expected_counts": expected_counts,
        "baseline_path": str(baseline_path), "expected_implementation_sha256": expected_implementation_sha256,
        "expected_api_source_sha256": expected_api_source_sha256}
    lock = BatchLock(runtime / "batch.lock")
    try:
        _require(_process_identity(expected_pid) is None, "The original worker PID is still live or reused; keep collection stopped")
        batch = Batch(config, runtime)
        example = batch.example(example_id)
        attempt = example / "raw" / attempt_id
        _, metadata, spec = records._load_example(example)
        if certificate_path.exists():
            certificate = verify_recovery(attempt, metadata)
            _require(certificate.get("guard_arguments") == guard_arguments, "Completed recovery guard arguments differ")
            receipt = records.read_json(receipt_path)
            original_receipt = records.read_json(certificate["archives"]["original-started-receipt.json"]["path"])
            _require(receipt.get("status") == "complete" and receipt.get("response", {}).get("ok") is False
                     and all(receipt.get(key) == original_receipt.get(key) for key in
                             ("schema_version", "request_id", "instance_id", "body", "body_sha256", "started_at_utc"))
                     and receipt["response"].get("original_operation_status") == "error"
                     and receipt["response"].get("recovery_ref") == records._reference(attempt / "execution-recovery.json")
                     and receipt["response"].get("timing") == {"phases": certificate["original_timings"]},
                     "A partially completed repair cannot be automatically resumed")
            return {"recovery_ref": records._reference(attempt / "execution-recovery.json"),
                    "certificate_ref": records._reference(certificate_path), "read_only_repeat": True,
                    "original_operation_status": "error", "release": certificate["release"]}
        _require(not release_marker_path.exists() and not release_marker_path.with_suffix(".json.pending").exists(),
                 "A prior release attempt has no completed certificate; no second DELETE is allowed")
        _baseline(root, _path(root, config["data_root"]), baseline_path)
        _require(not (example / "final").exists() and not records._judgments(example)
                 and [p.name for p in (example / "raw").iterdir() if p.is_dir()] == [attempt_id],
                 "An existing judgment/finalization or another attempt prevents this repair")
        _require(sha256(attempt / "session.json") == expected_session_sha256
                 and sha256(attempt / "session.pending.json") == expected_pending_sha256,
                 "Current or pending checkpoint bytes differ from the explicit held hashes")
        descriptor = records.read_json(runtime / "current.json")
        _require(descriptor.get("schema_version") == 1 and descriptor.get("status") in ("ready", "stopped")
                 and descriptor.get("instance_id") == instance_id and descriptor.get("pid") == expected_pid
                 and descriptor.get("creation_time") == expected_creation_time
                 and descriptor.get("config_sha256") == expected_config_sha256
                 and descriptor.get("manifest_sha256") == expected_manifest_sha256
                 and _path(root, descriptor["config_path"]) == config_path
                 and _path(root, descriptor["project_root"]) == root,
                 "Original worker/config/process descriptor identity differs")
        windows = records.read_json(runtime / "phase-windows.json")
        _require(windows.get("instance_id") == instance_id and not windows.get("active")
                 and not windows.get("interrupted_previous_windows"), "An external model phase is still open or interrupted")
        body = {"schema_version": 1, "request_id": request_id, "actor": "instructor", "operation": "execute_phase1",
                "arguments": {"example_id": example_id, "attempt_id": attempt_id}}
        receipt = records.read_json(receipt_path)
        _require(receipt.get("schema_version") == 1 and receipt.get("status") == "started"
                 and receipt.get("instance_id") == instance_id and receipt.get("request_id") == request_id
                 and receipt.get("body") == body and receipt.get("body_sha256") == body_sha256 == _hash_body(body),
                 "Only the exact original started Python execution request can be certified")
        _require(all(path == receipt_path or records.read_json(path).get("status") == "complete"
                     for path in (runtime / "receipts").glob("*.json")), "Another unfinished request remains")
        current = records.read_json(attempt / "session.json")
        pending = records.read_json(attempt / "session.pending.json")
        error = records.read_json(attempt / "execution-result.json")
        start = records.read_json(attempt / "execution-start.json")
        prefix = (attempt / "events.jsonl").read_bytes()
        records._verify_input(attempt, metadata)
        _, original_error = _error_and_prefix(attempt, metadata, current, pending, error, start, prefix)
        _require(start.get("instance_id") == instance_id and start.get("request_id") == request_id,
                 "The original execution-start marker has a different request or worker")
        original_timings_bytes = (milestone / "timings.jsonl").read_bytes()
        original_timings = _timing_proof(original_timings_bytes, request_id, example_id, attempt_id, instance_id, original_error)
        provenance = records._verify_executor(example, metadata)
        implementation = {Path(ref["path"]).name: ref["sha256"] for ref in provenance["implementation_refs"]}
        _require(implementation == expected_implementation_sha256, "The explicitly pinned original executor sources differ")
        count_keys = {"examples", "motor_dispatches", "motor_joint_actions", "finalized", "successful"}
        _require(set(expected_counts) == count_keys and all(type(v) is int and v >= 0 for v in expected_counts.values()),
                 "All five explicit held counters are required")
        state = batch.reconcile(active_attempt=str(attempt.resolve()), check_records=True)
        allowed_blockers = {f"Interrupted or mismatched checkpoint: {example_id}/{attempt_id}",
            f"Saved record check failed for {example_id}: Attempt checkpoint does not match its saved event order"}
        _require(state["counts"] == expected_counts and set(state["blockers"]) == allowed_blockers
                 and state["active_attempts"] == [str(attempt.resolve())]
                 and [entry["example_id"] for entry in state["examples"] if not entry["finalized"]] == [example_id],
                 "Actual counts, attempts or blockers differ from the single proven checkpoint failure")
        durable = records.read_json(runtime / "batch-accounting.json")
        _require(durable.get("manifest_sha256") == expected_manifest_sha256 and all(
            type(durable.get(k)) is int and 0 <= durable[k] <= expected_counts[k] for k in ("examples", "motor_dispatches")),
            "Durable accounting may lag confirmed raw dispatches but must never exceed or replenish them")
        _require(expected_api_source_sha256 and isinstance(expected_api_source_sha256, dict), "Pinned actual lease API source hashes are required")
        api_sources = {}
        for name, digest in expected_api_source_sha256.items():
            path = Path(name).resolve()
            _require(path.is_relative_to(Path(config["simulator"]["api_project"]).resolve()) and sha256(path) == digest,
                     "Pinned actual external lease API source differs")
            _require(path.name not in api_sources, "Pinned lease API sources must have distinct archive names")
            api_sources[path.name] = path
        _require(any(LEASE_NOT_CURRENT.encode() in p.read_bytes() for p in api_sources.values()),
                 "Pinned lease API source does not establish the exact not-current response")
        archives = {}
        sources = {"config.json": config_path, "descriptor.json": runtime / "current.json",
            "manifest.json": batch.manifest_path, "accounting-before.json": runtime / "batch-accounting.json",
            "phase-windows.json": runtime / "phase-windows.json", "baseline.json": baseline_path,
            "original-started-receipt.json": receipt_path, "session-before.json": attempt / "session.json",
            "session-pending.json": attempt / "session.pending.json", "events-prefix.jsonl": attempt / "events.jsonl",
            "execution-start.json": attempt / "execution-start.json", "execution-error.json": attempt / "execution-result.json",
            "timings-original.jsonl": milestone / "timings.jsonl", "request.json": example / "request.json",
            "provenance.json": Path(metadata["executor_ref"]["path"]),
            "recovery-implementation.py": Path(__file__), "recovery-records.py": Path(records.__file__),
            "recovery-executor.py": Path(__file__).with_name("executor.py"),
            "robot-session.py": records.PROJECT_ROOT / "src/tools/_session.py",
            "robot-transport.py": records.PROJECT_ROOT / "src/tools/_transport.py"}
        for ref in provenance["implementation_refs"]:
            sources["original-" + Path(ref["path"]).name] = Path(ref["path"])
        for name, path in api_sources.items():
            sources["lease-api-" + name] = path
        for name, path in sources.items():
            archives[name] = _archive(archive / name, path.read_bytes())
        # Repeat the decisive read-only guards immediately before the only state changes.
        _baseline(root, _path(root, config["data_root"]), baseline_path)
        _require(_process_identity(expected_pid) is None and sha256(config_path) == expected_config_sha256
                 and sha256(attempt / "session.json") == expected_session_sha256
                 and sha256(attempt / "session.pending.json") == expected_pending_sha256,
                 "Held process, config or checkpoint changed during archiving")
        from .timing import PhaseTimer
        from .worker import _creation_time
        repair_instance = "control-recovery-" + uuid.uuid4().hex
        timer = PhaseTimer(milestone / "timings.jsonl", repair_instance)
        timing_id = timer.start("control_recovery", example_id=example_id, attempt_id=attempt_id, request_id=request_id)
        try:
            _replace_pending(attempt / "session.pending.json", attempt / "session.json")
            _require(sha256(attempt / "session.json") == expected_pending_sha256, "Pending checkpoint was not promoted byte-for-byte")
            marker = {"schema_version": 1, "kind": KIND, "original_request_id": request_id,
                "repair_instance_id": repair_instance, "repair_pid": os.getpid(), "repair_creation_time": _creation_time(),
                "method": "DELETE", "path": "/v1/lease/" + pending["lease_id"],
                "started_at_utc": datetime.now(timezone.utc).isoformat()}
            atomic_json(release_marker_path, marker)
            archives["release-attempt.json"] = records._reference(release_marker_path)
            _, session = records._load_attempt(attempt)
            from tools import TransportError
            try:
                reply, refs = session._read_request("DELETE", marker["path"], None, "lease-release")
                _require(reply.http_status == 200 and reply.curl_returncode == 0 and isinstance(reply.data, dict)
                         and set(reply.data) == {"released"} and reply.data["released"] is True,
                         "The lease API did not confirm exact saved-token release")
                outcome = "released"
                session.state.update(lease_id=None, lease_expires_at=0)
                session._emit("observation", "lease_released")
            except TransportError as failure:
                reply = failure.reply
                _require(reply.http_status == 409 and reply.curl_returncode == 0
                         and reply.data == {"detail": LEASE_NOT_CURRENT},
                         "Lease reply is lost, different or uncertain; never automatically repeat DELETE")
                first = records._events(attempt)[25]
                refs = {key: first[key] for key in ("request_raw_ref", "response_raw_ref")}
                outcome = "saved_token_not_current"
                session.state.update(lease_id=None, lease_expires_at=0, lease_release_status=outcome)
                session._emit("observation", "lease_not_current", http_status=409)
            release = {"outcome": outcome, "http_status": reply.http_status, "curl_returncode": reply.curl_returncode,
                "request_ref": records._reference(records._inside(attempt, refs["request_raw_ref"])),
                "response_ref": records._reference(records._inside(attempt, refs["response_raw_ref"]))}
            appended = records._events(attempt)[25:]
            _verify_release(attempt, prefix, pending, release, appended)
            timing = timer.finish(timing_id, status="complete", details={"original_program_status": "error",
                "release_outcome": outcome, "repair_pid": marker["repair_pid"],
                "repair_creation_time": marker["repair_creation_time"]})
        except BaseException as failure:
            if timing_id in timer._active:
                timer.finish(timing_id, status="error", details={"error": str(failure), "original_program_status": "error"})
            raise
        certificate = {"schema_version": 1, "kind": KIND, "example_id": example_id, "attempt_id": attempt_id,
            "original_request_id": request_id, "original_instance_id": instance_id,
            "repair_instance_id": repair_instance, "repair_pid": os.getpid(), "repair_creation_time": _creation_time(),
            "guard_arguments": guard_arguments, "archives": archives, "expected_counts": expected_counts,
            "original_operation_status": "error", "original_error": original_error, "original_timings": original_timings,
            "pending_promotion_sha256": expected_pending_sha256, "release": release, "appended_events": appended,
            "final_session_ref": records._reference(attempt / "session.json"), "control_recovery_timing": timing}
        certificate_ref = _archive(certificate_path, records._bytes(certificate))
        recovery = {"schema_version": 1, "kind": KIND, "executor": "python", "example_id": example_id,
            "attempt_id": attempt_id, "executor_ref": metadata["executor_ref"], "original_request_id": request_id,
            "original_instance_id": instance_id, "original_execution_ref": records._reference(attempt / "execution-result.json"),
            "certificate_ref": certificate_ref}
        records._write_new(attempt / "execution-recovery.json", records._bytes(recovery))
        verify_recovery(attempt, metadata)
        _preserved_data(root, _path(root, config["data_root"]), records.read_json(baseline_path), attempt,
                        entire_dataset=True)
        after = batch.reconcile(check_records=True)
        _require(after["counts"] == expected_counts and not after["active_attempts"] and not after["blockers"],
                 "Post-repair raw records or counts are not clear; leave the original receipt blocked")
        batch.commit_accounting(after)
        from .journal import JournalWriter
        recovery_ref = records._reference(attempt / "execution-recovery.json")
        JournalWriter(root, milestone, repair_instance).record_phase({"phase": "control_recovery", "status": "complete",
            "example_id": example_id, "attempt_id": attempt_id, "request_id": request_id, "controller_id": None,
            "details": {"recovery_ref": recovery_ref, "original_operation_status": "error", "counts": after["counts"]}})
        response = {"ok": False, "instance_id": instance_id, "request_id": request_id,
            "error": {"code": "PROGRAM_ERROR_CONTROL_RECOVERED", "message": original_error, "movement_allowed": False},
            "original_operation_status": "error", "recovery_ref": recovery_ref, "timing": {"phases": original_timings}}
        receipt.update(status="complete", response=response, finished_at_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(receipt_path, receipt)
        return {"recovery_ref": recovery_ref, "certificate_ref": certificate_ref, "counts": after["counts"],
                "original_operation_status": "error", "release": release, "control_recovery_seconds": timing["elapsed_seconds"]}
    finally:
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--arguments-json", required=True, help="Explicit reviewed identity/hash/count guard arguments")
    args = parser.parse_args(argv)
    print(json.dumps(recover_stop_checkpoint(args.config, **records.read_json(args.arguments_json)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
