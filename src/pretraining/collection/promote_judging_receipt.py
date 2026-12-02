"""Promote one proven-complete judging/start receipt without repeating its phase.

The instructor must hold all mutations. This command reads the same live worker
and saved evidence, then renames only its already-written complete pending file.
It never calls a mutating RPC, a robot tool, judging or finalization.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from . import records
from .batch import Batch, _replace_pending, sha256


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _path(root, value):
    value = Path(value)
    return (value if value.is_absolute() else root / value).resolve()


def _body_hash(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _process_creation_time(pid):
    """Read the exact local process identity without launching a helper process."""
    if os.name != "nt":
        return Path(f"/proc/{pid}/stat").read_text().split()[21]
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    kernel.GetProcessTimes.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    _require(bool(handle), "The expected live worker process cannot be inspected")
    try:
        values = [wintypes.FILETIME() for _ in range(4)]
        _require(bool(kernel.GetProcessTimes(handle, *(ctypes.byref(value) for value in values))),
                 "The expected worker process creation time cannot be read")
        return str((values[0].dwHighDateTime << 32) | values[0].dwLowDateTime)
    finally:
        kernel.CloseHandle(handle)


def _read_status(descriptor):
    url = descriptor["base_url"]
    parsed = urlsplit(url)
    _require(parsed.scheme == "http" and parsed.hostname == "127.0.0.1"
             and not parsed.username and not parsed.password and not parsed.path
             and not parsed.query and not parsed.fragment
             and parsed.port == descriptor["port"] and descriptor["host"] == "127.0.0.1",
             "The saved worker endpoint must be the exact IPv4 loopback HTTP address")
    opener = build_opener(ProxyHandler({}))
    with opener.open(Request(url + "/status", method="GET"), timeout=30) as response:
        return json.loads(response.read())


def _archive(path, content):
    if path.exists():
        _require(path.read_bytes() == content, "An immutable promotion archive already contains different bytes")
    else:
        records._write_new(path, content)
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(content).hexdigest()}


def _data_baseline(root, config, baseline_path):
    baseline = records.read_json(baseline_path)
    _require(baseline.get("schema_version") == 1 and isinstance(baseline.get("files"), list)
             and baseline.get("file_count") == len(baseline["files"]), "The held data baseline schema/count differs")
    data_root = _path(root, config["data_root"])
    expected = {}
    for item in baseline["files"]:
        path = _path(root, item["path"])
        _require(path.is_relative_to(data_root) and path not in expected, "The held baseline has an outside or repeated data file")
        expected[path] = item["sha256"]
    actual = {path.resolve(): sha256(path) for path in data_root.rglob("*") if path.is_file()}
    _require(actual == expected, "Existing raw/example files differ from the held data baseline")
    return {"file_count": len(actual), "baseline_path": str(baseline_path), "baseline_sha256": sha256(baseline_path)}


def _receipt_pair(started_bytes, complete_bytes, *, request_id, example_id, attempt_id, instance_id, body_sha256):
    started, complete = json.loads(started_bytes), json.loads(complete_bytes)
    body = {"schema_version": 1, "request_id": request_id, "actor": "instructor", "operation": "phase",
            "arguments": {"example_id": example_id, "attempt_id": attempt_id, "phase": "judging", "action": "start"}}
    _require(started.get("schema_version") == 1 and started.get("status") == "started"
             and started.get("instance_id") == instance_id and started.get("request_id") == request_id
             and started.get("body") == body and started.get("body_sha256") == body_sha256 == _body_hash(body),
             "The original receipt is not the exact held instructor judging/start request")
    _require(set(started) == {"schema_version", "request_id", "instance_id", "body_sha256", "body", "status", "started_at_utc"},
             "The original started receipt has unexpected fields")
    immutable = {key: value for key, value in started.items() if key != "status"}
    _require({key: complete.get(key) for key in immutable} == immutable
             and set(complete) == set(started) | {"response", "finished_at_utc"}
             and complete.get("status") == "complete" and isinstance(complete.get("finished_at_utc"), str),
             "The pending receipt differs beyond completion status, finished time and response")
    response = complete["response"]
    _require(response.get("ok") is True and response.get("request_id") == request_id
             and response.get("instance_id") == instance_id and response.get("observations") is None
             and set(response) == {"ok", "instance_id", "request_id", "result", "observations", "timing"},
             "The complete pending response identity or non-motion shape differs")
    return started, complete


def _held_state(config_path, *, request_id, example_id, attempt_id, instance_id, timing_id,
                expected_pid, expected_creation_time, expected_counts, baseline_path, complete, promoted):
    root_config = records.read_json(config_path)
    _require(root_config.get("schema_version") == 1, "Unsupported collection configuration schema")
    root = Path(root_config["project_root"]).resolve()
    runtime = _path(root, root_config["runtime_directory"])
    milestone = _path(root, root_config["milestone_directory"])
    _require(runtime.is_relative_to(root / "milestones") and milestone.is_relative_to(root / "milestones"),
             "The collection runtime and milestone must remain inside the project")
    descriptor_path = runtime / "current.json"
    descriptor = records.read_json(descriptor_path)
    _require(descriptor.get("schema_version") == 1 and descriptor.get("status") == "ready"
             and descriptor.get("instance_id") == instance_id and descriptor.get("pid") == expected_pid
             and descriptor.get("creation_time") == expected_creation_time
             and _path(root, descriptor["project_root"]) == root and _path(root, descriptor["config_path"]) == config_path
             and descriptor.get("config_sha256") == sha256(config_path)
             and descriptor.get("manifest_sha256") == root_config["batch_manifest_sha256"]
             and _process_creation_time(expected_pid) == expected_creation_time,
             "The live descriptor, process creation identity or pinned configuration changed")
    window = {"phase": "judging", "example_id": example_id, "attempt_id": attempt_id,
              "controller_id": None, "timing_id": timing_id, "instance_id": instance_id, "request_id": request_id}
    key = f"judging:{example_id}:{attempt_id}"
    windows_path = runtime / "phase-windows.json"
    windows = records.read_json(windows_path)
    _require(windows.get("schema_version") == 1 and windows.get("instance_id") == instance_id
             and windows.get("active") == {key: window} and not windows.get("interrupted_previous_windows"),
             "The sole saved open phase is not the exact held judging window")
    _require(complete["response"]["result"] == window, "The pending response result differs from the held judging window")
    count_keys = {"examples", "motor_dispatches", "motor_joint_actions", "finalized", "successful"}
    _require(isinstance(expected_counts, dict) and set(expected_counts) == count_keys
             and all(type(value) is int and value >= 0 for value in expected_counts.values()),
             "All five explicit held counts are required")
    live = _read_status(descriptor)
    blocker = "Incomplete mutation receipts: " + request_id
    expected_blockers = [] if promoted else [blocker]
    _require(live.get("ok") is True and live.get("status") == "ready" and live.get("instance_id") == instance_id
             and live.get("pid") == expected_pid and live.get("creation_time") == expected_creation_time
             and _path(root, live["project_root"]) == root and live.get("phase_windows") == [window]
             and not live.get("interrupted_phase_windows")
             and live["batch"].get("manifest_sha256") == root_config["batch_manifest_sha256"]
             and live["batch"].get("counts") == expected_counts and not live["batch"].get("active_attempts")
             and live["batch"].get("blockers") == expected_blockers,
             "The live worker is not quiescent at the exact held counts, blocker and judging window")
    started_paths = []
    for path in (runtime / "receipts").glob("*.json"):
        if records.read_json(path).get("status") != "complete":
            started_paths.append(path.name)
    receipt_name = hashlib.sha256(request_id.encode()).hexdigest() + ".json"
    _require(sorted(started_paths) == ([] if promoted else [receipt_name]), "Another incomplete receipt prevents this narrow promotion")
    batch = Batch(root_config, runtime)
    state = batch.reconcile(check_records=True)
    consumed = {name: expected_counts[name] for name in ("examples", "motor_dispatches")}
    accounting_path = runtime / "batch-accounting.json"
    _require(not state["blockers"] and not state["active_attempts"] and state["counts"] == expected_counts
             and state["consumed_counts"] == consumed
             and records.read_json(accounting_path) == {"manifest_sha256": root_config["batch_manifest_sha256"], **consumed}
             and live["batch"].get("consumed_counts") == consumed
             and all(live["batch"].get(name) == state[name] for name in
                     ("remaining_examples", "remaining_motor_dispatches", "completed", "budget", "examples")),
             "Full raw-record checks, live counts and durable accounting do not agree")
    expected_allowed = bool(promoted and state["remaining_motor_dispatches"] > 0 and not state["completed"])
    _require(live.get("movement_allowed") is expected_allowed,
             "The live worker movement-permission flag differs from the single held receipt blocker")
    example = batch.example(example_id)
    checked = records.check_example(example)
    _require(checked.get("finalized") is False and checked.get("judging_turns") == 0
             and checked.get("attempts") and all(not attempt.get("active") for attempt in checked["attempts"])
             and not (example / "final/record.json").exists() and not (example / "final/targets.json").exists(),
             "The affected example already has a judgment/final record or an active attempt")
    attempt = example / "raw" / attempt_id
    saved = records.read_json(attempt / "session.json")
    events = records._events(attempt)
    parsed = records._parse(attempt)
    _require(saved.get("active") is False and not saved.get("lease_id")
             and saved.get("lease_expires_at", 0) == 0 and events
             and events[-1].get("kind") == "observation" and events[-1].get("status") == "lease_released"
             and any(event.get("kind") == "control" and event.get("tool") == "stop_movement"
                     and event.get("status") == "issued" for event in events)
             and parsed.get("has_uncertain_execution") is False and not parsed.get("unresolved_dispatch_refs"),
             "The held movement is not confirmed, ended and lease-released")
    issued_steps = []
    for event in events:
        if event.get("kind") == "issued" and event.get("status") == "issued":
            arguments = deepcopy(event["arguments"])
            issued_steps.append(arguments if event.get("tool") == "motor_group" else {"tool": event["tool"], **arguments})
    _require(issued_steps == batch.item(example_id)["steps"], "The confirmed movements differ from the complete pinned example steps")
    progress_path = milestone / "progress.json"
    progress = records.read_json(progress_path)
    latest = progress.get("latest", {})
    phase_key = f"phase:{example_id}:{attempt_id}:"
    _require(progress.get("schema_version") == 1 and progress.get("instance_id") == instance_id
             and latest.get("phase") == "phase" and latest.get("status") == "complete"
             and latest.get("instance_id") == instance_id and latest.get("request_id") == request_id
             and latest.get("example_id") == example_id and latest.get("attempt_id") == attempt_id
             and latest.get("controller_id") is None and latest.get("details") == {"result": window}
             and progress.get("phases", {}).get(phase_key) == latest,
             "Saved progress does not confirm this exact completed judging/start operation")
    history_path = _path(root, latest["history_receipt"])
    _require(history_path.parent == (root / "milestones/history").resolve()
             and progress.get("history_receipts", []).count("history/" + history_path.name) == 1,
             "The immutable judging/start history reference differs")
    history = history_path.read_text(encoding="utf-8")
    prefix = "- Checks and evidence: "
    evidence = [json.loads(line[len(prefix):]) for line in history.splitlines() if line.startswith(prefix)]
    identity = f"example_id={example_id}, attempt_id={attempt_id}, request_id={request_id}"
    _require(evidence == [{"result": window}] and "# Runtime collection phase: phase" in history
             and instance_id in history and
             f"- Resulting state / acceptance: phase=phase; status=complete; {identity}." in history,
             "Immutable history does not confirm the same non-motion judging/start window")
    timings_path = milestone / "timings.jsonl"
    timings = [json.loads(line) for line in timings_path.read_bytes().splitlines() if line.strip()]
    selected = [item for item in timings if item.get("request_id") == request_id]
    _require([(item.get("phase"), item.get("status")) for item in selected] == [("saving", "complete"), ("journal", "complete")]
             and all(item.get("instance_id") == instance_id and item.get("example_id") == example_id
                     and item.get("attempt_id") == attempt_id for item in selected)
             and complete["response"].get("timing") == {"phases": selected},
             "Pending response timings do not prove that accounting and journal completed exactly once")
    journal = selected[-1].get("details", {})
    _require(journal.get("history_receipt") == str(history_path) and journal.get("progress_path") == str(progress_path)
             and journal.get("phase_count") == progress.get("phase_count"), "Completed journal timing refers to different saved progress/history")
    baseline = _data_baseline(root, root_config, baseline_path)
    paths = [config_path, descriptor_path, batch.manifest_path, windows_path, accounting_path,
             progress_path, history_path, timings_path, baseline_path, attempt / "session.json", attempt / "events.jsonl"]
    hashes = {str(path): sha256(path) for path in paths}
    return {"root": root, "runtime": runtime, "live": live, "window": window,
            "guarded_file_sha256": hashes, "baseline": baseline}


def promote_judging_receipt(config_path, *, request_id, example_id, attempt_id, instance_id, body_sha256,
                            timing_id, expected_pid, expected_creation_time, expected_counts, baseline_path):
    """Promote only the existing complete pending bytes while all mutations are held."""
    for value in (request_id, example_id, attempt_id, instance_id, timing_id):
        records._id(value)
    _require(type(expected_pid) is int and expected_pid > 0 and isinstance(expected_creation_time, str),
             "An explicit expected process ID and creation identity are required")
    config_path, baseline_path = Path(config_path).resolve(), Path(baseline_path).resolve()
    config = records.read_json(config_path)
    root = Path(config["project_root"]).resolve()
    runtime = _path(root, config["runtime_directory"])
    name = hashlib.sha256(request_id.encode()).hexdigest()
    receipt_path = runtime / "receipts" / (name + ".json")
    pending_path = receipt_path.with_name(receipt_path.name + ".pending")
    archive_dir = runtime / "judging-receipt-promotions" / name
    already = not pending_path.exists()
    if already:
        _require((archive_dir / "audit.json").is_file(), "There is no archived narrow promotion to reverify")
        started_bytes = (archive_dir / "original-started-receipt.json").read_bytes()
        complete_bytes = receipt_path.read_bytes()
        _require(complete_bytes == (archive_dir / "complete-pending-receipt.json").read_bytes(),
                 "The existing complete destination differs from its immutable pending archive")
    else:
        started_bytes, complete_bytes = receipt_path.read_bytes(), pending_path.read_bytes()
    _, complete = _receipt_pair(started_bytes, complete_bytes, request_id=request_id, example_id=example_id,
                                attempt_id=attempt_id, instance_id=instance_id, body_sha256=body_sha256)
    arguments = dict(request_id=request_id, example_id=example_id, attempt_id=attempt_id, instance_id=instance_id,
                     timing_id=timing_id, expected_pid=expected_pid, expected_creation_time=expected_creation_time,
                     expected_counts=expected_counts, baseline_path=baseline_path, complete=complete)
    before = _held_state(config_path, **arguments, promoted=already)
    audit_path = archive_dir / "audit.json"
    if already:
        audit = records.read_json(audit_path)
        _require(audit.get("request_id") == request_id and audit.get("body_sha256") == body_sha256
                 and audit.get("instance_id") == instance_id and audit.get("window") == before["window"]
                 and audit.get("expected_counts") == expected_counts and audit.get("baseline") == before["baseline"]
                 and audit.get("guarded_file_sha256") == before["guarded_file_sha256"],
                 "The immutable promotion audit no longer matches the explicitly held state")
        for ref in (audit["original_started_ref"], audit["complete_pending_ref"], audit["baseline_archive_ref"]):
            _require(Path(ref["path"]).parent == archive_dir and sha256(Path(ref["path"])) == ref["sha256"],
                     "An immutable promotion evidence archive changed")
        return {"ok": True, "promoted": True, "already_promoted": True, "request_id": request_id,
                "receipt_path": str(receipt_path), "audit_ref": {"path": str(audit_path), "sha256": sha256(audit_path)}}
    original_ref = _archive(archive_dir / "original-started-receipt.json", started_bytes)
    pending_ref = _archive(archive_dir / "complete-pending-receipt.json", complete_bytes)
    baseline_ref = _archive(archive_dir / "data-baseline.json", baseline_path.read_bytes())
    audit = {"schema_version": 1, "operation": "promote_existing_complete_judging_start_receipt_only",
             "request_id": request_id, "body_sha256": body_sha256, "instance_id": instance_id,
             "expected_pid": expected_pid, "expected_creation_time": expected_creation_time,
             "expected_counts": expected_counts, "window": before["window"], "baseline": before["baseline"],
             "guarded_file_sha256": before["guarded_file_sha256"], "original_started_ref": original_ref,
             "complete_pending_ref": pending_ref, "baseline_archive_ref": baseline_ref}
    audit_ref = _archive(audit_path, records._bytes(audit))
    # Root/instructor hold mutations; nevertheless re-read every guard and live
    # state immediately before the only permitted change to the existing files.
    repeated = _held_state(config_path, **arguments, promoted=False)
    _require(repeated == before and receipt_path.read_bytes() == started_bytes and pending_path.read_bytes() == complete_bytes,
             "The guarded files, pending bytes or live held state changed before promotion")
    _replace_pending(pending_path, receipt_path)
    _require(not pending_path.exists() and receipt_path.read_bytes() == complete_bytes,
             "Receipt promotion did not preserve the exact complete pending bytes")
    after = _held_state(config_path, **arguments, promoted=True)
    expected_live = deepcopy(before["live"])
    expected_live["batch"]["blockers"] = []
    expected_live["movement_allowed"] = (expected_live["batch"]["remaining_motor_dispatches"] > 0
                                         and not expected_live["batch"]["completed"])
    _require(after["guarded_file_sha256"] == before["guarded_file_sha256"]
             and after["baseline"] == before["baseline"] and after["window"] == before["window"]
             and after["live"] == expected_live,
             "Post-promotion state changed beyond removal of this one receipt blocker; keep all mutations held")
    return {"ok": True, "promoted": True, "already_promoted": False, "request_id": request_id,
            "receipt_path": str(receipt_path), "audit_ref": audit_ref}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "request-id", "example-id", "attempt-id", "instance-id", "body-sha256", "timing-id",
                 "expected-creation-time", "expected-counts-json", "baseline-path"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--expected-pid", type=int, required=True)
    args = parser.parse_args(argv)
    result = promote_judging_receipt(args.config, request_id=args.request_id, example_id=args.example_id,
                                     attempt_id=args.attempt_id, instance_id=args.instance_id, body_sha256=args.body_sha256,
                                     timing_id=args.timing_id, expected_pid=args.expected_pid,
                                     expected_creation_time=args.expected_creation_time,
                                     expected_counts=json.loads(args.expected_counts_json), baseline_path=args.baseline_path)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
