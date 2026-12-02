"""Offline reconciliation of a saved finalize result whose journal views failed.

This command never finalizes again, runs a worker, contacts Isaac or replays tools.
The original started receipt can complete only after all saved evidence agrees.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from . import records
from .batch import Batch, BatchLock, atomic_json, sha256
from .journal import JournalWriter


def _semantic_hash(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _path(root, value):
    value = Path(value)
    return (value if value.is_absolute() else root / value).resolve()


def _identity(receipt, *, request_id, example_id, selected_attempt, instance_id, body_sha256):
    expected = {"schema_version": 1, "request_id": request_id, "actor": "instructor",
                "operation": "finalize", "arguments": {"example_id": example_id,
                                                        "selected_attempt": selected_attempt}}
    _require(receipt.get("schema_version") == 1 and receipt.get("request_id") == request_id,
             "The receipt schema or request identity differs from the requested finalization")
    _require(receipt.get("instance_id") == instance_id, "The receipt belongs to another original worker instance")
    _require(receipt.get("body") == expected, "Only the exact instructor finalize request can be reconciled")
    _require(isinstance(body_sha256, str) and re.fullmatch(r"[a-f0-9]{64}", body_sha256)
             and receipt.get("body_sha256") == body_sha256 == _semantic_hash(expected),
             "The exact finalization body hash was not confirmed")
    return expected


def _history_result(history_bytes, latest, identity):
    text = history_bytes.decode("utf-8")
    prefix = "- Checks and evidence: "
    lines = [line[len(prefix):] for line in text.splitlines() if line.startswith(prefix)]
    _require(len(lines) == 1, "The immutable history must contain one saved finalization result")
    evidence = json.loads(lines[0])
    _require(evidence == latest["details"], "Saved progress and immutable history results differ")
    _require("# Runtime collection phase: finalize" in text and
             f"- Resulting state / acceptance: phase=finalize; status=complete; {identity}." in text and
             latest["instance_id"] in text,
             "The immutable history does not confirm this completed finalization identity")
    return evidence["result"]


def _finalize_timings(path, request_id, example_id, attempt_id, instance_id):
    timings = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    selected = [item for item in timings if item.get("request_id") == request_id]
    expected = [("parsing", "complete"), ("saving", "complete"), ("saving", "complete"),
                ("checking", "complete"), ("saving", "complete"), ("journal", "error")]
    _require([(item.get("phase"), item.get("status")) for item in selected] == expected,
             "Timings must prove parse, two record saves, check and accounting completed, with only journal failure")
    _require(len({item.get("timing_id") for item in selected}) == len(selected), "Finalization timing identities repeat")
    for item in selected:
        _require(item.get("instance_id") == instance_id and item.get("example_id") == example_id
                 and item.get("attempt_id") == attempt_id,
                 "Finalization timing belongs to a different instance, example or attempt")
    error = selected[-1].get("details", {}).get("error", "")
    _require(isinstance(error, str) and re.search(r"\[WinError (?:5|32|33)\]", error)
             and any(name in error for name in ("progress.md", "milestone.md", "to-do.md")),
             "The recorded journal error is not the supported derived-view replacement failure")
    return selected, error


def _archive(path, content):
    """Create immutable supporting evidence; retries may only reuse identical bytes."""
    if path.exists():
        _require(path.read_bytes() == content, "An immutable recovery archive already contains different bytes: " + str(path))
    else:
        records._write_new(path, content)
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(content).hexdigest()}


def _data_hashes(batch):
    result = []
    for example_id in batch.items:
        example = batch._examples[example_id]
        if example.exists():
            result.extend({"path": str(path.resolve()), "sha256": sha256(path)}
                          for path in sorted(example.rglob("*")) if path.is_file())
    return result


def _recovered_response(receipt, audit_path, example):
    response = receipt.get("response", {})
    reference = response.get("recovery_audit_ref", {})
    _require(receipt.get("status") == "complete" and response.get("ok") is True
             and response.get("recovered") is True and reference.get("path") == str(audit_path),
             "This completed receipt is not a checked saved-finalization reconciliation")
    _require(audit_path.is_file() and sha256(audit_path) == reference.get("sha256"),
             "The immutable recovery audit changed")
    audit = records.read_json(audit_path)
    for reference in [audit["original_receipt_ref"], *audit["supporting_archives"].values()]:
        _require(Path(reference["path"]).parent == audit_path.parent and
                 sha256(Path(reference["path"])) == reference["sha256"], "A recovery evidence archive changed")
    original = records.read_json(audit["original_receipt_ref"]["path"])
    _require(original.get("status") == "started" and original.get("body") == receipt.get("body")
             and original.get("body_sha256") == receipt.get("body_sha256")
             and original.get("instance_id") == receipt.get("instance_id"), "Archived original receipt identity differs")
    checked = records.check_example(example)
    actual = {"record": records.read_json(example / "final/record.json"), "check": checked}
    _require(response.get("result") == actual, "The recovered result no longer matches its actual saved record/check")
    return deepcopy(response)


def recover_finalize(config_path, *, request_id, example_id, selected_attempt, instance_id, body_sha256):
    """Reconcile exactly one non-motion journal failure while the worker is stopped."""
    for identifier in (request_id, example_id, selected_attempt, instance_id):
        records._id(identifier)
    config_path = Path(config_path).resolve()
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    _require(config.get("schema_version") == 1, "Unsupported collection configuration")
    root = Path(config["project_root"]).resolve()
    runtime = _path(root, config["runtime_directory"])
    milestone = _path(root, config["milestone_directory"])
    _require(runtime.is_relative_to(root / "milestones") and milestone.is_relative_to(root / "milestones"),
             "Recovery runtime and milestone must remain inside this project")
    receipt_path = runtime / "receipts" / (hashlib.sha256(request_id.encode()).hexdigest() + ".json")
    archive_dir = runtime / "recovery" / hashlib.sha256(request_id.encode()).hexdigest()
    audit_path = archive_dir / "audit.json"
    lock = BatchLock(runtime / "batch.lock")
    try:
        receipt_bytes = receipt_path.read_bytes()
        receipt = json.loads(receipt_bytes)
        body = _identity(receipt, request_id=request_id, example_id=example_id, selected_attempt=selected_attempt,
                         instance_id=instance_id, body_sha256=body_sha256)
        batch = Batch(config, runtime)
        example = batch.example(example_id)
        if receipt.get("status") == "complete":
            return _recovered_response(receipt, audit_path, example)
        _require(receipt.get("status") == "started", "Only the original started finalize receipt can be reconciled")
        descriptor_path = runtime / "current.json"
        descriptor = records.read_json(descriptor_path)
        _require(descriptor.get("schema_version") == 1 and descriptor.get("instance_id") == instance_id
                 and _path(root, descriptor["config_path"]) == config_path
                 and _path(root, descriptor["project_root"]) == root
                 and descriptor.get("config_sha256") == hashlib.sha256(config_bytes).hexdigest()
                 and descriptor.get("manifest_sha256") == config["batch_manifest_sha256"],
                 "The saved original worker descriptor/configuration identity does not agree")
        for other_path in (runtime / "receipts").glob("*.json"):
            if other_path != receipt_path:
                _require(records.read_json(other_path).get("status") == "complete",
                         "Another incomplete mutation receipt remains; recovery cannot clear it")
        windows_path = runtime / "phase-windows.json"
        windows = records.read_json(windows_path)
        _require(windows.get("schema_version") == 1 and windows.get("instance_id") == instance_id
                 and not windows.get("active") and not windows.get("interrupted_previous_windows"),
                 "An active or interrupted model phase prevents reconciliation")
        state = batch.reconcile(check_records=True)
        _require(not state["blockers"] and not state["active_attempts"],
                 "Full record accounting is blocked or an attempt remains active: " + "; ".join(state["blockers"]))
        accounting_path = runtime / "batch-accounting.json"
        accounting = records.read_json(accounting_path)
        consumed = {name: state["counts"][name] for name in ("examples", "motor_dispatches")}
        _require(accounting == {"manifest_sha256": config["batch_manifest_sha256"], **consumed}
                 and state["consumed_counts"] == consumed,
                 "Actual counts and durable accounting differ; recovery never rolls back or increases allowance")
        checked = records.check_example(example)
        record_path = example / "final/record.json"
        record = records.read_json(record_path)
        _require(checked.get("valid") is True and checked.get("finalized") is True
                 and record.get("example_id") == example_id and record.get("selected_attempt") == selected_attempt,
                 "The exact selected final record was not saved and checked")
        targets_path = example / "final/targets.json"
        targets = records.read_json(targets_path)
        _require(targets.get("has_uncertain_execution") is False and not targets.get("unresolved_dispatch_refs"),
                 "Uncertain or pending movement cannot be reconciled as a journal-only failure")
        progress_path = milestone / "progress.json"
        progress = records.read_json(progress_path)
        latest = progress.get("latest", {})
        _require(progress.get("schema_version") == 1 and progress.get("instance_id") == instance_id
                 and isinstance(progress.get("phase_count"), int) and progress["phase_count"] > 0
                 and latest.get("phase") == "finalize" and latest.get("status") == "complete"
                 and latest.get("instance_id") == instance_id and latest.get("request_id") == request_id
                 and latest.get("example_id") == example_id and latest.get("attempt_id") == selected_attempt
                 and latest.get("controller_id") is None,
                 "Saved progress does not identify this completed finalization")
        key = f"finalize:{example_id}:{selected_attempt}:"
        _require(progress.get("phases", {}).get(key) == latest,
                 "The saved finalization phase and latest progress disagree")
        expected_result = {"record": record, "check": checked}
        _require(latest.get("details") == {"result": expected_result},
                 "Saved progress finalization result differs from the actual record/check")
        history_path = _path(root, latest["history_receipt"])
        _require(history_path.parent == (root / "milestones/history").resolve(),
                 "Saved immutable history is outside this project's history folder")
        history_ref = "history/" + history_path.name
        _require(progress.get("history_receipts", []).count(history_ref) == 1,
                 "Saved progress must retain exactly one matching immutable history receipt")
        identity = f"example_id={example_id}, attempt_id={selected_attempt}, request_id={request_id}"
        _require(_history_result(history_path.read_bytes(), latest, identity) == expected_result,
                 "Immutable history result differs from the actual finalization")
        timings_path = milestone / "timings.jsonl"
        timings, original_error = _finalize_timings(timings_path, request_id, example_id, selected_attempt, instance_id)
        # Every validation above is read-only. Archive before refreshing only the
        # derived views; a refresh failure must leave the started receipt intact.
        sources = {"config.json": config_path, "descriptor.json": descriptor_path,
                   "progress.json": progress_path, "history.md": history_path,
                   "timings.jsonl": timings_path, "accounting.json": accounting_path,
                   "phase-windows.json": windows_path, "record.json": record_path,
                   "targets.json": targets_path, "manifest.json": batch.manifest_path}
        original_ref = _archive(archive_dir / "original-started-receipt.json", receipt_bytes)
        archives = {name: _archive(archive_dir / name, path.read_bytes()) for name, path in sources.items()}
        data_hashes = _data_hashes(batch)
        archives["data-files.json"] = _archive(archive_dir / "data-files.json", records._bytes(data_hashes))
        audit = {"schema_version": 1, "operation": "reconcile_saved_finalize_journal_views_only",
                 "body": body, "body_sha256": body_sha256, "original_instance_id": instance_id,
                 "original_receipt_ref": original_ref, "supporting_archives": archives,
                 "supporting_source_sha256": {name: {"path": str(path), "sha256": sha256(path)}
                                               for name, path in sources.items()},
                 "checked_counts": consumed, "remaining_examples": state["remaining_examples"],
                 "remaining_motor_dispatches": state["remaining_motor_dispatches"],
                 "original_error": original_error, "original_timings": timings,
                 "data_file_count": len(data_hashes)}
        audit_ref = _archive(audit_path, records._bytes(audit))
        JournalWriter(root, milestone, instance_id).refresh_views(progress)
        _require(progress_path.read_bytes() == (archive_dir / "progress.json").read_bytes()
                 and history_path.read_bytes() == (archive_dir / "history.md").read_bytes()
                 and accounting_path.read_bytes() == (archive_dir / "accounting.json").read_bytes()
                 and _data_hashes(batch) == data_hashes,
                 "Saved progress, history, accounting or example data changed during view refresh")
        response = {"ok": True, "instance_id": instance_id, "request_id": request_id,
                    "result": expected_result, "observations": None, "timing": {"phases": timings},
                    "recovered": True, "original_error": {"code": "JOURNAL_VIEW_REPLACE_FAILED", "message": original_error},
                    "recovery_audit_ref": audit_ref}
        receipt.update(status="complete", response=response, finished_at_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(receipt_path, receipt)
        return response
    finally:
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "request-id", "example-id", "selected-attempt", "instance-id", "body-sha256"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    result = recover_finalize(args.config, request_id=args.request_id, example_id=args.example_id,
                              selected_attempt=args.selected_attempt, instance_id=args.instance_id,
                              body_sha256=args.body_sha256)
    print(json.dumps({"ok": result["ok"], "request_id": result["request_id"],
                      "recovered": result["recovered"], "recovery_audit_ref": result["recovery_audit_ref"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
