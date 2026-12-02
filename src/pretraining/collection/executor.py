"""Execute an already frozen Phase 1 program; Astra alone judges its outcome."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from . import records
from .batch import BatchError, atomic_json, normalize_step


def frozen_steps(batch, example_id: str, example: Path) -> list[dict]:
    """Require the original request, saved copy and manifest to prescribe one program."""
    item = batch.item(example_id)
    pinned_path, pinned = batch.request(item)
    _, metadata, _ = records._load_example(example)
    if pinned.get("phase") != "phase_1" or metadata.get("executor") != "python":
        raise BatchError("EXECUTOR_NOT_ALLOWED", "Pinned Python execution is only for prepared Phase 1 examples")
    if records._reference(pinned_path)["sha256"] != metadata["request_ref"]["sha256"]:
        raise BatchError("REQUEST_CHANGED", "The saved program differs from the pinned instructor request")
    saved = records.read_json(example / "request.json")
    steps = [normalize_step(step) for step in saved["steps"]]
    expected = [normalize_step(step) for step in item["steps"]]
    if not steps or steps != expected or pinned["steps"] != saved["steps"]:
        raise BatchError("STEP_NOT_AUTHORIZED", "The frozen program differs from its exact manifest steps")
    return steps


def _calls(steps):
    for step in steps:
        yield step
        yield {"tool": "stop_turn"}
    yield {"tool": "stop_movement"}


def _event_call(event):
    if event.get("tool") == "motor_group":
        return event["arguments"]
    if event.get("kind") == "control":
        return {"tool": event["tool"]}
    return {"tool": event["tool"], **event["arguments"]}


def verify_execution(attempt: Path, metadata: dict) -> dict:
    """Check protocol completion and exact issued calls, never physical success."""
    started = records.read_json(attempt / "execution-start.json")
    result = records.read_json(attempt / "execution-result.json")
    expected_identity = {"example_id": metadata["example_id"], "attempt_id": attempt.name,
                         "executor": "python", "executor_ref": metadata["executor_ref"]}
    if any(started.get(key) != value or result.get(key) != value
           for key, value in expected_identity.items()):
        raise ValueError("Python execution marker belongs to another example, attempt or executor")
    has_recovery = (attempt / "execution-recovery.json").is_file()
    if has_recovery and result.get("status") != "error":
        raise ValueError("Certified control recovery must retain an original error result")
    recovered_final_stop = result.get("status") == "error" and has_recovery
    if (started.get("status") != "started" or (result.get("status") != "complete" and not recovered_final_stop)
            or result.get("request_id") != started.get("request_id")
            or records._verify_reference(result["start_ref"]) != attempt / "execution-start.json"):
        raise ValueError("Python execution does not have one confirmed complete program result")
    request = records.read_json(attempt.parent.parent / "request.json")
    expected = list(_calls([normalize_step(step) for step in request["steps"]]))
    events = records._events(attempt)
    if any(event.get("kind") in ("uncertain", "rejected", "explanation") for event in events):
        raise ValueError("Python program contains rejected, uncertain or invented reasoning evidence")
    issued = [event for event in events if event.get("status") == "issued"
              and event.get("kind") in ("issued", "control")]
    if [_event_call(event) for event in issued] != expected:
        raise ValueError("Python program's issued calls or separate controls differ from the frozen order")
    if recovered_final_stop:
        from .recover_stop_checkpoint import verify_recovery
        verify_recovery(attempt, metadata)
        # Preserve the original ERROR result; the certificate proves only the
        # already-recorded final stop and separately completed lease control.
        return result
    calls = result.get("calls", [])
    if len(calls) != len(issued):
        raise ValueError("Python execution result does not retain every actual tool reply")
    for call, event, planned in zip(calls, issued, expected):
        returned = dict(call["result"])
        returned.pop("observation", None)  # stop_turn returns its separately saved next observation.
        saved = dict(event)
        saved.pop("raw_hashes", None)  # Hashes are attached by the raw-record callback.
        if call.get("arguments") != planned or returned != saved:
            raise ValueError("Python execution result differs from the actual saved tool event")
    session = records.read_json(attempt / "session.json")
    if session.get("active") is not False or session.get("lease_id") is not None:
        raise ValueError("Python program did not confirm final stop_movement and control release")
    return result


def execute(attempt: Path, metadata: dict, steps: list[dict], *, request_id: str,
            instance_id: str, dispatch, check) -> dict:
    """Run each prescribed step once through the worker's normal checked dispatcher."""
    started_path = attempt / "execution-start.json"
    result_path = attempt / "execution-result.json"
    if any(path.exists() for path in (started_path, started_path.with_suffix(".json.pending"), result_path)):
        raise BatchError("EXECUTION_ALREADY_STARTED", "This Python program was already started and cannot be replayed")
    if any(event.get("kind") in ("dispatch_started", "control", "explanation") for event in records._events(attempt)):
        raise BatchError("EXECUTION_ALREADY_STARTED", "The attempt already contains actions; Python cannot restart it")
    check()
    identity = {"example_id": metadata["example_id"], "attempt_id": attempt.name,
                "executor": "python", "executor_ref": metadata["executor_ref"]}
    started = {"schema_version": 1, **identity, "status": "started", "request_id": request_id,
               "instance_id": instance_id, "started_at_utc": datetime.now(timezone.utc).isoformat()}
    # This fsynced durable marker is additional to the outer durable RPC receipt.
    atomic_json(started_path, started)
    calls = []
    try:
        for call in _calls(steps):
            result, observation = dispatch(call)
            calls.append({"arguments": call, "result": result, "observations": observation})
            if result.get("status") != "issued":
                raise BatchError("EXECUTION_HALTED", "A program call was rejected or uncertain; further execution is blocked")
            if call.get("tool") == "stop_turn":
                if (not isinstance(result.get("observation"), dict)
                        or result["observation"].get("status") != "confirmed"
                        or not observation or observation.get("state_confirmed") is not True
                        or [item.get("camera") for item in observation.get("image_refs", [])] != ["front", "wrist"]):
                    raise BatchError("EXECUTION_HALTED", "Fresh stop_turn observations were not confirmed")
            elif call.get("tool") != "stop_movement":
                if not observation or observation.get("state_confirmed") is not True:
                    raise BatchError("EXECUTION_HALTED", "The movement did not leave confirmed measured state")
            check()
        result = {"schema_version": 1, **identity, "status": "complete", "request_id": request_id,
                  "start_ref": records._reference(started_path), "calls": calls,
                  "finished_at_utc": datetime.now(timezone.utc).isoformat()}
        atomic_json(result_path, result)
        verify_execution(attempt, metadata)
        return {"executor": "python", "executor_ref": metadata["executor_ref"],
                "execution_ref": records._reference(result_path), "attempt": str(attempt),
                "input": str(attempt / "input.json"), "calls": calls}
    except BaseException as error:
        # Recording an error does not make it resumable or decide its training outcome.
        if not result_path.exists() and not result_path.with_suffix(".json.pending").exists():
            atomic_json(result_path, {"schema_version": 1, **identity, "status": "error",
                        "request_id": request_id, "start_ref": records._reference(started_path),
                        "calls": calls, "error": str(error),
                        "finished_at_utc": datetime.now(timezone.utc).isoformat()})
        raise
