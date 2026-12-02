"""Save exact demonstration evidence separately from instructor judgments and targets."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import time

PROJECT_ROOT = Path(__file__).resolve().parents[3]
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")


def read_json(path: str | Path):
    return json.loads(Path(path).read_bytes())


def _bytes(value) -> bytes:
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _write_new(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(content)


def _reference(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _verify_reference(reference: dict) -> Path:
    path = Path(reference["path"])
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != reference["sha256"]:
        raise ValueError(f"Saved source changed: {path}")
    return path


def _check_evidence_spec(spec: dict, evidence: dict) -> None:
    expected = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
    if evidence.get("ready") is not True or evidence.get("environment_spec_sha256") != expected:
        raise ValueError("A successful environment preflight for this exact specification is required")


def _evidence_files(report_path: Path, report: dict) -> list[dict]:
    if not report.get("raw_refs") or [item.get("camera") for item in report.get("image_refs", [])] != ["front", "wrist"]:
        raise ValueError("The preflight report must retain actual raw setup reads and both original camera files")
    references = {report["starting_state_raw_ref"], report["ending_state_raw_ref"]}
    for item in report["raw_refs"]:
        references.update((item["request_raw_ref"], item["response_raw_ref"]))
    for item in report["image_refs"]:
        references.update((item["path"], item["raw_response_ref"]))
    return [_reference(_inside(report_path.parent, reference)) for reference in sorted(references)]


def _id(value: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("Example/attempt identifiers must contain only letters, digits, hyphens and underscores")
    return value


def _inside(root: Path, reference: str) -> Path:
    path = (root / reference).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Raw evidence path leaves the attempt: {reference}")
    return path


def _unfinalized(example: Path) -> None:
    if (example / "final/record.json").exists():
        raise ValueError("This example is already finalized; its evidence is frozen")


def _events(attempt: Path) -> list[dict]:
    path = attempt / "events.jsonl"
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()] if path.exists() else []


def _load_example(example: str | Path) -> tuple[Path, dict, dict]:
    path = Path(example).resolve()
    metadata = read_json(path / "example.json")
    request_path = _verify_reference(metadata["request_ref"])
    if request_path != path / "request.json":
        raise ValueError("The request reference belongs to another example")
    spec_path = _verify_reference(metadata["environment_spec_ref"])
    if spec_path != path / "environment-spec.json":
        raise ValueError("The specification reference belongs to another example")
    evidence_path = _verify_reference(metadata["environment_evidence_ref"])
    spec = read_json(spec_path)
    _check_evidence_spec(spec, read_json(evidence_path))
    if _evidence_files(evidence_path, read_json(evidence_path)) != metadata["environment_evidence_files"]:
        raise ValueError("Saved setup raw files or original images changed")
    request = read_json(request_path)
    if request.get("example_id") != metadata["example_id"] or request.get("phase") != metadata["phase"]:
        raise ValueError("Example identity differs from its frozen request")
    from .phase2_policy import goal_policy, MODE
    goal = goal_policy(request)
    if goal is not None:
        if metadata.get("phase2_execution_mode") != MODE:
            raise ValueError("The goal example is missing its Phase 2 execution identity")
        _verify_phase2_setup(metadata)
    elif metadata.get("phase2_execution_mode") is not None or metadata.get("phase2_setup_ref") is not None:
        raise ValueError("A legacy example cannot claim goal-driven setup provenance")
    for manual in metadata["manual_refs"]:
        _verify_reference(manual)
    _verify_executor(path, metadata)
    return path, metadata, spec


def _verify_phase2_setup(metadata: dict) -> dict:
    setup = read_json(_verify_reference(metadata["phase2_setup_ref"]))
    if (setup.get("status") != "complete" or setup.get("example_id") != metadata["example_id"]
            or setup.get("request_ref", {}).get("sha256") != metadata["request_ref"]["sha256"]
            or setup.get("environment_spec_ref", {}).get("sha256") != metadata["environment_spec_ref"]["sha256"]):
        raise ValueError("The Phase 2 setup does not establish this exact goal and starting environment")
    return setup


def _verify_executor(example: Path, metadata: dict) -> dict | None:
    """Verify new Python provenance without inventing it for legacy records."""
    reference = metadata.get("executor_ref")
    if reference is None:
        if metadata.get("executor") is not None or (example / "executor").exists():
            raise ValueError("Python execution provenance is missing its saved reference")
        return None
    if metadata.get("executor") != "python" or metadata["phase"] != "phase_1":
        raise ValueError("Python execution provenance belongs only to Phase 1")
    provenance_path = _verify_reference(reference)
    if provenance_path != example / "executor/provenance.json":
        raise ValueError("Executor provenance belongs to another example")
    provenance = read_json(provenance_path)
    if (provenance.get("schema_version") != 1 or provenance.get("executor") != "python"
            or provenance.get("mode") != "python_pinned"
            or provenance.get("example_id") != metadata["example_id"]
            or provenance.get("request_ref") != metadata["request_ref"]):
        raise ValueError("Saved Python executor identity or request differs")
    manifest = read_json(_verify_reference(provenance["manifest_ref"]))
    matching = [item for item in manifest["examples"] if item.get("example_id") == metadata["example_id"]]
    request = read_json(_verify_reference(metadata["request_ref"]))
    if (len(matching) != 1 or matching[0].get("request_sha256") != metadata["request_ref"]["sha256"]
            or matching[0].get("steps") != request.get("steps")):
        raise ValueError("Python executor request differs from its pinned manifest steps")
    implementation = provenance.get("implementation_refs", [])
    expected = {"executor.py", "worker.py", "records.py", "batch.py"}
    if len(implementation) != len(expected):
        raise ValueError("Python executor implementation sources are incomplete")
    seen = set()
    for item in implementation:
        path = _verify_reference(item)
        if path.parent != example / "executor/implementation" or path.name not in expected or path.name in seen:
            raise ValueError("Python executor implementation reference leaves its captured source set")
        seen.add(path.name)
    return provenance


def create_example(request_path: str | Path, root: str | Path, spec_path: str | Path,
                   evidence_path: str | Path, *, executor=None, setup_ref=None) -> dict:
    """Freeze the instructor's request and setup before acquiring observations."""
    request_path, spec_path, evidence_path = map(lambda p: Path(p).resolve(), (request_path, spec_path, evidence_path))
    request, spec, evidence = map(read_json, (request_path, spec_path, evidence_path))
    example_id = _id(request.get("example_id"))
    phase = request.get("phase")
    if phase not in ("phase_1", "phase_2"):
        raise ValueError("phase must be phase_1 or phase_2")
    if not isinstance(request.get("instruction"), str) or not request["instruction"].strip() or not request.get("criteria"):
        raise ValueError("A concrete instruction and judging criteria are required")
    from .phase2_policy import goal_policy, MODE
    goal = goal_policy(request)
    if goal is not None:
        if setup_ref is None:
            raise ValueError("A goal requires its own checked Phase 2 setup before capturing input")
        setup = read_json(_verify_reference(setup_ref))
        if (setup.get("status") != "complete" or setup.get("example_id") != example_id
                or setup.get("request_ref") != _reference(request_path)
                or setup.get("environment_spec_ref") != _reference(spec_path)):
            raise ValueError("The checked setup does not match this frozen goal and environment")
    elif setup_ref is not None:
        raise ValueError("Per-task setup provenance belongs only to an explicit Phase 2 goal")
    _check_evidence_spec(spec, evidence)
    evidence_files = _evidence_files(evidence_path, evidence)
    manuals = spec.get("manual_refs", [])
    if len(manuals) != 3:
        raise ValueError("The original three-file manual set must be pinned in the specification")
    manuals = [_reference(_verify_reference(item)) for item in manuals]
    if executor is not None:
        if phase != "phase_1" or executor.get("executor") != "python" or executor.get("mode") != "python_pinned":
            raise ValueError("Only Phase 1 supports the pinned Python executor")
        manifest = read_json(_verify_reference(executor["manifest_ref"]))
        matching = [item for item in manifest["examples"] if item.get("example_id") == example_id]
        if (len(matching) != 1 or matching[0].get("request_sha256") != hashlib.sha256(request_path.read_bytes()).hexdigest()
                or matching[0].get("steps") != request.get("steps")):
            raise ValueError("Python executor request differs from its pinned manifest steps")
        if set(executor["implementation_sources"]) != {"executor.py", "worker.py", "records.py", "batch.py"}:
            raise ValueError("Python executor implementation sources are incomplete")
    example = (Path(root).resolve() / phase / example_id)
    example.mkdir(parents=True, exist_ok=False)
    _write_new(example / "request.json", request_path.read_bytes())
    _write_new(example / "environment-spec.json", spec_path.read_bytes())
    metadata = {
        "schema_version": 1, "example_id": example_id, "phase": phase,
        "request_ref": _reference(example / "request.json"),
        "environment_spec_ref": _reference(example / "environment-spec.json"),
        "environment_evidence_ref": _reference(evidence_path), "environment_evidence_files": evidence_files,
        "manual_refs": manuals,
    }
    if goal is not None:
        metadata.update(phase2_execution_mode=MODE, phase2_setup_ref=setup_ref)
    if executor is not None:
        implementations = []
        for name, content in executor["implementation_sources"].items():
            if name not in {"executor.py", "worker.py", "records.py", "batch.py"}:
                raise ValueError("Unexpected Python executor source name")
            target = example / "executor/implementation" / name
            _write_new(target, content)
            implementations.append(_reference(target))
        provenance = {"schema_version": 1, "executor": "python", "mode": "python_pinned",
            "example_id": example_id, "request_ref": metadata["request_ref"],
            "manifest_ref": executor["manifest_ref"], "implementation_refs": implementations}
        target = example / "executor/provenance.json"
        _write_new(target, _bytes(provenance))
        metadata.update(executor="python", executor_ref=_reference(target))
        _verify_executor(example, metadata)
    _write_new(example / "example.json", _bytes(metadata))
    return {"example": str(example), **metadata}


def _record_callback(attempt: Path):
    """Persist raw bytes, then the ordered event, then its measured-state checkpoint."""
    def record(event: dict, raw_files: dict[str, bytes], snapshot: dict) -> None:
        current = _events(attempt)
        if event["sequence"] != len(current) + 1 or snapshot["event_sequence"] != event["sequence"]:
            raise ValueError("Checkpoint and event order differ; inspect the attempt before continuing")
        for key in ("example_id", "attempt_id"):
            if event.get(key) != snapshot.get(key):
                raise ValueError("An event and checkpoint belong to different attempts")
        for reference, content in raw_files.items():
            path = _inside(attempt, reference)
            if path.exists():
                if path.read_bytes() != content:
                    raise ValueError(f"Refusing to overwrite raw evidence: {reference}")
            else:
                _write_new(path, content)
        saved_event = dict(event)
        hashes = dict(saved_event.get("raw_hashes", {}))
        references = set(raw_files)
        for key in ("pre_state_raw_ref", "request_raw_ref", "response_raw_ref", "post_state_raw_ref", "starting_state_raw_ref"):
            if saved_event.get(key):
                references.add(saved_event[key])
        for item in saved_event.get("image_refs", []):
            references.update(item[key] for key in ("path", "raw_response_ref") if item.get(key))
        for reference in references:
            hashes[reference] = hashlib.sha256(_inside(attempt, reference).read_bytes()).hexdigest()
        saved_event["raw_hashes"] = hashes
        with (attempt / "events.jsonl").open("ab") as stream:
            stream.write(json.dumps(saved_event, allow_nan=False).encode("utf-8") + b"\n")
        temporary = attempt / "session.pending.json"
        with temporary.open("wb") as stream:
            stream.write(_bytes(snapshot))
            stream.flush()
            os.fsync(stream.fileno())
        for retry in range(5):
            try:
                temporary.replace(attempt / "session.json")
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32, 33) or retry == 4:
                    raise
                # Retry only the same checkpoint rename, never its event or tool.
                time.sleep(0.025 * (retry + 1))
    return record


def _load_attempt(attempt_path: str | Path):
    from tools import CurlTransport, RobotSession
    attempt = Path(attempt_path).resolve()
    if attempt.parent.name != "raw":
        raise ValueError("The attempt must be inside its example's raw folder")
    example, metadata, spec = _load_example(attempt.parent.parent)
    _unfinalized(example)
    saved = read_json(attempt / "session.json")
    if saved.get("example_id") != metadata["example_id"] or saved.get("attempt_id") != attempt.name:
        raise ValueError("The session belongs to another example or attempt")
    if saved.get("event_sequence") != len(_events(attempt)):
        raise ValueError("Interrupted checkpoint: inspect this attempt before any further movement")
    return attempt, RobotSession(saved, CurlTransport(spec["base_url"]), spec, _record_callback(attempt))


def start_attempt(example_path: str | Path, attempt_id: str | None = None) -> dict:
    from tools import CurlTransport, RobotSession
    example, metadata, spec = _load_example(example_path)
    _unfinalized(example)
    existing = list((example / "raw").glob("*/session.json"))
    if any(read_json(path).get("active") for path in existing):
        raise ValueError("End the active attempt before starting another")
    attempt_id = _id(attempt_id or f"attempt-{len(existing) + 1:03d}")
    attempt = example / "raw" / attempt_id
    attempt.mkdir(parents=True, exist_ok=False)
    saved = {
        "schema_version": 1, "example_id": metadata["example_id"], "attempt_id": attempt_id,
        "phase": metadata["phase"], "owner": f"{metadata['example_id']}/{attempt_id}",
        "active": True, "known_state": False, "event_sequence": 0, "turn_id": 0,
    }
    _write_new(attempt / "session.json", _bytes(saved))
    session = RobotSession(saved, CurlTransport(spec["base_url"]), spec, _record_callback(attempt))
    observation = session.start_turn()
    if not session.snapshot().get("known_state"):
        raise ValueError("Starting observation failed; raw evidence is retained in the attempt")
    initial = {
        "schema_version": 1, "example_id": metadata["example_id"], "attempt_id": attempt_id,
        "phase": metadata["phase"], "request_ref": metadata["request_ref"],
        "manual_refs": metadata["manual_refs"], "environment_spec_ref": metadata["environment_spec_ref"],
        "environment_evidence_ref": metadata["environment_evidence_ref"],
        "environment_evidence_files": metadata["environment_evidence_files"],
        "starting_state_raw_ref": observation["starting_state_raw_ref"],
        "image_refs": observation["image_refs"], "acquisition_order": observation["acquisition_order"],
    }
    if metadata.get("executor_ref") is not None:
        initial.update(executor=metadata["executor"], executor_ref=metadata["executor_ref"])
    if metadata.get("phase2_setup_ref") is not None:
        initial.update(phase2_execution_mode=metadata["phase2_execution_mode"],
                       phase2_setup_ref=metadata["phase2_setup_ref"])
    references = {item["path"] for item in initial["acquisition_order"]}
    references.update(item["raw_response_ref"] for item in initial["acquisition_order"] if item.get("raw_response_ref"))
    initial["raw_hashes"] = {reference: hashlib.sha256(_inside(attempt, reference).read_bytes()).hexdigest()
                             for reference in references}
    _write_new(attempt / "input.json", _bytes(initial))
    return {"attempt": str(attempt), "input": str(attempt / "input.json"), "observation": observation}


def call_tool(attempt_path: str | Path, tool: str, delta=None, duration=None) -> dict:
    import tools
    _, session = _load_attempt(attempt_path)
    if tool not in tools.TOOL_ORDER:
        raise ValueError(f"Unknown standard tool: {tool}")
    function = getattr(tools, tool)
    if tool in ("stop_turn", "stop_movement"):
        if delta is not None or duration is not None:
            raise ValueError("Stop controls take no movement arguments")
        return function(session)
    if delta is None or duration is None:
        raise ValueError("Motor calls require both --delta and --duration")
    return function(session, delta, duration)


def call_group(attempt_path: str | Path, calls: list[dict], duration) -> dict:
    """Issue one checked group of standard motor functions in a shared interval."""
    _, session = _load_attempt(attempt_path)
    return session.move_group(calls, duration)


def explain(attempt_path: str | Path, text: str) -> dict:
    attempt, session = _load_attempt(attempt_path)
    snapshot = session.snapshot()
    if not snapshot.get("active"):
        raise ValueError("The run has ended; no further reasoning may be added")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("An explanation cannot be empty")
    snapshot["event_sequence"] += 1
    event = {
        "schema_version": 1, "sequence": snapshot["event_sequence"],
        "example_id": snapshot["example_id"], "attempt_id": snapshot["attempt_id"],
        "turn_id": snapshot["turn_id"], "kind": "explanation", "status": "recorded",
        "tool": None, "arguments": {}, "explanation": text,
    }
    _record_callback(attempt)(event, {}, snapshot)
    return event


def request_action(attempt_path: str | Path, tool: str, arguments: dict) -> dict:
    """Consume one already-saved explanation before a goal-selected tool call."""
    attempt, session = _load_attempt(attempt_path)
    _, metadata, _ = _load_example(attempt.parent.parent)
    if metadata.get("phase2_execution_mode") != "astra_goal":
        raise ValueError("Action-request records belong only to the checked Phase 2 goal path")
    snapshot = session.snapshot()
    if not snapshot.get("active"):
        raise ValueError("The run has ended; no further action may be requested")
    events = _events(attempt)
    explanations = [event for event in events if event.get("kind") == "explanation"]
    latest = explanations[-1] if explanations else None
    valid_explanation = not (latest is None or latest.get("status") != "recorded"
            or latest.get("turn_id") != snapshot["turn_id"]
            or not isinstance(latest.get("explanation"), str) or not latest["explanation"].strip()
            or any(event.get("kind") == "action_requested"
                   and event["sequence"] > latest["sequence"] for event in events))
    arguments = json.loads(_bytes(arguments))
    snapshot["event_sequence"] += 1
    event = {"schema_version": 1, "sequence": snapshot["event_sequence"],
             "example_id": snapshot["example_id"], "attempt_id": snapshot["attempt_id"],
             "turn_id": snapshot["turn_id"], "kind": "action_requested", "status": "recorded",
             "tool": tool, "arguments": arguments,
             "explanation_sequence": latest["sequence"] if latest is not None else None}
    _record_callback(attempt)(event, {}, snapshot)
    if not valid_explanation:
        message = "Save a new explanation in this turn before every movement, group or stop control"
        rejected = reject_action(attempt, tool, arguments, message)
        record_action_return(attempt, event["sequence"], rejected)
        raise ValueError(message)
    return event


def reject_action(attempt_path: str | Path, tool: str, arguments: dict, feedback: str) -> dict:
    """Save an actual pre-dispatch policy rejection; never invent an issued call."""
    attempt, session = _load_attempt(attempt_path)
    snapshot = session.snapshot()
    snapshot["event_sequence"] += 1
    event = {"schema_version": 1, "sequence": snapshot["event_sequence"],
             "example_id": snapshot["example_id"], "attempt_id": snapshot["attempt_id"],
             "turn_id": snapshot["turn_id"], "kind": "rejected", "status": "rejected",
             "tool": tool, "arguments": arguments, "feedback": str(feedback)}
    _record_callback(attempt)(event, {}, snapshot)
    return event


def record_action_return(attempt_path: str | Path, action_request_sequence: int, result: dict) -> dict:
    """Save the exact function reply after all of its observations/feedback exist."""
    attempt, session = _load_attempt(attempt_path)
    metadata = read_json(attempt.parent.parent / "example.json")
    if metadata.get("phase2_execution_mode") != "astra_goal":
        raise ValueError("Tool-return records belong only to the Phase 2 goal path")
    events = _events(attempt)
    if (isinstance(action_request_sequence, bool) or not isinstance(action_request_sequence, int)
            or not 1 <= action_request_sequence <= len(events)):
        raise ValueError("The function reply requires its actual action request")
    request = events[action_request_sequence - 1]
    result_sequence = result.get("sequence") if isinstance(result, dict) else None
    if (request.get("kind") != "action_requested"
            or isinstance(result_sequence, bool) or not isinstance(result_sequence, int)
            or not action_request_sequence < result_sequence <= len(events)
            or any(event.get("kind") == "action_returned"
                   and event.get("action_request_sequence") == action_request_sequence for event in events)):
        raise ValueError("The actual function reply cannot be missing, reused or invented")
    original = events[result_sequence - 1]
    if (original.get("kind") not in ("issued", "control", "rejected", "uncertain")
            or any(result.get(key) != original.get(key) for key in (
                "sequence", "example_id", "attempt_id", "turn_id", "kind", "status", "tool", "arguments"))
            or result.get("tool") != request.get("tool")
            or result.get("arguments", {}) != request.get("arguments", {})):
        raise ValueError("The function reply differs from its original requested tool/result event")
    snapshot = session.snapshot()
    snapshot["event_sequence"] += 1
    event = {"schema_version": 1, "sequence": snapshot["event_sequence"],
             "example_id": snapshot["example_id"], "attempt_id": snapshot["attempt_id"],
             "turn_id": snapshot["turn_id"], "kind": "action_returned", "status": "recorded",
             "tool": result["tool"], "arguments": json.loads(_bytes(result.get("arguments", {}))),
             "action_request_sequence": action_request_sequence, "result_event_sequence": result_sequence,
             "result": json.loads(_bytes(result))}
    _record_callback(attempt)(event, {}, snapshot)
    return event


def require_goal_closure(attempt_path: str | Path, *, session=None, events=None) -> dict:
    """Require actual ended-and-released proof; never retry or repair a control."""
    attempt = Path(attempt_path).resolve()
    if read_json(attempt.parent.parent / "example.json").get("phase2_execution_mode") != "astra_goal":
        raise ValueError("This closure proof belongs only to Phase 2 goal attempts")
    session = read_json(attempt / "session.json") if session is None else session
    events = _events(attempt) if events is None else events
    if (session.get("active") is not False or "lease_id" not in session
            or session["lease_id"] is not None or session.get("lease_expires_at") != 0
            or session.get("event_sequence") != len(events)):
        raise ValueError("The goal run ended without confirmed command-ownership release; retain its evidence without replay")
    stops = [event for event in events if event.get("kind") == "control"
             and event.get("status") == "issued" and event.get("tool") == "stop_movement"]
    if len(stops) != 1:
        raise ValueError("Goal closure needs its one actual issued stop_movement")
    stop = stops[0]
    tail = events[stop["sequence"]:]
    if (len(tail) != 3 or tail[0].get("kind") != "observation" or tail[0].get("status") != "captured"
            or tail[0].get("method") != "DELETE"
            or tail[1].get("kind") != "observation" or tail[1].get("status") != "lease_released"
            or tail[2].get("kind") != "action_returned" or tail[2].get("status") != "recorded"
            or tail[2].get("tool") != "stop_movement" or tail[2].get("result_event_sequence") != stop["sequence"]):
        raise ValueError("Goal closure lacks a captured lease release, its confirmation or actual final tool reply")

    def verified_reply(event):
        for key in ("request_raw_ref", "response_raw_ref"):
            relative = event.get(key)
            if (not relative or event.get("raw_hashes", {}).get(relative)
                    != hashlib.sha256(_inside(attempt, relative).read_bytes()).hexdigest()):
                raise ValueError("The actual lease request/reply evidence changed or is missing")
        return read_json(_inside(attempt, event["response_raw_ref"]))

    confirmations = [event for event in events[:stop["sequence"] - 1]
                     if event.get("kind") == "observation" and event.get("status") == "lease_confirmed"]
    if not confirmations or confirmations[-1]["sequence"] < 2:
        raise ValueError("Goal closure has no actual prior command-ownership confirmation")
    confirmation = confirmations[-1]
    source = events[confirmation["sequence"] - 2]
    if (source.get("kind") != "observation" or source.get("status") != "captured"
            or source.get("method") not in ("POST", "PATCH")):
        raise ValueError("The last command-ownership confirmation lacks its captured reply")
    ownership = verified_reply(source)
    lease_id = ownership.get("lease_id") if isinstance(ownership, dict) else None
    if (not isinstance(lease_id, str) or not lease_id
            or source.get("path") != ("/v1/lease" if source["method"] == "POST" else "/v1/lease/" + lease_id)
            or tail[0].get("path") != "/v1/lease/" + lease_id):
        raise ValueError("The final release is not bound to the actual last confirmed command lease")
    reply = verified_reply(tail[0])
    if (not isinstance(reply, dict) or set(reply) != {"released"} or reply["released"] is not True
            or _inside(attempt, tail[0]["request_raw_ref"]).read_bytes() != b""):
        raise ValueError("The captured release reply does not confirm literal released:true")
    request_sequence = tail[2].get("action_request_sequence")
    if (isinstance(request_sequence, bool) or not isinstance(request_sequence, int)
            or not 1 <= request_sequence < stop["sequence"]):
        raise ValueError("The final function reply lacks its actual stop request")
    requested = events[request_sequence - 1]
    expected_result = {key: value for key, value in stop.items() if key != "raw_hashes"}
    if (requested.get("kind") != "action_requested" or requested.get("tool") != "stop_movement"
            or requested.get("arguments") != {} or tail[2].get("result") != expected_result):
        raise ValueError("The final function reply differs from the actual issued stop")
    return {"stop_event_sequence": stop["sequence"],
            "lease_confirmation_event_sequence": confirmation["sequence"],
            "release_event_sequence": tail[0]["sequence"],
            "lease_released_event_sequence": tail[1]["sequence"],
            "action_returned_event_sequence": tail[2]["sequence"],
            "request_ref": _reference(_inside(attempt, tail[0]["request_raw_ref"])),
            "response_ref": _reference(_inside(attempt, tail[0]["response_raw_ref"])),
            "session_ref": _reference(attempt / "session.json")}


def _judgments(example: Path) -> list[dict]:
    path = example / "evaluation/judgments.jsonl"
    judgments = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()] if path.exists() else []
    if len(judgments) > 3:
        raise ValueError("More than three judging turns are recorded")
    for number, item in enumerate(judgments, 1):
        original = read_json(_verify_reference(item["source_ref"]))
        if item.get("judging_turn") != number or any(item.get(key) != original.get(key) for key in ("attempt_id", "outcome", "feedback")):
            raise ValueError("Judgment index differs from the saved instructor judgment")
    return judgments


def judge(example_path: str | Path, judgment_path: str | Path) -> dict:
    example, _, _ = _load_example(example_path)
    _unfinalized(example)
    judgments = _judgments(example)
    if len(judgments) == 3:
        raise ValueError("The three judging turns for this example are already used")
    source = Path(judgment_path)
    judgment = read_json(source)
    attempt_id = _id(judgment.get("attempt_id"))
    if not (example / "raw" / attempt_id / "input.json").is_file():
        raise ValueError("The judgment must refer to an existing captured attempt")
    if judgment.get("outcome") not in ("successful", "unsuccessful", "uncertain"):
        raise ValueError("outcome must be successful, unsuccessful or uncertain")
    if not isinstance(judgment.get("feedback"), str) or not judgment["feedback"].strip():
        raise ValueError("A judgment must include concrete feedback")
    target = example / "evaluation" / f"{len(judgments) + 1:03d}.judgment.json"
    _write_new(target, source.read_bytes())
    record = {**judgment, "judging_turn": len(judgments) + 1, "source_ref": _reference(target)}
    with (example / "evaluation/judgments.jsonl").open("ab") as stream:
        stream.write(json.dumps(record, allow_nan=False).encode("utf-8") + b"\n")
    return record


def _parse(attempt: Path) -> dict:
    path = PROJECT_ROOT / "src/data-parser/parser.py"
    module_spec = importlib.util.spec_from_file_location("issued_command_parser", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.parse_attempt(attempt)


def _phase2_sequence(attempt: Path) -> dict:
    path = PROJECT_ROOT / "src/data-parser/phase2.py"
    module_spec = importlib.util.spec_from_file_location("phase2_training_sequence", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.serialize_attempt(attempt)


def _verify_goal_clock(attempt: Path, metadata: dict) -> dict:
    from .phase2_policy import goal_policy, clock_allowance
    clock = read_json(attempt / "goal-clock.json")
    policy = goal_policy(read_json(_verify_reference(metadata["request_ref"])), required=True)
    if (clock.get("example_id") != metadata["example_id"] or clock.get("attempt_id") != attempt.name
            or not isinstance(clock.get("instance_id"), str) or not clock["instance_id"]):
        raise ValueError("The saved goal clock belongs to another attempt")
    # Verify the original clock itself, not today's elapsed time for an old final.
    clock_allowance(clock, policy, instance_id=clock["instance_id"],
                    wall_time=clock.get("started_wall_seconds"),
                    monotonic_time=clock.get("started_monotonic_seconds"))
    return clock


def _verify_input(attempt: Path, metadata: dict) -> dict:
    initial = read_json(attempt / "input.json")
    if initial.get("example_id") != metadata["example_id"] or initial.get("attempt_id") != attempt.name or initial.get("phase") != metadata["phase"]:
        raise ValueError("The selected input belongs to another example or attempt")
    for key in ("request_ref", "environment_spec_ref", "environment_evidence_ref", "environment_evidence_files", "manual_refs"):
        if initial.get(key) != metadata[key]:
            raise ValueError(f"Starting input has a different {key}")
    if any(initial.get(key) != metadata.get(key) for key in ("executor", "executor_ref")):
        raise ValueError("Starting input has different executor provenance")
    if any(initial.get(key) != metadata.get(key) for key in ("phase2_execution_mode", "phase2_setup_ref")):
        raise ValueError("Starting input has different Phase 2 setup provenance")
    observations = [event for event in _events(attempt) if event.get("kind") == "observation" and event.get("status") == "confirmed"]
    if not observations or any(initial.get(key) != observations[0].get(key) for key in ("starting_state_raw_ref", "image_refs", "acquisition_order")):
        raise ValueError("Starting input must be this attempt's first confirmed observation, never later evidence")
    for reference, expected in initial.get("raw_hashes", {}).items():
        if hashlib.sha256(_inside(attempt, reference).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Starting observation changed: {reference}")
    for reference in [initial["starting_state_raw_ref"], *[image[key] for image in initial["image_refs"] for key in ("path", "raw_response_ref")]]:
        if not _inside(attempt, reference).is_file() or reference not in initial.get("raw_hashes", {}):
            raise ValueError(f"Starting observation is missing: {reference}")
    if [item["camera"] for item in initial["image_refs"]] != ["front", "wrist"]:
        raise ValueError("Starting input must retain the ordered original front and wrist images")
    return initial


def finalize(example_path: str | Path, selected_attempt: str, *, phase=None) -> dict:
    example, metadata, _ = _load_example(example_path)
    _unfinalized(example)
    attempt = example / "raw" / _id(selected_attempt)
    _verify_input(attempt, metadata)
    session = read_json(attempt / "session.json")
    if session.get("example_id") != metadata["example_id"] or session.get("attempt_id") != selected_attempt:
        raise ValueError("The selected checkpoint belongs to a different attempt")
    if session.get("active"):
        raise ValueError("End the selected run with stop_movement before finalizing")
    if any(read_json(path).get("active") for path in (example / "raw").glob("*/session.json")):
        raise ValueError("End every active run before freezing this example")
    closure = None
    if metadata.get("phase2_execution_mode") == "astra_goal":
        closure = require_goal_closure(attempt, session=session)
    execution_ref = None
    if metadata.get("executor_ref") is not None:
        from .executor import verify_execution
        verify_execution(attempt, metadata)
        execution_ref = _reference(attempt / "execution-result.json")
    judgments = _judgments(example)
    matching = [item for item in judgments if item["attempt_id"] == selected_attempt]
    if not matching:
        raise ValueError("The selected attempt needs an actual instructor judgment")
    targets = phase("parsing", lambda: _parse(attempt)) if phase else _parse(attempt)
    outcome = matching[-1]["outcome"]
    positive = outcome == "successful" and not targets["has_uncertain_execution"]
    sequence = None
    if metadata.get("phase2_execution_mode") == "astra_goal":
        _verify_goal_clock(attempt, metadata)
        sequence = phase("parsing", lambda: _phase2_sequence(attempt)) if phase else _phase2_sequence(attempt)
        positive = positive and sequence["quality"]["complete"]
    if positive and not targets["action_count"]:
        raise ValueError("A positive demonstration needs at least one confirmed standard call")
    if positive and metadata["phase"] == "phase_2" and not any(event["kind"] == "explanation" for event in targets["trace"]):
        raise ValueError("A phase_2 positive demonstration needs explicit saved explanations")
    target_path = example / "final/targets.json"
    if phase:
        phase("saving", lambda: _write_new(target_path, _bytes(targets)))
    else:
        _write_new(target_path, _bytes(targets))
    record = {
        "schema_version": 1, "example_id": metadata["example_id"], "phase": metadata["phase"],
        "selected_attempt": selected_attempt, "outcome": outcome, "positive_target": positive,
        "input_ref": _reference(attempt / "input.json"), "request_ref": metadata["request_ref"],
        "targets_ref": _reference(target_path), "parser": targets["parser"],
        "attempts": [{"attempt_id": item.name, "path": str(item.resolve()), "input_ref": _reference(item / "input.json") if (item / "input.json").is_file() else None}
                     for item in sorted((example / "raw").iterdir()) if item.is_dir()],
        "judgments_ref": _reference(example / "evaluation/judgments.jsonl"),
        "judging_turns": len(judgments), "example_count": 1, "action_count": targets["action_count"],
        "split_group": read_json(example / "request.json").get("split_group", metadata["example_id"]),
    }
    if sequence is not None:
        sequence_path = example / "final/phase2-sequence.json"
        save = lambda: _write_new(sequence_path, _bytes(sequence))
        phase("saving", save) if phase else save()
        record.update(phase2_execution_mode="astra_goal", phase2_setup_ref=metadata["phase2_setup_ref"],
                      phase2_sequence_ref=_reference(sequence_path), phase2_quality=sequence["quality"],
                      goal_clock_ref=_reference(attempt / "goal-clock.json"), phase2_closure=closure)
    if execution_ref is not None:
        record.update(executor="python", executor_ref=metadata["executor_ref"], execution_ref=execution_ref)
        if (attempt / "execution-recovery.json").exists():
            record.update(original_execution_status="error",
                          execution_recovery_ref=_reference(attempt / "execution-recovery.json"))
    if phase:
        phase("saving", lambda: _write_new(example / "final/record.json", _bytes(record)))
    else:
        _write_new(example / "final/record.json", _bytes(record))
    return record


def check_example(example_path: str | Path) -> dict:
    example, metadata, _ = _load_example(example_path)
    judgments = _judgments(example)
    attempts = []
    for attempt in sorted((example / "raw").glob("*")):
        if not attempt.is_dir():
            continue
        session = read_json(attempt / "session.json")
        if session.get("example_id") != metadata["example_id"] or session.get("attempt_id") != attempt.name:
            raise ValueError("A saved checkpoint belongs to another attempt")
        events = _events(attempt)
        if session.get("event_sequence") != len(events):
            raise ValueError("Attempt checkpoint does not match its saved event order")
        if metadata.get("phase2_execution_mode") == "astra_goal" and session.get("active") is False:
            require_goal_closure(attempt, session=session, events=events)
        if not (attempt / "input.json").is_file():
            for sequence, event in enumerate(events, 1):
                if event.get("sequence") != sequence or event.get("example_id") != metadata["example_id"] or event.get("attempt_id") != attempt.name:
                    raise ValueError("An incomplete capture has mismatched event identity/order")
                for reference, expected in event.get("raw_hashes", {}).items():
                    if hashlib.sha256(_inside(attempt, reference).read_bytes()).hexdigest() != expected:
                        raise ValueError("An incomplete capture's retained raw evidence changed")
            attempts.append({"attempt_id": attempt.name, "action_count": 0, "active": session.get("active"), "incomplete_capture": True})
            continue
        _verify_input(attempt, metadata)
        parsed = _parse(attempt)
        if (attempt / "execution-recovery.json").exists():
            from .executor import verify_execution
            verify_execution(attempt, metadata)
        attempts.append({"attempt_id": attempt.name, "action_count": parsed["action_count"], "active": session.get("active")})
    finalized = (example / "final/record.json").is_file()
    if finalized:
        record = read_json(example / "final/record.json")
        if record.get("example_id") != metadata["example_id"] or record.get("phase") != metadata["phase"]:
            raise ValueError("The final record belongs to another example")
        if any(record.get(key) != metadata.get(key) for key in ("executor", "executor_ref")):
            raise ValueError("Final record has different executor provenance")
        if any(record.get(key) != metadata.get(key) for key in ("phase2_execution_mode", "phase2_setup_ref")):
            raise ValueError("Final record has different Phase 2 setup provenance")
        attempt = example / "raw" / _id(record["selected_attempt"])
        if metadata.get("executor_ref") is not None:
            from .executor import verify_execution
            verify_execution(attempt, metadata)
            if _verify_reference(record["execution_ref"]) != attempt / "execution-result.json":
                raise ValueError("Final record execution reference belongs to another attempt")
            if (attempt / "execution-recovery.json").exists():
                if (record.get("original_execution_status") != "error"
                        or _verify_reference(record["execution_recovery_ref"]) != attempt / "execution-recovery.json"):
                    raise ValueError("Final record must explicitly preserve original error and certified control recovery")
            elif record.get("execution_recovery_ref") is not None or record.get("original_execution_status") is not None:
                raise ValueError("Final record refers to a control recovery that does not exist")
        if _verify_reference(record["input_ref"]) != attempt / "input.json":
            raise ValueError("Finalized input is not the selected attempt's own input")
        targets_path = _verify_reference(record["targets_ref"])
        if targets_path != example / "final/targets.json":
            raise ValueError("The target reference belongs to another example")
        targets = read_json(targets_path)
        parsed = _parse(attempt)
        saved_parser = targets.get("parser")
        if record.get("parser") != saved_parser:
            raise ValueError("Final record parser identity differs from saved targets")
        if saved_parser != parsed["parser"]:
            canonical_parser = PROJECT_ROOT / "src/data-parser/parser.py"
            archived_parser = canonical_parser.with_name("parser_v1_0.py")
            if (not isinstance(saved_parser, dict)
                    or saved_parser.get("version") != "1.0"
                    or saved_parser.get("source") != str(canonical_parser.resolve())
                    or saved_parser.get("sha256") != "3b45ca996864cc2a57bf9f36bd5d8d95b74e23ec3f64e7600a4ad3aae35870b5"
                    or hashlib.sha256(archived_parser.read_bytes()).hexdigest() != saved_parser["sha256"]):
                raise ValueError("Saved parser provenance is not the current parser or verified original parser")
            parsed["parser"] = saved_parser
        if targets != parsed:
            raise ValueError("Saved targets differ from deterministic selected-attempt parsing")
        matching = [item for item in judgments if item["attempt_id"] == record["selected_attempt"]]
        if not matching or record["outcome"] != matching[-1]["outcome"]:
            raise ValueError("Final outcome differs from the selected instructor judgment")
        expected_positive = record["outcome"] == "successful" and not targets["has_uncertain_execution"]
        if metadata.get("phase2_execution_mode") == "astra_goal":
            if record.get("phase2_closure") != require_goal_closure(attempt):
                raise ValueError("The final goal closure differs from its actual stop/release proof")
            sequence = _phase2_sequence(attempt)
            sequence_path = _verify_reference(record["phase2_sequence_ref"])
            if (sequence_path != example / "final/phase2-sequence.json"
                    or read_json(sequence_path) != sequence or record.get("phase2_quality") != sequence["quality"]):
                raise ValueError("Final Phase 2 sequence differs from its exact saved text/action/result chronology")
            clock_path = _verify_reference(record["goal_clock_ref"])
            if clock_path != attempt / "goal-clock.json":
                raise ValueError("The saved goal clock belongs to another attempt")
            _verify_goal_clock(attempt, metadata)
            expected_positive = expected_positive and sequence["quality"]["complete"]
        if record["positive_target"] != expected_positive:
            raise ValueError("Failed/uncertain evidence cannot become an ordinary positive target")
        _verify_reference(record["judgments_ref"])
        if record["judging_turns"] != len(judgments) or record["action_count"] != targets["action_count"]:
            raise ValueError("Finalized evidence counts do not match saved records")
        if [item["attempt_id"] for item in record["attempts"]] != [item["attempt_id"] for item in attempts]:
            raise ValueError("The final record must retain all attempts")
        for item in record["attempts"]:
            if item["input_ref"] and _verify_reference(item["input_ref"]) != example / "raw" / item["attempt_id"] / "input.json":
                raise ValueError("A retained attempt input reference belongs to another attempt")
    return {"valid": True, "example_id": metadata["example_id"], "attempts": attempts,
            "judging_turns": len(judgments), "finalized": finalized}
