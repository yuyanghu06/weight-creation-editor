"""Astra-only grouped demonstrations; one durable, unqueued command per invocation.

CLI: --attempt DIR --request-id ID --operation OP --payload JSON
Operations: init, open-group, action, observe, finalize, status.
Init payload: example_id, instruction, environment_spec, api_origin, manual_refs.
Action payload: tool, arguments, return_to_text (boolean).
No Qwen loading, simulator startup, resets, or training are performed here.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import time
from urllib import request, error
from urllib.parse import urlsplit

from src.tools import RobotSession, RawReply, TransportError, TOOL_ORDER
from src.tools._transport import _encode_payload


def read(path):
    return json.loads(Path(path).read_bytes())


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(encoded(value)); stream.flush(); os.fsync(stream.fileno())


def atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(encoded(value)); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


class LocalTransport:
    """Cross-platform exact-body transport restricted to the local Isaac API."""
    def __init__(self, origin, timeout=60):
        parsed = urlsplit(origin)
        if (parsed.scheme != "http" or parsed.hostname not in ("localhost", "127.0.0.1")
                or parsed.username or parsed.password or parsed.path not in ("", "/")
                or parsed.query or parsed.fragment):
            raise ValueError("Expected a local HTTP Isaac origin")
        self.origin, self.timeout = origin.rstrip("/"), timeout

    def request(self, method, path, payload=None):
        if method not in ("GET", "POST", "PATCH", "DELETE") or not path.startswith("/v1/"):
            raise ValueError("Unsupported Isaac request")
        body = _encode_payload(payload)
        req = request.Request(self.origin + path, data=body if payload is not None else None,
                              method=method, headers={"Content-Type": "application/json"})
        reply = RawReply(body, b"")
        try:
            with request.build_opener(request.ProxyHandler({})).open(req, timeout=self.timeout) as response:
                reply.response_bytes, reply.http_status = response.read(), response.status
            reply.data = json.loads(reply.response_bytes)
            if not isinstance(reply.data, dict):
                raise ValueError("Expected an object reply")
            return reply
        except (OSError, ValueError, error.HTTPError) as exc:
            if isinstance(exc, error.HTTPError):
                reply.response_bytes, reply.http_status = exc.read(), exc.code
            raise TransportError(str(exc), reply) from exc


class Attempt:
    def __init__(self, directory, transport_factory=LocalTransport, clock=time.time):
        self.directory = Path(directory).resolve()
        self.transport_factory, self.clock = transport_factory, clock

    def record(self, event, raw_files, snapshot):
        for name, body in raw_files.items():
            path = (self.directory / name).resolve()
            if not path.is_relative_to(self.directory):
                raise ValueError("Evidence path leaves attempt")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(body); stream.flush(); os.fsync(stream.fileno())
        refs = set(raw_files)
        refs.update(event[key] for key in ("pre_state_raw_ref", "request_raw_ref", "response_raw_ref",
                     "post_state_raw_ref", "starting_state_raw_ref") if event.get(key))
        event = {**event, "raw_hashes": {name: hashlib.sha256((self.directory / name).read_bytes()).hexdigest()
                                         for name in refs}}
        with (self.directory / "events.jsonl").open("ab") as stream:
            stream.write(encoded(event)); stream.flush(); os.fsync(stream.fileno())
        atomic(self.directory / "session.json", snapshot)

    def invoke(self, operation, payload, request_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", request_id):
            raise ValueError("Invalid request ID")
        self.directory.mkdir(parents=True, exist_ok=True)
        lock = self.directory / "operation.lock"
        with lock.open("x") as stream:
            stream.write(str(os.getpid()))
        try:
            receipt = self.directory / "receipts" / (request_id + ".json")
            identity = {"operation": operation, "payload": payload}
            if operation == "status":
                return {"metadata": read(self.directory / "grouped.json"),
                        "session": read(self.directory / "session.json")}
            if receipt.exists():
                prior = read(receipt)
                if prior["request"] != identity or prior["status"] != "complete":
                    raise ValueError("Request differs or its execution is unresolved; do not replay")
                return prior["result"]
            started = list((self.directory / "receipts").glob("*.json"))
            archival = operation == "finalize" and payload.get("outcome") in ("unsuccessful", "uncertain", "incomplete")
            if any(read(path)["status"] != "complete" for path in started) and not archival:
                raise ValueError("An earlier request is unresolved; do not dispatch again")
            write_new(receipt, {"request": identity, "status": "started", "started_at": self.clock()})
            self.current_receipt = receipt
            result = self._operate(operation, payload)
            atomic(receipt, {"request": identity, "status": "complete", "result": result})
            return result
        finally:
            lock.unlink()

    def _operate(self, operation, payload):
        meta_path = self.directory / "grouped.json"
        if operation == "init":
            meta = {"schema_version": "grouped-phase2-v1", "example_id": payload["example_id"],
                    "instruction": payload["instruction"], "api_origin": payload["api_origin"],
                    "started_at": self.clock(), "wall_seconds": 1200, "motor_cap": 100,
                    "motor_calls": 0, "groups": [], "actions": [], "finalized": False,
                    "manual_refs": payload.get("manual_refs", [])}
            write_new(meta_path, meta)
            write_new(self.directory / "environment-spec.json", payload["environment_spec"])
            write_new(self.directory / "session.json", {"example_id": meta["example_id"],
                      "attempt_id": "attempt-001", "owner": meta["example_id"]})
        else:
            meta = read(meta_path)
        if meta["finalized"]:
            raise ValueError("Attempt is finalized")
        session = RobotSession(read(self.directory / "session.json"),
                               self.transport_factory(meta["api_origin"]),
                               read(self.directory / "environment-spec.json"), self.record)
        expired = self.clock() - meta["started_at"] >= meta["wall_seconds"]
        if operation not in ("finalize",) and expired:
            raise ValueError("Original 1200-second attempt clock exhausted")
        if operation == "init":
            observation = session.start_turn()
            write_new(self.directory / "input.json", {"phase": "phase_2", "example_id": meta["example_id"],
                      "attempt_id": "attempt-001", "instruction": meta["instruction"],
                      "manual_refs": meta["manual_refs"], **observation})
            return observation
        if operation == "open-group":
            explanation = payload["explanation"]
            if not isinstance(explanation, str) or not explanation.strip():
                raise ValueError("A group needs an explicit explanation")
            interrupted = None
            if meta["groups"] and not meta["groups"][-1]["closed"]:
                interrupted = payload.get("interruption_reason")
                if not isinstance(interrupted, str) or not interrupted.strip():
                    raise ValueError("An unfinished group needs a new-observation interruption reason")
                meta["groups"][-1]["interruption"] = {"reason": interrupted,
                     "observation_sequence": session.state["event_sequence"], "recorded_at": self.clock()}
                meta["groups"][-1]["closed"] = True
            group = {"group_id": f"group-{len(meta['groups']) + 1:04d}", "explanation": explanation,
                     "available_observation_sequence": session.state["event_sequence"],
                     "recorded_at": self.clock(), "closed": False}
            write_new(self.directory / "groups" / (group["group_id"] + ".json"), group)
            meta["groups"].append(group); atomic(meta_path, meta)
            return group
        if operation == "observe":
            return session.start_turn()  # Acquires frames/state; emits no stop-turn vector.
        if operation == "action":
            tool, arguments, returned = payload["tool"], payload.get("arguments", {}), payload["return_to_text"]
            if type(returned) is not bool or tool not in (*TOOL_ORDER, "motor_group"):
                raise ValueError("Expected a standard tool and a boolean return choice")
            if not meta["groups"] or meta["groups"][-1]["closed"]:
                raise ValueError("Open an explanation group first")
            motor = tool in TOOL_ORDER[:6] or tool == "motor_group"
            if motor and meta["motor_calls"] >= meta["motor_cap"]:
                raise ValueError("100 motor-call allowance exhausted")
            prior = meta["actions"][-1] if meta["actions"] else None
            if prior and prior.get("status") not in ("issued",):
                raise ValueError("Prior action was not certainly issued")
            decision = {"action_id": len(meta["actions"]) + 1, "group_id": meta["groups"][-1]["group_id"],
                        "tool": tool, "arguments": deepcopy(arguments), "return_to_text": returned,
                        "available_event_sequence": session.state["event_sequence"],
                        "available_observation": deepcopy(session.state["last_observation"]),
                        "recorded_at": self.clock(), "status": "started"}
            write_new(self.directory / "decisions" / f"{decision['action_id']:04d}.json", decision)
            meta["actions"].append(decision)
            if motor:
                meta["motor_calls"] += 1
            atomic(meta_path, meta)  # Both label and allowance are durable BEFORE dispatch.
            if tool == "motor_group":
                result = session.move_group(**arguments)
            elif tool in TOOL_ORDER[:6]:
                result = session.move_joint(tool, **arguments)
            else:
                if arguments:
                    raise ValueError("Stop controls take no arguments")
                result = getattr(session, tool)()
            decision.update(status=result["status"], result_event_sequence=result["sequence"])
            if returned:
                meta["groups"][-1]["closed"] = True
            atomic(meta_path, meta)
            if result["status"] != "issued":
                raise ValueError("Action was rejected/uncertain; inspect evidence without replay")
            if tool == "stop_movement" and not self._release_confirmed():
                raise ValueError("Stop movement did not confirm released:true; do not retry")
            observation = session.start_turn() if session.state["active"] and tool != "stop_turn" else session.state["last_observation"]
            decision["feedback_event_sequence"] = session.state["event_sequence"]
            atomic(meta_path, meta)
            return {"decision": decision, "result": result, "observation": observation}
        if operation == "finalize":
            if payload["outcome"] not in ("successful", "unsuccessful", "uncertain", "incomplete"):
                raise ValueError("Expected an honest bounded-attempt outcome")
            if not isinstance(payload.get("explanation"), str) or not payload["explanation"].strip():
                raise ValueError("An outcome needs its evidence explanation")
            if payload["outcome"] == "successful" and (not meta["actions"] or not meta["groups"][-1]["closed"]):
                raise ValueError("A successful demonstration must finish its explanation group")
            unresolved = [path.name for path in (self.directory / "receipts").glob("*.json")
                          if path != self.current_receipt and read(path)["status"] != "complete"]
            if unresolved or (not session.state.get("known_state", False) and not self._release_confirmed()):
                if payload["outcome"] == "successful":
                    raise ValueError("Unknown execution cannot become a successful demonstration")
                # Archival only: preserve every pending marker and issue NO request,
                # including release. Root must resolve ownership before scene changes.
                released = self._release_confirmed()
                meta.update(finalized=True, outcome=payload["outcome"], outcome_explanation=payload["explanation"],
                            finalized_at=self.clock(), control_released=released,
                            archival_only=True, unresolved_receipts=unresolved,
                            requires_root_closure=not released)
                atomic(meta_path, meta)
                return meta
            if session.state.get("lease_id"):
                reply, _ = session._read_request("DELETE", "/v1/lease/" + session.state["lease_id"], None, "final-release")
                if reply.data.get("released") is not True:
                    raise ValueError("Control release not confirmed; do not retry")
                session.state.update(lease_id=None, active=False)
                atomic(self.directory / "session.json", session.snapshot())
            if not self._release_confirmed():
                raise ValueError("No exact successful control-release receipt")
            meta.update(finalized=True, outcome=payload["outcome"], outcome_explanation=payload["explanation"],
                        finalized_at=self.clock(), control_released=True)
            atomic(meta_path, meta)
            return meta
        raise ValueError("Unknown operation")

    def _release_confirmed(self):
        if not (self.directory / "events.jsonl").exists():
            return False
        events = [json.loads(line) for line in (self.directory / "events.jsonl").read_bytes().splitlines()]
        releases = [event for event in events if event.get("method") == "DELETE"
                    and event.get("path", "").startswith("/v1/lease/")]
        return bool(releases and releases[-1]["status"] == "captured"
                    and read(self.directory / releases[-1]["response_raw_ref"]).get("released") is True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--request-id", required=True)
    parser.add_argument("--operation", required=True)
    parser.add_argument("--payload", default="{}")
    args = parser.parse_args(argv)
    result = Attempt(args.attempt).invoke(args.operation, json.loads(args.payload), args.request_id)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
