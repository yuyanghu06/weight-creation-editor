"""Prepare immutable, causal Phase 1 traces from the existing checked export.

This module reads demonstrations. It never contacts the simulator or changes a
record, and it never derives a numerical action label itself.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

ACTION_TOKEN = "<|robot_action|>"
VECTOR_ORDER = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
                "wrist_roll", "gripper", "stop_turn", "stop_movement"]


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class VerifiedFiles:
    """Verify each referenced source once, recording its exact content hash."""

    def __init__(self):
        self.sources = {}

    def check(self, path, expected=None):
        path = Path(path).resolve()
        key = str(path)
        if key not in self.sources:
            self.sources[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        digest = self.sources[key]
        if expected is not None and digest != expected:
            raise ValueError(f"Changed dataset source: {path}")
        return {"path": key, "sha256": digest}

    def ref(self, value, base):
        path = Path(value["path"])
        return self.check(path if path.is_absolute() else Path(base) / path,
                          value["sha256"])


def _text(text):
    return {"type": "text", "text": text}


def _state(raw):
    """Keep actual returned state, without transport IDs or future criteria."""
    body = raw.get("body", raw)
    if isinstance(body, dict) and isinstance(body.get("state"), dict):
        return body["state"]
    return body


def build_trace(example_directory, links, vectors, verifier=None):
    """Build one whole trace; action labels come exclusively from export rows."""
    example = Path(example_directory).resolve()
    verified = verifier or VerifiedFiles()
    record = _json(example / "final/record.json")
    if record["phase"] != "phase_1" or record["outcome"] != "successful" or record["positive_target"] is not True:
        raise ValueError(f"Not a successful Phase 1 target: {example.name}")
    verified.check(example / "final/record.json")
    for name in ("input_ref", "request_ref", "targets_ref"):
        verified.ref(record[name], example)
    request = _json(record["request_ref"]["path"])
    attempt = example / "raw" / record["selected_attempt"]
    original = _json(attempt / "input.json")
    targets = _json(example / "final/targets.json")
    if targets["has_uncertain_execution"] is not False or targets["vector_order"] != VECTOR_ORDER:
        raise ValueError("Uncertain execution or unexpected action order")
    verified.check(attempt / targets["events_ref"], targets["events_sha256"])
    verified.check(attempt / "input.json", targets["input_sha256"])
    events = [json.loads(line) for line in (attempt / "events.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if events != targets["trace"]:
        raise ValueError("Final targets disagree with the original event log")
    event_sequences = [event["sequence"] for event in events]
    if event_sequences != sorted(set(event_sequences)):
        raise ValueError("Event order is not strictly increasing")
    for event in events:
        for relative, digest in event.get("raw_hashes", {}).items():
            verified.check(attempt / relative, digest)
    manuals = []
    for ref in original["manual_refs"]:
        checked = verified.ref(ref, example)
        manuals.append(f"Original manual: {Path(checked['path']).name}\n" + Path(checked["path"]).read_text(encoding="utf-8"))
    contract = ("You control the six named robot joints using relative radians. "
                "Follow the task and the actual observations. Emit the trained action marker when ready "
                "for one numerical action. Its eight entries are " + ", ".join(VECTOR_ORDER) + ". "
                "The first six are relative radians; the last two are separate yes/no stop controls. "
                "The numerical head also returns a separate return-to-text signal. "
                "A tool result is available only after that action. Do not invent future results.\n\n")
    system = contract + "\n\n".join(manuals)
    if ACTION_TOKEN in system or ACTION_TOKEN in request["instruction"]:
        raise ValueError("The action marker may appear only at supervised assistant boundaries")
    messages = [{"role": "system", "content": [_text(system)]}]
    pending = [_text("Task: " + request["instruction"])]
    indexed = {}
    for link in sorted(links, key=lambda row: row["target_index"]):
        target = targets["targets"][link["target_index"] - 1]
        vector = vectors[link["line"] - 1]
        if target["event_sequence"] != link["event_sequence"] or target["vector"] != vector:
            raise ValueError("Export label and its original parser target disagree")
        if target["source_refs"] != link["source_refs"] or target["turn_id"] != link["turn_id"]:
            raise ValueError("Export action source/order mismatch")
        if len(vector) != 8 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in vector[:6]):
            raise ValueError("Invalid eight-entry numerical action")
        if any(v not in (0, 1, False, True) for v in vector[6:]) or (any(vector[:6]) and any(vector[6:])):
            raise ValueError("Mixed movement and stop controls")
        if target.get("action_start") is not True or target.get("return_to_text") is not True:
            raise ValueError("Missing original switching target")
        indexed[target["event_sequence"]] = (link, target, vector)
    if len(indexed) != len(targets["targets"]):
        raise ValueError("Export does not cover the complete successful demonstration")
    actions, causal = [], []
    seen_raw = set(original.get("raw_hashes", {}))
    for event in events:
        sequence = event["sequence"]
        if sequence in indexed:
            link, target, vector = indexed[sequence]
            if event["kind"] not in ("issued", "control"):
                raise ValueError("Target is not an actually issued action/control")
            pre_ref = target["source_refs"].get("pre_state_raw_ref")
            if pre_ref:
                if pre_ref not in seen_raw:
                    raise ValueError("Pre-action state was not available before the action")
                pending.append(_text("Latest confirmed pre-action state: " + _canonical(_state(_json(attempt / pre_ref)))))
            messages.append({"role": "user", "content": pending})
            messages.append({"role": "assistant", "content": [_text(ACTION_TOKEN)]})
            actions.append({"vector": [*vector[:6], *map(int, vector[6:])], "return_to_text": 1,
                            "event_sequence": sequence, "export_line": link["line"],
                            "turn_id": target["turn_id"]})
            causal.append({"action_event_sequence": sequence, "assistant_message_index": len(messages) - 1})
            # These values enter AFTER their assistant boundary, never before it.
            response = event.get("response_raw_ref")
            feedback = {"tool": event["tool"], "arguments": event.get("arguments", {}),
                        "status": event["status"]}
            if response:
                feedback["actual_result"] = _json(attempt / response)
            pending = [_text("Actual completed tool result: " + _canonical(feedback))]
        elif event["kind"] == "observation" and event["status"] == "confirmed" and "state" in event:
            pending.append(_text("Confirmed observation: " + _canonical(event["state"])))
            for image in event["image_refs"]:
                path = (attempt / image["path"]).resolve()
                verified.check(path)
                pending.append(_text(image["camera"] + " camera:"))
                pending.append({"type": "image", "image": str(path)})
        seen_raw.update(event.get("raw_hashes", {}))
    if len(actions) != len(links):
        raise ValueError("A canonical action was lost from the chronological trace")
    if pending:
        messages.append({"role": "user", "content": pending})
    instruction_key = re.sub(r"\s+", " ", request["instruction"]).strip().lower()
    action_key = _canonical([action["vector"] for action in actions])
    return {"schema_version": 1, "example_id": example.name,
            "messages": messages, "actions": actions, "causal_boundaries": causal,
            "instruction_group_key": hashlib.sha256(instruction_key.encode()).hexdigest(),
            "action_group_key": hashlib.sha256(action_key.encode()).hexdigest(),
            "source_refs": {"record": verified.check(example / "final/record.json"),
                            "input": record["input_ref"], "request": record["request_ref"],
                            "targets": record["targets_ref"]}}


def assign_splits(traces, seed=42):
    """Keep connected repeated instructions OR complete action patterns together."""
    parent = {trace["example_id"]: trace["example_id"] for trace in traces}

    def find(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    seen = {}
    for trace in traces:
        for kind in ("instruction_group_key", "action_group_key"):
            key = (kind, trace[kind])
            if key in seen:
                a, b = find(trace["example_id"]), find(seen[key])
                parent[max(a, b)] = min(a, b)
            seen[key] = trace["example_id"]
    groups = defaultdict(list)
    for trace in traces:
        groups[find(trace["example_id"])].append(trace)
    for members in groups.values():
        identity = hashlib.sha256(_canonical(sorted(t["example_id"] for t in members)).encode()).hexdigest()
        value = int(hashlib.sha256(f"{seed}:{identity}".encode()).hexdigest()[:8], 16) / 2**32
        split = "train" if value < .8 else "validation" if value < .9 else "test"
        for trace in members:
            trace["group_id"] = identity
            trace["split"] = split
    return traces


def validate_source_profile(project_root, source_profile):
    """Verify the accepted complete release before trusting any prepared cache."""
    root = Path(project_root).resolve()
    if source_profile.get("name") != "phase1-large-v1":
        raise ValueError("Unknown Phase 1 source profile")
    verified = VerifiedFiles()
    receipt_ref = verified.ref(source_profile["accepted_source"], root)
    receipt = _json(receipt_ref["path"])
    if (receipt.get("status") != "ACCEPTED_COMPLETE_PHASE1_LARGE_RELEASE"
            or receipt.get("decision") != "ACCEPT" or receipt.get("scope") != "DATA_ONLY"
            or receipt.get("collection_id") != "phase1-large-v1"
            or receipt.get("collection_complete") is not True
            or receipt.get("all_attempts_finalized") is not True
            or receipt.get("counts", {}).get("finalized_attempts") != 1000):
        raise ValueError("The source profile requires the accepted, finalized 1,000-attempt release")
    refs = {name: verified.ref(receipt[name], root) for name in (
        "manifest", "vector_export", "input_index", "completed_audit", "reviewer_acceptance",
        "preservation", "native_instructor_attestation", "collection_config", "collection_pins", "accepted_plan")}
    manifest = _json(refs["manifest"]["path"])
    audit = _json(refs["completed_audit"]["path"])
    acceptance = _json(refs["reviewer_acceptance"]["path"])
    index = _json(refs["input_index"]["path"])
    if (manifest.get("collection_id") != "phase1-large-v1"
            or acceptance.get("decision") != "ACCEPT"
            or acceptance.get("scope") != "COMPLETE_PHASE1_LARGE_DATA_ONLY"
            or acceptance.get("counts") != receipt["counts"]
            or audit.get("collection_audit_complete") is not True
            or audit.get("passed_for_requested_scope") is not True
            or audit.get("errors") != [] or audit.get("unfinalized_examples") != []
            or audit.get("unresolved_attempts") != [] or audit.get("missing_examples") != 0
            or audit.get("observed", {}).get("examples") != 1000
            or audit.get("manifest_sha256") != refs["manifest"]["sha256"]):
        raise ValueError("The completed source audit or independent acceptance does not match this release")
    if (verified.check(index["manifest_path"], index["manifest_sha256"]) != refs["manifest"]
            or verified.check(index["vector_path"], index["vector_sha256"]) != refs["vector_export"]):
        raise ValueError("The export index points outside its accepted release")
    items = manifest["examples"]
    ids = [item["example_id"] for item in items]
    if (len(ids) != 1000 or len(set(ids)) != 1000
            or any(not name.startswith("phase1-large-v1-") for name in ids)
            or sum(len(item["steps"]) for item in items) != 1700):
        raise ValueError("The source manifest is partial, foreign or outside the fixed collection scope")
    positive, fingerprints, outcomes = {}, [], Counter()
    for item in items:
        eid = item["example_id"]
        if not re.fullmatch(r"phase1-large-v1-(?:single|sequence|coordinated)-[0-9]{3}", eid):
            raise ValueError("Foreign example in the larger-movement release")
        example = root / "data/phase_1" / eid
        record_ref = verified.check(example / "final/record.json")
        record = _json(record_ref["path"])
        if (record.get("example_id") != eid or record.get("phase") != "phase_1"
                or record.get("outcome") not in {"successful", "unsuccessful", "uncertain"}):
            raise ValueError("A collection attempt is missing its matching finalized outcome")
        request_ref = verified.ref(record["request_ref"], example)
        if request_ref["sha256"] != item["request_sha256"]:
            raise ValueError("A finalized request differs from the frozen release manifest")
        targets_ref = verified.ref(record["targets_ref"], example)
        targets = _json(targets_ref["path"])
        outcomes[record["outcome"]] += 1
        fingerprints.append([eid, record_ref["sha256"], targets_ref["sha256"]])
        if record["outcome"] == "successful":
            if record.get("positive_target") is not True or targets.get("has_uncertain_execution") is not False:
                raise ValueError("A successful source must be positive with certain execution")
            positive[eid] = len(targets["targets"])
            if positive[eid] != record["action_count"]:
                raise ValueError("A positive example's action count differs from its canonical targets")
        elif record.get("positive_target") is not False:
            raise ValueError("A failed or uncertain example cannot supply positive targets")
    counts = receipt["counts"]
    actions = sum(positive.values())
    if (len(positive) != counts["successful_positive_examples"]
            or actions != counts["positive_export_labels"]
            or outcomes["unsuccessful"] != counts["unsuccessful_examples"]
            or outcomes["uncertain"] != counts["uncertain_examples"]
            or index["positive_examples"] != len(positive) or index["vectors"] != actions
            or Counter(link["example_id"] for link in index["links"]) != Counter(positive)):
        raise ValueError("Derived source outcomes and action counts disagree with the accepted full export")
    return {"name": source_profile["name"], "accepted_source_ref": receipt_ref,
            "references": refs, "finalized_attempts": len(ids), "examples": len(positive),
            "actions": actions, "positive_example_ids": sorted(positive),
            "final_records_sha256": hashlib.sha256(_canonical(fingerprints).encode()).hexdigest()}


def validate_prepared_source(project_root, prepared_directory, source_profile):
    """Reject an old or foreign prepared cache even when its files are intact."""
    identity = validate_source_profile(project_root, source_profile)
    manifest = _json(Path(prepared_directory) / "manifest.json")
    split_ids = [eid for ids in manifest.get("split_ids", {}).values() for eid in ids]
    if (manifest.get("source_profile_identity") != identity
            or manifest["examples"] != identity["examples"] or manifest["actions"] != identity["actions"]
            or sorted(split_ids) != identity["positive_example_ids"]):
        raise ValueError("Prepared cache belongs to another or incomplete source profile")
    return identity


def prepare_dataset(project_root, output_directory, source_profile=None):
    root, output = Path(project_root).resolve(), Path(output_directory).resolve()
    if output == root / "data/phase_1" or output.is_relative_to(root / "data/phase_1") or output.is_relative_to(root / "data/phase_2"):
        raise ValueError("Prepared inputs must stay outside original demonstration folders")
    identity = validate_source_profile(root, source_profile) if source_profile is not None else None
    if (output / "manifest.json").exists():
        cached = _json(output / "manifest.json")
        if cached.get("source_profile_identity") != identity:
            raise ValueError("Prepared cache belongs to another source profile")
        if identity is not None:
            ids = [eid for rows in cached.get("split_ids", {}).values() for eid in rows]
            if (cached["examples"] != identity["examples"] or cached["actions"] != identity["actions"]
                    or sorted(ids) != identity["positive_example_ids"]):
                raise ValueError("Prepared cache is incomplete for the accepted source profile")
        load_traces(output)
        return cached
    if output.exists() and any(output.iterdir()):
        raise ValueError("Prepared output must be new and empty")
    index_path = (Path(identity["references"]["input_index"]["path"]) if identity is not None
                  else root / "milestones/phase-1-pilot/export-input-index.json")
    index = _json(index_path)
    verified = VerifiedFiles()
    index_ref = verified.check(index_path)
    vector_ref = verified.check(index["vector_path"], index["vector_sha256"])
    verified.check(index["manifest_path"], index["manifest_sha256"])
    vectors = [json.loads(line) for line in Path(index["vector_path"]).read_text(encoding="utf-8").splitlines() if line]
    links = index["links"]
    expected_actions = identity["actions"] if identity is not None else 4391
    expected_examples = identity["examples"] if identity is not None else 999
    if len(vectors) != expected_actions or len(links) != len(vectors) or [row["line"] for row in links] != list(range(1, len(vectors) + 1)):
        raise ValueError(f"Expected the completed {expected_actions:,}-vector Phase 1 export")
    grouped = defaultdict(list)
    for link in links:
        grouped[link["example_id"]].append(link)
    if len(grouped) != expected_examples or index["positive_examples"] != expected_examples:
        raise ValueError(f"Expected exactly {expected_examples} successful Phase 1 demonstrations")
    traces = assign_splits([build_trace(root / "data/phase_1" / eid, rows, vectors, verified)
                            for eid, rows in sorted(grouped.items())])
    counts = dict(Counter(trace["split"] for trace in traces))
    if set(counts) != {"train", "validation", "test"}:
        raise ValueError("All three whole-group splits must be nonempty")
    content = "".join(_canonical(trace) + "\n" for trace in traces).encode("utf-8")
    manifest = {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "stage": "phase_1", "examples": len(traces), "actions": len(vectors),
                "action_token": ACTION_TOKEN, "vector_order": VECTOR_ORDER,
                "return_to_text": "Separate binary action-head output; not a ninth robot entry",
                "split_seed": 42, "split_policy": "Whole demonstration and connected identical instruction OR complete action sequence; deterministic 80/10/10 group hash buckets",
                "split_counts": counts, "groups": len({trace["group_id"] for trace in traces}),
                "split_ids": {split: [t["example_id"] for t in traces if t["split"] == split] for split in counts},
                "excluded": index["excluded"], "export_index_ref": index_ref,
                "vector_ref": vector_ref, "traces_sha256": hashlib.sha256(content).hexdigest(),
                "verified_sources": [{"path": p, "sha256": h} for p, h in sorted(verified.sources.items())],
                "input_policy": "All three original manuals once, original task, chronological confirmed front/wrist images and actual state/results. Current action labels and future observations never precede their action. Phase1 assistant targets contain the marker only; no invented explanations.",
                "training_scope": "Stage1 only. All retained Phase2 data remains unchanged and is not trained by this manifest."}
    if identity is not None:
        manifest["source_profile_identity"] = identity
    output.mkdir(parents=True, exist_ok=True)
    (output / "traces.jsonl").write_bytes(content)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def load_traces(prepared_directory, split=None):
    folder = Path(prepared_directory)
    manifest = _json(folder / "manifest.json")
    data = (folder / "traces.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["traces_sha256"]:
        raise ValueError("Prepared training traces changed")
    traces = [json.loads(line) for line in data.decode("utf-8").splitlines() if line]
    if len(traces) != manifest["examples"]:
        raise ValueError("Prepared trace count changed")
    # Images remain in the original folders instead of being copied into JSONL.
    # Verify the pinned originals before a reused preparation can read them.
    verified = VerifiedFiles()
    for source in manifest["verified_sources"]:
        verified.ref(source, folder)
    return [trace for trace in traces if split is None or trace["split"] == split]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--output-directory", required=True)
    args = parser.parse_args()
    manifest = prepare_dataset(args.project_root, args.output_directory)
    print(json.dumps({key: manifest[key] for key in
                      ("stage", "examples", "actions", "groups", "split_counts", "excluded", "traces_sha256")}, indent=2))


if __name__ == "__main__":
    main()
