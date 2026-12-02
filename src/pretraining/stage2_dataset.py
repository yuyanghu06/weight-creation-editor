"""Prepare accepted Phase2 observation-turn windows without changing records."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

from .dataset import ACTION_TOKEN, VECTOR_ORDER, VerifiedFiles, _canonical, _text


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    from .train import sha256
    return sha256(path)


def verify_source(root, source_ref):
    root = Path(root).resolve()
    verified = VerifiedFiles()
    accepted_ref = verified.ref(source_ref, root)
    accepted = read(accepted_ref["path"])
    if (accepted.get("decision") != "ACCEPT" or accepted.get("status") != "ACCEPTED_RETAINED_PHASE2_POSITIVE_SOURCES_FOR_STAGE2_PREPARATION"
            or accepted.get("eligible_actions") != 141 or accepted.get("eligible_explanations") != 141):
        raise ValueError("Stage2 requires its exact accepted three-demonstration release")
    for value in accepted.values():
        if isinstance(value, dict) and "path" in value and "sha256" in value:
            verified.ref(value, root)
    audit = read(root / accepted["audit"]["path"])
    inventory = read(root / accepted["retained_inventory"]["path"])
    for name, expected in inventory["files"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Retained Phase2 evidence changed: {name}")
    for name, expected in audit["source_hashes_unchanged"].items():
        verified.check(root / name, expected)
    membership = read(root / accepted["membership"]["path"])
    ids = [item["example_id"] for item in membership["retained_ten_minute_successes"]]
    ids += [eid for batch in membership["authorized_twenty_minute_batches"] for eid in batch["example_ids"]]
    if sorted(path.name for path in (root / "data/phase_2").iterdir() if path.is_dir()) != sorted(ids):
        raise ValueError("Retained Phase2 membership changed")
    if any((root / "data/phase_2" / eid).exists() for eid in membership["discarded_ten_minute_ids"]):
        raise ValueError("A discarded Phase2 attempt was restored")
    if accepted["explicit_split"] != {"train": ["phase2-lift-hold-008", "phase2-push-target-008"],
                                      "validation": ["phase2-push-target-009"], "test": []}:
        raise ValueError("Stage2 whole-demonstration split differs from the accepted plan")
    return {"accepted_source": accepted_ref, "split": accepted["explicit_split"],
            "context_policy": accepted["context_policy"], "retained_files": len(inventory["files"]),
            "references": [{"path": path, "sha256": value} for path, value in sorted(verified.sources.items())]}


def build_windows(example_directory, split, verifier=None):
    """Join each target's actual returned feedback across stop_turn rollover."""
    from .collection.phase2_export import _serialize
    example = Path(example_directory).resolve()
    verified = verifier or VerifiedFiles()
    record = read(example / "final/record.json")
    if record["phase"] != "phase_2" or record["outcome"] != "successful" or record["positive_target"] is not True:
        raise ValueError("Only successful, certain, complete Phase2 records are positive targets")
    verified.check(example / "final/record.json")
    for key in ("input_ref", "request_ref", "targets_ref", "phase2_sequence_ref"):
        verified.ref(record[key], example)
    attempt = example / "raw" / record["selected_attempt"]
    serialized = _serialize(attempt)
    if (serialized != read(record["phase2_sequence_ref"]["path"]) or not serialized["quality"]["complete"]
            or serialized["has_uncertain_execution"] or serialized["vector_order"] != VECTOR_ORDER):
        raise ValueError("Canonical Phase2 labels or explanation chronology changed")
    original, request = read(attempt / "input.json"), read(example / "request.json")
    manuals = []
    for ref in original["manual_refs"]:
        p = Path(verified.ref(ref, example)["path"])
        manuals.append("Original manual: " + p.name + "\n" + p.read_text(encoding="utf-8"))
    contract = ("You control six named robot joints using relative radians. Follow the task and actual observations. "
                "Explain before each numerical action. Emit the trained action marker for one numerical action. "
                "Its eight entries are shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper, stop_turn, stop_movement. "
                "The first six are relative radians; the last two are separate yes/no stop controls. "
                "Return-to-text is separate. A tool result is available only after that action. Do not invent future results.\n\n")
    sequence = serialized["sequence"]
    anchors = [entry for entry in sequence if entry["kind"] == "observation"
               and entry["observation"].get("status") == "confirmed" and "state" in entry["observation"]]
    if len({entry["turn_id"] for entry in anchors}) != len(anchors):
        raise ValueError("An observation turn has more than one starting anchor")
    windows, seen_vectors, seen_text = [], [], []
    for number, anchor in enumerate(anchors, 1):
        turn = anchor["turn_id"]
        vectors = [entry for entry in sequence if entry["kind"] == "vector" and entry["turn_id"] == turn]
        texts = [entry for entry in sequence if entry["kind"] == "text" and entry["turn_id"] == turn]
        requests = {entry["action_request_sequence"] for entry in vectors}
        own = [entry for entry in sequence if entry["kind"] == "tool_result" and entry["action_request_sequence"] in requests]
        returns = {entry["action_request_sequence"]: entry for entry in sequence if entry["kind"] == "return_to_text"
                   and entry["action_request_sequence"] in requests}
        if not vectors or len(texts) != len(vectors) or len(own) != len(vectors) or len(returns) != len(vectors):
            raise ValueError("Each window needs one original explanation and completed return per action")
        first_text = min(entry["event_sequence"] for entry in texts)
        prior = [entry for entry in sequence if entry["kind"] == "tool_result"
                 and anchor["event_sequence"] < entry["event_sequence"] < first_text
                 and entry["action_request_sequence"] not in requests]
        messages = [{"role": "system", "content": [_text(contract + "\n\n".join(manuals))]}]
        observation = anchor["observation"]
        pending = [_text("Task: " + request["instruction"]), _text("Confirmed observation: " + _canonical(observation["state"]))]
        images = observation["image_refs"]
        if [item["camera"] for item in images] != ["front", "wrist"]:
            raise ValueError("A window needs its original front and wrist frames")
        for image in images:
            p = attempt / image["path"]
            verified.check(p)
            pending.extend([_text(image["camera"] + " camera:"), {"type": "image", "image": str(p)}])
        actions = []

        def flush():
            nonlocal pending
            if pending:
                messages.append({"role": "user", "content": pending})
                pending = []

        for entry in sorted([*texts, *vectors, *own, *prior], key=lambda value: value["event_sequence"]):
            if entry["kind"] == "text":
                flush()
                if ACTION_TOKEN in entry["text"]:
                    raise ValueError("Teacher text contains an unrecorded action marker")
                messages.append({"role": "assistant", "content": [_text(entry["text"])], "stage2_supervise": True,
                                 "explanation_sequence": entry["event_sequence"]})
            elif entry["kind"] == "vector":
                flush()
                feedback = next(item for item in own if item["action_request_sequence"] == entry["action_request_sequence"])
                if (messages[-1].get("explanation_sequence") != entry["explanation_sequence"]
                        or not anchor["event_sequence"] < entry["explanation_sequence"] < entry["event_sequence"] < entry["target_event_sequence"] < feedback["event_sequence"]
                        or returns[entry["action_request_sequence"]]["completed_feedback_sequence"] != feedback["event_sequence"]):
                    raise ValueError("An action explanation, request or returned-feedback boundary is out of order")
                messages[-1]["content"].append(_text(ACTION_TOKEN))
                target = serialized["vector_links"][entry["vector_index"] - 1]
                if target["event_sequence"] != entry["target_event_sequence"]:
                    raise ValueError("Action request does not reference its canonical vector")
                actions.append({"vector": [*target["vector"][:6], *map(int, target["vector"][6:])], "return_to_text": 1,
                                "vector_index": entry["vector_index"], "event_sequence": entry["target_event_sequence"],
                                "action_request_sequence": entry["action_request_sequence"], "explanation_sequence": entry["explanation_sequence"],
                                "feedback_sequence": feedback["event_sequence"]})
            else:
                event = entry["result"]
                feedback = {"tool": event["tool"], "arguments": event.get("arguments", {}), "status": event["status"]}
                if event.get("response_raw_ref"):
                    p = attempt / event["response_raw_ref"]
                    verified.check(p)
                    feedback["actual_result"] = read(p)
                pending.append(_text("Actual completed tool result: " + _canonical(feedback)))
        flush()
        indices = [entry["vector_index"] for entry in vectors]
        text_indices = [entry["event_sequence"] for entry in texts]
        seen_vectors.extend(indices)
        seen_text.extend(text_indices)
        windows.append({"schema_version": 1, "window_id": f"{example.name}-turn-{number:03d}", "example_id": example.name,
                        "group_id": record["split_group"], "split": split, "turn_id": turn,
                        "anchor_observation_sequence": anchor["event_sequence"], "vector_indices": indices,
                        "text_event_sequences": text_indices, "prior_boundary_feedback_context_only": [item["event_sequence"] for item in prior],
                        "explanations": [entry["text"] for entry in texts], "messages": messages, "actions": actions})
    if (sorted(seen_vectors) != list(range(1, serialized["action_count"] + 1))
            or len(set(seen_text)) != len(seen_text) or len(seen_text) != len(seen_vectors)):
        raise ValueError("Each canonical action and explanation must be supervised exactly once")
    return windows


def prepare_dataset(root, output, source_ref):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.is_relative_to(root / "data/phase_1") or output.is_relative_to(root / "data/phase_2"):
        raise ValueError("Prepared windows cannot modify original demonstrations")
    identity = verify_source(root, source_ref)
    if (output / "manifest.json").exists():
        manifest = read(output / "manifest.json")
        if manifest["source_identity"] != identity:
            raise ValueError("Prepared Stage2 source identity changed")
        load_windows(output)
        return manifest
    if output.exists() and any(output.iterdir()):
        raise ValueError("Stage2 preparation requires a new empty directory")
    verified = VerifiedFiles()
    windows = [window for split in ("train", "validation") for eid in identity["split"][split]
               for window in build_windows(root / "data/phase_2" / eid, split, verified)]
    counts = dict(Counter(window["split"] for window in windows))
    actions = {split: sum(len(window["actions"]) for window in windows if window["split"] == split) for split in counts}
    if counts != {"train": 37, "validation": 12} or actions != {"train": 103, "validation": 38}:
        raise ValueError("Stage2 preparation differs from the accepted 49-window/141-action coverage")
    content = "".join(_canonical(window) + "\n" for window in windows).encode()
    manifest = {"schema_version": 1, "stage": "phase_2", "project_root": str(root), "source_ref": source_ref,
                "source_identity": identity, "windows": len(windows), "actions": 141, "split_counts": counts,
                "split_actions": actions, "whole_demonstrations": 3, "windows_sha256": hashlib.sha256(content).hexdigest(),
                "verified_sources": [{"path": p, "sha256": h} for p, h in sorted(verified.sources.items())],
                "context_policy": identity["context_policy"]}
    output.mkdir(parents=True, exist_ok=True)
    (output / "windows.jsonl").write_bytes(content)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_windows(prepared, split=None):
    prepared = Path(prepared)
    manifest = read(prepared / "manifest.json")
    if verify_source(manifest["project_root"], manifest["source_ref"]) != manifest["source_identity"]:
        raise ValueError("Stage2 source changed before prepared-cache use")
    if digest(prepared / "windows.jsonl") != manifest["windows_sha256"]:
        raise ValueError("Prepared Stage2 windows changed")
    verified = VerifiedFiles()
    for ref in manifest["verified_sources"]:
        verified.ref(ref, prepared)
    windows = [json.loads(line) for line in (prepared / "windows.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(windows) != 49 or sum(len(window["actions"]) for window in windows) != 141:
        raise ValueError("Prepared Stage2 coverage changed")
    return [window for window in windows if split is None or window["split"] == split]
