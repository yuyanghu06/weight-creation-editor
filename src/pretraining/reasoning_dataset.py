"""Prepare explicitly selected portable grouped demonstrations, without editing evidence."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from .model import ACTION_TOKEN, VECTOR_ORDER

VERSION = "robot-reasoning-v1"


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def checked_path(root, relative):
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file():
        raise ValueError("Missing or out-of-export evidence: " + str(relative))
    return path


def verify_export(directory, expected=None):
    directory = Path(directory).resolve()
    if expected is not None and digest(directory / "manifest.json") != expected:
        raise ValueError("Selected grouped-export manifest changed")
    manifest = read(directory / "manifest.json")
    if manifest.get("schema_version") != "grouped-phase2-v1":
        raise ValueError("Expected a portable grouped Phase2 export")
    actual = {p.relative_to(directory).as_posix(): digest(p) for p in directory.rglob("*")
              if p.is_file() and p != directory / "manifest.json"}
    if actual != manifest["files"]:
        raise ValueError("Portable grouped evidence inventory changed")
    for name in manifest["files"]:
        checked_path(directory, name)
    rows = [json.loads(line) for line in (directory / "dataset.jsonl").read_bytes().splitlines() if line.strip()]
    if len(rows) != 1:
        raise ValueError("Select individual portable episode directories")
    return rows[0]


def _observation(action):
    value = action.get("available_observation")
    return value if value is not None else json.loads(action["available_observation_json"])


def _arguments(action):
    return action.get("arguments", json.loads(action.get("arguments_json", "{}")))


def build_episode(directory, split, manual_refs=None, expected_manifest=None):
    """One full causal history; no fixed episode/action counts or invented explanations."""
    from .reasoning_format import assistant_message, observation_message, feedback_message

    if split not in ("train", "validation"):
        raise ValueError("Training preparation accepts train/validation only; test stays untouched")
    directory = Path(directory).resolve()
    episode = verify_export(directory, expected_manifest)
    if (episode.get("positive_target") is not True or episode.get("outcome") != "successful"
            or episode.get("has_uncertain_execution") or episode.get("control_released") is not True
            or episode.get("requires_root_closure") or episode.get("return_label_timing") != "pre_dispatch"
            or episode["vector_order"] != VECTOR_ORDER):
        raise ValueError("Only complete, certain, positively labelled episodes are training targets")
    evidence = checked_path(directory, episode.get("evidence_directory", "evidence") + "/input.json").parent
    original = read(evidence / "input.json")
    original_refs = original.get("manual_refs", [])
    supplied = manual_refs if manual_refs is not None else original_refs
    by_hash = {ref["sha256"]: ref for ref in supplied}
    manuals, manual_sources = [], []
    for ref in original_refs:
        if ref["sha256"] not in by_hash:
            raise ValueError("Bind an accessible local copy of every recorded manual")
        bound = by_hash[ref["sha256"]]
        path = Path(bound["path"]).resolve()
        if digest(path) != ref["sha256"]:
            raise ValueError("A recorded manual changed")
        manuals.append("Original manual: " + Path(ref["path"]).name + "\n" + path.read_text(encoding="utf-8"))
        manual_sources.append({"path": str(path), "sha256": ref["sha256"]})
    messages = [{"role": "system", "content": [{"type": "text", "text":
        "Follow the task and actual observations. Produce reasoning inside <think>, then request numerical actions. "
        "The numerical head supplies six relative-radian movements, two separate stop controls and a separate return-to-reasoning choice. "
        "Continue directly in motor mode when return is false. Do not produce a separate final written answer.\n\n"
        + "\n\n".join(manuals)}]}]
    events = {e["sequence"]: e for e in (json.loads(line) for line in (evidence / "events.jsonl").read_bytes().splitlines())}
    groups = {g["group_id"]: g for g in episode["groups"]}
    if len(groups) != len(episode["groups"]):
        raise ValueError("Duplicate explanation group")
    actions, seen_groups, previous, previous_result = [], [], None, 0
    for index, action in enumerate(episode["actions"], 1):
        group = groups[action["group_id"]]
        if (action["action_id"] != index or type(action["return_to_text"]) is not bool
                or action["status"] != "issued"):
            raise ValueError("Invalid issued action or pre-dispatch return choice")
        available, result_sequence = action["available_event_sequence"], action["result_event_sequence"]
        if not previous_result <= available < result_sequence:
            raise ValueError("Action chronology changed")
        result = events[result_sequence]
        if (result.get("status") != "issued" or result.get("tool") != action["tool"]
                or result.get("arguments", {}) != _arguments(action)):
            raise ValueError("Action differs from its actual completed result")
        observation = _observation(action)
        matching = [e for e in events.values() if e.get("kind") == "observation" and e.get("status") == "confirmed"
                    and e.get("turn_id") == observation["turn_id"] and e["sequence"] <= available]
        if (len(matching) != 1 or matching[0]["sequence"] <= previous_result
                or any(matching[0].get(k) != v for k, v in observation.items() if k != "status")):
            raise ValueError("Every action needs its exact fresh pre-action observation")
        new_group = previous is None or action["group_id"] != previous["group_id"]
        if new_group:
            if action["group_id"] in seen_groups or not isinstance(group["explanation"], str) or not group["explanation"].strip():
                raise ValueError("Explanation groups must be nonempty and contiguous")
            if ACTION_TOKEN in group["explanation"] or "<think>" in group["explanation"] or "</think>" in group["explanation"]:
                raise ValueError("Recorded explanation contains reserved reasoning/action delimiters")
            if group["available_observation_sequence"] > available or group["recorded_at"] > action["recorded_at"]:
                raise ValueError("Explanation was unavailable when the action was selected")
            if previous is not None and not previous["return_to_text"]:
                prior_group = groups[previous["group_id"]]
                interruption = prior_group.get("interruption", json.loads(prior_group.get("interruption_json", "null")))
                if (not interruption or not interruption.get("reason")
                        or not previous_result < interruption["observation_sequence"] <= available
                        or events.get(interruption["observation_sequence"], {}).get("kind") != "observation"
                        or events[interruption["observation_sequence"]].get("status") != "confirmed"):
                    raise ValueError("A false-return group can change only at a recorded fresh-observation interruption")
            seen_groups.append(action["group_id"])
        elif previous["return_to_text"]:
            raise ValueError("A group cannot continue after its recorded return=true")
        messages.append(observation_message(observation, observation_root=evidence,
                                            instruction=episode["instruction"] if index == 1 else None))
        messages.append(assistant_message(group["explanation"] if new_group else "",
                                           mode="reasoning" if new_group else "motor", supervise=True))
        vector = action["vector"]
        if (len(vector) != 8 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in vector)
                or any(v not in (0, 1) for v in vector[6:])):
            raise ValueError("Invalid canonical numerical vector")
        expected = [0.] * 8
        arguments = _arguments(action)
        if action["tool"] == "motor_group":
            for member in arguments["calls"]:
                expected[VECTOR_ORDER.index(member["tool"])] = member["delta_radians"]
        else:
            position = VECTOR_ORDER.index(action["tool"])
            expected[position] = arguments["delta_radians"] if position < 6 else 1.
        if list(vector) != expected:
            raise ValueError("Vector differs from its recorded issued command")
        feedback = {"tool": result["tool"], "arguments": result.get("arguments", {}), "status": result["status"]}
        if result.get("response_raw_ref"):
            feedback["actual_result"] = read(checked_path(evidence, result["response_raw_ref"]))
        messages.append(feedback_message(feedback))
        actions.append({"vector": vector, "return_to_text": int(action["return_to_text"]), "group_id": action["group_id"],
                        "mode": "reasoning" if new_group else "motor", "action_id": index,
                        "available_event_sequence": available, "result_event_sequence": result_sequence})
        previous, previous_result = action, result_sequence
    if not actions or set(seen_groups) != set(groups) or [a["vector"] for a in actions] != episode["issued_vectors"]:
        raise ValueError("An episode lost a group or issued action")
    return {"schema_version": VERSION, "window_id": episode["example_id"], "example_id": episode["example_id"],
            "group_id": episode["example_id"], "split": split, "messages": messages, "actions": actions,
            "explanations": [groups[g]["explanation"] for g in seen_groups], "manual_sources": manual_sources,
            "source": {"directory": str(directory), "manifest_sha256": digest(directory / "manifest.json")}}


def prepare_dataset(config):
    from .checkpoint import durable_json
    output = Path(config["prepared_directory"]).resolve()
    selected = config["episodes"]
    if not selected:
        raise ValueError("Select actual grouped episode exports before preparation")
    for ref in selected:
        source = Path(ref["directory"]).resolve()
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("Prepared output must be separate from original exports")
    windows = [build_episode(ref["directory"], ref["split"], config.get("manual_refs"), ref["manifest_sha256"])
               for ref in selected]
    ids = [w["example_id"] for w in windows]
    if len(set(ids)) != len(ids):
        raise ValueError("An episode cannot occur twice or cross train/validation")
    payload = ("\n".join(canonical(w) for w in windows) + "\n").encode()
    manifest = {"schema_version": VERSION, "episodes": [w["source"] | {"split": w["split"], "example_id": w["example_id"]} for w in windows],
                "windows_sha256": hashlib.sha256(payload).hexdigest(), "windows": len(windows),
                "actions": sum(len(w["actions"]) for w in windows), "source_sha256": digest(__file__)}
    if output.exists():
        if read(output / "manifest.json") != manifest or (output / "windows.jsonl").read_bytes() != payload:
            raise ValueError("Prepared output already exists with different data/format")
        return manifest
    output.mkdir(parents=True)
    (output / "windows.jsonl").write_bytes(payload)
    durable_json(output / "manifest.json", manifest)
    return manifest


def load_windows(prepared, split=None):
    prepared = Path(prepared)
    manifest = read(prepared / "manifest.json")
    if manifest["schema_version"] != VERSION or manifest["source_sha256"] != digest(__file__):
        raise ValueError("Prepared reasoning format/source changed")
    if digest(prepared / "windows.jsonl") != manifest["windows_sha256"]:
        raise ValueError("Prepared reasoning windows changed")
    for ref in manifest["episodes"]:
        verify_export(ref["directory"], ref["manifest_sha256"])
    windows = [json.loads(line) for line in (prepared / "windows.jsonl").read_bytes().splitlines()]
    for window in windows:
        for ref in window["manual_sources"]:
            if digest(ref["path"]) != ref["sha256"]:
                raise ValueError("Prepared recorded manual changed")
    return [w for w in windows if split is None or w["split"] == split]
