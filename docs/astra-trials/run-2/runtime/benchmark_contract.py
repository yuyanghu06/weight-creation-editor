"""CPU-safe Run 2 identities, raw-radian conversion and model-visible fields."""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

COMMIT = "470e09e2b66658049e1248378f20ce39bd134ad6"
TRIAL_IDS = (11, 12, 57, 59, 102)
QWEN_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
USD_JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")
CAMERA_MAPPING = {"front": "overhead", "wrist": "wrist"}
PROTOCOL_TAG = "SO101_RUN2_JSON:"
# Actual non-action failure outcomes returned by ReasoningRuntime.decide.
# Cancellation, operator interruption and unknown execution are not completed
# model failures and cannot authorize a diagnostic baseline or layer seal.
KNOWN_MODEL_STOP_REASONS = frozenset({
    "eos", "total_context_cap", "new_token_cap", "generation_stopped_without_marker",
    "invalid_reasoning_format", "invalid_head_output",
})


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def reference(path):
    return {"path": str(Path(path).resolve()), "sha256": digest(path)}


def write_record(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return reference(path)


def resolve(root, value):
    path = Path(value)
    return (path if path.is_absolute() else Path(root) / path).resolve()


def load_config(path):
    path = Path(path).resolve()
    config = read_json(path)
    root = Path(config.get("project_root", path.parents[4])).resolve()
    if config.get("schema_version") != 1 or tuple(config["selected_trial_ids"]) != TRIAL_IDS:
        raise ValueError("Use the exact five assigned Run 2 trial IDs")
    if config["benchmark"]["commit"] != COMMIT:
        raise ValueError("The official benchmark source commit differs")
    config["project_root"], config["config_path"] = str(root), str(path)
    for name in ("repository_root", "episodes_jsonl", "layouts_jsonl", "assets_root"):
        config["benchmark"][name] = str(resolve(root, config["benchmark"][name]))
    config["output_directory"] = str(resolve(root, config["output_directory"]))
    run2 = Path(__file__).resolve().parents[1]
    if not Path(config["output_directory"]).is_relative_to(run2):
        raise ValueError("Run 2 records must stay inside Run 2")
    return config


def load_trials(episodes_path, layouts_path):
    def rows(path):
        result = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                trial = row["trial_id"]
                if trial in result:
                    raise ValueError("Duplicate official trial ID")
                result[trial] = row
        return result
    episodes, layouts = rows(episodes_path), rows(layouts_path)
    selected = {}
    for trial in TRIAL_IDS:
        episode, layout = episodes[trial], layouts[trial]
        if (episode["n_objects"] != 4 or len(episode["objects"]) != 4
                or len(layout["objects"]) != 4
                or episode["instruction"] != layout["instruction"]
                or set(episode["objects"]) != {item["name"] for item in layout["objects"]}
                or layout["task_family"] != "bin"):
            raise ValueError("Exact official four-object task/layout rows do not match")
        selected[trial] = {"episode": deepcopy(episode), "layout": deepcopy(layout)}
    return selected


def measured_state(joint_names, positions, velocities, bounds, velocity_limits=None):
    joints = []
    for qwen, usd in zip(QWEN_JOINTS, USD_JOINTS):
        index = list(joint_names).index(usd)
        position, velocity = float(positions[index]), float(velocities[index])
        lower, upper = map(float, bounds[index])
        if not all(math.isfinite(v) for v in (position, velocity, lower, upper)) or lower > upper:
            raise ValueError("Measured USD joints/bounds must be finite and ordered")
        value = {"name": qwen, "usd_name": usd, "position": position, "velocity": velocity,
                 "lower": lower, "upper": upper, "units": "radians"}
        if velocity_limits is not None:
            value["native_velocity_limit"] = float(velocity_limits[index])
        joints.append(value)
    return {"joints": joints, "joint_order": list(QWEN_JOINTS), "units": "raw_USD_radians"}


def absolute_targets(state, deltas):
    if isinstance(deltas, dict):
        if set(deltas) != set(QWEN_JOINTS):
            raise ValueError("Relative movement must name all six Qwen joints")
        deltas = [deltas[name] for name in QWEN_JOINTS]
    if len(deltas) != 6:
        raise ValueError("Six relative radians are required")
    by_name = {joint["name"]: joint for joint in state["joints"]}
    targets = []
    for name, delta in zip(QWEN_JOINTS, deltas):
        joint, delta = by_name[name], float(delta)
        target = float(joint["position"]) + delta
        if not math.isfinite(delta) or not math.isfinite(target) or not joint["lower"] <= target <= joint["upper"]:
            raise ValueError("Requested raw-radian target is nonfinite or outside the measured USD joint limits")
        targets.append(target)
    return targets


def checked_absolute_targets(state, targets):
    if len(targets) != 6:
        raise ValueError("Six absolute USD-radian targets are required")
    joints = {joint["name"]: joint for joint in state["joints"]}
    result = []
    for name, value in zip(QWEN_JOINTS, targets):
        value = float(value)
        if not math.isfinite(value) or not joints[name]["lower"] <= value <= joints[name]["upper"]:
            raise ValueError("Absolute target violates the measured USD limits; no clipping is performed")
        result.append(value)
    return result


def model_projection(reply):
    """Keep measured joints/images and issued-tool facts; exclude scoring/debug."""
    projected = {}
    if reply.get("observation") is not None:
        observation = reply["observation"]
        projected["observation"] = {key: deepcopy(observation[key]) for key in
            ("status", "turn_id", "state", "image_refs", "camera_mapping", "frame_timing")}
    if reply.get("feedback") is not None:
        feedback = reply["feedback"]
        projected["feedback"] = {key: deepcopy(feedback[key]) for key in ("tool", "arguments", "status", "reason") if key in feedback}
    return projected
