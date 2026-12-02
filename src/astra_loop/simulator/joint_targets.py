"""One joint mapping and raw-radian target check for Qwen and Isaac."""

import math


QWEN_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
USD_JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")


def measured_state(joint_names, positions, velocities, bounds, velocity_limits=None):
    indices = {name: index for index, name in enumerate(joint_names)}
    joints = []
    for qwen, usd in zip(QWEN_JOINTS, USD_JOINTS):
        index = indices[usd]
        position, velocity = float(positions[index]), float(velocities[index])
        lower, upper = map(float, bounds[index])
        if not all(math.isfinite(v) for v in (position, velocity, lower, upper)) or lower > upper:
            raise ValueError("Measured USD joints and limits must be finite and ordered")
        value = {"name": qwen, "usd_name": usd, "position": position, "velocity": velocity,
                 "lower": lower, "upper": upper, "units": "radians"}
        if velocity_limits is not None:
            value["native_velocity_limit"] = float(velocity_limits[index])
        joints.append(value)
    return {"joints": joints, "joint_order": list(QWEN_JOINTS), "units": "raw_USD_radians"}


def checked_absolute_targets(state, targets):
    if len(targets) != len(QWEN_JOINTS):
        raise ValueError("Six absolute USD-radian targets are required")
    joints = {joint["name"]: joint for joint in state["joints"]}
    result = []
    for name, value in zip(QWEN_JOINTS, targets):
        value = float(value)
        if not math.isfinite(value) or not joints[name]["lower"] <= value <= joints[name]["upper"]:
            raise ValueError("Absolute target is nonfinite or outside measured USD joint limits")
        result.append(value)
    return result


def absolute_targets(state, deltas):
    if isinstance(deltas, dict):
        if set(deltas) != set(QWEN_JOINTS):
            raise ValueError("Relative movement must name all six Qwen joints")
        deltas = [deltas[name] for name in QWEN_JOINTS]
    if len(deltas) != len(QWEN_JOINTS):
        raise ValueError("Six relative radians are required")
    positions = {joint["name"]: joint["position"] for joint in state["joints"]}
    targets = [float(positions[name]) + float(delta) for name, delta in zip(QWEN_JOINTS, deltas)]
    return checked_absolute_targets(state, targets)
