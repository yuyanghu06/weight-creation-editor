"""Prepare a separate 15–30-degree Phase 1 collection; never execute motion."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from . import records
from .batch import normalize_step

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
QUOTAS = {"single": 600, "sequence": 200, "coordinated_sequence": 200}
LENGTHS = {2: 100, 3: 60, 4: 30, 5: 10}
DEGREES = (15, 20, 25, 30)
DURATIONS = {15: 5.0, 20: 6.0, 25: 7.0, 30: 8.0}
MILESTONE = "milestones/phase1-large-movements"
SPEC_PATH = "config/dataset-environment-phase1-large-v1.json"
CONFIG_PATH = "config/collection-worker-phase1-large-v1.json"


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def _single(tool, degrees):
    return {"tool": tool, "delta_radians": math.radians(degrees),
            "duration_seconds": DURATIONS[abs(degrees)]}


def _group(names, degrees):
    return {"calls": [{"tool": name, "delta_radians": math.radians(value)}
                      for name, value in zip(names, degrees)],
            "duration_seconds": DURATIONS[max(abs(value) for value in degrees)]}


def _outgoing(tool, degrees):
    # From the fresh nominal pose the gripper has only ten degrees below zero.
    return abs(degrees) if tool == "gripper" else degrees


def _sequence(index, length, coordinated):
    names = [MOTORS[(index + offset) % len(MOTORS)] for offset in range(len(MOTORS))]
    magnitude = 15 if length in (3, 5) else DEGREES[(index // 6) % len(DEGREES)]
    delta = magnitude * (-1 if (index // 24) % 2 else 1)
    if not coordinated:
        a, b = names[:2]
        da, db = _outgoing(a, delta), _outgoing(b, -delta)
        if length == 2:
            return [_single(a, da), _single(a, -da)]
        if length == 3:
            return [_single(a, da), _single(a, da), _single(a, -2 * da)]
        if length == 4:
            return [_single(a, da), _single(b, db), _single(a, -da), _single(b, -db)]
        return [_single(a, da), _single(b, db), _single(a, da), _single(b, -db),
                _single(a, -2 * da)]
    width = 3 if index % 4 == 0 else 2
    joints, extra = names[:width], names[width]
    values = [_outgoing(name, delta * (-1 if offset % 2 else 1))
              for offset, name in enumerate(joints)]
    inverse = [-value for value in values]
    extra_delta = _outgoing(extra, delta)
    if length == 2:
        return [_group(joints, values), _group(joints, inverse)]
    if length == 3:
        return [_group(joints, values), _group(joints, values),
                _group(joints, [2 * value for value in inverse])]
    if length == 4:
        return [_group(joints, values), _single(extra, extra_delta), _group(joints, inverse),
                _single(extra, -extra_delta)]
    return [_group(joints, values), _single(extra, extra_delta), _group(joints, values),
            _single(extra, -extra_delta), _group(joints, [2 * value for value in inverse])]


def _request(example_id, kind, steps):
    descriptions = []
    for number, step in enumerate(steps, 1):
        changes = ", ".join(f"{call['tool']} {call['delta_radians']:+.17g} radians"
                            for call in step.get("calls", [step]))
        descriptions.append(f"Step {number}: move {changes}"
                            + (" together" if "calls" in step else "")
                            + f" over {step['duration_seconds']:.1f} simulation seconds.")
    instruction = " ".join(descriptions) + (
        " Use each step's confirmed measured starting angles. Read the actual reply and use stop_turn after each movement step"
        " for fresh front/wrist images and measured state. Then use stop_movement after the final stop_turn."
        " Movement and controls are separate calls. Leave Isaac running; do not reset, retry, or add movements.")
    return {"example_id": example_id, "phase": "phase_1", "kind": kind,
            "instruction": instruction, "steps": deepcopy(steps), "split_group": example_id,
            "endpoint_tolerance_radians": 0.002, "expected_motor_call_count": len(steps),
            "criteria": {
                "requested_motor_calls_in_order": deepcopy(steps),
                "issued_calls": "Exactly the listed movement steps in order. A simultaneous group must be one raw multi-target command with the listed shared duration, not sequential sends.",
                "maximum_signed_change_error_radians": 0.002,
                "maximum_absolute_endpoint_error_radians": 0.002,
                "measured_motion": "For every named joint in every step, measured endpoint minus that step's confirmed pre-position must match the requested delta within 0.002 radians; measured endpoint must match the issued absolute target within 0.002 radians. All steps must pass.",
                "controls": "Every movement has both stop controls false. Controls contain no joint movement. Require fresh stop_turn observations after each movement and final stop_movement control release.",
                "evidence": "Use this attempt's original starting manual/request/front/wrist/state input and each step's exact common pre-state, issued raw command, measured reply and subsequent observations. Never replace earlier input with later evidence.",
                "reporting": "Judge commanded joints from actual measured replies and inspect the actual images. Report other-joint drift, endpoint velocity and visible interference separately. Keep demonstrated failures unsuccessful and unresolved execution uncertain; never replay to resolve doubt. Command validity alone does not establish achieved motion, clearance, grasping or Qwen performance.",
            }}


def build_large_plan(project_root) -> dict:
    """Return the deterministic fresh candidate, without reading or changing old data."""
    Path(project_root).resolve()
    items, requests = [], {}

    def append(example_id, kind, steps):
        requests[example_id] = _request(example_id, kind, steps)
        items.append({"example_id": example_id, "kind": kind, "steps": steps})

    for pair in range(300):
        tool = MOTORS[pair % len(MOTORS)]
        degrees = DEGREES[(pair // len(MOTORS)) % len(DEGREES)]
        outward = _outgoing(tool, degrees * (-1 if (pair // 24) % 2 else 1))
        for side, value in enumerate((outward, -outward)):
            append(f"phase1-large-v1-single-{2 * pair + side + 1:03d}", "single", [_single(tool, value)])
    for kind, coordinated in (("sequence", False), ("coordinated_sequence", True)):
        serial = 0
        for length, total in LENGTHS.items():
            for _ in range(total):
                serial += 1
                name = "coordinated" if coordinated else "sequence"
                append(f"phase1-large-v1-{name}-{serial:03d}", kind,
                       _sequence(serial - 1, length, coordinated))
    positions = dict.fromkeys(MOTORS, 0.0)
    minimum, maximum = math.radians(15), math.radians(30)
    for item in items:
        for step in item["steps"]:
            normalize_step(step)
            for member in step.get("calls", [step]):
                delta = member["delta_radians"]
                if not minimum <= abs(delta) <= maximum:
                    raise ValueError("Every moving joint must receive a 15–30-degree command")
                if 1.5 * abs(delta) / step["duration_seconds"] > 0.1:
                    raise ValueError("A planned movement exceeds the unchanged speed limit")
                tool = member["tool"]
                positions[tool] += delta
                lower = 0 if tool == "gripper" else -maximum
                if not lower - 1e-12 <= positions[tool] <= maximum + 1e-12:
                    raise ValueError("A nominal movement prefix exceeds the selected starting margins")
    distribution = Counter(item["kind"] for item in items)
    dispatches = sum(len(item["steps"]) for item in items)
    if distribution != QUOTAS or len(requests) != 1000 or dispatches != 1700:
        raise ValueError("The fresh Phase 1 quota or dispatch arithmetic differs from the selected scope")
    return {"schema_version": 1, "phase": "phase_1", "collection_id": "phase1-large-v1",
            "quotas": dict(distribution), "max_sequence_steps": 5,
            "sequence_lengths_per_category": dict(LENGTHS), "movement_degrees": list(DEGREES),
            "duration_seconds_by_degrees": dict(DURATIONS),
            "max_motor_dispatches": dispatches, "existing_examples": 0, "new_examples": 1000,
            "existing_motor_dispatches": 0, "new_motor_dispatches": dispatches,
            "starting_margins_radians": {"arm_both_directions": maximum, "gripper_positive": maximum},
            "examples": items, "requests": requests}


def materialize_large(project_root, plan=None) -> dict:
    """Create only new pinned files; reject conflicting bytes before writing any file."""
    root = Path(project_root).resolve()
    expected = build_large_plan(root)
    plan = expected if plan is None else deepcopy(plan)
    if plan != expected:
        raise ValueError("Materialization requires the exact reviewed large-movement candidate plan")
    outputs, examples = {}, []
    for original in plan["examples"]:
        item = deepcopy(original)
        relative = f"{MILESTONE}/instructor/requests/{item['example_id']}.json"
        content = records._bytes(plan["requests"][item["example_id"]])
        outputs[root / relative] = content
        item.update(request_path=relative, request_sha256=_digest(content))
        examples.append(item)
    manifest = {key: value for key, value in plan.items() if key not in ("requests", "examples")}
    manifest["examples"] = examples
    manifest_relative = f"{MILESTONE}/instructor/manifest.json"
    manifest_content = records._bytes(manifest)
    outputs[root / manifest_relative] = manifest_content
    spec = records.read_json(root / "config/dataset-environment.json")
    spec["purpose"] = "Separate user-selected Phase 1 rebuild: 15–30-degree commands at the existing slow speed; preserve the original small-movement specification."
    spec["policy"]["max_delta_radians"] = math.radians(30)
    spec["conventions"]["limits"] = "User-selected 15–30-degree Phase 1 commands; maximum 30 degrees per joint, unchanged 0.1-radian/second peak commanded speed and 0.1–10-second duration bounds. Fresh native limits still apply; these settings do not establish tracking accuracy or clearance."
    outputs[root / SPEC_PATH] = records._bytes(spec)
    config = records.read_json(root / "config/collection-worker-phase1-pilot.json")
    config.update(project_root=str(root), data_root="data", environment_spec_path=SPEC_PATH,
                  runtime_directory=f"{MILESTONE}/runtime", milestone_directory=MILESTONE,
                  batch_manifest_path=manifest_relative, batch_manifest_sha256=_digest(manifest_content),
                  phase1_execution_mode="python_pinned",
                  budget={"max_examples": 1000, "max_motor_dispatches": 1700,
                          "max_attempts_per_example": 1, "max_judgments_per_example": 3},
                  scope="Fresh user-selected Phase 1 rebuild: 1000 NEW examples, 600 singles/200 sequential/200 coordinated; 1700 NEW motor dispatches, 15–30 degrees per moving joint per step, maximum five steps, one attempt. Preserve old records and consumed allowances. Python executes frozen commands; Astra judges every example. No hidden homing, reset, replay, replacements, Phase2, training, installation or external/global edits.")
    outputs[root / CONFIG_PATH] = records._bytes(config)
    for path, content in outputs.items():
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"A pinned large-movement file already exists with different content: {path}")
    for path, content in outputs.items():
        if not path.exists():
            records._write_new(path, content)
    return {"config_path": str(root / CONFIG_PATH), "environment_spec_path": str(root / SPEC_PATH),
            "manifest_path": str(root / manifest_relative), "manifest_sha256": _digest(manifest_content),
            "quotas": plan["quotas"], "new_examples": 1000, "new_motor_dispatches": 1700}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(records.PROJECT_ROOT))
    parser.add_argument("--materialize", action="store_true",
                        help="Create exact new candidate files after instructor selection and independent acceptance")
    args = parser.parse_args(argv)
    result = materialize_large(args.project_root) if args.materialize else {
        key: value for key, value in build_large_plan(args.project_root).items()
        if key not in ("examples", "requests")}
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
