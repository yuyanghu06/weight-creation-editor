"""Prepare the instructor-selected, bounded Phase 1 pilot; never execute motion."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from . import records
from .batch import normalize_step

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
QUOTAS = {"single": 600, "sequence": 200, "coordinated_sequence": 200}
LENGTHS = {2: 100, 3: 60, 4: 30, 5: 10}


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _single(tool, delta):
    return {"tool": tool, "delta_radians": round(delta, 8), "duration_seconds": 1.0}


def _group(names, deltas):
    return {"calls": [{"tool": name, "delta_radians": round(delta, 8)}
                      for name, delta in zip(names, deltas)], "duration_seconds": 1.0}


def _sequence(index, length, coordinated):
    names = [MOTORS[(index + offset) % 6] for offset in range(6)]
    # Three/five-step patterns use a doubled final return, still at most .02 rad.
    magnitude = (0.005, 0.01)[(index // 6) % 2] if length in (3, 5) else (0.005, 0.01, 0.015, 0.02)[(index // 6) % 4]
    sign = -1 if (index // 24) % 2 else 1
    delta = sign * magnitude
    if not coordinated:
        a, b = names[:2]
        patterns = {
            2: [_single(a, delta), _single(a, -delta)],
            3: [_single(a, delta), _single(a, delta), _single(a, -2 * delta)],
            4: [_single(a, delta), _single(b, -delta), _single(a, -delta), _single(b, delta)],
            5: [_single(a, delta), _single(b, -delta), _single(a, delta), _single(b, delta), _single(a, -2 * delta)],
        }
        return patterns[length]
    width = 3 if index % 4 == 0 else 2
    joints = names[:width]
    values = [delta * (-1 if offset % 2 else 1) for offset in range(width)]
    inverse = [-value for value in values]
    extra = names[width]
    patterns = {
        2: [_group(joints, values), _group(joints, inverse)],
        3: [_group(joints, values), _group(joints, values), _group(joints, [2 * value for value in inverse])],
        4: [_group(joints, values), _single(extra, delta), _group(joints, inverse), _single(extra, -delta)],
        5: [_group(joints, values), _single(extra, delta), _group(joints, values), _single(extra, -delta),
            _group(joints, [2 * value for value in inverse])],
    }
    return patterns[length]


def _request(example_id, kind, steps):
    descriptions = []
    for number, step in enumerate(steps, 1):
        members = step.get("calls", [step])
        changes = ", ".join(f"{call['tool']} {call['delta_radians']:+.4f} radians" for call in members)
        descriptions.append(f"Step {number}: move {changes}" + (" together" if "calls" in step else "") + " over 1.0 simulation second.")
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
                "reporting": "Judge commanded joints from actual measured replies. Report other-joint drift and endpoint velocity separately. Keep demonstrated failures unsuccessful and unresolved execution uncertain; never replay to resolve doubt. These small angle exercises do not establish collision safety, general calibration, grasping or Qwen performance.",
            }}


def build_pilot_plan(project_root) -> dict:
    """Return deterministic candidate requests for native instructor selection."""
    root = Path(project_root).resolve()
    old_manifest = records.read_json(root / "milestones/basic-movement-batch/instructor/manifest.json")
    originals = {item["example_id"]: item for item in old_manifest["examples"]}
    originals["astra-cli-trial-001"] = {
        "example_id": "astra-cli-trial-001", "kind": "single",
        "steps": [_single("wrist_roll", 0.01)],
        "request_path": "data/phase_1/astra-cli-trial-001/request.json",
    }
    items = []
    for example_id in ["astra-cli-trial-001", *[item["example_id"] for item in old_manifest["examples"]]]:
        item = deepcopy(originals[example_id])
        path = Path(item["request_path"])
        path = path if path.is_absolute() else root / path
        record_path = root / "data/phase_1" / example_id / "final/record.json"
        if not record_path.is_file() or records.read_json(record_path).get("outcome") != "successful":
            raise ValueError(f"The expected original successful example is missing: {example_id}")
        item["request_sha256"] = _hash(path)
        item["kind"] = "single" if len(item["steps"]) == 1 else "sequence"
        item["adopt_existing"] = True
        items.append(item)
    existing = Counter(item["kind"] for item in items)
    if existing != {"single": 13, "sequence": 6}:
        raise ValueError("The original Phase 1 subset differs from the approved 13-single/6-sequence baseline")
    new_requests = {}
    for index in range(587):
        example_id = f"phase1-pilot-single-{index + 1:03d}"
        if index == 0:
            step = _single("wrist_roll", -0.01)
        else:
            pair, side = divmod(index - 1, 2)
            step = _single(MOTORS[pair % 6], (0.005, 0.01, 0.015, 0.02)[(pair // 6) % 4] * (1 if side == 0 else -1))
        new_requests[example_id] = _request(example_id, "single", [step])
        items.append({"example_id": example_id, "kind": "single", "steps": [step]})
    for kind, coordinated in (("sequence", False), ("coordinated_sequence", True)):
        serial = 0
        for length, total in LENGTHS.items():
            needed = total - (6 if kind == "sequence" and length == 2 else 0)
            for local_index in range(needed):
                serial += 1
                example_id = f"phase1-pilot-{'coordinated' if coordinated else 'sequence'}-{serial:03d}"
                steps = _sequence(serial - 1, length, coordinated)
                new_requests[example_id] = _request(example_id, kind, steps)
                items.append({"example_id": example_id, "kind": kind, "steps": steps})
    for item in items:
        for step in item["steps"]:
            normalize_step(step)
            for member in step.get("calls", [step]):
                if not 0 < abs(member["delta_radians"]) <= 0.02:
                    raise ValueError("A planned pilot movement exceeds its selected .02-radian bound")
    distribution = Counter(item["kind"] for item in items)
    dispatches = sum(len(item["steps"]) for item in items)
    if distribution != QUOTAS or len(items) != 1000 or dispatches != 1700 or len(new_requests) != 981:
        raise ValueError("Pilot quota or dispatch arithmetic differs from the approved bound")
    return {"schema_version": 1, "phase": "phase_1", "quotas": dict(distribution),
            "max_sequence_steps": 5, "sequence_lengths_per_category": LENGTHS,
            "max_motor_dispatches": dispatches, "existing_examples": 19,
            "new_examples": 981, "existing_motor_dispatches": 25,
            "new_motor_dispatches": 1675, "examples": items, "requests": new_requests}


def materialize_pilot(project_root, plan=None) -> dict:
    """Save the instructor-selected plan without changing any original record."""
    root = Path(project_root).resolve()
    plan = build_pilot_plan(root) if plan is None else deepcopy(plan)
    expected = build_pilot_plan(root)
    if plan != expected:
        raise ValueError("Materialization requires the exact reviewed pilot candidate plan")
    directory = root / "milestones/phase-1-pilot/instructor"
    examples = []
    for original_item in plan["examples"]:
        item = deepcopy(original_item)
        example_id = item["example_id"]
        if example_id in plan["requests"]:
            path = directory / "requests" / f"{example_id}.json"
            content = records._bytes(plan["requests"][example_id])
            if path.exists():
                if path.read_bytes() != content:
                    raise ValueError(f"Pinned pilot request already exists with different content: {path}")
            else:
                records._write_new(path, content)
            item.update(request_path=str(path.relative_to(root)), request_sha256=_hash(path))
        examples.append(item)
    manifest = {key: value for key, value in plan.items() if key not in ("requests", "examples")}
    manifest["examples"] = examples
    path = directory / "manifest.json"
    content = records._bytes(manifest)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError("An existing pinned pilot manifest has different content")
    else:
        records._write_new(path, content)
    config = records.read_json(root / "config/collection-worker.json")
    config.update(project_root=str(root), runtime_directory="milestones/phase-1-pilot/runtime",
                  milestone_directory="milestones/phase-1-pilot",
                  batch_manifest_path=str(path.relative_to(root)), batch_manifest_sha256=_hash(path),
                  budget={"max_examples": 1000, "max_motor_dispatches": 1700,
                          "max_attempts_per_example": 1, "max_judgments_per_example": 3},
                  scope="User-authorized 1,000-total Phase 1 pilot only: adopt 19 original examples/25 dispatches; at most 981 new examples/1675 new dispatches. 600 singles,200 sequential-only,200 coordinated sequences; max five movement steps,2–3 joints per group. No resets/replays/Qwen/training/installs/external or global edits.")
    config_path = root / "config/collection-worker-phase1-pilot.json"
    if config_path.exists():
        previous = records.read_json(config_path)
        if previous.get("batch_manifest_sha256") not in (None, config["batch_manifest_sha256"]):
            raise ValueError("The pilot config already pins a different manifest")
    from .batch import atomic_json
    atomic_json(config_path, config)
    return {"config_path": str(config_path), "manifest_path": str(path),
            "manifest_sha256": config["batch_manifest_sha256"],
            "quotas": plan["quotas"], "new_examples": 981, "new_motor_dispatches": 1675}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(records.PROJECT_ROOT))
    parser.add_argument("--materialize", action="store_true", help="Save the exact reviewed candidate after native instructor selection")
    args = parser.parse_args(argv)
    if args.materialize:
        result = materialize_pilot(args.project_root)
    else:
        result = {key: value for key, value in build_pilot_plan(args.project_root).items()
                  if key not in ("examples", "requests")}
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
