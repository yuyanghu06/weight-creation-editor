"""Author bounded Phase 2 requests and USD candidates offline; never run Isaac.

Exact fresh starts currently require loading a different candidate stage. This
module records that limitation explicitly and never authorizes those reloads.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path


FAMILIES = ("lift_hold", "push_target", "bucket_sort", "block_stack")
EXECUTION_POLICY = {"mode": "astra_goal", "max_motor_dispatches": 100,
                    "max_elapsed_seconds": 600, "timer_rule": "controller_phase_start"}
GEOMETRY_SOURCE = Path("C:/Users/Yuyang Hu/Documents/AstraBot-isaac-integration/generated/"
                       "workspace-geometry-preparation/source-aabbs.json")
TABLE_PATH = "/World/Scene/counter_right_main_group/geometry_0"
PIN_DIRECTORY = Path("milestones/phase2-collection/pinned")
COLORS = ((0.85, 0.08, 0.06), (0.06, 0.20, 0.85), (0.85, 0.08, 0.06))


def _bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def _hash(path):
    return _digest(Path(path).read_bytes())


def _path(root, value):
    value = Path(value)
    return value.resolve() if value.is_absolute() else (root / value).resolve()


def _checked_inputs(root, geometry_path):
    base_config_path = root / "config/collection-worker-phase1-pilot.json"
    base_config = json.loads(base_config_path.read_bytes())
    spec_path = _path(root, base_config["environment_spec_path"])
    spec = json.loads(spec_path.read_bytes())
    for reference in (spec["stage"], *spec.get("assets", []), *spec.get("manual_refs", [])):
        if _hash(_path(root, reference["path"])) != reference["sha256"]:
            raise ValueError("A pinned source changed: " + reference["path"])
    geometry_path = Path(geometry_path).resolve()
    geometry_bytes = geometry_path.read_bytes()
    geometry = json.loads(geometry_bytes)
    table = next((item for item in geometry["scene_meshes"] if item["path"] == TABLE_PATH), None)
    if table is None or geometry.get("up_axis") != "Z" or geometry.get("source_layers_unchanged") is not True:
        raise ValueError("The saved table geometry lacks the required source evidence")
    recorded = {str(Path(path).resolve()): value for path, value in geometry["source_layers_sha256"].items()}
    matching_assets = [item for item in spec["assets"]
                       if recorded.get(str(_path(root, item["path"]))) == item["sha256"]]
    if not any("table_with_cube" in item["path"].replace("\\", "/") for item in matching_assets):
        raise ValueError("The saved geometry does not pin this environment's table asset")
    bounds = table["aabb_authored_world_m"]
    minimum, maximum = bounds["minimum"], bounds["maximum"]
    if (len(minimum) != 3 or len(maximum) != 3
            or not all(math.isfinite(value) for value in minimum + maximum)
            or not all(a < b for a, b in zip(minimum, maximum))):
        raise ValueError("Saved authored table bounds are invalid")
    provenance = {"source_path": str(geometry_path), "sha256": _digest(geometry_bytes),
                  "source_stage_path": geometry["stage"],
                  "source_stage_sha256": geometry["source_stage_sha256"],
                  "table_asset_hash_matches": True, "table_mesh_path": TABLE_PATH,
                  "authored_table_bounds_m": {"minimum": minimum, "maximum": maximum},
                  "scope": "Saved authored source mesh bounds; not fresh live object poses or collision validation."}
    return base_config, spec, geometry_bytes, provenance


def _tuple(values):
    return "(" + ", ".join(format(value, ".12g") for value in values) + ")"


def _cube(name, position, dimensions, color, *, dynamic=False, mass=0.01, collision=True):
    schemas = (["PhysicsRigidBodyAPI", "PhysicsMassAPI"] if dynamic else [])
    if collision:
        schemas.append("PhysicsCollisionAPI")
    metadata = " (\n                prepend apiSchemas = " + json.dumps(schemas) + "\n            )" if schemas else ""
    extra = (f"\n                float physics:mass = {mass:.12g}"
             "\n                bool physics:rigidBodyEnabled = true"
             "\n                bool physics:kinematicEnabled = false") if dynamic else ""
    return (f'            def Cube "{name}"{metadata}\n            {{\n'
            '                double size = 1\n'
            f'                double3 xformOp:translate = {_tuple(position)}\n'
            f'                double3 xformOp:scale = {_tuple(dimensions)}\n'
            '                uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]\n'
            f'                color3f[] primvars:displayColor = [{_tuple(color)}]{extra}\n'
            '            }\n')


def render_stage(base_stage, start):
    """Return USDA candidate bytes; this is text authoring, not USD validation."""
    path = Path(base_stage).resolve().as_posix()
    if any(character in path for character in ("@", "\n", "\r")):
        raise ValueError("The sublayer path cannot be represented safely")
    text = ('#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n'
            f'    upAxis = "Z"\n    subLayers = [@{path}@]\n)\n\n'
            'over "World"\n{\n    over "Scene"\n    {\n'
            '        over "cube" (active = false) {}\n    }\n'
            '    over "Robot"\n    {\n        over "joints"\n        {\n')
    for name, angle in start["arm_start_radians"].items():
        degrees = math.degrees(angle)
        text += (f'            over "{name}" (prepend apiSchemas = ["PhysicsJointStateAPI:angular"])\n'
                 '            {\n'
                 f'                float state:angular:physics:position = {degrees:.12g}\n'
                 '                float state:angular:physics:velocity = 0\n'
                 f'                float drive:angular:physics:targetPosition = {degrees:.12g}\n'
                 '                float drive:angular:physics:targetVelocity = 0\n            }\n')
    text += '        }\n    }\n    def Xform "Phase2"\n    {\n'
    for item in start["objects"]:
        text += _cube(item["name"], item["position_m"], [item["size_m"]] * 3,
                      item["color_rgb"], dynamic=True, mass=item["mass_kg"])
    for target in start["targets"]:
        x, y, z = target["position_m"]
        if target["kind"] == "bucket":
            inner, thickness, height = target["inner_width_m"], target["wall_thickness_m"], target["wall_height_m"]
            outer = inner + 2 * thickness
            text += _cube(target["name"] + "_floor", [x, y, z + thickness / 2],
                          [outer, outer, thickness], target["color_rgb"])
            wall_z = z + thickness + height / 2
            for suffix, delta, dimensions in (("left", [-inner / 2 - thickness / 2, 0], [thickness, outer, height]),
                                               ("right", [inner / 2 + thickness / 2, 0], [thickness, outer, height]),
                                               ("near", [0, -inner / 2 - thickness / 2], [inner, thickness, height]),
                                               ("far", [0, inner / 2 + thickness / 2], [inner, thickness, height])):
                text += _cube(target["name"] + "_" + suffix, [x + delta[0], y + delta[1], wall_z],
                              dimensions, target["color_rgb"])
        else:
            # Thin visual marker has no CollisionAPI and cannot support a block.
            text += _cube(target["name"], [x, y, z + 0.0001],
                          [target["width_m"], target["width_m"], 0.0002], target["color_rgb"], collision=False)
    text += '    }\n}\n'
    return text.encode("utf-8")


def _criteria(family):
    goals = {
        "lift_hold": "The assigned block is visibly captured between the pads with its bottom at least one block-height clear of the tabletop in observations before and after the recorded physics-time hold interval.",
        "push_target": "The entire assigned block ends inside the marked target area while supported by the table; the gripper withdraws so the block and target boundary are visible.",
        "bucket_sort": "Every assigned block is released inside its matching-color bucket; none remains outside or in the wrong bucket, and the gripper withdraws enough to inspect every assigned object.",
        "block_stack": "All assigned blocks form one upright supported vertical stack inside the marked area; the gripper releases and withdraws, and the full stack is visibly upright in observations before and after the recorded physics-time stability interval.",
    }
    return {"whole_task": goals[family], "decision_authority": "independent native Astra instructor",
            "observation_basis": "Inspect actual original and subsequent front/wrist PNGs plus raw issued calls/replies; USD default-time object transforms are not measured live object poses.",
            "stability_interval_simulation_seconds": 1.0,
            "stability_evidence": "Use actual recorded simulation timestamps spanning at least 1.0 seconds. Paused wall-clock waiting and repeated stop_turn do not establish holding or stability. Any explained zero-change standard motor hold is a counted motor command inside this same attempt. Endpoint observations support observed before/after stability, not continuous-video proof.",
            "ambiguity": "Occluded, missing, conflicting or insufficient evidence stays unsuccessful or uncertain; do not infer whole-task success from valid commands or partial progress.",
            "explanations": "A separately confirmed saved explanation must precede every movement/group and every stop control; later text must follow actual feedback.",
            "termination": "Stop as soon as the whole task including stability interval succeeds, otherwise at 100 motor commands or 600 elapsed seconds from controller-phase start. No replacements or movement replay."}


def _start(family, index, spec, provenance):
    x_offset = ((index % 5) - 2) * 0.008
    y_offset = ((index // 5) - 2) * 0.006
    top = provenance["authored_table_bounds_m"]["maximum"][2]
    count = 1 if family in ("lift_hold", "push_target") else (1 + index % 3 if family == "bucket_sort" else 2 + index % 2)
    arm = dict(zip(spec["joint_order"], (x_offset, y_offset / 2, -y_offset / 2, x_offset / 2, -x_offset, 0.35 + (index % 3) * 0.01)))
    for name, value in arm.items():
        if not spec["joint_limits"][name]["lower"] <= value <= spec["joint_limits"][name]["upper"]:
            raise ValueError("A candidate arm start exceeds the unchanged native limits")
    objects = []
    for number in range(count):
        position = [0.345 + x_offset + (number - (count - 1) / 2) * 0.045,
                    -0.365 + y_offset, top + 0.015 + 0.0005]
        objects.append({"name": f"block_{number + 1:02d}", "prim_path": f"/World/Phase2/block_{number + 1:02d}",
                        "position_m": position, "orientation_wxyz": [1, 0, 0, 0],
                        "size_m": 0.03, "mass_kg": 0.01, "color_rgb": list(COLORS[number]),
                        "assigned_bucket": ("red_bucket" if number % 2 == 0 else "blue_bucket") if family == "bucket_sort" else None})
    targets = []
    if family == "bucket_sort":
        for name, x, color in (("red_bucket", 0.265, COLORS[0]), ("blue_bucket", 0.425, COLORS[1])):
            targets.append({"name": name, "kind": "bucket", "position_m": [x + x_offset, -0.255 + y_offset, top],
                            "inner_width_m": 0.08, "wall_thickness_m": 0.005,
                            "wall_height_m": 0.045, "color_rgb": list(color)})
    elif family in ("push_target", "block_stack"):
        targets.append({"name": "target_area", "kind": "marked_area",
                        "position_m": [0.415 + x_offset if family == "push_target" else 0.345 + x_offset,
                                       -0.335 + y_offset if family == "push_target" else -0.285 + y_offset, top],
                        "width_m": 0.06, "color_rgb": [0.10, 0.65, 0.15]})
    minimum, maximum = (provenance["authored_table_bounds_m"][key] for key in ("minimum", "maximum"))
    for item in objects:
        if not all(minimum[axis] < item["position_m"][axis] - 0.015
                   < item["position_m"][axis] + 0.015 < maximum[axis] for axis in (0, 1)):
            raise ValueError("A candidate object starts outside the authored table bounds")
    return {"objects": objects, "targets": targets, "arm_start_radians": arm,
            "arm_start_tolerance_radians": 0.002, "authored_table_top_m": top,
            "geometry_provenance": deepcopy(provenance),
            "visual_success_criteria": _criteria(family),
            "setup_status": "offline candidate; USD composition, startup measurements, camera framing, collision and reachability are unverified",
            "initialization": "Only before a new attempt; loading the candidate requires a scene switch through unchanged launchers. Never reset/replay an open attempt or hide setup motor commands."}


def build_phase2_plan(project_root, *, geometry_path=None):
    """Return all candidate bytes and requests, with no writes or runtime calls."""
    root = Path(project_root).resolve()
    base_config, original_spec, geometry_bytes, provenance = _checked_inputs(root, geometry_path or GEOMETRY_SOURCE)
    files = {str(PIN_DIRECTORY / "geometry-source.json"): geometry_bytes}
    examples, requests = [], {}
    for family in FAMILIES:
        for index in range(25):
            example_id = f"phase2-{family.replace('_', '-')}-{index + 1:03d}"
            start = _start(family, index, original_spec, provenance)
            stage_path = PIN_DIRECTORY / "scenes" / (example_id + ".usda")
            stage_bytes = render_stage(_path(root, original_spec["stage"]["path"]), start)
            files[str(stage_path)] = stage_bytes
            spec = deepcopy(original_spec)
            spec["purpose"] = "Phase 2 offline candidate; requires checked scene transition and actual setup evidence before collection."
            spec["stage"] = {"path": str((root / stage_path).resolve()), "sha256": _digest(stage_bytes)}
            if original_spec["stage"] not in spec["assets"]:
                spec["assets"].append(deepcopy(original_spec["stage"]))
            spec["phase2_setup"] = {"example_id": example_id, "task_family": family,
                                    "objects": deepcopy(start["objects"]), "targets": deepcopy(start["targets"]),
                                    "arm_start_radians": start["arm_start_radians"],
                                    "live_validated": False}
            spec_path = PIN_DIRECTORY / "environments" / (example_id + ".json")
            spec_bytes = _bytes(spec)
            files[str(spec_path)] = spec_bytes
            start.update(environment_spec_ref={"path": str((root / spec_path).resolve()),
                                               "sha256": _digest(spec_bytes)},
                         stage=deepcopy(spec["stage"]))
            count = len(start["objects"])
            goals = {"lift_hold": "Lift and hold the assigned red block clear of the table.",
                     "push_target": "Push the assigned red block completely into the green marked target area.",
                     "bucket_sort": f"Sort all {count} assigned blocks into their matching-color red or blue buckets.",
                     "block_stack": f"Build one upright stack using all {count} assigned blocks inside the green marked area."}
            request = {"schema_version": 1, "example_id": example_id, "phase": "phase_2",
                       "task_family": family, "object_count": count, "execution_policy": deepcopy(EXECUTION_POLICY),
                       "instruction": goals[family] + " Complete the entire task, explain before every tool, inspect actual feedback, use separate stops, and end at success or the pinned limit. This is one attempt; no replacements or uncertain replay.",
                       "criteria": _criteria(family), "start_configuration": start,
                       "split_group": example_id, "candidate_only": True}
            request_path = PIN_DIRECTORY / "requests" / (example_id + ".json")
            request_bytes = _bytes(request)
            files[str(request_path)] = request_bytes
            item = deepcopy(request)
            item.update(request_path=str(request_path), request_sha256=_digest(request_bytes), adopt_existing=False)
            examples.append(item)
            requests[example_id] = request
    reuse = {"same_scene_reuse_supported": False, "requires_scene_switch_for_every_exact_start": True,
             "candidate_stage_count": 100, "task_families": 4,
             "authorization": "Candidate files grant no live authority. The separate checked release must authorize necessary one-worker scene changes between ended attempts, retaining the existing API.",
             "reason": "The unchanged API cannot reposition free objects or set varied initial arm states in a running scene. reset does not reload all free scene objects. Four task templates alone do not establish 100 fresh varied starts.",
             "release_requirement": "Independent ACCEPT and a pinned completed-1000 Phase 1 ownership release must precede live-ready config flags. Do not disguise 100 candidate loads as four scene switches."}
    manifest = {"schema_version": 1, "phase": "phase_2", "quotas": {family: 25 for family in FAMILIES},
                "max_motor_dispatches": 10000, "max_attempts_per_example": 1,
                "examples": examples, "scene_reuse_analysis": reuse, "live_collection_ready": False}
    manifest_path = PIN_DIRECTORY / "manifest.json"
    manifest_bytes = _bytes(manifest)
    files[str(manifest_path)] = manifest_bytes
    config = deepcopy(base_config)
    config.pop("phase1_execution_mode", None)
    config.update(project_root=str(root), phase2_execution_mode="astra_goal",
                  runtime_directory="milestones/phase2-collection/runtime", milestone_directory="milestones/phase2-collection",
                  batch_manifest_path=str(manifest_path), batch_manifest_sha256=_digest(manifest_bytes),
                  budget={"max_examples": 100, "max_motor_dispatches": 10000,
                          "max_attempts_per_example": 1, "max_judgments_per_example": 3},
                  live_collection_ready=False, scene_transition_authorized=False, scene_reuse_analysis=reuse,
                  scope="Approved 100 Phase 2 attempts:25 each lift/hold,push target,sort1–3,stack2–3.100 motor commands OR600 seconds from controller-phase start per example;10000 aggregate. Candidate setup is offline only; no live scene/restart authority, replay, replacements, Qwen training, installs, publication or external code edits.")
    files["config/collection-worker-phase2.json"] = _bytes(config)
    assert Counter(item["task_family"] for item in examples) == {family: 25 for family in FAMILIES}
    return {"files": files, "manifest": manifest, "config": config, "requests": requests}


def materialize_phase2(project_root, *, geometry_path=None):
    """Write new candidate files once. Refuse every preexisting destination."""
    root = Path(project_root).resolve()
    plan = build_phase2_plan(root, geometry_path=geometry_path)
    paths = [(root / name, content) for name, content in plan["files"].items()]
    if any(path.exists() for path, _ in paths):
        raise FileExistsError("A Phase 2 candidate destination already exists; no files were overwritten")
    for path, content in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
    return {"config_path": str(root / "config/collection-worker-phase2.json"),
            "manifest_path": str(root / PIN_DIRECTORY / "manifest.json"),
            "manifest_sha256": plan["config"]["batch_manifest_sha256"],
            "files_written": len(paths), "attempts": 100, "max_motor_dispatches": 10000,
            "live_collection_ready": False, "scene_transition_authorized": False,
            "scene_reuse_analysis": plan["manifest"]["scene_reuse_analysis"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[3]))
    parser.add_argument("--geometry-path")
    parser.add_argument("--materialize", action="store_true")
    args = parser.parse_args(argv)
    if args.materialize:
        result = materialize_phase2(args.project_root, geometry_path=args.geometry_path)
    else:
        plan = build_phase2_plan(args.project_root, geometry_path=args.geometry_path)
        result = {"attempts": len(plan["requests"]), "quotas": plan["manifest"]["quotas"],
                  "files_proposed": len(plan["files"]), "live_collection_ready": False,
                  "scene_reuse_analysis": plan["manifest"]["scene_reuse_analysis"]}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
