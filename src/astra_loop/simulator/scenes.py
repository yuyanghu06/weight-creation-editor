"""Load one saved SO-101 scene or prepare files from selected official rows."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

from ..configuration import load_config
from ..records import checked_reference, read_json, resolve, write_record
from .joint_targets import USD_JOINTS


def load_scene(ref):
    path = Path(ref["path"]).resolve()
    raw = path.read_bytes()
    actual_ref = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
    if actual_ref["sha256"] != ref["sha256"]:
        raise ValueError("Saved scene changed since it was selected")
    payload = json.loads(raw)
    trial_id, episode, layout = payload["trial_id"], payload["episode"], payload["layout"]
    if (type(payload.get("schema_version")) is not int or payload["schema_version"] != 1
            or type(trial_id) is not int or any(row.get("trial_id") != trial_id for row in (episode, layout))):
        raise ValueError("Saved scene must identify the same trial in its episode and layout")
    _validate_rows(episode, layout)
    start = payload.get("robot_start_radians")
    if start is not None and (not isinstance(start, dict) or set(start) != set(USD_JOINTS) or
                              any(type(value) not in (float, int) or not math.isfinite(value) for value in start.values())):
        raise ValueError("Saved robot start must name all six finite USD-radian joint positions")
    return {"episode": episode, "layout": layout, "robot_start_radians": start, "scene_ref": actual_ref}


def load_scenes(config):
    scenes = {}
    for ref in config.get("scene_refs", []):
        scene = load_scene(ref)
        trial_id = scene["episode"]["trial_id"]
        if trial_id in scenes:
            raise ValueError(f"Multiple saved scenes have trial ID {trial_id}")
        scenes[trial_id] = scene
    if not scenes:
        raise ValueError("Configure at least one saved scene reference")
    selected = config.get("selected_trial_ids")
    if selected is not None and (set(selected) != set(scenes) or len(selected) != len(scenes)):
        raise ValueError("Saved scenes must cover the configured trial IDs")
    return scenes


def _validate_rows(episode, layout):
    names = episode["objects"]
    placed = [item["name"] for item in layout["objects"]]
    if (not names or len(names) != len(set(names)) or episode.get("n_objects", len(names)) != len(names)
            or len(names) != len(placed) or set(names) != set(placed)
            or episode["instruction"] != layout["instruction"]):
        raise ValueError("Saved episode and layout objects or instructions differ")


def _rows(path):
    rows = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                trial_id = row["trial_id"]
                if type(trial_id) is not int or trial_id in rows:
                    raise ValueError("Official rows must have distinct integer trial IDs")
                rows[trial_id] = row
    return rows


def official_rows(config):
    benchmark = config["benchmark"]
    episodes, layouts = _rows(benchmark["episodes_jsonl"]), _rows(benchmark["layouts_jsonl"])
    trial_ids = config["selected_trial_ids"]
    if (not trial_ids or any(type(trial_id) is not int for trial_id in trial_ids)
            or len(set(trial_ids)) != len(trial_ids)):
        raise ValueError("Select distinct trial IDs to prepare from the official rows")
    scenes = {}
    for trial_id in trial_ids:
        episode, layout = episodes[trial_id], layouts[trial_id]
        _validate_rows(episode, layout)
        scenes[trial_id] = {"episode": episode, "layout": layout}
    selected_ref = benchmark.get("selected_trials_ref")
    if selected_ref:
        selected_ref = {**selected_ref, "path": str(resolve(config["project_root"], selected_ref["path"]))}
        selected = read_json(checked_reference(selected_ref))
        selected_episodes = {row["trial_id"]: row for row in selected["tasks"]}
        selected_layouts = {row["trial_id"]: row for row in selected["layouts"]}
        if (selected.get("commit") != benchmark["commit"] or set(selected["selected_trial_ids"]) != set(scenes)
                or selected_episodes != {trial_id: scene["episode"] for trial_id, scene in scenes.items()}
                or selected_layouts != {trial_id: scene["layout"] for trial_id, scene in scenes.items()}):
            raise ValueError("Prepared rows differ from the configured official episodes and layouts")
    return scenes


def official_start_radians(config):
    benchmark = config["benchmark"]
    source_name = "source/so101_bench/so101_bench/utils/lerobot_calibration.py"
    path = Path(benchmark["repository_root"]) / source_name
    source_ref = benchmark["source_manifest_ref"]
    source_ref = {**source_ref, "path": str(resolve(config["project_root"], source_ref["path"]))}
    source = read_json(checked_reference(source_ref))
    if Path(source["root"]).resolve() != Path(benchmark["repository_root"]).resolve():
        raise ValueError("Official calibration manifest belongs to another benchmark source")
    checked_reference({"path": str(path), "sha256": source["files"][source_name]})
    calibration = runpy.run_path(str(path))
    return calibration["lerobot_pose_to_sim_joint_pos"](calibration["LEROBOT_INITIAL_JOINT_POS"])


def prepare_official_scenes(config, directory):
    rows = official_rows(config)
    start = official_start_radians(config)
    return [write_record(Path(directory) / f"trial-{trial_id}.json", {
        "schema_version": 1, "trial_id": trial_id, **scene, "robot_start_radians": start,
    }) for trial_id, scene in rows.items()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--directory", required=True)
    args = parser.parse_args(argv)
    refs = prepare_official_scenes(load_config(args.config), args.directory)
    print(json.dumps(refs, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
