"""Check configured scene files, simulator source and model inputs without starting a run."""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess

from ...configuration import load_config
from ...model.checkpoint import verify_checkpoint, validate_allowance_config
from ...records import digest, read_json, resolve, write_record
from ...trials.limits import checked_limits
from ..scenes import load_scenes, official_rows, official_start_radians


def verify_manifest(ref, *, project_root):
    path = resolve(project_root, ref["path"])
    if digest(path) != ref["sha256"]:
        raise ValueError("Preparation manifest changed")
    manifest = read_json(path)
    root = Path(manifest["root"]).resolve()
    for name, expected in manifest["files"].items():
        file_path = (root / name).resolve()
        if not file_path.is_relative_to(root) or digest(file_path) != expected:
            raise ValueError("Prepared source/asset payload differs: " + name)
    return {"verified": True, "files": len(manifest["files"]), "root": str(root),
            "manifest_sha256": ref["sha256"], "commit": manifest.get("commit")}


def probe_runtime(simulator):
    executable = simulator.get("python_executable")
    if not executable or not Path(executable).is_file():
        return {"verified": False, "reason": "Explicit matching simulator Python is unbound or absent"}
    # Metadata and top-level module lookup only. Do not import Isaac or torch.
    code = (
        "import importlib.metadata as m,json;"
        "names=['isaacsim','isaaclab','isaaclab_assets','isaaclab_tasks','torch','gymnasium','numpy','Pillow'];"
        "out={};"
        "\nfor name in names:\n"
        " try: out[name]=m.version(name)\n"
        " except m.PackageNotFoundError: out[name]=None\n"
        "print(json.dumps({'versions':out,'python':__import__('sys').version,'executable':__import__('sys').executable}))"
    )
    result = subprocess.run([str(executable), "-B", "-c", code], capture_output=True, text=True)
    if result.returncode:
        return {"verified": False, "reason": "Simulator Python metadata probe failed", "stderr": result.stderr}
    values = json.loads(result.stdout)
    versions = values["versions"]
    isaac = versions.get("isaacsim") or ""
    lab = versions.get("isaaclab") or ""
    def matches(actual, expected):
        return actual == str(expected) or actual.startswith(str(expected) + ".")
    required = ("isaaclab_assets", "isaaclab_tasks", "torch", "gymnasium", "numpy", "Pillow")
    values["missing_dependencies"] = [name for name in required if not versions.get(name)]
    expected_python = simulator.get("expected_python_version")
    values["verified"] = (matches(isaac, simulator["expected_isaac_sim_version"])
        and matches(lab, simulator["expected_isaaclab_version"])
        and (expected_python is None or matches(values["python"], expected_python))
        and not values["missing_dependencies"])
    if not values["verified"]:
        values["reason"] = "Required core packages are absent or actual Python/Isaac package versions differ from the explicitly selected target"
    return values


def probe_gpu():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits"], capture_output=True, text=True)
        processes = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits"], capture_output=True, text=True)
        return {"available": result.returncode == 0, "memory_mib_raw": result.stdout.strip(),
                "compute_processes_raw": processes.stdout.strip(), "combined_fit_tested": False,
                "existing_processes_changed": False}
    except OSError as error:
        return {"available": False, "error": str(error), "combined_fit_tested": False}


def inspect_config(config, *, runtime_probe=None, gpu_probe=None, checkpoint_verifier=None):
    result = {"schema_version": 1, "live_scene_started": False, "model_loaded": False, "training_changed": False}
    benchmark, root = config["benchmark"], config["project_root"]
    for label, key in (("source", "source_manifest_ref"), ("assets", "asset_manifest_ref")):
        try:
            result[label] = verify_manifest(benchmark[key], project_root=root)
            expected_root = Path(benchmark["repository_root"]) if label == "source" else Path(benchmark["assets_root"]).parent
            if Path(result[label]["root"]).resolve() != expected_root.resolve():
                raise ValueError("Pinned preparation manifest belongs to another source/asset root")
            if label == "source" and result[label]["commit"] != benchmark["commit"]:
                raise ValueError("Prepared official source commit differs")
        except (OSError, ValueError, KeyError) as error:
            result[label] = {"verified": False, "reason": str(error)}
    try:
        simulator = config["simulator"]
        ref = simulator["isaaclab_source_manifest_ref"]
        lab = verify_manifest(ref, project_root=root)
        manifest = read_json(resolve(root, ref["path"]))
        if (Path(lab["root"]).resolve() != Path(simulator["isaaclab_root"]).resolve()
                or manifest.get("release") != simulator["isaaclab_release"]
                or manifest.get("package_versions", {}).get("isaaclab") != simulator["expected_isaaclab_version"]):
            raise ValueError("Pinned Isaac Lab release/source and selected package version differ")
        result["isaaclab_source"] = dict(lab, release=manifest["release"], package_versions=manifest["package_versions"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        result["isaaclab_source"] = {"verified": False, "reason": str(error)}
    try:
        scenes = load_scenes(config)
        if benchmark.get("selected_trials_ref"):
            approved = official_rows(config)
            start = official_start_radians(config)
            if any({"episode": scene["episode"], "layout": scene["layout"]} != approved[trial]
                   or scene["robot_start_radians"] != start for trial, scene in scenes.items()):
                raise ValueError("Saved scenes differ from the pinned official task, layout or starting pose")
        result["trials"] = {"verified": True, "trial_ids": list(scenes),
                            "scene_refs": {str(trial): scene["scene_ref"] for trial, scene in scenes.items()}}
    except (OSError, ValueError, KeyError) as error:
        result["trials"] = {"verified": False, "reason": str(error)}
    result["runtime"] = (runtime_probe or probe_runtime)(config["simulator"])
    result["gpu"] = (gpu_probe or probe_gpu)()
    try:
        policy = validate_allowance_config(config)
        policy_fields = {} if policy is None else {**policy.manifest_fields(), "store": policy.store}
        result["edit_allowance"] = {"configured": policy is not None, **policy_fields,
            "actual_layer_selection_audited": False,
            "actual_unique_model_scalar_count": None, "actual_maximum_changed_scalars": None,
            "actual_model_audited": False}
    except ValueError as error:
        result["edit_allowance"] = {"configured": False, "reason": str(error), "actual_model_audited": False}
    checkpoint = config.get("checkpoint")
    if checkpoint is None:
        result["checkpoint"] = {"verified": False, "reason": "Delivered reasoning checkpoint path/hash is unbound"}
    else:
        try:
            checked = (checkpoint_verifier or verify_checkpoint)(resolve(root, checkpoint["path"]), checkpoint["manifest_sha256"])
            result["checkpoint"] = {"verified": True, "checkpoint": checked["checkpoint"], "model_load_tested": False}
        except (OSError, ValueError, KeyError) as error:
            result["checkpoint"] = {"verified": False, "reason": str(error)}
    try:
        result["experiment_limits"] = {"configured": True, **checked_limits(config.get("experiment_limits"))}
    except (TypeError, ValueError) as error:
        result["experiment_limits"] = {"configured": False, "reason": str(error)}
    result["inference"] = {"settings": deepcopy(config.get("inference")),
        "context_capacity_source": "actual_loaded_model" if not config.get("inference") else "explicit_configuration",
        "actual_capacity_checked": False}
    result["scene_preparation_ready"] = all(result[label].get("verified") for label in ("source", "assets", "isaaclab_source", "trials", "runtime"))
    result["live_run_ready"] = False
    result["remaining_actual_checks"] = ["Official scene import/reset/render and actual USD dependency resolution",
        "Combined simulator/Qwen GPU fit without disturbing the separate training process", "Delivered checkpoint actual load/reload",
        "Verify the loaded model's native context capacity"]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    result = inspect_config(load_config(args.config))
    if args.output:
        target = Path(args.output).resolve()
        write_record(target, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
