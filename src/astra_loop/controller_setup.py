"""Prepare local controller-study file references without starting either runtime."""
import argparse
from pathlib import Path

from .records import checked_reference, durable_record, read_json, reference


PROJECT = Path(__file__).resolve().parents[2]
BENCHMARK_STUDY = "docs/astra-trials/run-2"


def _localize(value, project):
    portable = value.replace("\\", "/")
    marker = BENCHMARK_STUDY + "/"
    if marker not in portable:
        raise ValueError(f"Unexpected path in the copied SO-101 configuration: {value}")
    path = (project / marker / portable.split(marker, 1)[1]).resolve(strict=True)
    if not path.is_relative_to(project):
        raise ValueError("Pinned benchmark paths must stay in the project copy")
    return path


def _copy_ref(ref, project):
    local = {**ref, "path": str(_localize(ref["path"], project))}
    checked_reference(local)
    return local


def _relocate_manifest(ref, project, destination):
    source = _copy_ref(ref, project)
    manifest = read_json(source["path"])
    durable_record(destination, {**manifest, "root": str(_localize(manifest["root"], project)),
                                 "copied_manifest_ref": source})
    return reference(destination)


def prepare_controller_config(output, *, simulator_python, isaac_sim_root, encoder_snapshot=None, project=PROJECT):
    """Bind user-selected runtime paths to the verified copied scene and source manifests."""
    project, output = Path(project).resolve(), Path(output).resolve()
    original = (Path.home() / "Documents" / "qwen-800m-robot").resolve()
    if output.is_relative_to(original):
        raise ValueError("Use a new controller config location outside the original Qwen project")
    if output.exists():
        raise FileExistsError(output)
    executable = Path(simulator_python).resolve(strict=True)
    sim_root = Path(isaac_sim_root).resolve(strict=True)
    if not executable.is_file() or not sim_root.is_dir():
        raise ValueError("Supply the intended simulator Python executable and Isaac Sim directory")
    if encoder_snapshot is not None:
        encoder_snapshot = Path(encoder_snapshot).resolve(strict=True)
        if not (encoder_snapshot / "config.json").is_file():
            raise ValueError("Use the local Qwen input snapshot directory containing config.json")

    stored = read_json(project / BENCHMARK_STUDY / "config" / "run2.json")
    simulator, benchmark = stored["simulator"], stored["benchmark"]
    pins = output.with_suffix(".pins")
    pins.mkdir(parents=True, exist_ok=False)
    for field in ("repository_root", "episodes_jsonl", "layouts_jsonl", "assets_root"):
        benchmark[field] = str(_localize(benchmark[field], project))
    for field in ("source_manifest_ref", "asset_manifest_ref"):
        benchmark[field] = _relocate_manifest(benchmark[field], project, pins / f"{field}.json")
    benchmark["selected_trials_ref"] = _copy_ref(benchmark["selected_trials_ref"], project)

    simulator["isaaclab_root"] = str(_localize(simulator["isaaclab_root"], project))
    simulator["isaaclab_source_manifest_ref"] = _relocate_manifest(
        simulator["isaaclab_source_manifest_ref"], project, pins / "isaaclab_source_manifest_ref.json")
    simulator["isaac_sim_root"], simulator["python_executable"] = str(sim_root), str(executable)
    simulator["session_directory"] = None
    result = {"schema_version": 1, "project_root": str(project), "simulator": simulator, "benchmark": benchmark,
              "selected_trial_ids": stored["selected_trial_ids"],
              "scene_refs": [_copy_ref(ref, project) for ref in stored["scene_refs"]],
              "controller": {"encoder_snapshot": str(encoder_snapshot) if encoder_snapshot is not None else None}}
    durable_record(output, result)
    return reference(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--simulator-python", required=True)
    parser.add_argument("--isaac-sim-root", required=True)
    parser.add_argument("--encoder-snapshot")
    args = parser.parse_args(argv)
    outcome = prepare_controller_config(args.output, simulator_python=args.simulator_python,
                                        isaac_sim_root=args.isaac_sim_root, encoder_snapshot=args.encoder_snapshot)
    print(outcome["path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
