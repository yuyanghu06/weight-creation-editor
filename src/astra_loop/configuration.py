"""Read paths and settings for a caller-selected study."""

from pathlib import Path

from .records import read_json, resolve


def _resolve_paths(values, names, root):
    for name in names:
        if values.get(name) is not None:
            values[name] = str(resolve(root, values[name]))


def load_config(path):
    path = Path(path).resolve()
    config = read_json(path)
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("Use a supported study configuration schema")
    root = resolve(path.parent, config.get("project_root", Path(__file__).resolve().parents[2]))
    config["project_root"], config["config_path"] = str(root), str(path)
    _resolve_paths(config, ("output_directory",), root)
    _resolve_paths(config.get("benchmark", {}), ("repository_root", "episodes_jsonl", "layouts_jsonl", "assets_root"), root)
    _resolve_paths(config.get("simulator", {}), ("isaaclab_root", "isaac_sim_root", "python_executable", "session_directory"), root)
    _resolve_paths(config.get("edit_allowance") or {}, ("store",), root)
    if isinstance(config.get("checkpoint"), str):
        config["checkpoint"] = {"path": config["checkpoint"]}
    _resolve_paths(config.get("checkpoint") or {}, ("path",), root)
    for key in ("scene_refs", "manual_refs"):
        for ref in config.get(key, []):
            _resolve_paths(ref, ("path",), root)
    return config
