"""Inspect CPU copies of model weights and trial records."""

import os
from pathlib import Path
import subprocess
import sys

from ...records import checked_reference, identifier, read_json, reference, write_record


def export_weights(runtime, directory, names):
    """Write the actual loaded values, with their native types and names."""
    import torch

    parameters = dict(runtime.model.named_parameters(remove_duplicate=False))
    if not isinstance(names, list) or not names or any(name not in parameters for name in names):
        raise ValueError("Name actual model parameters to export")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    exports = []
    for index, name in enumerate(names):
        value = parameters[name].detach().cpu().clone()
        path = directory / f"tensor-{index:06d}.pt"
        torch.save(value, path)
        exports.append({"name": name, "shape": list(value.shape), "dtype": str(value.dtype), "tensor_ref": reference(path)})
    return {"version_id": runtime.version_id, "weights": exports}


def read_activations(trials_directory, run_id, decision_id):
    path = Path(trials_directory) / identifier(run_id) / identifier(decision_id) / "decision.json"
    decision = read_json(path)
    return {"decision_ref": reference(path), "version_id": decision["version_id"], "activations": decision["activations"]}


def run_analysis(runtime, directory, arguments, *, task_id=None, allowance=None):
    """Execute one runner-admitted analysis on referenced files, without the live model."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    inputs, originals = {}, {}
    for item in arguments.get("inputs", []):
        name, supplied = item["name"], item["tensor_ref"]
        if name in inputs:
            raise ValueError("Analysis input names must be distinct")
        inputs[name] = reference(checked_reference(supplied))
    if arguments.get("weight_names"):
        weights = export_weights(runtime, directory / "weights", arguments["weight_names"])
        for item in weights["weights"]:
            name, tensor_ref = item["name"], item["tensor_ref"]
            if name in inputs:
                raise ValueError("An analysis input repeats a current weight name")
            inputs[name] = tensor_ref
            if allowance is not None:
                original = allowance.manifest["original_tensors"].get(allowance.aliases.get(name))
                if original is not None:
                    originals[name] = {**original, "path": str(allowance.store / original["path"])}
            elif runtime.identity.get("base_checkpoint") is None:
                originals[name] = tensor_ref
    submission = write_record(directory / "submission.json", {"code": arguments["code"], "inputs": inputs,
        "originals": originals, "task_id": task_id, "version_id": runtime.version_id})
    workspace = str(Path(__file__).resolve().parents[4])
    python_path = os.pathsep.join(filter(None, (workspace, os.environ.get("PYTHONPATH"))))
    environment = dict(os.environ, PYTHONPATH=python_path, CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with ((directory / "launcher-stdout.txt").open("x", encoding="utf-8") as out,
          (directory / "launcher-stderr.txt").open("x", encoding="utf-8") as err):
        completed = subprocess.run([sys.executable, "-B", "-m", "src.astra_loop.tools.weight_viewing.analysis_worker",
                                    submission["path"]], cwd=directory, env=environment, stdout=out, stderr=err,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    path = directory / "result.json"
    if not path.is_file():
        raise RuntimeError("The analysis process ended without a result. See its saved launcher output.")
    return {**read_json(path), "analysis_ref": reference(path), "submission_ref": submission, "task_id": task_id,
            "helper_exit_code": completed.returncode}
