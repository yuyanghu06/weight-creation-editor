"""A counted CPU numerical submission, with copied files and no live model."""
from __future__ import annotations
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import sys
import traceback

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.benchmark_contract import digest, read_json, reference, write_record


def execute(submission_path):
    import numpy as np
    import torch
    submission = read_json(submission_path)
    directory = Path(submission_path).resolve().parent
    sources, originals, saved = submission["inputs"], submission["originals"], []

    def read(supplied):
        path = Path(supplied["path"])
        if digest(path) != supplied["sha256"]:
            raise ValueError("A copied analysis input changed")
        if path.suffix == ".npy":
            return np.load(path, allow_pickle=False).copy()
        value = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(value, torch.Tensor):
            raise ValueError("An analysis tensor file must contain one tensor")
        return value.detach().float().numpy().copy() if value.dtype == torch.bfloat16 else value.detach().numpy().copy()

    def save_tensor(name, value):
        if not isinstance(name, str) or not name:
            raise ValueError("Name the actual parameter represented by this candidate tensor")
        path = directory / "candidate-tensors" / f"tensor-{len(saved):06d}.pt"
        path.parent.mkdir(exist_ok=True)
        value = value.detach().cpu().clone() if isinstance(value, torch.Tensor) else torch.from_numpy(np.asarray(value).copy())
        torch.save(value, path)
        item = {"name": name, "tensor_ref": reference(path)}
        saved.append(item)
        return item

    namespace = {"np": np, "load": lambda name: read(sources[name]),
        "load_original": lambda name: read(originals[name]), "save_tensor": save_tensor}
    stdout, stderr = directory / "stdout.txt", directory / "stderr.txt"
    outcome = {"ok": False, "saved_tensors": saved, "live_model_available": False, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    with stdout.open("x", encoding="utf-8") as out, stderr.open("x", encoding="utf-8") as err:
        with redirect_stdout(out), redirect_stderr(err):
            try:
                # Verify every declared input, including ones the submission never reads.
                for supplied in [*sources.values(), *originals.values()]:
                    if digest(supplied["path"]) != supplied["sha256"]:
                        raise ValueError("A copied analysis input changed")
                exec(submission["code"], namespace, namespace)
                outcome["ok"] = True
            except BaseException as error:
                traceback.print_exc()
                outcome["error"] = {"type": type(error).__name__, "message": str(error)}
    outcome.update(stdout_ref=reference(stdout), stderr_ref=reference(stderr))
    return write_record(directory / "result.json", outcome)


if __name__ == "__main__":
    execute(sys.argv[1])
