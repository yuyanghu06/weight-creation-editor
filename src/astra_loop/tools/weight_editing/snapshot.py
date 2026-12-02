"""Read a complete edited Qwen snapshot together with the named original model."""

import hashlib
from pathlib import Path
import re

from ...records import checked_reference, digest, read_json, resolve


NATIVE_KINDS = {"native-language-edit-v1", "run2-bounded-native-language-edit-v1"}
ARCHIVED_KINDS = {"astra-complete-native-weight-version-v2", "astra-complete-bf16-weight-version-v1"}
LANGUAGE_BLOCK = re.compile(r"^backbone\.base_model\.model\.model\.language_model\.layers\.(\d+)\.")


def _payload(directory, ref):
    return checked_reference({**ref, "path": str(resolve(directory, ref["path"]))})


def select_snapshot(path, manifest_sha256=None):
    """Recognize an exact snapshot or weight payload path and verify the named files."""
    selected = Path(path).resolve(strict=True)
    manifest_path = selected / "edit-manifest.json" if selected.is_dir() else selected
    if selected.is_file() and selected.name == "weights.pt":
        manifest_path = selected.with_name("edit-manifest.json")
    if manifest_path.suffix != ".json" or not manifest_path.is_file():
        return None
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict):
        return None
    kind = manifest.get("kind")
    if kind not in NATIVE_KINDS | ARCHIVED_KINDS:
        return None
    actual_sha256 = digest(manifest_path)
    if manifest_sha256 is not None and manifest_sha256 != actual_sha256:
        raise ValueError("The selected edited snapshot manifest differs")
    original = manifest.get("original_checkpoint", {})
    if not original.get("path") or not original.get("manifest_sha256"):
        raise ValueError("An edited snapshot must name its exact original model and manifest hash")
    directory = manifest_path.parent
    if kind in NATIVE_KINDS:
        if manifest.get("schema_version") != 1 or manifest.get("complete_snapshot") is not True:
            raise ValueError("Select a complete cumulative set of saved weights")
        weights_path = _payload(directory, manifest["weights"])
        if selected.name == "weights.pt" and weights_path != selected:
            raise ValueError("The snapshot manifest points to a different weight file")
        payload_paths = weights_path
    else:
        if (manifest.get("complete_cumulative_weights") is not True
                or manifest.get("original_checkpoint_modified") is not False
                or manifest.get("representation") not in {"complete_changed_native_tensors_over_original",
                                                          "complete_changed_bf16_tensors_over_original"}):
            raise ValueError("Select a complete archived weight version with its original model")
        payload_paths = [_payload(directory, tensor["blob_ref"]) for tensor in manifest["tensors"]]
    return {"selected_path": str(selected), "checkpoint": {"path": str(manifest_path), "manifest_sha256": actual_sha256},
            "original_checkpoint": {**original, "path": str(resolve(directory, original["path"]))},
            "manifest": manifest, "payload_paths": payload_paths}


def _archived_tensor(parameter, saved, path):
    import numpy as np
    import torch

    dtype = {torch.bfloat16: ("bfloat16", np.dtype("uint16")), torch.float32: ("float32", np.dtype("float32"))}.get(parameter.dtype)
    if dtype is None or saved.get("dtype") != dtype[0] or tuple(saved["shape"]) != tuple(parameter.shape):
        raise ValueError("Archived weight dtype or shape differs from the named model")
    stored = np.load(path, allow_pickle=False)
    if stored.dtype != dtype[1] or stored.shape != tuple(parameter.shape):
        raise ValueError("Archived weight payload has a different native dtype or shape")
    values = (stored.astype(np.uint32) << np.uint32(16)).view(np.float32) if parameter.dtype == torch.bfloat16 else stored
    original = parameter.detach().cpu().float().contiguous().numpy()
    if (hashlib.sha256(original.tobytes()).hexdigest() != saved["original_tensor_sha256"]
            or hashlib.sha256(values.tobytes()).hexdigest() != saved["effective_tensor_sha256"]):
        raise ValueError("Archived model weights do not match their original and edited fingerprints")
    return torch.from_numpy(values).to(dtype=parameter.dtype)


def apply_snapshot(model, selected, *, tensor_loader):
    """Load exact native values into the already verified original allocation."""
    import torch
    from ...model.checkpoint import tensor_fingerprint

    parameters = dict(model.named_parameters(remove_duplicate=False))
    manifest, payload = selected["manifest"], selected["payload_paths"]
    if manifest["kind"] in NATIVE_KINDS:
        values = tensor_loader(payload, map_location="cpu", weights_only=True)
        if (not isinstance(values, dict) or set(values) != set(manifest["tensors"])
                or any(not isinstance(value, torch.Tensor) or tensor_fingerprint(value) != manifest["tensors"][name]
                       for name, value in values.items())):
            raise ValueError("The native snapshot does not match its recorded tensor fingerprints")
    else:
        values = {}
        for tensor, path in zip(manifest["tensors"], payload, strict=True):
            name = tensor["name"]
            if name in values or name not in parameters:
                raise ValueError("An archived snapshot must identify each actual parameter once")
            values[name] = _archived_tensor(parameters[name], tensor, path)

    seen = set()
    for name, value in values.items():
        parameter = parameters.get(name)
        if (parameter is None or not LANGUAGE_BLOCK.match(name) or id(parameter) in seen
                or value.shape != parameter.shape or value.dtype != parameter.dtype
                or not bool(torch.isfinite(value).all())):
            raise ValueError("An edited snapshot contains an incompatible language weight: " + str(name))
        seen.add(id(parameter))
    if any(id(parameter) in seen and not LANGUAGE_BLOCK.match(name) for name, parameter in parameters.items()):
        raise ValueError("An edited snapshot would also change a protected model parameter")
    fingerprints = {name: tensor_fingerprint(value) for name, value in values.items()}
    with torch.no_grad():
        for name, value in values.items():
            parameters[name].copy_(value.to(parameters[name].device))
    if any(tensor_fingerprint(parameters[name]) != expected for name, expected in fingerprints.items()):
        raise ValueError("The selected snapshot's native values did not load exactly")
    return fingerprints
