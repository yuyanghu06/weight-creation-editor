"""Load the robot model explicitly selected by path, using its saved weight metadata."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import hashlib

from ..records import digest, read_json, resolve
from ..tools.weight_editing.policy import validate_edit_policy
from ..tools.weight_editing.snapshot import apply_snapshot, select_snapshot

FORMAT = "robot-reasoning-v1"
LEGACY_FORMAT = "robot-action-marker-v1"
TRAINING_MANIFESTS = {
    "reasoning-manifest.json": "reasoning-checkpoint.json",
    "stage2-manifest.json": "stage2-checkpoint.json",
    "partial-manifest.json": "checkpoint.partial.json",
}
CANONICAL_WEIGHTS = "live-trainable-weights.pt"
MOVEMENT_HEAD = "action-head.pt"
ADAPTER_WEIGHTS = {"adapter/adapter_model.safetensors", "adapter/adapter_model.bin"}
OPAQUE_TRAINING_PAYLOADS = {"training-state.pt", "pending-gradients.pt"}


def _checkpoint_location(path):
    selected = Path(path).resolve(strict=True)
    if selected.is_dir():
        directory = selected
    elif selected.name in TRAINING_MANIFESTS:
        return selected, selected.parent, selected
    elif selected.name in {CANONICAL_WEIGHTS, MOVEMENT_HEAD, *TRAINING_MANIFESTS.values()}:
        directory = selected.parent
    elif selected.parent.name == "adapter" and "adapter/" + selected.name in ADAPTER_WEIGHTS:
        directory = selected.parent.parent
    else:
        raise ValueError("Choose a robot checkpoint directory, manifest, or its canonical weights, movement head or adapter weight file")
    matches = [directory / name for name in TRAINING_MANIFESTS if (directory / name).is_file()]
    if len(matches) != 1:
        raise ValueError("The selected path needs one robot checkpoint manifest with matching base, processor and movement head metadata")
    return selected, directory, matches[0]


def _checked_bytes(directory, relative_path, expected):
    name = Path(relative_path)
    if name.anchor or ".." in name.parts or not name.parts:
        raise ValueError("A checkpoint payload path must be relative to its declared directory: " + str(name))
    path = directory / name
    # Hugging Face's local cache uses symlinks from a snapshot to pinned blobs.
    if not path.is_file() or digest(path) != expected:
        raise ValueError("Checkpoint payload hash differs: " + str(path))


def _verify_training_manifest(manifest_path, manifest, metadata):
    name = manifest_path.name
    if name == "reasoning-manifest.json":
        if (manifest.get("kind") != "reasoning-complete-state" or manifest.get("schema_version") != FORMAT
                or metadata.get("kind") != "reasoning-complete-state" or metadata.get("schema_version") != FORMAT
                or not isinstance(metadata.get("learned_names"), list) or not metadata["learned_names"]
                or not all(isinstance(name, str) for name in metadata["learned_names"])
                or len(set(metadata["learned_names"])) != len(metadata["learned_names"])
                or metadata.get("config", {}).get("schema_version") != FORMAT):
            raise ValueError("The selected reasoning checkpoint metadata differs from the model format")
        return FORMAT, metadata.get("model_config")
    if name == "stage2-manifest.json":
        if (manifest.get("kind") != "stage2-complete-state" or manifest.get("schema_version") != 1
                or metadata.get("schema_version") != 1 or metadata.get("stage") != "phase_2"):
            raise ValueError("The selected Phase 2 checkpoint metadata differs from the model format")
    elif (manifest.get("kind"), manifest.get("schema_version")) not in {
        ("stage1-partial-checkpoint", 2), ("stage1-selected-partial-checkpoint", 3),
    } or metadata.get("schema_version") != 1:
        raise ValueError("The selected Phase 1 checkpoint metadata differs from the model format")
    return LEGACY_FORMAT, metadata.get("config")


def _verify_training_checkpoint(path, manifest_sha256):
    selected, directory, manifest_path = _checkpoint_location(path)
    actual_sha256 = digest(manifest_path)
    if manifest_sha256 is not None and actual_sha256 != manifest_sha256:
        raise ValueError("The explicitly selected robot checkpoint manifest differs")
    manifest = read_json(manifest_path)
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("The robot checkpoint manifest must list its file hashes")
    actual = {item.relative_to(directory).as_posix() for item in directory.rglob("*") if item.is_file()}
    if actual != set(files) | {manifest_path.name} or manifest_path.name in files:
        raise ValueError("Checkpoint payload membership differs from the selected manifest")
    if selected.is_file() and selected != manifest_path and selected.relative_to(directory).as_posix() not in files:
        raise ValueError("The selected weight file does not belong to this checkpoint")
    for name, expected in files.items():
        _checked_bytes(directory, name, expected)
    metadata_name = TRAINING_MANIFESTS[manifest_path.name]
    required = {metadata_name, MOVEMENT_HEAD, CANONICAL_WEIGHTS, "adapter/adapter_config.json"}
    if (not required.issubset(files) or len(ADAPTER_WEIGHTS.intersection(files)) != 1
            or not any(name.startswith("processor/") for name in files)):
        raise ValueError("A complete portable adapter, processor, movement head and canonical weights are required")
    metadata = read_json(directory / metadata_name)
    format_version, model_config = _verify_training_manifest(manifest_path, manifest, metadata)
    base = metadata.get("base_model", {})
    snapshot_path, base_files = base.get("snapshot_path"), base.get("files")
    if (not isinstance(snapshot_path, str) or not snapshot_path or not isinstance(base_files, list) or not base_files
            or not isinstance(model_config, dict) or type(metadata.get("action_token_id")) is not int):
        raise ValueError("Checkpoint metadata must identify the base model, model settings and action token")
    snapshot = resolve(directory, snapshot_path)
    for item in base_files:
        _checked_bytes(snapshot, item["path"], item["sha256"])
    return {"directory": str(directory), "selected_path": str(selected), "base_snapshot": str(snapshot),
        "checkpoint": {"path": str(directory), "manifest_sha256": actual_sha256},
        "metadata": metadata, "manifest": manifest, "model_config": model_config, "format_version": format_version,
        "weight_only": True,
        "opaque_training_payloads_hashed": sorted(OPAQUE_TRAINING_PAYLOADS & set(files)),
        "training_state_deserialized": False}


def verify_checkpoint(path, manifest_sha256=None):
    snapshot = select_snapshot(path, manifest_sha256)
    if snapshot is None:
        return _verify_training_checkpoint(path, manifest_sha256)
    original = snapshot["original_checkpoint"]
    base = _verify_training_checkpoint(original["path"], original["manifest_sha256"])
    return {**base, "base_checkpoint": base["checkpoint"], "selected_path": snapshot["selected_path"],
            "checkpoint": snapshot["checkpoint"], "edited_snapshot": snapshot}


def tensor_fingerprint(value):
    import torch
    value = value.detach().cpu().contiguous()
    return {"shape": list(value.shape), "dtype": str(value.dtype),
            "sha256": hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}


def load_checkpoint(path, manifest_sha256=None, *, device, model_builder=None, processor_loader=None, tensor_loader=None):
    import torch
    checked = verify_checkpoint(path, manifest_sha256)
    metadata, directory = checked["metadata"], Path(checked["directory"])
    if model_builder is None:
        from src.pretraining.model import build_model
        model_builder = build_model
    if processor_loader is None:
        from src.pretraining.encoding import load_processor
        processor_loader = load_processor
    tensor_loader = tensor_loader or torch.load
    model_config = deepcopy(checked["model_config"])
    # Inference does not enable training's gradient hooks/offload.
    model_config["gradient_checkpointing"] = False
    model_config["activation_offload_cpu"] = False
    processor = processor_loader(checked["base_snapshot"], model_config, directory / "processor")
    model = model_builder(checked["base_snapshot"], processor, model_config, device=device,
                          adapter_path=directory / "adapter", head_path=directory / MOVEMENT_HEAD)
    canonical = tensor_loader(directory / CANONICAL_WEIGHTS, map_location="cpu", weights_only=True)
    head = tensor_loader(directory / MOVEMENT_HEAD, map_location="cpu", weights_only=True)
    learned = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if (not canonical or set(learned) != set(canonical) or list(canonical) != metadata.get("learned_names", list(canonical))
            or int(model.marker_id) != metadata["action_token_id"]):
        raise ValueError("Loaded learned parameters or action marker differ from checkpoint metadata")
    for name, parameter in learned.items():
        expected = canonical[name]
        if (parameter.shape != expected.shape or parameter.dtype != expected.dtype
                or not bool(torch.isfinite(expected).all()) or not torch.equal(parameter.detach().cpu(), expected)):
            raise ValueError("Portable adapter/head do not exactly match canonical learned values: " + name)
    actual_head = model.head.state_dict()
    if set(actual_head) != set(head) or any(actual_head[name].dtype != value.dtype
            or not bool(torch.isfinite(value).all()) or not torch.equal(actual_head[name].detach().cpu(), value)
            for name, value in head.items()):
        raise ValueError("Loaded movement head does not match its saved payload")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    proof = {"checkpoint": checked["checkpoint"], "selected_path": checked["selected_path"],
        "base_model": deepcopy(metadata["base_model"]),
        "processor_files": {name: value for name, value in checked["manifest"]["files"].items() if name.startswith("processor/")},
        "learned_tensors": len(canonical), "learned_values": sum(value.numel() for value in canonical.values()),
        "learned_fingerprints": {name: tensor_fingerprint(value) for name, value in canonical.items()},
        "portable_canonical_exact_match": True, "head_exact_match": True, "weight_only": True,
        "training_state_deserialized": False, "opaque_training_payloads_hashed": checked["opaque_training_payloads_hashed"],
        "action_token_id": model.marker_id, "format_version": checked["format_version"]}
    if "edited_snapshot" in checked:
        proof["base_checkpoint"] = checked["base_checkpoint"]
        proof["snapshot_tensor_fingerprints"] = apply_snapshot(model, checked["edited_snapshot"], tensor_loader=tensor_loader)
    # Recheck selected bytes after model construction and before returning them.
    verify_checkpoint(path, checked["checkpoint"]["manifest_sha256"])
    return model, processor, proof


def reload_edit(runtime, manifest_ref, version_id):
    proof = require_allowance(runtime).restore(manifest_ref, version_id)
    runtime.version_id = version_id
    return proof


def require_allowance(runtime):
    allowance = getattr(runtime, "edit_allowance", None)
    if allowance is None:
        raise ValueError("Supply an approved edit policy to change the loaded weights")
    return allowance


def attach_allowance(runtime, config):
    """Bind B0 once, then restore any incoming cumulative snapshot through it."""
    from ..tools.weight_editing.allowance import EditAllowance
    selected = validate_allowance_config(config)
    incoming = config.get("incoming_weight_version_ref")
    if selected is None:
        if incoming is not None:
            raise ValueError("Supply the saved edit policy to restore an incoming edited weight version")
        return None
    if runtime.identity.get("base_checkpoint") is not None:
        raise ValueError("Bind the edit allowance to the original checkpoint, then restore a compatible incoming weight snapshot")
    store = resolve(config["project_root"], selected.store)
    allowance = EditAllowance.attach(runtime.model, runtime.identity["checkpoint"], store, selected)
    runtime.edit_allowance = allowance
    if incoming is not None:
        reload_edit(runtime, incoming, config.get("incoming_version_id", "incoming"))
    return allowance


def validate_allowance_config(config):
    """Validate an optional edit policy without loading the model."""
    return validate_edit_policy(config)
