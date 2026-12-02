"""Generic reasoning-complete-state inference load; never restore learner state."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import re

from .benchmark_contract import digest, read_json, reference, write_record

FORMAT = "robot-reasoning-v1"
OPAQUE_TRAINING_PAYLOADS = {"training-state.pt", "pending-gradients.pt"}


def verify_checkpoint(path, manifest_sha256):
    directory = Path(path).resolve()
    manifest_path = directory / "reasoning-manifest.json"
    if not manifest_sha256 or digest(manifest_path) != manifest_sha256:
        raise ValueError("The explicitly selected reasoning checkpoint manifest differs")
    manifest = read_json(manifest_path)
    if manifest.get("kind") != "reasoning-complete-state" or manifest.get("schema_version") != FORMAT:
        raise ValueError("Select a complete robot-reasoning-v1 checkpoint")
    files = manifest["files"]
    actual = {item.relative_to(directory).as_posix() for item in directory.rglob("*") if item.is_file()}
    if actual != set(files) | {"reasoning-manifest.json"}:
        raise ValueError("Checkpoint payload membership differs from the selected manifest")
    for name, expected in files.items():
        file_path = (directory / name).resolve()
        if not file_path.is_relative_to(directory) or digest(file_path) != expected:
            raise ValueError("Checkpoint payload hash differs: " + name)
    required = {"reasoning-checkpoint.json", "action-head.pt", "live-trainable-weights.pt"}
    if not required.issubset(files) or not any(name.startswith("adapter/") for name in files) or not any(name.startswith("processor/") for name in files):
        raise ValueError("A complete portable adapter, processor, movement head and canonical weights are required")
    metadata = read_json(directory / "reasoning-checkpoint.json")
    if (metadata.get("kind") != "reasoning-complete-state" or metadata.get("schema_version") != FORMAT
            or not metadata.get("learned_names") or len(set(metadata["learned_names"])) != len(metadata["learned_names"])
            or metadata["config"].get("schema_version") != FORMAT):
        raise ValueError("Reasoning checkpoint metadata or learned parameter membership differs")
    base = metadata["base_model"]
    snapshot = Path(base["snapshot_path"]).resolve()
    for item in base["files"]:
        file_path = (snapshot / item["path"]).resolve()
        if not file_path.is_relative_to(snapshot) or digest(file_path) != item["sha256"]:
            raise ValueError("Original base-model bytes differ from checkpoint provenance")
    return {"directory": str(directory), "checkpoint": {"path": str(directory), "manifest_sha256": manifest_sha256},
        "metadata": metadata, "manifest": manifest, "weight_only": True,
        "opaque_training_payloads_hashed": sorted(OPAQUE_TRAINING_PAYLOADS & set(files)),
        "training_state_deserialized": False}


def tensor_fingerprint(value):
    import torch
    value = value.detach().cpu().contiguous()
    return {"shape": list(value.shape), "dtype": str(value.dtype),
            "sha256": hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}


def load_checkpoint(path, manifest_sha256, *, device, model_builder=None, processor_loader=None, tensor_loader=None):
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
    model_config = deepcopy(metadata["model_config"])
    # Inference does not enable training's gradient hooks/offload.
    model_config["gradient_checkpointing"] = False
    model_config["activation_offload_cpu"] = False
    processor = processor_loader(metadata["base_model"]["snapshot_path"], model_config, directory / "processor")
    model = model_builder(metadata["base_model"]["snapshot_path"], processor, model_config, device=device,
                          adapter_path=directory / "adapter", head_path=directory / "action-head.pt")
    canonical = tensor_loader(directory / "live-trainable-weights.pt", map_location="cpu", weights_only=True)
    head = tensor_loader(directory / "action-head.pt", map_location="cpu", weights_only=True)
    learned = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if (set(learned) != set(canonical) or list(canonical) != metadata["learned_names"]
            or int(model.marker_id) != metadata["action_token_id"]):
        raise ValueError("Loaded learned parameters or action marker differ from checkpoint metadata")
    for name, parameter in learned.items():
        expected = canonical[name]
        if (parameter.shape != expected.shape or parameter.dtype != expected.dtype
                or not bool(torch.isfinite(expected).all()) or not torch.equal(parameter.detach().cpu(), expected)):
            raise ValueError("Portable adapter/head do not exactly match canonical learned values: " + name)
    actual_head = model.head.state_dict()
    if set(actual_head) != set(head) or any(not torch.equal(actual_head[name].detach().cpu(), head[name]) for name in head):
        raise ValueError("Loaded movement head does not match its saved payload")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    proof = {"checkpoint": checked["checkpoint"], "base_model": deepcopy(metadata["base_model"]),
        "processor_files": {name: value for name, value in checked["manifest"]["files"].items() if name.startswith("processor/")},
        "learned_tensors": len(canonical), "learned_values": sum(value.numel() for value in canonical.values()),
        "learned_fingerprints": {name: tensor_fingerprint(value) for name, value in canonical.items()},
        "portable_canonical_exact_match": True, "head_exact_match": True, "weight_only": True,
        "training_state_deserialized": False, "opaque_training_payloads_hashed": checked["opaque_training_payloads_hashed"],
        "action_token_id": model.marker_id, "format_version": FORMAT}
    # Recheck selected bytes after model construction and before returning them.
    verify_checkpoint(path, manifest_sha256)
    return model, processor, proof


def save_edit(runtime, directory, selected_names):
    """Save the complete cumulative state through the approved shared allowance."""
    allowance = require_allowance(runtime)
    allowance.audit_current()
    # Historical callers may still pass a selected-name list. The approved
    # snapshot always records every currently changed ordinary tensor so a
    # later restore can also reset omitted differences to the original B0.
    return allowance.snapshot(directory, runtime.version_id)


def reload_edit(runtime, manifest_ref, version_id, *, tensor_loader=None):
    proof = require_allowance(runtime).restore(manifest_ref, version_id)
    runtime.version_id = version_id
    return proof


def require_allowance(runtime):
    allowance = getattr(runtime, "edit_allowance", None)
    if allowance is None:
        raise ValueError("Attach the approved shared Run 2 edit allowance to the original B0 before edits, snapshots or trials")
    return allowance


def attach_allowance(runtime, config):
    """Bind B0 once, then restore any incoming cumulative snapshot through it."""
    from .edit_allowance import EditAllowance
    selected = validate_allowance_config(config)
    store = Path(selected["store"])
    if not store.is_absolute():
        store = Path(config["project_root"]) / store
    allowance = EditAllowance.attach(runtime.model, runtime.identity["checkpoint"], store)
    runtime.edit_allowance = allowance
    incoming = config.get("incoming_weight_version_ref")
    if incoming is not None:
        reload_edit(runtime, incoming, config.get("incoming_version_id", "incoming"))
    return allowance


def validate_allowance_config(config):
    """Validate the user's actual policy without needing a model or its N."""
    selected = config.get("edit_allowance")
    if not isinstance(selected, dict) or not selected.get("store"):
        raise ValueError("Run 2 shared edit-allowance configuration is unbound")
    expected = {"schema_version": 1, "fraction_numerator": 1, "fraction_denominator": 5000,
        "counting_rule": "current_differences_from_original_checkpoint", "scope": "ordinary-language-block-parameters",
        "adapters_editable": False, "movement_head_editable": False, "original_checkpoint_bound_on_load": True}
    if any(selected.get(key) != value or type(selected.get(key)) is not type(value) for key, value in expected.items()):
        raise ValueError("Run 2 edit-allowance settings differ from the explicitly approved current-difference ordinary-language policy")
    return selected
