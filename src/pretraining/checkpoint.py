"""Verified partial-epoch checkpoints and the one explicitly pinned legacy bridge."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import uuid


def durable_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    _sync_directory(path.parent)


def _sync_directory(path):
    if os.name != "nt":
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def validate_cursor(cursor, ordered_ids, accumulation):
    """Validate an unstepped group, including a full group or the final short group."""
    if cursor["ordered_example_ids"] != list(ordered_ids) or len(set(ordered_ids)) != len(ordered_ids):
        raise ValueError("Saved training order differs from the pinned epoch order")
    index, pending = cursor["next_index"], cursor["pending_microbatches"]
    if not isinstance(index, int) or not isinstance(pending, int) or not 0 <= index <= len(ordered_ids):
        raise ValueError("Invalid partial training cursor")
    if cursor["epoch_index_zero_based"] < 0 or cursor["phase"] not in {"train", "await_validation"}:
        raise ValueError("Invalid partial training phase")
    group_start = index - pending
    divisor = min(accumulation, len(ordered_ids) - group_start)
    if pending < 0 or pending > divisor or group_start < 0 or (group_start % accumulation and group_start != len(ordered_ids)):
        raise ValueError("Pending gradients do not match their original accumulation group")
    if cursor["accumulation_divisor"] != divisor:
        raise ValueError("The saved gradient divisor differs from the original group")
    if not math.isfinite(cursor["accumulated_loss"]) or (pending == 0 and cursor["accumulated_loss"] != 0):
        raise ValueError("Invalid saved accumulation loss")
    if cursor["phase"] == "await_validation" and (index != len(ordered_ids) or pending != 0):
        raise ValueError("Validation cannot begin before all training updates finish")
    if cursor.get("training_finished") and (cursor["phase"] != "train" or index != 0 or pending != 0):
        raise ValueError("A finished run must point to a clean next-epoch boundary")
    return cursor


def optimizer_parameter_names(model, optimizer):
    names = {id(parameter): name for name, parameter in model.named_parameters() if parameter.requires_grad}
    try:
        groups = [[names[id(parameter)] for parameter in group["params"]] for group in optimizer.param_groups]
    except KeyError as error:
        raise ValueError("Optimizer contains a parameter outside the learned scope") from error
    flat = [name for group in groups for name in group]
    if len(flat) != len(set(flat)) or set(flat) != set(names.values()):
        raise ValueError("Optimizer parameter membership is incomplete or duplicated")
    return groups


def _validate_updates(cursor, updates, accumulation, selection_state=None):
    if selection_state is not None:
        from .selection import validate_selected_cursor
        validate_selected_cursor(selection_state, cursor, updates, accumulation)
        return
    if "selected" in cursor:
        raise ValueError("Selected cursors require the explicit selected checkpoint path")
    examples = len(cursor["ordered_example_ids"])
    per_epoch = math.ceil(examples / accumulation)
    completed_in_epoch = math.ceil((cursor["next_index"] - cursor["pending_microbatches"]) / accumulation)
    if updates != cursor["epoch_index_zero_based"] * per_epoch + completed_in_epoch:
        raise ValueError("Optimizer update count differs from the saved training cursor")


def _cpu_copy(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    return value


def _assert_equal(expected, actual, description):
    import torch
    if isinstance(expected, torch.Tensor):
        equal = isinstance(actual, torch.Tensor) and expected.dtype == actual.dtype and torch.equal(expected.cpu(), actual.cpu())
    elif isinstance(expected, dict):
        equal = isinstance(actual, dict) and expected.keys() == actual.keys()
        if equal:
            for key in expected:
                _assert_equal(expected[key], actual[key], description)
    elif isinstance(expected, (list, tuple)):
        equal = type(expected) is type(actual) and len(expected) == len(actual)
        if equal:
            for first, second in zip(expected, actual):
                _assert_equal(first, second, description)
    else:
        equal = expected == actual
    if not equal:
        raise ValueError(f"Saved {description} differs from live state")


def _inventory(directory):
    from .train import sha256
    return {path.relative_to(directory).as_posix(): sha256(path)
            for path in sorted(Path(directory).rglob("*")) if path.is_file()}


def _verify_inventory(directory, expected, excluded=()):
    actual = _inventory(directory)
    for name in excluded:
        actual.pop(name, None)
    if actual != expected:
        raise ValueError("Checkpoint file inventory/hash differs from its pinned manifest")


def save_partial_checkpoint(directory, model, processor, optimizer, config, source,
                            dataset_hash, encoded_identity, cursor, updates, selection=None,
                            selection_state=None, latest_pointer="latest-stopped-checkpoint.json"):
    """Publish only after every payload is flushed, hashed and reopened on CPU."""
    import torch
    from .train import save_checkpoint

    directory = Path(directory).resolve()
    if directory.exists():
        raise FileExistsError("A partial checkpoint must use a new directory")
    validate_cursor(cursor, cursor["ordered_example_ids"], config["gradient_accumulation_steps"])
    _validate_updates(cursor, updates, config["gradient_accumulation_steps"], selection_state)
    for device in {p.device for p in model.parameters() if p.device.type == "cuda"}:
        torch.cuda.synchronize(device)
    weights = {name: _cpu_copy(p) for name, p in model.named_parameters() if p.requires_grad}
    gradients = {name: _cpu_copy(p.grad) for name, p in model.named_parameters() if p.grad is not None}
    if bool(gradients) != bool(cursor["pending_microbatches"]):
        raise ValueError("Pending gradient tensors do not match the saved microbatch count")
    if gradients and set(gradients) != set(weights):
        raise ValueError("Pending gradients do not cover every learned parameter")
    if any(not bool(torch.isfinite(value).all()) for value in [*weights.values(), *gradients.values()]):
        raise ValueError("Cannot save nonfinite learned weights or gradients")
    state = {"optimizer": _cpu_copy(optimizer.state_dict()), "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
             "python_rng": random.getstate()}
    groups = optimizer_parameter_names(model, optimizer)
    staging = directory.with_name(directory.name + ".staging-" + uuid.uuid4().hex)
    metadata = save_checkpoint(staging, model, processor, optimizer, config, source, dataset_hash,
                               encoded_identity, cursor["epoch_index_zero_based"], updates, selection)
    (staging / "checkpoint.json").unlink()
    torch.save(state, staging / "training-state.pt")
    torch.save(weights, staging / "live-trainable-weights.pt")
    torch.save(gradients, staging / "pending-gradients.pt")
    partial = {"schema_version": 2, "cursor": cursor, "optimizer_parameter_names": groups}
    durable_json(staging / "partial-state.json", partial)
    if selection_state is not None:
        durable_json(staging / "selection-state.json", selection_state)
    metadata["files"] = [{"path": name, "sha256": digest} for name, digest in _inventory(staging).items()]
    durable_json(staging / "checkpoint.partial.json", metadata)
    for name, expected in [("training-state.pt", state), ("live-trainable-weights.pt", weights),
                           ("pending-gradients.pt", gradients), ("action-head.pt", _cpu_copy(model.head.state_dict()))]:
        _assert_equal(expected, torch.load(staging / name, map_location="cpu", weights_only=True), name)
    _assert_equal(weights, {name: _cpu_copy(p) for name, p in model.named_parameters() if p.requires_grad}, "unchanged weights")
    _assert_equal(gradients, {name: _cpu_copy(p.grad) for name, p in model.named_parameters() if p.grad is not None}, "unchanged gradients")
    _assert_equal(state["optimizer"], _cpu_copy(optimizer.state_dict()), "unchanged optimizer")
    for path in staging.rglob("*"):
        if path.is_file():
            with path.open("r+b") as stream:
                stream.flush()
                os.fsync(stream.fileno())
    manifest = {"schema_version": 3 if selection_state is not None else 2,
                "kind": "stage1-selected-partial-checkpoint" if selection_state is not None else "stage1-partial-checkpoint",
                "files": _inventory(staging)}
    durable_json(staging / "partial-manifest.json", manifest)
    _verify_inventory(staging, manifest["files"], excluded=["partial-manifest.json"])
    staging.rename(directory)
    _sync_directory(directory.parent)
    from .train import sha256
    result = {"path": str(directory), "manifest_sha256": sha256(directory / "partial-manifest.json"),
              "optimizer_updates": updates, "cursor": cursor, "verified": True}
    if latest_pointer is not None:
        durable_json(directory.parent / latest_pointer, result)
    return result


def read_partial_cursor(directory):
    directory = Path(directory)
    native = directory / "partial-state.json"
    if native.exists():
        return json.loads(native.read_text(encoding="utf-8"))["cursor"]
    old = json.loads((directory / "mid-epoch-user-stop.json").read_text(encoding="utf-8"))
    return {"phase": "train", "epoch_index_zero_based": old["epoch_index_zero_based"],
            "next_index": old["completed_microbatches_this_epoch"],
            "ordered_example_ids": old["ordered_example_ids"], "pending_microbatches": old["pending_microbatches"],
            "accumulation_divisor": old["divisor"], "accumulated_loss": old["accumulated_loss"]}


def _legacy_header(directory, config, source, dataset_hash, encoded_identity, receipt_path, receipt_hash):
    from .train import learner_sources, read_json, sha256
    if not receipt_path or not receipt_hash or sha256(receipt_path) != receipt_hash:
        raise ValueError("The legacy partial snapshot requires an explicit pinned compatibility receipt")
    receipt = read_json(receipt_path)
    if receipt.get("schema_version") != 1 or receipt.get("kind") != "stage1-exact-legacy-partial-compatibility":
        raise ValueError("Unrecognized legacy compatibility receipt")
    if Path(receipt["snapshot_directory"]).resolve() != directory.resolve():
        raise ValueError("Compatibility receipt pins another snapshot directory")
    if len(receipt["snapshot_files"]) != 14 or (directory / "checkpoint.json").exists():
        raise ValueError("The exact fourteen-file legacy partial snapshot is required")
    _verify_inventory(directory, receipt["snapshot_files"])
    metadata = read_json(directory / "checkpoint.mid-epoch-user-stop.json")
    old = read_json(directory / "mid-epoch-user-stop.json")
    if metadata["learner_source_hashes"] != receipt["legacy_learner_source_hashes"] or metadata["config"] != receipt["legacy_config"]:
        raise ValueError("Legacy source/config pins differ from the compatibility receipt")
    if learner_sources() != receipt["current_learner_source_hashes"] or config != receipt["current_config"]:
        raise ValueError("Current learner source/config pins differ from the compatibility receipt")
    allowed = {"require_fast_gdn", "activation_offload_cpu", "source_config", "source_config_sha256"}
    if ({k: v for k, v in config.items() if k not in allowed} !=
            {k: v for k, v in metadata["config"].items() if k not in allowed} or
            config.get("require_fast_gdn") is not True or config.get("activation_offload_cpu") is not False):
        raise ValueError("The legacy bridge permits only the accepted runtime/config-file changes")
    if (source != metadata["base_model"] or source != receipt["base_model"] or
            dataset_hash != metadata["dataset_manifest_sha256"] or dataset_hash != receipt["dataset_manifest_sha256"] or
            encoded_identity != metadata["encoded_identity"] or encoded_identity != receipt["encoded_identity"]):
        raise ValueError("Legacy original-base/dataset/encoding identity changed")
    if (metadata["optimizer_updates"], old["optimizer_updates"], old["epoch_index_zero_based"],
            old["completed_microbatches_this_epoch"], old["pending_microbatches"], old["divisor"]) != (7, 7, 0, 60, 4, 8):
        raise ValueError("The legacy bridge is limited to the exact saved seven-update boundary")
    if (old["last_completed_index"], old["group_start"], old["gradient_accumulation_steps"],
            old["accumulated_loss"]) != (59, 56, 8, 5.353706121444702):
        raise ValueError("The legacy saved boundary/loss accounting changed")
    if old["checkpoint_metadata_sha256"] != sha256(directory / "checkpoint.mid-epoch-user-stop.json"):
        raise ValueError("The legacy metadata hash changed")
    if old["pending_example_ids"] != old["ordered_example_ids"][56:60] or len(old["ordered_example_ids"]) != 826:
        raise ValueError("The legacy pending examples/order changed")
    groups = receipt["optimizer_parameter_names"]
    if [len(group) for group in groups] != [373, 4] or [name for group in groups for name in group] != old["canonical_trainable_parameter_names"]:
        raise ValueError("The legacy optimizer's ordered parameter names changed")
    return metadata, {"cursor": read_partial_cursor(directory), "optimizer_parameter_names": groups}


def load_partial_checkpoint(directory, config, source, dataset_hash, encoded_identity, ordered_ids,
                            compatibility_receipt=None, compatibility_sha256=None):
    from .train import learner_sources, read_json

    directory = Path(directory).resolve()
    if (directory / "partial-manifest.json").exists():
        manifest = read_json(directory / "partial-manifest.json")
        if manifest.get("kind") != "stage1-partial-checkpoint" or manifest.get("schema_version") != 2:
            raise ValueError("Unrecognized native partial checkpoint")
        _verify_inventory(directory, manifest["files"], excluded=["partial-manifest.json"])
        metadata, partial = read_json(directory / "checkpoint.partial.json"), read_json(directory / "partial-state.json")
        if metadata["config"] != config or metadata["base_model"] != source or metadata["learner_source_hashes"] != learner_sources():
            raise ValueError("Partial checkpoint settings/base/learner source changed")
        if metadata["dataset_manifest_sha256"] != dataset_hash or metadata["encoded_identity"] != encoded_identity:
            raise ValueError("Partial checkpoint dataset/encoding identity changed")
    else:
        metadata, partial = _legacy_header(directory, config, source, dataset_hash, encoded_identity,
                                           compatibility_receipt, compatibility_sha256)
    cursor = validate_cursor(partial["cursor"], ordered_ids, config["gradient_accumulation_steps"])
    _validate_updates(cursor, metadata["optimizer_updates"], config["gradient_accumulation_steps"])
    if cursor["epoch_index_zero_based"] != metadata["completed_epochs"]:
        raise ValueError("Saved cursor and completed epoch count differ")
    if cursor["epoch_index_zero_based"] > config["epochs"] or (
            cursor["epoch_index_zero_based"] == config["epochs"] and not cursor.get("training_finished")):
        raise ValueError("The partial cursor exceeds the selected epoch limit")
    return _restore_partial_payload(directory, config, source, metadata, partial)


def _restore_partial_payload(directory, config, source, metadata, partial, discard_pending=False):
    """Shared restoration after an ordinary or explicit transition guard succeeds."""
    import torch
    from .encoding import load_processor
    from .model import build_model
    from .train import optimizer_for

    directory = Path(directory)
    cursor = partial["cursor"]
    weights = torch.load(directory / "live-trainable-weights.pt", map_location="cpu", weights_only=True)
    gradients = {} if discard_pending else torch.load(directory / "pending-gradients.pt", map_location="cpu", weights_only=True)
    state = torch.load(directory / "training-state.pt", map_location="cpu", weights_only=True)
    processor = load_processor(source["snapshot_path"], config, directory / "processor")
    model = build_model(source["snapshot_path"], processor, config,
                        adapter_path=directory / "adapter", head_path=directory / "action-head.pt")
    if model.marker_id != metadata["action_token_id"]:
        raise ValueError("The saved action marker ID changed")
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if set(parameters) != set(weights) or (set(gradients) != set(parameters) if cursor["pending_microbatches"] else bool(gradients)):
        raise ValueError("Canonical weights/pending gradient membership changed")
    _assert_equal(weights, {name: _cpu_copy(p) for name, p in parameters.items()}, "portable learned weights")
    with torch.no_grad():
        for name, parameter in parameters.items():
            for value in [weights[name]] + ([gradients[name]] if name in gradients else []):
                if value.dtype != parameter.dtype or value.shape != parameter.shape or not bool(torch.isfinite(value).all()):
                    raise ValueError("Saved parameter/gradient dtype, shape or finite values changed")
            parameter.copy_(weights[name].to(parameter.device))
            parameter.grad = gradients[name].to(parameter.device) if name in gradients else None
    optimizer = optimizer_for(model, config)
    groups = optimizer_parameter_names(model, optimizer)
    if groups != partial["optimizer_parameter_names"]:
        raise ValueError("Optimizer ordered parameter names changed; numeric IDs alone are insufficient")
    saved_groups = state["optimizer"]["param_groups"]
    ids = [value for group in saved_groups for value in group["params"]]
    if [len(group["params"]) for group in saved_groups] != [len(group) for group in groups] or len(ids) != len(set(ids)):
        raise ValueError("Saved optimizer parameter groups changed")
    optimizer.load_state_dict(state["optimizer"])
    _assert_equal(state["optimizer"], _cpu_copy(optimizer.state_dict()), "restored optimizer")
    _assert_equal(weights, {name: _cpu_copy(p) for name, p in parameters.items()}, "restored canonical weights")
    _assert_equal(gradients, {name: _cpu_copy(p.grad) for name, p in parameters.items() if p.grad is not None}, "restored pending gradients")
    # Model construction and verification may consume random numbers. Restore LAST.
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    random.setstate(state["python_rng"])
    return model, processor, optimizer, {**metadata, "cursor": cursor,
                                        "restoration_verified": True, "optimizer_parameter_names": groups}
