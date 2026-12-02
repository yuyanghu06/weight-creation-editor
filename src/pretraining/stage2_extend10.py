"""Continue the accepted five-epoch Stage2 state through ten total epochs maximum."""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import time
import uuid

from .checkpoint import (durable_json, _assert_equal, _cpu_copy, _inventory, _sync_directory,
                         optimizer_parameter_names, validate_cursor, _validate_updates)
from .control import RunControl, learner_handshake, native_creation, request_save_stop
from .dataset import ACTION_TOKEN, VECTOR_ORDER
from .evaluate import _checkpoint_header, _parameter_fingerprints
from .resume_phase1_tail import DegreeAccumulator, state_digest
from . import stage2_five as five
from .stage2_dataset import digest, read, verify_source, load_windows
from .stage2_encoding import training_template
from .stage2_train import (stage2_sources, forward, validate_stage2, _cursor,
                           _checkpoint_metadata as core_metadata, load_checkpoint as core_load)
from .train import optimizer_for, exclusive_training_lock, require_gpu, update_progress, now
from .validate_snapshot import confirm_learner_exit


ROOT = Path(__file__).resolve().parents[2]
HISTORICAL_CONFIG_SHA256 = "2117789d3c2fa5fc0904384f3ec4600e67e3e278194d070531109cdcbbf67224"
HISTORICAL_ENCODING_PATH = "data/pretraining/encoded-phase2-stage2-v1/8825d2f1fe10b1fbaafec4ccbd8218ac2d3efc8c9a025beb3c499e6f20a5d174/manifest.json"
HISTORICAL_ENCODING_SHA256 = "16f7e76a60831416fee9c596b8d9ee017f423236e87d66e8ebfdddd9717347fb"
PARENT_RUN = "stage2-five-20261116-01"
PARENT_MANIFEST = "748f7310c8995e8127cfb4d5dcb06dfc4815d90ceab3fab26e2608ebfa7e9a3b"
FIVE_CONFIG_SHA256 = "e4277f0f883490fbfde1098e86f65b97369142d235cf2bc26381fd9b3420bf34"
FIVE_SOURCE_SHA256 = "ed7b552bec2d2e2d29659c9a7c7a648f49d49e8af105e0637d48cff9d7033dfe"
FIVE_READY_SHA256 = "b693ad2636e15427db0aa6ee59fea6ef259de329ec9b276284e74266d6819943"
PARENT_ARTIFACTS = {"result.json", "training-result.json", "control.json", "save-stop-request.json",
                    "save-stop-ack.json", "latest-stopped-checkpoint.json", "latest-checkpoint.json",
                    "best-checkpoint.json", "best-selection.json", "worker-completion.json", "initialization.json",
                    "run-config.json", "launch-receipt.json", "epoch-05-result.json", "validation-epoch-05.json",
                    "validation-epoch-04.json", "phase1-validation-retention/summary.json"}
SETTINGS = ("stage", "model_id", "model_revision", "model_cache", "prepared_directory", "encoding_cache",
            "runs_directory", "seed", "batch_size", "gradient_accumulation_steps", "gradient_checkpointing",
            "attention_backend", "max_sequence_tokens", "images", "lora", "action_head", "learning_rates",
            "weight_decay", "max_gradient_norm", "loss_weights", "wrong_joint_threshold_radians",
            "early_stop_on_validation_worsening", "require_fast_gdn", "activation_offload_cpu",
            "accepted_source", "phase1_encoded_manifest")


def _path(value):
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def checked(ref, hashes=None):
    if not ref.get("path") or not ref.get("sha256"):
        raise ValueError("An actual pinned file is required; unbound drafts cannot run")
    path = _path(ref["path"])
    if digest(path) != ref["sha256"]:
        raise ValueError(f"Pinned input changed: {path}")
    if hashes is not None:
        hashes[str(path)] = ref["sha256"]
    return path


def runner_sources():
    core, folder = stage2_sources(), Path(__file__).parent
    flat = {f"src/pretraining/{name}": value for group in ("stage1", "stage2")
            for name, value in core[group].items()}
    flat.update({f"src/pretraining/{name}": core[name] for name in ("evaluate.py", "validate_snapshot.py")})
    flat.update({f"src/pretraining/{name}": digest(folder / name)
                 for name in ("resume_phase1_tail.py", "stage2_five.py", "stage2_extend10.py")})
    return flat


def read_config(path):
    path = _path(path)
    config = read(path)
    if (config.get("continuation_binding_status") != "BOUND_ACCEPTED_STAGE2_FIVE_CONTINUATION"
            or not config.get("stage2_continuation_parent", {}).get("path")
            or not config.get("stage2_continuation_parent", {}).get("manifest_sha256")):
        raise ValueError("The accepted five-epoch terminal state must be bound before continuation")
    original_path = checked(config["original_five_config"])
    if config["original_five_config"]["sha256"] != FIVE_CONFIG_SHA256:
        raise ValueError("Continuation requires the unchanged original five-epoch configuration")
    original = read(original_path)
    changed = {"epochs", "authority", "accepted_plan", "scope"}
    if any(config[key] != value for key, value in original.items() if key not in changed):
        raise ValueError("Continuation changed an original Phase1 parent, provenance or training setting")
    if (config["epochs"] != 10 or original["epochs"] != 5
            or config["early_stop_on_validation_worsening"] is not True):
        raise ValueError("Continuation permits ten total epochs with the same validation stopping rule")
    for key in ("authority", "accepted_plan", "continuation_parent_certificate"):
        checked(config[key])
    for key in ("model_cache", "prepared_directory", "encoding_cache", "runs_directory"):
        config[key] = str(_path(config[key]))
    for key in ("parent_checkpoint", "stage2_continuation_parent"):
        config[key] = {**config[key], "path": str(_path(config[key]["path"]))}
    # The original reader keeps its original Phase1 certificate/authority pair.
    old_config = five.read_config(original_path)
    config.update(project_root=str(ROOT), source_config=str(path), source_config_sha256=digest(path),
                  implementation_hashes=stage2_sources(), new_implementation_hashes=runner_sources(),
                  historical_encoding_manifest=old_config["historical_encoding_manifest"])
    return config


def unseal_cursor(sealed, order_ids):
    """Clear only the old completed-cap flags in a deep-copied execution cursor."""
    validate_cursor(sealed, list(order_ids), 8)
    _validate_updates(sealed, 25, 8)
    if (sealed["epoch_index_zero_based"], sealed["next_index"], sealed["pending_microbatches"],
            sealed["accumulation_divisor"], sealed["accumulated_loss"], sealed["phase"],
            sealed.get("training_finished"), sealed.get("completion_reason")) != (5, 0, 0, 8, 0.0, "train", True, "complete"):
        raise ValueError("Only the successfully completed five-epoch cap can be extended")
    execution = copy.deepcopy(sealed)
    execution.pop("training_finished")
    execution.pop("completion_reason")
    return execution


def verify_parent_certificate(config, old_context):
    hashes = {}
    certificate = read(checked(config["continuation_parent_certificate"], hashes))
    if certificate.get("schema_version") != 1 or certificate.get("status") != "ACCEPTED_STAGE2_FIVE_CONTINUATION_PARENT":
        raise ValueError("A terminal five-epoch FINAL ACCEPT certificate is required")
    if certificate["authority"] != config["authority"]:
        raise ValueError("The continuation certificate belongs to another new authority")
    checked(certificate["authority"], hashes)
    expected = {"original_five_config": FIVE_CONFIG_SHA256, "original_five_source": FIVE_SOURCE_SHA256,
                "original_five_ready": FIVE_READY_SHA256}
    for key, value in expected.items():
        if certificate[key]["sha256"] != value:
            raise ValueError("A frozen five-epoch lineage identity changed")
        checked(certificate[key], hashes)
    if certificate["original_five_config"] != config["original_five_config"]:
        raise ValueError("The extension selected another original configuration")
    parent_run = certificate["parent_run"]
    run, identity = _path(parent_run["run_directory"]), parent_run["identity"]
    if (parent_run["run_id"] != PARENT_RUN or run.name != PARENT_RUN
            or identity["run_id"] != PARENT_RUN or _path(identity["run_directory"]) != run):
        raise ValueError("The certificate is not for the authorized current Stage2 sequence")
    acceptance = read(checked(certificate["final_acceptance"], hashes))
    audit_path = checked(certificate["audit"], hashes)
    audit = read(audit_path)
    if (acceptance["status"] != "FINAL_ACCEPT_STAGE2_FIVE_EXECUTION_SAVING_RETENTION_AND_PRESERVATION"
            or _path(acceptance["evidence"]["path"]) != audit_path
            or acceptance["evidence"]["sha256"] != certificate["audit"]["sha256"]
            or acceptance["source_sha256"] != FIVE_SOURCE_SHA256 or acceptance["config_sha256"] != FIVE_CONFIG_SHA256
            or acceptance["ready_sha256"] != FIVE_READY_SHA256 or acceptance["exit_code"] != 0
            or acceptance["training_lock_free"] is not True
            or audit["status"] != "PASS_STAGE2_FIVE_EXECUTION_SAVING_RETENTION_AND_PRESERVATION"
            or not audit["checks"] or any(value is not True for value in audit["checks"].values())
            or audit["global_lock_free"] is not True):
        raise ValueError("The original Stage2 execution, retention or preservation is not accepted")
    if not PARENT_ARTIFACTS.issubset(certificate["artifacts"]):
        raise ValueError("The continuation certificate omitted required closure records")
    for name, ref in certificate["artifacts"].items():
        path = checked(ref, hashes)
        if path != (run / name).resolve() or not path.is_relative_to(run):
            raise ValueError("A closure artifact leaves the original five-epoch run")
        if name in audit["artifact_hashes"] and audit["artifact_hashes"][name] != ref["sha256"]:
            raise ValueError("A closure artifact differs from its independent audit")
    records = {name: read(run / name) for name in PARENT_ARTIFACTS}
    result, training = records["result.json"], records["training-result.json"]
    ack, pointer = records["save-stop-ack.json"], records["latest-stopped-checkpoint.json"]
    if (result["status"] != "STAGE2_COMPLETE_SAVED_AND_STOPPED"
            or training["status"] != "STAGE2_TRAINING_SEALED_READY_FOR_RETENTION"
            or result.get("stopped_validation_worsened") or training.get("stopped_validation_worsened")
            or any((value["completed_epochs"], value["optimizer_updates"], value["training_windows"],
                    value["validation_passes"]) != (5, 25, 185, 5) for value in (result, training))
            or records["control.json"] != identity or records["save-stop-request.json"]["identity"] != identity
            or records["save-stop-request.json"]["command"] != "save-stop"
            or ack["identity"] != identity or ack["status"] != "saved_and_stopped"
            or pointer != ack["checkpoint"] or pointer.get("verified") is not True
            or records["latest-checkpoint.json"] != pointer
            or result["latest_training_checkpoint"] != pointer or training["latest_training_checkpoint"] != pointer
            or result["best_checkpoint"] != pointer or training["best_checkpoint"] != pointer
            or records["worker-completion.json"]["identity"] != identity
            or records["worker-completion.json"]["status"] != result["status"]
            or acceptance["checkpoint"] != pointer or acceptance["best_selection"] != result["best_selection"]
            or acceptance["result_sha256"] != certificate["artifacts"]["result.json"]["sha256"]):
        raise ValueError("Five-epoch result, best/latest state, ACK, identity or completion do not agree")
    retention = records["phase1-validation-retention/summary.json"]
    if (retention != result["phase1_retention"] or retention["validation_complete"] is not True
            or (retention["validation_examples"], retention["validation_actions"], retention["final_test_examples_used"]) != (114, 510, 0)
            or retention["learned_weights_unchanged"] is not True
            or retention["latest_training_checkpoint"] != pointer):
        raise ValueError("The five-epoch run did not complete its required Phase1 retention check")
    exited = read(checked(certificate["physical_exit"], hashes))
    if (exited != audit["physical_exit"] or exited["status"] != "OBSERVED_EXACT_WORKER_EXIT" or exited["exit_code"] != 0
            or any(exited[key] != identity[key] for key in ("pid", "native_creation", "instance_id"))
            or any(audit["identity"][key] != identity[key] for key in ("pid", "native_creation", "instance_id", "run_id"))):
        raise ValueError("The old physical worker has not completed the accepted exit")
    confirm_learner_exit(identity)
    latest, best = certificate["latest_checkpoint"], certificate["best_checkpoint"]
    if (latest != best or latest["manifest_sha256"] != PARENT_MANIFEST
            or config["stage2_continuation_parent"] != {"path": str(_path(latest["path"])), "manifest_sha256": PARENT_MANIFEST}
            or _path(pointer["path"]) != _path(latest["path"]) or pointer["manifest_sha256"] != PARENT_MANIFEST):
        raise ValueError("The continuation must use the actual latest=best25-update checkpoint")
    old_config, encoded = old_context["config"], old_context["encoded"]
    metadata = five.checkpoint_metadata(latest["path"], old_config, encoded, PARENT_MANIFEST)
    checked({"path": str(_path(latest["path"]) / "stage2-checkpoint.json"), "sha256": latest["metadata_sha256"]}, hashes)
    if metadata["cursor"] != pointer["cursor"] or metadata["optimizer_updates"] != 25:
        raise ValueError("The completed checkpoint cursor differs from its accepted latest ACK")
    ordered = [row for row in encoded["rows"] if row["split"] == "train"]
    random.Random(config["seed"] + 5).shuffle(ordered)
    execution = unseal_cursor(metadata["cursor"], [row["window_id"] for row in ordered])
    validation5 = read(checked(certificate["validation_report"], hashes))
    validation4 = read(checked(certificate["prior_validation_report"], hashes))
    selected = certificate["inherited_selection"]
    if (selected != metadata["selection"] or selected != result["best_selection"]
            or selected["best_checkpoint_path"] != pointer["path"]
            or validation5 != records["validation-epoch-05.json"] or validation4 != records["validation-epoch-04.json"]
            or validation5["metrics"]["loss"] != selected["best_validation_loss"]
            or not math.isfinite(validation5["metrics"]["loss"])
            or not validation5["metrics"]["loss"] < validation4["metrics"]["loss"]
            or (validation5["epoch"], validation5["update"], validation5["windows"], validation5["actions"], validation5["text_tokens"]) != (5, 25, 12, 38, 1597)):
        raise ValueError("Epoch five did not strictly improve and validate the inherited best score")
    for path in sorted(_path(latest["path"]).rglob("*")):
        if path.is_file():
            hashes[str(path)] = digest(path)
    return {"certificate": certificate, "metadata": metadata, "receipt": pointer,
            "execution_cursor": execution, "protected_hashes": hashes}


def verify_receipt(receipt_path, receipt_sha256):
    hashes = {}
    receipt = read(checked({"path": str(receipt_path), "sha256": receipt_sha256}, hashes))
    if receipt.get("schema_version") != 1 or receipt.get("status") != "ROOT_READY_STAGE2_EXTEND10":
        raise ValueError("A new accepted ten-epoch continuation Ready is required")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", receipt["run_id"]):
        raise ValueError("Continuation requires an unused simple run ID")
    config = read_config(checked(receipt["config"], hashes))
    if receipt["authority"] != config["authority"] or receipt["source_hashes"] != runner_sources():
        raise ValueError("Continuation Ready authority or source pins changed")
    checked(receipt["authority"], hashes)
    for path, value in receipt["source_hashes"].items():
        checked({"path": path, "sha256": value}, hashes)
    certificate = read(checked(config["continuation_parent_certificate"], hashes))
    old_ready = certificate["original_five_ready"]
    old_context = five.verify_receipt(checked(old_ready, hashes), old_ready["sha256"])
    if old_context["config"] != five.read_config(checked(config["original_five_config"], hashes)):
        raise ValueError("The original five-epoch lineage does not match its original configuration")
    if receipt["encoded_manifest"] != old_context["receipt"]["encoded_manifest"]:
        raise ValueError("Continuation must preserve the same immutable49-window encoding cache")
    parent = verify_parent_certificate(config, old_context)
    hashes.update(old_context["protected_hashes"])
    hashes.update(parent["protected_hashes"])
    return {**old_context, "config": config, "old_config": old_context["config"], "continuation_parent": parent,
            "receipt": receipt, "receipt_path": str(_path(receipt_path)), "receipt_sha256": receipt_sha256,
            "run_directory": str(Path(config["runs_directory"]) / receipt["run_id"]), "protected_hashes": hashes}


def restore_parent(config, old_config, encoded, parent_receipt, device="cuda", load_fn=None):
    """Restore exact25-update state; random states are restored last, never reseeded."""
    import torch
    metadata = five.checkpoint_metadata(parent_receipt["path"], old_config, encoded, parent_receipt["manifest_sha256"])
    model, processor, loaded = (load_fn or core_load)(parent_receipt["path"], old_config, encoded, device=device)
    names = tuple(model._evaluation_learned_names)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in names)
        parameter.grad = None
    checkpoint = Path(parent_receipt["path"])
    weights = torch.load(checkpoint / "live-trainable-weights.pt", map_location="cpu", weights_only=True)
    pending = torch.load(checkpoint / "pending-gradients.pt", map_location="cpu", weights_only=True)
    state = torch.load(checkpoint / "training-state.pt", map_location="cpu", weights_only=True)
    parameters = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if len(parameters) != 377 or pending or metadata["optimizer_updates"] != 25:
        raise ValueError("The continuation requires complete377 learned tensors and an empty pending state at25")
    _assert_equal(weights, {name: _cpu_copy(value) for name, value in parameters.items()}, "restored canonical Stage2 weights")
    fingerprints = _parameter_fingerprints(model, names)
    if fingerprints != loaded["weight_verification"]["learned_fingerprints"]:
        raise ValueError("Portable/canonical parent weights differ during continuation restoration")
    optimizer = optimizer_for(model, config)
    groups = optimizer_parameter_names(model, optimizer)
    if groups != metadata["optimizer_parameter_names"]:
        raise ValueError("The saved optimizer's ordered learned parameter membership changed")
    saved_optimizer = state["optimizer"]
    if (len(saved_optimizer["state"]) != 377
            or any(float(value["step"]) != 25 for value in saved_optimizer["state"].values())
            or any(not bool(torch.isfinite(item).all()) for value in saved_optimizer["state"].values()
                   for item in value.values() if isinstance(item, torch.Tensor))):
        raise ValueError("The parent Adam state is incomplete, nonfinite or not at update25")
    optimizer.load_state_dict(saved_optimizer)
    actual_optimizer = _cpu_copy(optimizer.state_dict())
    _assert_equal(saved_optimizer, actual_optimizer, "restored Stage2 Adam state")
    sealed = copy.deepcopy(metadata["cursor"])
    order = [row for row in encoded["rows"] if row["split"] == "train"]
    random.Random(config["seed"] + 5).shuffle(order)
    execution = unseal_cursor(sealed, [row["window_id"] for row in order])
    # No model construction, optimizer restoration or seeding may follow this.
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    random.setstate(state["python_rng"])
    actual_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
    _assert_equal(state["torch_rng"], torch.get_rng_state(), "restored CPU RNG")
    _assert_equal(state["cuda_rng"], actual_cuda, "restored CUDA RNG")
    _assert_equal(state["python_rng"], random.getstate(), "restored Python RNG")
    proof = {"status": "PASS_EXACT_STAGE2_25_FULL_STATE_RESTORED", "optimizer_updates": 25,
             "sealed_parent_cursor": sealed, "execution_cursor": execution,
             "inherited_selection": metadata["selection"], "learned_fingerprints": fingerprints,
             "optimizer_parameter_names": groups, "optimizer_state_sha256": state_digest(actual_optimizer),
             "cpu_rng_sha256": state_digest(torch.get_rng_state()), "cuda_rng_sha256": state_digest(actual_cuda),
             "python_rng_sha256": state_digest(random.getstate()), "canonical_weights_exact": True,
             "optimizer_state_exact": True, "pending_gradients_empty": True, "rng_restored_last": True,
             "original_parent_cursor_unchanged": metadata["cursor"] == sealed,
             "first_window_ids": [row["window_id"] for row in order[:8]], "new_optimizer_updates": 0}
    return model, processor, optimizer, proof


def guard_snapshot(config, encoded):
    return {"runner_hashes": config["new_implementation_hashes"],
            "continuation_certificate": config["continuation_parent_certificate"],
            "stage2_continuation_parent": config["stage2_continuation_parent"],
            "original_five_config": config["original_five_config"], "authority": config["authority"],
            "original_phase1_parent": config["parent_checkpoint"], "historical_encoding_parent": encoded["pins"]["parent"],
            "config": {"path": config["source_config"], "sha256": config["source_config_sha256"]}}


def verify_runtime_guards(config, encoded):
    if (digest(config["source_config"]) != config["source_config_sha256"]
            or stage2_sources() != config["implementation_hashes"]
            or runner_sources() != config["new_implementation_hashes"]):
        raise ValueError("The frozen Stage2 core, new runner/helper or configuration changed")
    for key in ("continuation_parent_certificate", "original_five_config", "authority", "accepted_plan"):
        checked(config[key])
    old_config = five.read_config(checked(config["original_five_config"]))
    # Preserve the old certificate/authority relationship under its original config.
    five.verify_runtime_guards(old_config, encoded)
    parent = config["stage2_continuation_parent"]
    five.checkpoint_metadata(parent["path"], old_config, encoded, parent["manifest_sha256"])


def checkpoint_metadata(checkpoint, config, encoded, manifest_sha256=None):
    """Keep the old strict core-source guard and add separately guarded new provenance."""
    verify_runtime_guards(config, encoded)
    metadata = core_metadata(checkpoint, config, encoded, manifest_sha256)
    old_config = five.read_config(checked(config["original_five_config"]))
    if (metadata.get("continuation_guards") != guard_snapshot(config, encoded)
            or metadata.get("new_guards") != five.guard_snapshot(old_config, encoded)
            or metadata.get("stage2_continuation_parent") != config["stage2_continuation_parent"]
            or metadata["source_hashes"] != stage2_sources()
            or metadata["parent_optimizer_updates"] != read(
                Path(config["parent_checkpoint"]["path"]) / "checkpoint.partial.json")["optimizer_updates"]):
        raise ValueError("Stage2 checkpoint new-run, helper, certificate or actual weight-parent guards changed")
    cursor = metadata["cursor"]
    validate_cursor(cursor, cursor["ordered_example_ids"], 8)
    _validate_updates(cursor, metadata["optimizer_updates"], 8)
    if not 5 <= cursor["epoch_index_zero_based"] <= 10 or not 25 <= metadata["optimizer_updates"] <= 50:
        raise ValueError("Continuation checkpoint exceeds its five-to-ten-epoch/25-to50-update range")
    return metadata


def save_checkpoint(directory, model, processor, optimizer, config, encoded, cursor, updates, selection=None):
    """Publish the original complete-state layout with new guards in a separate field."""
    import torch
    verify_runtime_guards(config, encoded)
    directory = Path(directory).resolve()
    if directory.exists():
        raise FileExistsError("A new Stage2 checkpoint destination is required")
    validate_cursor(cursor, cursor["ordered_example_ids"], 8)
    _validate_updates(cursor, updates, 8)
    if not 5 <= cursor["epoch_index_zero_based"] <= 10 or not 25 <= updates <= 50:
        raise ValueError("Stage2 checkpoint exceeds its authorized endpoint")
    weights = {name: _cpu_copy(parameter) for name, parameter in model.named_parameters() if parameter.requires_grad}
    gradients = {name: _cpu_copy(parameter.grad) for name, parameter in model.named_parameters() if parameter.grad is not None}
    if (len(weights) != 377 or sum(value.numel() for value in weights.values()) != 5677065
            or bool(gradients) != bool(cursor["pending_microbatches"])
            or gradients and set(gradients) != set(weights)
            or any(not bool(torch.isfinite(value).all()) for value in [*weights.values(), *gradients.values()])):
        raise ValueError("Stage2 complete weights or pending gradients are missing or nonfinite")
    state = {"optimizer": _cpu_copy(optimizer.state_dict()), "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [], "python_rng": random.getstate()}
    parent = read(Path(config["parent_checkpoint"]["path"]) / "checkpoint.partial.json")
    staging = directory.with_name(directory.name + ".staging-" + uuid.uuid4().hex)
    staging.mkdir(parents=True, exist_ok=False)
    model.backbone.save_pretrained(staging / "adapter", safe_serialization=True)
    processor.save_pretrained(staging / "processor")
    for name, value in (("action-head.pt", _cpu_copy(model.head.state_dict())), ("live-trainable-weights.pt", weights),
                        ("pending-gradients.pt", gradients), ("training-state.pt", state)):
        torch.save(value, staging / name)
        _assert_equal(value, torch.load(staging / name, map_location="cpu", weights_only=True), name)
    old_config = five.read_config(checked(config["original_five_config"]))
    metadata = {"schema_version": 1, "stage": "phase_2", "config": config, "base_model": parent["base_model"],
                "parent": config["parent_checkpoint"], "parent_optimizer_updates": parent["optimizer_updates"],
                "source_hashes": stage2_sources(), "new_guards": five.guard_snapshot(old_config, encoded),
                "stage2_continuation_parent": config["stage2_continuation_parent"],
                "continuation_guards": guard_snapshot(config, encoded),
                "dataset_manifest_sha256": digest(Path(config["prepared_directory"]) / "manifest.json"),
                "encoded_identity": encoded["identity"], "encoding_pins": encoded["pins"],
                "mask_pins": {row["window_id"]: row["mask_sha256"] for row in encoded["rows"]},
                "action_token": ACTION_TOKEN, "action_token_id": model.marker_id, "vector_order": VECTOR_ORDER,
                "optimizer_updates": updates, "cursor": cursor, "selection": selection,
                "optimizer_parameter_names": optimizer_parameter_names(model, optimizer)}
    durable_json(staging / "stage2-checkpoint.json", metadata)
    _assert_equal(weights, {name: _cpu_copy(p) for name, p in model.named_parameters() if p.requires_grad}, "unchanged live weights")
    _assert_equal(gradients, {name: _cpu_copy(p.grad) for name, p in model.named_parameters() if p.grad is not None}, "unchanged live pending gradients")
    _assert_equal(state["optimizer"], _cpu_copy(optimizer.state_dict()), "unchanged live optimizer")
    for path in staging.rglob("*"):
        if path.is_file():
            with path.open("r+b") as stream:
                stream.flush()
                os.fsync(stream.fileno())
    durable_json(staging / "stage2-manifest.json",
                 {"schema_version": 1, "kind": "stage2-complete-state", "files": _inventory(staging)})
    # This invokes the unmodified core reader as well as all new separate guards.
    loaded = checkpoint_metadata(staging, config, encoded, digest(staging / "stage2-manifest.json"))
    _assert_equal(metadata, loaded, "complete Stage2 metadata readback")
    staging.rename(directory)
    _sync_directory(directory.parent)
    return {"path": str(directory), "manifest_sha256": digest(directory / "stage2-manifest.json"),
            "optimizer_updates": updates, "cursor": cursor, "verified": True}


def train_epoch(model, optimizer, rows, cursor, config, *, forward_fn=None, read_fn=None,
                clip_fn=None, on_metric=None, on_progress=None, should_stop=None):
    import torch
    from .stage2_encoding import read_encoding
    forward_fn, read_fn = forward_fn or forward, read_fn or read_encoding
    clip_fn = clip_fn or torch.nn.utils.clip_grad_norm_
    on_metric, on_progress = on_metric or (lambda row: None), on_progress or (lambda **fields: None)
    should_stop = should_stop or (lambda current, updates: False)
    cursor = copy.deepcopy(cursor)
    epoch = cursor["epoch_index_zero_based"]
    validate_cursor(cursor, [row["window_id"] for row in rows], 8)
    if (epoch not in range(5, 10) or len(rows) != 37 or sum(row["actions"] for row in rows) != 103
            or any(row["split"] != "train" for row in rows)
            or cursor["next_index"] != 0 or cursor["pending_microbatches"] != 0):
        raise ValueError("Each Stage2 epoch needs its complete clean37-window/103-action queue")
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError("A Stage2 epoch must start without pending gradients")
    updates, completed, degrees = epoch * 5, 0, DegreeAccumulator()
    model.train()
    for index, row in enumerate(rows):
        if should_stop(cursor, updates):
            return {"stopped": True, "cursor": cursor, "updates": updates, "new_training_windows": completed}
        on_progress(state="training", epoch=epoch + 1, current_window=row["window_id"],
                    window_index=index, training_windows_done=index, optimizer_updates=updates)
        batch = read_fn(row, str(next(model.parameters()).device))
        output = forward_fn(model, batch)
        if not bool(torch.isfinite(output.loss)):
            raise RuntimeError("Stage2 training loss is not finite")
        degrees.add(output.motors, batch["vectors"], row["window_id"])
        divisor = min(8, 37 - (index // 8) * 8)
        (output.loss / divisor).backward()
        cursor = _cursor(epoch, rows, index + 1, cursor["pending_microbatches"] + 1,
            cursor["accumulated_loss"] + float(output.loss.detach()) / divisor,
            {key: cursor["component_sums"][key] + float(output.losses[key]) / divisor for key in cursor["component_sums"]},
            cursor["text_tokens"] + output.text_tokens, cursor["text_correct"] + int(output.text_correct))
        completed += 1
        del batch, output
        on_progress(state="backward_complete", epoch=epoch + 1, current_window=row["window_id"],
                    training_windows_done=index + 1, optimizer_updates=updates,
                    pending_microbatches=cursor["pending_microbatches"], cursor=cursor)
        if should_stop(cursor, updates):
            return {"stopped": True, "cursor": cursor, "updates": updates, "new_training_windows": completed}
        if cursor["pending_microbatches"] == divisor:
            norm = clip_fn(model.parameters(), config["max_gradient_norm"])
            if not bool(torch.isfinite(torch.as_tensor(norm))):
                raise RuntimeError("Stage2 training gradients are not finite")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            on_metric({"phase": "train", "epoch": epoch + 1, "update": updates, "loss": cursor["accumulated_loss"],
                       "losses": cursor["component_sums"], "text_tokens": cursor["text_tokens"],
                       "text_correct": cursor["text_correct"],
                       "text_accuracy": cursor["text_correct"] / cursor["text_tokens"], "gradient_norm": float(norm),
                       **degrees.report()})
            degrees = DegreeAccumulator()
            cursor = _cursor(epoch, rows, index + 1, phase="await_validation" if index + 1 == 37 else "train")
            on_progress(state="update_complete", epoch=epoch + 1, optimizer_updates=updates,
                        training_windows_done=index + 1, pending_microbatches=0, cursor=cursor)
    if (completed, updates) != (37, (epoch + 1) * 5):
        raise ValueError("Stage2 did not complete exactly five updates for its37-window epoch")
    return {"stopped": False, "cursor": cursor, "updates": updates, "new_training_windows": completed}


def validate_epoch(model, rows, config, directory, epoch, updates, stop_callback=None, validate_fn=None):
    if (len(rows), sum(row["actions"] for row in rows), sum(row["text_tokens"] for row in rows)) != (12, 38, 1597):
        raise ValueError("Stage2 validation requires all12 held-out windows/38 actions/1597 explanation tokens")
    names = tuple(name for name, parameter in model.named_parameters() if parameter.requires_grad)
    before = _parameter_fingerprints(model, names)
    report = (validate_fn or validate_stage2)(model, rows, config, directory, epoch,
                                             stop_callback=stop_callback)
    after = _parameter_fingerprints(model, names)
    if before != after:
        raise ValueError("Stage2 validation changed learned weights")
    if report is None:
        return None
    if ((report["windows"], report["actions"], report["text_tokens"]) != (12, 38, 1597)
            or not math.isfinite(report["loss"])):
        raise ValueError("Stage2 validation is incomplete or nonfinite")
    result = {"phase": "validation", "epoch": epoch, "update": updates,
              "moving_joint_mae_degrees": math.degrees(report["active_motor_mae_radians"]),
              "all_joint_mae_degrees": math.degrees(report["motor_mae_radians"]), "windows": 12, "actions": 38,
              "text_tokens": 1597, "learned_weights_unchanged": True, "metrics": report}
    result.update(text_metrics(report))
    durable_json(Path(directory) / f"validation-epoch-{epoch:02d}.json",
                 {**result, "learned_weights_before": before, "learned_weights_after": after})
    return result


def text_metrics(report):
    tokens, accuracy = report["text_tokens"], report["text_accuracy"]
    raw = accuracy * tokens
    if (tokens != 1597 or not math.isfinite(accuracy) or not 0 <= accuracy <= 1
            or not math.isclose(raw, round(raw), rel_tol=0, abs_tol=1e-8)):
        raise ValueError("Recorded explanation-token accuracy must represent an integral correct count out of1597")
    perplexity = math.exp(report["losses"]["text"])
    if not math.isfinite(perplexity):
        raise ValueError("Recorded explanation-token perplexity must be finite")
    return {"text_correct": int(round(raw)), "text_tokens": tokens, "text_accuracy": accuracy,
            "text_perplexity": perplexity, "text_measurement": "recorded_context_next_token_predictions"}


def append_measurement(directory, row):
    with (Path(directory) / "degree-metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"at_utc": now(), **row}, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    value = row["moving_joint_mae_degrees"]
    degree = f"{value:.2f} degrees" if value is not None else "no moving-target measurement"
    coverage = f"{row['measured_examples']} fully measured windows" if row["phase"] == "train" else "12 held-out windows"
    print(f"Stage2 epoch{row['epoch']} update{row['update']} {row['phase']}: {degree}; {coverage}", flush=True)
    if row["phase"] == "validation":
        print(f"Explanation tokens: {row['text_correct']}/1597 correct ({row['text_accuracy']:.2%}); "
              f"perplexity {row['text_perplexity']:.4f}; recorded context supplied", flush=True)


def request_planned_stop(directory, progress=None, sleep_fn=None):
    progress, sleep_fn = progress or (lambda **fields: None), sleep_fn or time.sleep
    while True:
        try:
            return request_save_stop(directory)
        except BaseException as error:
            try:
                progress(state="stop_request_failed_holding", error=str(error))
            except BaseException:
                pass
            try:
                sleep_fn(1)
            except BaseException:
                pass


Stage2Publisher = five.Stage2Publisher


def run_training(verified, directory, control):
    """Return only sealed JSON training state; release training objects before retention."""
    require_gpu()
    config, encoded = verified["config"], verified["encoded"]
    parent_receipt = verified["continuation_parent"]["receipt"]
    model, processor, optimizer, proof = restore_parent(config, verified["old_config"], encoded, parent_receipt)
    train_rows = [row for row in encoded["rows"] if row["split"] == "train"]
    validation_rows = [row for row in encoded["rows"] if row["split"] == "validation"]
    first = list(train_rows)
    random.Random(config["seed"] + 5).shuffle(first)
    durable_json(Path(directory) / "resume-verification.json",
                 {**proof, "ordered_window_ids": [row["window_id"] for row in first],
                  "encoded_identity": encoded["identity"], "new_guards": guard_snapshot(config, encoded),
                  "source_hashes": stage2_sources()})
    progress = lambda **fields: update_progress(directory, **fields)

    def native_save(destination, cursor, updates, selected):
        return save_checkpoint(destination, model, processor, optimizer, config, encoded, cursor, updates, selected)

    publisher = Stage2Publisher(native_save, durable_json, proof["inherited_selection"], directory, progress)
    publisher.best_checkpoint = copy.deepcopy(parent_receipt)
    durable_json(Path(directory) / "best-selection.json", publisher.selection)
    durable_json(Path(directory) / "best-checkpoint.json", {**parent_receipt, "inherited_from_original_five": True})

    def stop_now(cursor, updates):
        cached = None

        def save(attempt):
            nonlocal cached
            if cached is None:
                cached = (publisher.committed["checkpoint"] if publisher.matches(cursor, updates) else
                          native_save(Path(directory) / f"stop-{time.time_ns()}-{attempt:03d}", cursor, updates,
                                      copy.deepcopy(publisher.selection)))
            durable_json(Path(directory) / "latest-stopped-checkpoint.json", cached)
            return cached

        stopped = control.save_if_requested(save, progress_callback=progress)
        if stopped:
            progress(state="saved_and_stopped", cursor=cursor, optimizer_updates=updates)
        return stopped

    reports, windows, updates, validation_stop = [], 0, 25, False
    cursor = copy.deepcopy(proof["execution_cursor"])
    for epoch in range(5, 10):
        ordered = list(train_rows)
        random.Random(config["seed"] + epoch).shuffle(ordered)
        validate_cursor(cursor, [row["window_id"] for row in ordered], 8)
        trained = train_epoch(model, optimizer, ordered, cursor, config,
            on_metric=lambda row: append_measurement(directory, row), on_progress=progress, should_stop=stop_now)
        cursor, updates = trained["cursor"], trained["updates"]
        windows += trained["new_training_windows"]
        if trained["stopped"] or stop_now(cursor, updates):
            saved = read(Path(directory) / "save-stop-ack.json")["checkpoint"]
            return {"status": "USER_SAVE_STOP_DURING_STAGE2_TRAINING", "stopped": True, "retention_allowed": False,
                    "optimizer_updates": updates, "training_windows": windows, "cursor": cursor,
                    "latest_training_checkpoint": saved, "epoch_reports": reports}
        error = None
        try:
            validation = validate_epoch(model, validation_rows, config, directory, epoch + 1, updates,
                                         stop_callback=lambda: stop_now(cursor, updates))
            if validation is not None:
                append_measurement(directory, validation)
        except BaseException as failure:
            validation, error = None, failure
        if validation is None:
            ack_path = Path(directory) / "save-stop-ack.json"
            ack = read(ack_path) if ack_path.exists() else None
            matching_ack = (ack is not None and ack.get("identity") == control.identity
                            and ack.get("status") == "saved_and_stopped" and ack["checkpoint"].get("verified") is True
                            and ack["checkpoint"]["cursor"] == cursor and ack["checkpoint"]["optimizer_updates"] == updates)
            genuine_stop = error is None and matching_ack
            if not matching_ack:
                request_planned_stop(directory, progress)
                if not stop_now(cursor, updates):
                    raise RuntimeError("Failed Stage2 validation state was not saved and acknowledged")
            saved = read(ack_path)["checkpoint"]
            result = {"status": "USER_SAVE_STOP_DURING_STAGE2_VALIDATION" if genuine_stop
                      else "STAGE2_VALIDATION_FAILED_SAVED_AND_STOPPED", "stopped": True,
                      "retention_allowed": False, "validation_complete": False, "optimizer_updates": updates,
                      "training_windows": windows, "cursor": cursor, "latest_training_checkpoint": saved,
                      "best_selection": publisher.selection, "epoch_reports": reports,
                      "error_type": type(error).__name__ if error else "IncompleteValidation",
                      "error": str(error) if error else "Validation did not complete12 windows/38 actions"}
            durable_json(Path(directory) / f"validation-epoch-{epoch + 1:02d}-interrupted.json", result)
            return result
        best = publisher.selection["best_validation_loss"]
        validation_stop = best is not None and validation["metrics"]["loss"] >= best
        terminal = validation_stop or epoch == 9
        next_order = list(train_rows)
        random.Random(config["seed"] + epoch + 1).shuffle(next_order)
        cursor = _cursor(epoch + 1, next_order)
        if terminal:
            cursor.update(training_finished=True,
                          completion_reason="validation_non_improvement" if validation_stop else "complete")
        publisher.publish(cursor, updates, validation, epoch + 1)
        reports.append(copy.deepcopy(publisher.committed))
        progress(state="training_sealed" if terminal else "epoch_complete", completed_epochs=epoch + 1,
                 optimizer_updates=updates, cursor=cursor, pending_microbatches=0,
                 moving_joint_mae_degrees=validation["moving_joint_mae_degrees"])
        if stop_now(cursor, updates):
            return {"status": "USER_SAVE_STOP_AT_SEALED_STAGE2_EPOCH", "stopped": True, "retention_allowed": False,
                    "optimizer_updates": updates, "training_windows": windows, "cursor": cursor,
                    "latest_training_checkpoint": publisher.committed["checkpoint"], "epoch_reports": reports}
        if terminal:
            break
    if not publisher.best_checkpoint or not 30 <= updates <= 50:
        raise ValueError("The Stage2 run did not produce a bounded validated best checkpoint")
    result = {"status": "STAGE2_EXTENSION_TRAINING_SEALED_READY_FOR_RETENTION", "stopped": False, "retention_allowed": True,
              "optimizer_updates": updates, "training_windows": windows, "training_actions": 103 * len(reports),
              "training_text_tokens": 4220 * len(reports), "completed_epochs": cursor["epoch_index_zero_based"],
              "initial_optimizer_updates": 25, "new_optimizer_updates": updates - 25,
              "total_training_windows": 185 + windows,
              "validation_passes": len(reports), "epoch_reports": reports, "stopped_validation_worsened": validation_stop,
              "cursor": cursor, "best_checkpoint": publisher.best_checkpoint, "best_selection": publisher.selection,
              "latest_training_checkpoint": publisher.committed["checkpoint"]}
    try:
        durable_json(Path(directory) / "training-result.json", result)
    except BaseException as error:
        request_planned_stop(directory, progress)
        if not stop_now(cursor, updates):
            raise RuntimeError("The sealed training state was not acknowledged after result recording failed")
        result.update(status="STAGE2_TRAINING_RECORD_FAILED_SAVED_AND_STOPPED", stopped=True,
                      retention_allowed=False, error_type=type(error).__name__, error=str(error))
        durable_json(Path(directory) / "training-record-failure.json", result)
    return result


def metadata_dispatch(verified):
    """Inherited best25 uses its old configuration; new checkpoints use new guards."""
    config, old_config, encoded = verified["config"], verified["old_config"], verified["encoded"]
    inherited_path = _path(verified["continuation_parent"]["receipt"]["path"])

    def metadata_fn(checkpoint, _config, _encoded, manifest_sha256=None):
        if _path(checkpoint) == inherited_path:
            return five.checkpoint_metadata(checkpoint, old_config, encoded, manifest_sha256 or PARENT_MANIFEST)
        return checkpoint_metadata(checkpoint, config, encoded, manifest_sha256)

    def load_fn(checkpoint, _config, _encoded, device="cuda"):
        old = _path(checkpoint) == inherited_path
        metadata_fn(checkpoint, config, encoded, PARENT_MANIFEST if old else None)
        return core_load(checkpoint, old_config if old else config, encoded, device=device)

    return metadata_fn, load_fn


def acknowledge_latest(verified, directory, control, latest_training, metadata_fn=None):
    dispatch, _ = metadata_dispatch(verified)
    return five.acknowledge_latest(verified, directory, control, latest_training, metadata_fn or dispatch)


def retention_best(verified, directory, control, best_checkpoint, latest_training, *,
                   load_fn=None, validate_fn=None, metadata_fn=None):
    metadata_dispatch_fn, load_dispatch_fn = metadata_dispatch(verified)
    return five.retention_best(verified, directory, control, best_checkpoint, latest_training,
        load_fn=load_fn or load_dispatch_fn, validate_fn=validate_fn, metadata_fn=metadata_fn or metadata_dispatch_fn)


def execute_run(verified, directory, control):
    result = run_training(verified, directory, control)
    if result["retention_allowed"]:
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        retained = retention_best(verified, directory, control, result["best_checkpoint"], result["latest_training_checkpoint"])
        result["phase1_retention"] = retained
        if retained["validation_complete"]:
            request_planned_stop(directory, lambda **fields: update_progress(directory, **fields))
            if not acknowledge_latest(verified, directory, control, result["latest_training_checkpoint"]):
                raise RuntimeError("The terminal extension state was not acknowledged after retention")
            result.update(status="STAGE2_EXTENSION_COMPLETE_SAVED_AND_STOPPED", stopped=True)
        else:
            result.update(status=retained["status"], stopped=True)
    for path, value in verified["protected_hashes"].items():
        if digest(path) != value:
            raise ValueError(f"Protected continuation input changed: {path}")
    result["protected_original_files_unchanged"] = True
    durable_json(Path(directory) / "result.json", result)
    update_progress(directory, state=result["status"], optimizer_updates=result["optimizer_updates"],
                    latest_training_checkpoint=result["latest_training_checkpoint"], test_split_used=False)
    return result


def worker(receipt_path, receipt_sha256, launch_control):
    receipt = read(checked({"path": str(receipt_path), "sha256": receipt_sha256}))
    if receipt.get("status") != "ROOT_READY_STAGE2_EXTEND10":
        raise ValueError("The physical worker requires its new Stage2 Ready")
    config_path = checked(receipt["config"])
    raw = read(config_path)
    if raw.get("continuation_binding_status") != "BOUND_ACCEPTED_STAGE2_FIVE_CONTINUATION":
        raise ValueError("An unbound draft cannot launch a learner")
    instance = learner_handshake(launch_control, receipt["run_id"], {"source_config": str(config_path)})
    verified = verify_receipt(receipt_path, receipt_sha256)
    config, directory = verified["config"], Path(verified["run_directory"])
    with exclusive_training_lock(config, directory.name):
        directory.mkdir(exist_ok=False)
        control = RunControl(directory, instance_id=instance)
        durable_json(directory / "run-config.json", config)
        durable_json(directory / "launch-receipt.json", verified["receipt"])
        durable_json(directory / "encoded-dataset.json", verified["encoded"])
        update_progress(directory, state="restoring_exact_stage2_25_state", pid=os.getpid(),
                        run_id=directory.name, optimizer_updates=25, pending_microbatches=0)
        try:
            result = execute_run(verified, directory, control)
        except BaseException as error:
            update_progress(directory, state="failed", error_type=type(error).__name__, error=str(error))
            raise
        durable_json(directory / "worker-completion.json",
                     {"at_utc": now(), "status": result["status"], "identity": control.identity})
    return result


def launch(receipt_path, receipt_sha256):
    from .performance import physical_worker_command
    verified = verify_receipt(receipt_path, receipt_sha256)
    config, directory = verified["config"], Path(verified["run_directory"])
    runs, run_id = directory.parent, directory.name
    if directory.exists():
        raise FileExistsError("The Stage2 output already exists; inspect it without relaunching")
    control = runs / (run_id + ".launch-control")
    control.mkdir(exist_ok=False)
    settings = {"run_id": run_id, "instance_id": uuid.uuid4().hex,
                "config_sha256": config["source_config_sha256"]}
    durable_json(control / "launch-settings.json", settings)
    arguments = ["-u", "-m", "src.pretraining.stage2_extend10", "worker", "--receipt", str(_path(receipt_path)),
                 "--receipt-sha256", receipt_sha256, "--launch-control", str(control)]
    command, environment = physical_worker_command(arguments, config["project_root"])
    environment["TRITON_CACHE_DIR"] = str(ROOT / "data/pretraining/speed-cache/triton")
    stdout_path, stderr_path = runs / (run_id + ".stdout.log"), runs / (run_id + ".stderr.log")
    with stdout_path.open("x", encoding="utf-8") as stdout, stderr_path.open("x", encoding="utf-8") as stderr:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=stdout, stderr=stderr,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    output = {"status": "starting", "run_id": run_id, "run_directory": str(directory), "pid": process.pid,
              "native_creation": native_creation(process.pid, getattr(process, "_handle", None)),
              "instance_id": settings["instance_id"], "stdout": str(stdout_path), "stderr": str(stderr_path),
              "authority_receipt": str(_path(receipt_path)), "authority_receipt_sha256": receipt_sha256}
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and process.poll() is None:
        identity_path = control / "learner-identity.json"
        if identity_path.exists():
            identity = read(identity_path)
            expected = {key: output[key] for key in ("pid", "native_creation", "run_id", "instance_id")}
            if identity != expected:
                output["status"] = "identity_rejected"
                break
            durable_json(control / "parent-accepted.json", identity)
            output["status"] = "learner_identity_verified"
            break
        time.sleep(.02)
    durable_json(runs / (run_id + ".launch.json"), output)
    if output["status"] != "learner_identity_verified":
        raise RuntimeError(f"The one Stage2 launch is not verified; inspect without relaunching: {output}")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "launch", "worker"))
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--launch-control")
    args = parser.parse_args(argv)
    if args.command == "verify":
        value = verify_receipt(args.receipt, args.receipt_sha256)
        result = {"status": "PASS_STAGE2_EXTENSION_FULL_STATE_INPUTS", "run_directory": value["run_directory"],
                  "protected_files": len(value["protected_hashes"]), "maximum_epochs": 10, "maximum_updates": 50,
                  "train_windows_per_epoch": 37, "validation_windows_per_epoch": 12}
    elif args.command == "launch":
        result = launch(args.receipt, args.receipt_sha256)
    else:
        if not args.launch_control:
            parser.error("worker requires its physical launch identity handshake")
        value = worker(args.receipt, args.receipt_sha256, args.launch_control)
        result = {"status": value["status"], "optimizer_updates": value["optimizer_updates"],
                  "training_windows": value["training_windows"],
                  "phase1_retention_error_degrees": value.get("phase1_retention", {}).get("moving_joint_mae_degrees"),
                  "latest_training_checkpoint": value["latest_training_checkpoint"]["path"]}
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
