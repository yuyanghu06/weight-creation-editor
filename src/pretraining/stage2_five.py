"""Five-epoch maximum Stage2 run from a late-bound, accepted best Phase1 model."""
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
PHASE1_RUN = "stage1-finish5-20261115-01"
PHASE1_SOURCE_SHA256 = "6fd9df153a6bf494203cadfddb2b0d2d504e46a30a6efec16aa9ff5166e6d391"
PARENT_ARTIFACTS = {"result.json", "control.json", "save-stop-request.json", "save-stop-ack.json",
                    "latest-stopped-checkpoint.json", "worker-completion.json"}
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
                 for name in ("resume_phase1_tail.py", "stage2_five.py")})
    return flat


def read_config(path):
    """Read this new plan without weakening the old hard85/three-epoch reader."""
    path = _path(path)
    config = read(path)
    if (config.get("parent_binding_status") != "BOUND_ACCEPTED_BEST_VALIDATED_PHASE1_PARENT"
            or not config.get("parent_checkpoint", {}).get("path")
            or not config.get("parent_checkpoint", {}).get("manifest_sha256")):
        raise ValueError("Phase1 must close and its accepted best parent must be bound first")
    historical = checked(config["encoding_provenance_config"])
    if config["encoding_provenance_config"]["sha256"] != HISTORICAL_CONFIG_SHA256:
        raise ValueError("Encoding provenance must remain the accepted historical Stage2 configuration")
    prior = read(historical)
    if any(config[key] != prior[key] for key in SETTINGS):
        raise ValueError("The new Stage2 run changed an original model, data or optimization setting")
    if (config["epochs"] != 5 or config["stage"] != "phase_2" or config["seed"] != 42
            or config["batch_size"] != 1 or config["gradient_accumulation_steps"] != 8
            or config["loss_weights"] != dict.fromkeys(("marker", "motor", "stop", "return", "text"), 1.0)):
        raise ValueError("Stage2 requires the authorized maximum five epochs and unchanged loss settings")
    if any(config.get(key) is not None for key in ("resume", "resume_partial", "selection_manifest", "compatibility_receipt", "checkpoint")):
        raise ValueError("This new Stage2 run is weights-only initialization, not continuation")
    for key in ("accepted_source", "accepted_plan", "phase1_encoded_manifest", "authority", "selected_phase1_parent_certificate"):
        checked(config[key])
    for key in ("model_cache", "prepared_directory", "encoding_cache", "runs_directory"):
        config[key] = str(_path(config[key]))
    config["parent_checkpoint"] = {**config["parent_checkpoint"], "path": str(_path(config["parent_checkpoint"]["path"]))}
    config.update(project_root=str(ROOT), source_config=str(path), source_config_sha256=digest(path),
                  implementation_hashes=stage2_sources(), new_implementation_hashes=runner_sources(),
                  historical_encoding_manifest={"path": HISTORICAL_ENCODING_PATH, "sha256": HISTORICAL_ENCODING_SHA256})
    return config


def verify_parent_certificate(config):
    """Bind the selected best weights to the actual accepted terminal Phase1 run."""
    hashes = {}
    certificate = read(checked(config["selected_phase1_parent_certificate"], hashes))
    if certificate.get("schema_version") != 1 or certificate.get("status") != "ACCEPTED_BEST_VALIDATED_PHASE1_PARENT":
        raise ValueError("The selected Phase1 parent has not been independently accepted")
    checked(certificate["authority"], hashes)
    if certificate["authority"] != config["authority"]:
        raise ValueError("Parent certificate and new Stage2 authority differ")
    phase1 = certificate["phase1"]
    run, identity = _path(phase1["run_directory"]), phase1["identity"]
    if (phase1["run_id"] != PHASE1_RUN or run.name != PHASE1_RUN or identity["run_id"] != PHASE1_RUN
            or _path(identity["run_directory"]) != run or phase1["source"]["sha256"] != PHASE1_SOURCE_SHA256):
        raise ValueError("The certificate belongs to another Phase1 continuation")
    checked(phase1["source"], hashes)
    ready = read(checked(phase1["ready"], hashes))
    if ready["run_id"] != PHASE1_RUN:
        raise ValueError("The Phase1 Ready belongs to another terminal run")
    acceptance_path = checked(certificate["final_acceptance"], hashes)
    audit_path = checked(certificate["audit"], hashes)
    acceptance, audit = read(acceptance_path), read(audit_path)
    evidence = acceptance["evidence"]
    evidence_path = _path(evidence["path"])
    if (acceptance["status"] != "FINAL_ACCEPT_PHASE1_FINISH5_EXECUTION_SAVING_AND_PRESERVATION"
            or evidence_path != audit_path or evidence["sha256"] != certificate["audit"]["sha256"]
            or acceptance["source_sha256"] != phase1["source"]["sha256"]
            or acceptance["ready_sha256"] != phase1["ready"]["sha256"]
            or acceptance["exit_code"] != 0 or acceptance["training_lock_free"] is not True
            or audit["status"] != "PASS_ACTUAL_PHASE1_FINISH5_COMPLETION_AND_PRESERVATION"
            or not audit["checks"] or any(value is not True for value in audit["checks"].values())
            or audit["global_lock_free"] is not True):
        raise ValueError("Phase1 terminal execution or preservation is not accepted")
    if not PARENT_ARTIFACTS.issubset(certificate["artifacts"]):
        raise ValueError("The parent certificate must pin every Phase1 closure record")
    for name, value in certificate["artifacts"].items():
        if len(Path(name).parts) != 1 or Path(name).is_absolute():
            raise ValueError("A Phase1 artifact must stay in its original run directory")
        checked({"path": str(run / name), "sha256": value}, hashes)
        if name in audit["artifact_hashes"] and audit["artifact_hashes"][name] != value:
            raise ValueError("A Phase1 closure artifact differs from the independent audit")
    records = {name: read(run / name) for name in PARENT_ARTIFACTS}
    result, control, ack = records["result.json"], records["control.json"], records["save-stop-ack.json"]
    request, pointer, completion = records["save-stop-request.json"], records["latest-stopped-checkpoint.json"], records["worker-completion.json"]
    if (result["status"] not in ("FIVE_EPOCHS_COMPLETE_SAVED_AND_STOPPED", "STOPPED_VALIDATION_WORSENED_SAVED_AND_STOPPED")
            or control != identity or request["identity"] != identity or request["command"] != "save-stop"
            or ack["identity"] != identity or ack["status"] != "saved_and_stopped"
            or ack["checkpoint"].get("verified") is not True or pointer != ack["checkpoint"]
            or result["checkpoint"] != pointer or acceptance["checkpoint"] != pointer
            or result["cursor"] != pointer["cursor"] or not pointer["cursor"].get("training_finished")
            or completion["identity"] != identity or completion["status"] != result["status"]
            or acceptance["result_sha256"] != certificate["artifacts"]["result.json"]
            or acceptance["best_selection"] != result["best_selection"]):
        raise ValueError("Phase1 result, selected best, save, ACK and completion do not agree")
    exited = read(checked(certificate["physical_exit"], hashes))
    if (exited != audit["physical_exit"] or exited["status"] != "OBSERVED_EXACT_WORKER_EXIT"
            or exited["exit_code"] != 0
            or any(exited[key] != identity[key] for key in ("pid", "native_creation", "instance_id"))
            or any(audit["identity"][key] != identity[key] for key in ("pid", "native_creation", "instance_id", "run_id"))):
        raise ValueError("Phase1 physical exit does not match its accepted terminal identity")
    confirm_learner_exit(identity)
    latest = pointer
    latest_metadata = _checkpoint_header(latest["path"], latest["manifest_sha256"])
    if (latest_metadata["optimizer_updates"] != latest["optimizer_updates"]
            or read(Path(latest["path"]) / "partial-state.json")["cursor"] != latest["cursor"]):
        raise ValueError("The terminal Phase1 checkpoint differs from its verified ACK")
    selected = certificate["selected_checkpoint"]
    checkpoint = _path(selected["path"])
    metadata = _checkpoint_header(checkpoint, selected["manifest_sha256"])
    checked({"path": str(checkpoint / "checkpoint.partial.json"), "sha256": selected["metadata_sha256"]}, hashes)
    expected_parent = {"path": str(checkpoint), "manifest_sha256": selected["manifest_sha256"]}
    best = {"best_validation_loss": certificate["best_validation_loss"], "best_checkpoint_path": str(checkpoint)}
    if (config["parent_checkpoint"] != expected_parent or result["best_selection"] != best
            or metadata["selection"] != best or latest_metadata["selection"] != best
            or (certificate["selected_optimizer_updates"], certificate["selected_completed_epochs"]) not in ((198, 2), (297, 3), (396, 4), (495, 5))
            or metadata["optimizer_updates"] != certificate["selected_optimizer_updates"]
            or metadata["completed_epochs"] != certificate["selected_completed_epochs"]):
        raise ValueError("The proposed Phase2 initializer is not the terminally selected best Phase1 checkpoint")
    if (metadata["base_model"] != certificate["base_model"] or metadata["config"] != certificate["phase1_config"]
            or metadata["learner_source_hashes"] != certificate["phase1_source_hashes"]
            or metadata["learner_source_hashes"] != stage2_sources()["stage1"]
            or metadata["dataset_manifest_sha256"] != certificate["dataset_manifest_sha256"]
            or metadata["encoded_identity"] != certificate["encoded_identity"]):
        raise ValueError("Selected Phase1 base, configuration, source or encoding identity changed")
    if any(latest_metadata[key] != metadata[key] for key in
           ("base_model", "config", "learner_source_hashes", "dataset_manifest_sha256", "encoded_identity")):
        raise ValueError("Selected best and terminal latest Phase1 checkpoints have different identities")
    if (result["completed_epochs"] not in (3, 4, 5)
            or result["optimizer_updates"] != 99 * result["completed_epochs"]
            or latest["cursor"]["epoch_index_zero_based"] != result["completed_epochs"]):
        raise ValueError("Phase1 closure counters do not describe the actual bounded terminal epoch")
    report = read(checked(certificate["validation_report"], hashes))
    if ((report["examples"], report["actions"], report["epoch"], report["update"]) !=
            (114, 510, certificate["selected_completed_epochs"], certificate["selected_optimizer_updates"])
            or report["metrics"]["loss"] != certificate["best_validation_loss"]
            or report["moving_joint_mae_degrees"] != certificate["moving_joint_mae_degrees"]
            or report["learned_weights_before"] != report["learned_weights_after"]
            or report["learned_weights_unchanged"] is not True or len(report["learned_weights_after"]) != 377):
        raise ValueError("Selected parent weights lack their exact complete validated report")
    processor = _inventory(checkpoint / "processor")
    if processor != certificate["processor_inventory"]:
        raise ValueError("The selected processor differs from the late-bound certificate")
    for path in sorted(checkpoint.rglob("*")):
        if path.is_file():
            hashes[str(path)] = digest(path)
    return {"certificate": certificate, "metadata": metadata, "validation_report": report,
            "processor_inventory": processor, "protected_hashes": hashes}


def verify_cache(config, encoded_ref, parent):
    """Reuse the exact historical tensors; learned-weight parent is a separate identity."""
    from .stage2_train import read_config as old_read_config, verify_parent as old_verify_parent
    hashes = {}
    if (_path(encoded_ref["path"]) != _path(HISTORICAL_ENCODING_PATH)
            or encoded_ref["sha256"] != HISTORICAL_ENCODING_SHA256):
        raise ValueError("The immutable historical Stage2 encoded manifest must be reused exactly")
    historical_config = old_read_config(checked(config["encoding_provenance_config"], hashes))
    original = old_verify_parent(historical_config)
    if parent["processor_inventory"] != _inventory(Path(historical_config["parent_checkpoint"]["path"]) / "processor"):
        raise ValueError("The selected parent processor cannot reuse the historical encoding cache")
    for key in ("model_id", "model_revision", "images", "max_sequence_tokens", "lora", "action_head"):
        if config[key] != original["config"][key] or config[key] != parent["metadata"]["config"][key]:
            raise ValueError(f"Historical cache and selected weight-parent setting differ: {key}")
    if original["action_token_id"] != parent["metadata"]["action_token_id"]:
        raise ValueError("The selected parent action marker no longer matches the historical encoding")
    encoded = read(checked(encoded_ref, hashes))
    pins = encoded["pins"]
    template = (Path(config["parent_checkpoint"]["path"]) / "processor/chat_template.jinja").read_text(encoding="utf-8")
    expected = {"prepared_manifest_sha256": digest(Path(config["prepared_directory"]) / "manifest.json"),
                "source_identity": verify_source(config["project_root"], config["accepted_source"]),
                "parent": historical_config["parent_checkpoint"], "model_revision": config["model_revision"],
                "max_sequence_tokens": config["max_sequence_tokens"], "images": config["images"],
                "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
                "training_template_sha256": hashlib.sha256(training_template(template).encode()).hexdigest(),
                "encoder_sha256": digest(Path(__file__).with_name("stage2_encoding.py")),
                "mask_policy": "verbatim_target_assistant_text_only_marker_separate_causal_shift_one"}
    if pins != expected or encoded["identity"] != hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest():
        raise ValueError("Historical encoding provenance, processor/template or mask policy changed")
    windows = load_windows(config["prepared_directory"])
    indexed = {row["window_id"]: row for row in encoded["rows"]}
    if (len(indexed), encoded["windows"], encoded["actions"], encoded["text_tokens"]) != (49, 49, 141, 5817):
        raise ValueError("The complete accepted Stage2 targets are required")
    for window in windows:
        row = indexed[window["window_id"]]
        if (row["window_sha256"] != hashlib.sha256(json.dumps(window, sort_keys=True).encode()).hexdigest()
                or row["split"] != window["split"] or row["actions"] != len(window["actions"])
                or row["example_id"] != window["example_id"] or row["group_id"] != window["group_id"]):
            raise ValueError("A cached target or whole-demonstration split differs from its saved window")
        path = checked({"path": row["path"], "sha256": row["encoded_sha256"]}, hashes)
        sidecar = path.with_suffix(".json")
        if read(sidecar) != row:
            raise ValueError("A cached target mask sidecar differs from the pinned historical manifest")
        hashes[str(sidecar)] = digest(sidecar)
    if (sum(row["split"] == "train" for row in indexed.values()),
            sum(row["actions"] for row in indexed.values() if row["split"] == "train"),
            sum(row["text_tokens"] for row in indexed.values() if row["split"] == "train")) != (37, 103, 4220):
        raise ValueError("Stage2 must keep the original37 TRAIN/103actions/4220 explanation tokens")
    for name in ("manifest.json", "windows.jsonl"):
        path = Path(config["prepared_directory"]) / name
        hashes[str(path)] = digest(path)
    return encoded, historical_config, hashes


def verify_receipt(receipt_path, receipt_sha256):
    hashes = {}
    receipt = read(checked({"path": str(receipt_path), "sha256": receipt_sha256}, hashes))
    if receipt.get("schema_version") != 1 or receipt.get("status") != "ROOT_READY_STAGE2_FIVE":
        raise ValueError("A new accepted late-parent Stage2 Ready is required")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", receipt["run_id"]):
        raise ValueError("Stage2 requires an unused simple run ID")
    config = read_config(checked(receipt["config"], hashes))
    if receipt["authority"] != config["authority"] or receipt["source_hashes"] != runner_sources():
        raise ValueError("The new Ready does not pin its authority and exact19 core/helper/runner sources")
    checked(receipt["authority"], hashes)
    for path, value in receipt["source_hashes"].items():
        checked({"path": path, "sha256": value}, hashes)
    parent = verify_parent_certificate(config)
    hashes.update(parent["protected_hashes"])
    encoded, historical_config, cache_hashes = verify_cache(config, receipt["encoded_manifest"], parent)
    hashes.update(cache_hashes)
    from .validate_snapshot import verify_inputs
    original = verify_inputs(historical_config["parent_checkpoint"]["path"],
        historical_config["parent_checkpoint"]["manifest_sha256"], _path(config["phase1_encoded_manifest"]["path"]),
        config["phase1_encoded_manifest"]["sha256"], _path(historical_config["parent_stop_verification"]["path"]),
        historical_config["parent_stop_verification"]["sha256"])
    hashes.update(original["input_hashes"])
    return {"config": config, "parent": parent, "encoded": encoded, "historical_config": historical_config,
            "phase1_rows": original["rows"], "phase1_config": original["config"],
            "receipt": receipt, "receipt_path": str(_path(receipt_path)), "receipt_sha256": receipt_sha256,
            "run_directory": str(Path(config["runs_directory"]) / receipt["run_id"]), "protected_hashes": hashes}


def initialize_from_parent(config, parent_metadata, device="cuda", load_fn=None, validated_fingerprints=None):
    """Load weights only and start a fresh optimizer, random state and Stage2 counters."""
    import torch
    from .evaluate import load_evaluation_model
    from .stage2_model import Stage2Model
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    original, processor, proof = (load_fn or load_evaluation_model)(
        config["parent_checkpoint"]["path"], parent_metadata, device=device)
    names = tuple(original._evaluation_learned_names)
    model = Stage2Model(original.backbone, original.head, original.marker_id, config["loss_weights"],
                        activation_offload_cpu=config["activation_offload_cpu"])
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in names)
        parameter.grad = None
    actual = _parameter_fingerprints(model, names)
    if (len(names) != 377 or sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad) != 5677065
            or actual != proof["learned_fingerprints"]
            or validated_fingerprints is not None and actual != validated_fingerprints):
        raise ValueError("Stage2 initialization is not the exact377 selected validated Phase1 tensors")
    optimizer = optimizer_for(model, config)
    if optimizer.state_dict()["state"] or any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError("Stage2 requires a new empty optimizer and no inherited pending gradients")
    # Construction may consume random numbers. The new learning stage starts at
    # its own recorded seed, never at any Phase1 or previous Stage2 random state.
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    proof = {**proof, "initialization": "accepted_best_phase1_weights_only", "weights_only": True,
             "parent_checkpoint": config["parent_checkpoint"],
             "parent_optimizer_updates": parent_metadata["optimizer_updates"],
             "old_optimizer_rng_pending_loaded": False, "stage2_optimizer_updates": 0, "optimizer_updates": 0,
             "optimizer_state_entries": 0, "pending_microbatches": 0, "seed": config["seed"],
             "fingerprints": actual, "cpu_rng_sha256": state_digest(torch.get_rng_state()),
             "cuda_rng_sha256": state_digest(torch.cuda.get_rng_state_all()) if torch.cuda.is_initialized() else None,
             "python_rng_sha256": state_digest(random.getstate())}
    return model, processor, optimizer, proof


def guard_snapshot(config, encoded):
    return {"runner_hashes": config["new_implementation_hashes"],
            "parent_certificate": config["selected_phase1_parent_certificate"],
            "weight_parent": config["parent_checkpoint"],
            "encoding_provenance_config": config["encoding_provenance_config"],
            "historical_encoding_manifest": config["historical_encoding_manifest"],
            "historical_encoding_parent": encoded["pins"]["parent"],
            "config": {"path": config["source_config"], "sha256": config["source_config_sha256"]}}


def verify_runtime_guards(config, encoded):
    if (digest(config["source_config"]) != config["source_config_sha256"]
            or stage2_sources() != config["implementation_hashes"]
            or runner_sources() != config["new_implementation_hashes"]):
        raise ValueError("The frozen Stage2 core, new runner/helper or configuration changed")
    for key in ("selected_phase1_parent_certificate", "encoding_provenance_config", "historical_encoding_manifest"):
        checked(config[key])
    if (digest(Path(config["prepared_directory"]) / "manifest.json") != encoded["pins"]["prepared_manifest_sha256"]
            or verify_source(config["project_root"], config["accepted_source"]) != encoded["pins"]["source_identity"]):
        raise ValueError("The prepared windows, labels, masks or retained demonstrations changed")
    verify_parent_certificate(config)


def checkpoint_metadata(checkpoint, config, encoded, manifest_sha256=None):
    """Keep the old strict core-source guard and add separately guarded new provenance."""
    verify_runtime_guards(config, encoded)
    metadata = core_metadata(checkpoint, config, encoded, manifest_sha256)
    if (metadata.get("new_guards") != guard_snapshot(config, encoded)
            or metadata["source_hashes"] != stage2_sources()
            or metadata["parent_optimizer_updates"] != read(
                Path(config["parent_checkpoint"]["path"]) / "checkpoint.partial.json")["optimizer_updates"]):
        raise ValueError("Stage2 checkpoint new-run, helper, certificate or actual weight-parent guards changed")
    cursor = metadata["cursor"]
    validate_cursor(cursor, cursor["ordered_example_ids"], 8)
    _validate_updates(cursor, metadata["optimizer_updates"], 8)
    if not 0 <= cursor["epoch_index_zero_based"] <= 5 or not 0 <= metadata["optimizer_updates"] <= 25:
        raise ValueError("Stage2 checkpoint exceeds its five-epoch/25-update maximum")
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
    if not 0 <= cursor["epoch_index_zero_based"] <= 5 or not 0 <= updates <= 25:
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
    metadata = {"schema_version": 1, "stage": "phase_2", "config": config, "base_model": parent["base_model"],
                "parent": config["parent_checkpoint"], "parent_optimizer_updates": parent["optimizer_updates"],
                "source_hashes": stage2_sources(), "new_guards": guard_snapshot(config, encoded),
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
    if (epoch not in range(5) or len(rows) != 37 or sum(row["actions"] for row in rows) != 103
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
    durable_json(Path(directory) / f"validation-epoch-{epoch:02d}.json",
                 {**result, "learned_weights_before": before, "learned_weights_after": after})
    return result


def append_measurement(directory, row):
    with (Path(directory) / "degree-metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"at_utc": now(), **row}, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    value = row["moving_joint_mae_degrees"]
    degree = f"{value:.2f} degrees" if value is not None else "no moving-target measurement"
    coverage = f"{row['measured_examples']} fully measured windows" if row["phase"] == "train" else "12 held-out windows"
    print(f"Stage2 epoch{row['epoch']} update{row['update']} {row['phase']}: {degree}; {coverage}", flush=True)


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


class Stage2Publisher:
    """Publish once, then retry only unfinished pointers before another forward."""

    def __init__(self, save_fn, write_fn, selection, directory, on_progress=None, sleep_fn=None):
        self.save_fn, self.write_fn = save_fn, write_fn
        self.selection = copy.deepcopy(selection or {"best_validation_loss": None, "best_checkpoint_path": None})
        self.directory, self.on_progress = Path(directory), on_progress or (lambda **fields: None)
        self.sleep_fn = sleep_fn or time.sleep
        self.committed, self.best_checkpoint = None, None

    def matches(self, cursor, updates):
        return (self.committed is not None and self.committed["cursor"] == cursor
                and self.committed["updates"] == updates)

    def publish(self, cursor, updates, validation, epoch):
        if self.matches(cursor, updates):
            return self.committed["checkpoint"]
        best = self.selection["best_validation_loss"]
        improved = best is None or validation["metrics"]["loss"] < best
        saved, tasks, selected, event, attempt, done = None, None, None, None, 0, set()
        while True:
            try:
                if saved is None:
                    destination = self.directory / f"epoch-{epoch:02d}-{time.time_ns()}-{attempt:03d}"
                    selected = ({"best_validation_loss": validation["metrics"]["loss"],
                                 "best_checkpoint_path": str(destination.resolve())}
                                if improved else copy.deepcopy(self.selection))
                    candidate = self.save_fn(destination, cursor, updates, selected)
                    if (candidate.get("verified") is not True or candidate["cursor"] != cursor
                            or candidate["optimizer_updates"] != updates):
                        raise ValueError("Stage2 publication did not verify its actual complete state")
                    saved = candidate
                    event = {"epoch": epoch, "updates": updates, "cursor": copy.deepcopy(cursor),
                             "checkpoint": saved, "validation": validation, "selection": selected,
                             "selected_as_best": improved, "at_utc": now()}
                    tasks = [("latest", self.directory / "latest-checkpoint.json", saved)]
                    if improved:
                        tasks.append(("best", self.directory / "best-checkpoint.json", {**saved, "validation": validation}))
                    tasks.append(("epoch", self.directory / f"epoch-{epoch:02d}-result.json", event))
                for name, path, value in tasks:
                    if name not in done:
                        self.write_fn(path, value)
                        done.add(name)
                self.selection, self.committed = copy.deepcopy(selected), event
                if improved:
                    self.best_checkpoint = saved
                return saved
            except BaseException as error:
                try:
                    self.on_progress(state="checkpoint_failed_holding", epoch=epoch, optimizer_updates=updates,
                                     checkpoint_already_published=saved is not None, error=str(error), save_attempt=attempt + 1)
                except BaseException:
                    pass
                attempt += 1
                try:
                    self.sleep_fn(1)
                except BaseException:
                    pass


def run_training(verified, directory, control):
    """Return only sealed JSON training state; release training objects before retention."""
    require_gpu()
    config, encoded = verified["config"], verified["encoded"]
    model, processor, optimizer, proof = initialize_from_parent(config, verified["parent"]["metadata"],
        validated_fingerprints=verified["parent"]["validation_report"]["learned_weights_after"])
    train_rows = [row for row in encoded["rows"] if row["split"] == "train"]
    validation_rows = [row for row in encoded["rows"] if row["split"] == "validation"]
    first = list(train_rows)
    random.Random(config["seed"]).shuffle(first)
    durable_json(Path(directory) / "initialization.json",
                 {**proof, "ordered_window_ids": [row["window_id"] for row in first],
                  "encoded_identity": encoded["identity"], "new_guards": guard_snapshot(config, encoded),
                  "source_hashes": stage2_sources()})
    progress = lambda **fields: update_progress(directory, **fields)

    def native_save(destination, cursor, updates, selected):
        return save_checkpoint(destination, model, processor, optimizer, config, encoded, cursor, updates, selected)

    publisher = Stage2Publisher(native_save, durable_json, None, directory, progress)
    durable_json(Path(directory) / "best-selection.json", publisher.selection)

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

    reports, windows, updates, validation_stop = [], 0, 0, False
    for epoch in range(5):
        ordered = list(train_rows)
        random.Random(config["seed"] + epoch).shuffle(ordered)
        cursor = _cursor(epoch, ordered)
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
        terminal = validation_stop or epoch == 4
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
    if not publisher.best_checkpoint or not 5 <= updates <= 25:
        raise ValueError("The Stage2 run did not produce a bounded validated best checkpoint")
    result = {"status": "STAGE2_TRAINING_SEALED_READY_FOR_RETENTION", "stopped": False, "retention_allowed": True,
              "optimizer_updates": updates, "training_windows": windows, "training_actions": 103 * len(reports),
              "training_text_tokens": 4220 * len(reports), "completed_epochs": len(reports),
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


def acknowledge_latest(verified, directory, control, latest_training, metadata_fn=None):
    """Acknowledge the sealed training checkpoint without serializing an inference model."""
    config, encoded = verified["config"], verified["encoded"]

    def verify_saved(_attempt):
        metadata = (metadata_fn or checkpoint_metadata)(latest_training["path"], config, encoded,
                                                        latest_training["manifest_sha256"])
        if (metadata["cursor"] != latest_training["cursor"]
                or metadata["optimizer_updates"] != latest_training["optimizer_updates"]
                or metadata["cursor"]["pending_microbatches"] != 0
                or latest_training.get("verified") is not True):
            raise ValueError("Retention stop must reuse the actual sealed latest training state")
        durable_json(Path(directory) / "latest-stopped-checkpoint.json", latest_training)
        return latest_training

    return control.save_if_requested(verify_saved,
        progress_callback=lambda **fields: update_progress(directory, **fields))


def retention_failure(verified, directory, control, best_checkpoint, latest_training, *,
                      metadata_fn=None, error=None, user_stopped=False, weights_unchanged=None):
    if not user_stopped:
        request_planned_stop(directory, lambda **fields: update_progress(directory, **fields))
        if not acknowledge_latest(verified, directory, control, latest_training, metadata_fn):
            raise RuntimeError("Incomplete retention did not acknowledge the sealed training checkpoint")
    result = {"status": "RETENTION_INTERRUPTED_SAVED_AND_STOPPED" if user_stopped
              else "RETENTION_FAILED_SAVED_AND_STOPPED", "validation_complete": False,
              "retention_interrupted": user_stopped, "latest_training_checkpoint": latest_training,
              "selected_best_inference_checkpoint": best_checkpoint, "final_test_examples_used": 0,
              "learned_weights_unchanged": weights_unchanged,
              "error_type": type(error).__name__ if error else "IncompleteRetention",
              "error": str(error) if error else "Retention did not complete114 examples/510 actions"}
    durable_json(Path(directory) / "retention-interrupted.json", result)
    return result


def retention_best(verified, directory, control, best_checkpoint, latest_training, *,
                   load_fn=None, validate_fn=None, metadata_fn=None):
    """Reload best weights only; every stop reuses the separately sealed training state."""
    from .train import validate
    config, encoded = verified["config"], verified["encoded"]
    metadata_fn = metadata_fn or checkpoint_metadata
    latest = metadata_fn(latest_training["path"], config, encoded, latest_training["manifest_sha256"])
    if (latest["cursor"] != latest_training["cursor"] or latest["optimizer_updates"] != latest_training["optimizer_updates"]
            or latest["cursor"]["pending_microbatches"] or not latest["cursor"].get("training_finished")):
        raise ValueError("Best-weight reload requires the durable terminal training checkpoint first")
    output = Path(directory) / "phase1-validation-retention"
    try:
        output.mkdir(exist_ok=False)
    except BaseException as failure:
        return retention_failure(verified, directory, control, best_checkpoint, latest_training,
                                 metadata_fn=metadata_fn, error=failure)
    error, report, before, after = None, None, None, None
    user_stopped = False

    def stop_callback():
        nonlocal user_stopped
        user_stopped = acknowledge_latest(verified, directory, control, latest_training, metadata_fn)
        return user_stopped

    try:
        if not stop_callback():
            metadata_fn(best_checkpoint["path"], config, encoded, best_checkpoint["manifest_sha256"])
            model, processor, loaded = (load_fn or core_load)(best_checkpoint["path"], config, encoded)
            names = tuple(model._evaluation_learned_names)
            before = _parameter_fingerprints(model, names)
            if before != loaded["weight_verification"]["learned_fingerprints"]:
                raise ValueError("The selected retention model is not its verified best checkpoint")
            report = (validate_fn or validate)(model, verified["phase1_rows"], verified["phase1_config"],
                                               directory=output, stop_callback=stop_callback)
            if user_stopped:
                report = None
            model.eval()
            after = _parameter_fingerprints(model, names)
            if before != after:
                raise ValueError("Phase1 retention changed the selected Stage2 weights")
            if report is not None and ((report["examples"], report["actions"]) != (114, 510)
                                       or not math.isfinite(report["loss"])):
                raise ValueError("Phase1 retention did not complete114 examples/510 actions with finite metrics")
    except BaseException as failure:
        report, error = None, failure
    if report is None:
        return retention_failure(verified, directory, control, best_checkpoint, latest_training,
            metadata_fn=metadata_fn, error=error, user_stopped=user_stopped,
            weights_unchanged=before == after if before is not None and after is not None else None)
    parent = verified["parent"]["validation_report"]
    result = {"status": "PASS_PHASE1_RETENTION_COMPLETE", "validation_complete": True, "metrics": report,
              "moving_joint_mae_degrees": math.degrees(report["active_motor_mae_radians"]),
              "all_joint_mae_degrees": math.degrees(report["motor_mae_radians"]),
              "parent_moving_joint_mae_degrees": parent["moving_joint_mae_degrees"],
              "parent_metrics": parent["metrics"], "latest_training_checkpoint": latest_training,
              "selected_best_inference_checkpoint": best_checkpoint, "learned_weights_before": before,
              "learned_weights_after": after, "learned_weights_unchanged": True, "no_text_targets": True,
              "validation_examples": 114, "validation_actions": 510, "final_test_examples_used": 0}
    try:
        durable_json(output / "summary.json", result)
    except BaseException as failure:
        return retention_failure(verified, directory, control, best_checkpoint, latest_training,
                                 metadata_fn=metadata_fn, error=failure, weights_unchanged=True)
    return result


def execute_run(verified, directory, control):
    result = run_training(verified, directory, control)
    if result["retention_allowed"]:
        # The training frame and its optimizer are gone before best weights load.
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        retained = retention_best(verified, directory, control, result["best_checkpoint"],
                                  result["latest_training_checkpoint"])
        result["phase1_retention"] = retained
        if retained["validation_complete"]:
            request_planned_stop(directory, lambda **fields: update_progress(directory, **fields))
            if not acknowledge_latest(verified, directory, control, result["latest_training_checkpoint"]):
                raise RuntimeError("The terminal Stage2 training state was not acknowledged after retention")
            result.update(status="STAGE2_COMPLETE_SAVED_AND_STOPPED", stopped=True)
        else:
            result.update(status=retained["status"], stopped=True)
    for path, value in verified["protected_hashes"].items():
        if digest(path) != value:
            raise ValueError(f"Protected original Stage2 input changed: {path}")
    result["protected_original_files_unchanged"] = True
    durable_json(Path(directory) / "result.json", result)
    update_progress(directory, state=result["status"], optimizer_updates=result["optimizer_updates"],
                    latest_training_checkpoint=result["latest_training_checkpoint"], test_split_used=False)
    return result


def worker(receipt_path, receipt_sha256, launch_control):
    receipt = read(checked({"path": str(receipt_path), "sha256": receipt_sha256}))
    if receipt.get("status") != "ROOT_READY_STAGE2_FIVE":
        raise ValueError("The physical worker requires its new Stage2 Ready")
    config_path = checked(receipt["config"])
    raw = read(config_path)
    if raw.get("parent_binding_status") != "BOUND_ACCEPTED_BEST_VALIDATED_PHASE1_PARENT":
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
        update_progress(directory, state="initializing_selected_phase1_weights_only", pid=os.getpid(),
                        run_id=directory.name, optimizer_updates=0, pending_microbatches=0)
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
    arguments = ["-u", "-m", "src.pretraining.stage2_five", "worker", "--receipt", str(_path(receipt_path)),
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
        result = {"status": "PASS_STAGE2_LATE_PARENT_AND_IMMUTABLE_INPUTS", "run_directory": value["run_directory"],
                  "protected_files": len(value["protected_hashes"]), "maximum_epochs": 5, "maximum_updates": 25,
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
