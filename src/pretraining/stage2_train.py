"""Bounded Stage2 training from the exact saved Stage1 weights, never a robot loop."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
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
from .control import RunControl, learner_handshake, native_creation
from .dataset import ACTION_TOKEN, VECTOR_ORDER
from .stage2_dataset import digest, prepare_dataset, read, verify_source
from .train import exclusive_training_lock, optimizer_for, update_progress, append_metric, require_gpu


def stage2_sources():
    from .train import learner_sources
    folder = Path(__file__).parent
    return {"stage2": {name: digest(folder / name) for name in
                        ("stage2_dataset.py", "stage2_encoding.py", "stage2_model.py", "stage2_train.py")},
            "stage1": learner_sources(), "evaluate.py": digest(folder / "evaluate.py"),
            "validate_snapshot.py": digest(folder / "validate_snapshot.py")}


def read_config(path):
    path = Path(path).resolve()
    config = read(path)
    root = path.parent.parent
    if (config["stage"] != "phase_2" or config["epochs"] != 3 or config["batch_size"] != 1
            or config["gradient_accumulation_steps"] != 8 or config["seed"] != 42
            or config["max_sequence_tokens"] != 49152 or config["loss_weights"] != dict.fromkeys(("marker", "motor", "stop", "return", "text"), 1.0)):
        raise ValueError("Stage2 settings differ from the accepted bounded training plan")
    if any(config.get(key) is not None for key in ("resume", "resume_partial", "selection_manifest", "compatibility_receipt", "checkpoint")):
        raise ValueError("Stage2 accepts only its pinned parent-weight initialization, not continuation inputs")
    for key in ("model_cache", "prepared_directory", "encoding_cache", "runs_directory"):
        p = Path(config[key])
        config[key] = str((p if p.is_absolute() else root / p).resolve())
    p = Path(config["parent_checkpoint"]["path"])
    config["parent_checkpoint"]["path"] = str((p if p.is_absolute() else root / p).resolve())
    config.update(project_root=str(root), source_config=str(path), source_config_sha256=digest(path))
    config["implementation_hashes"] = stage2_sources()
    for key in ("accepted_source", "accepted_plan", "parent_stop_verification", "phase1_encoded_manifest"):
        ref = config[key]
        if digest(root / ref["path"]) != ref["sha256"]:
            raise ValueError(f"Pinned Stage2 authority/input changed: {key}")
    return config


def verify_parent(config):
    from .validate_snapshot import verify_inputs
    root = Path(config["project_root"])
    parent = config["parent_checkpoint"]
    context = verify_inputs(parent["path"], parent["manifest_sha256"],
                            root / config["phase1_encoded_manifest"]["path"], config["phase1_encoded_manifest"]["sha256"],
                            root / config["parent_stop_verification"]["path"], config["parent_stop_verification"]["sha256"])
    metadata = context["metadata"]
    if metadata["optimizer_updates"] != 85 or metadata["completed_epochs"] != 0:
        raise ValueError("Stage2 must initialize the exact saved 85-update weights")
    for key in ("model_id", "model_revision", "lora", "action_head", "learning_rates", "weight_decay",
                "max_gradient_norm", "gradient_checkpointing", "attention_backend", "images", "require_fast_gdn", "activation_offload_cpu"):
        if config[key] != metadata["config"][key]:
            raise ValueError(f"Stage2 changed an accepted model/optimization setting: {key}")
    return metadata


def inspect_encodings(config):
    from .encoding import load_processor
    from .stage2_encoding import prepare_encodings
    verify_source(config["project_root"], config["accepted_source"])
    parent = verify_parent(config)
    prepare_dataset(config["project_root"], config["prepared_directory"], config["accepted_source"])
    processor = load_processor(parent["base_model"]["snapshot_path"], config,
                               Path(config["parent_checkpoint"]["path"]) / "processor")
    return processor, prepare_encodings(config, processor)


def _fingerprints(model):
    from .evaluate import _parameter_fingerprints
    names = tuple(name for name, p in model.named_parameters() if p.requires_grad)
    return _parameter_fingerprints(model, names)


def record_initialization(directory, model, optimizer, proof, config, encoded):
    current = _fingerprints(model)
    if current != proof["learned_fingerprints"] or optimizer.state_dict()["state"] or any(p.grad is not None for p in model.parameters()):
        raise ValueError("Stage2 must start with exact parent weights, empty Adam and no inherited gradients")
    order = [row["window_id"] for row in encoded["rows"] if row["split"] == "train"]
    random.Random(config["seed"]).shuffle(order)
    result = {"parent": config["parent_checkpoint"], "parent_optimizer_updates": 85,
              "weights_only": True, "old_optimizer_rng_pending_loaded": False, "seed": config["seed"],
              "stage2_optimizer_updates": 0, "epoch_index_zero_based": 0, "pending_microbatches": 0,
              "optimizer_state_entries": 0, "fingerprints": current, "ordered_window_ids": order,
              "encoded_identity": encoded["identity"], "source_hashes": stage2_sources()}
    durable_json(Path(directory) / "initialization.json", result)
    return result


def save_checkpoint(directory, model, processor, optimizer, config, encoded, cursor, updates, selection=None):
    """Verify complete new Stage2 state before atomic publication or stop ACK."""
    import torch
    directory = Path(directory).resolve()
    if directory.exists():
        raise FileExistsError("A Stage2 checkpoint requires a new destination")
    if (digest(config["source_config"]) != config["source_config_sha256"]
            or stage2_sources() != config["implementation_hashes"]
            or digest(Path(config["prepared_directory"]) / "manifest.json") != encoded["pins"]["prepared_manifest_sha256"]
            or verify_source(config["project_root"], config["accepted_source"]) != encoded["pins"]["source_identity"]):
        raise ValueError("Stage2 source, configuration, dataset or mask identity changed before saving")
    verify_parent(config)
    validate_cursor(cursor, cursor["ordered_example_ids"], config["gradient_accumulation_steps"])
    _validate_updates(cursor, updates, config["gradient_accumulation_steps"])
    weights = {name: _cpu_copy(p) for name, p in model.named_parameters() if p.requires_grad}
    gradients = {name: _cpu_copy(p.grad) for name, p in model.named_parameters() if p.grad is not None}
    if (bool(gradients) != bool(cursor["pending_microbatches"])
            or gradients and set(gradients) != set(weights)
            or any(not bool(torch.isfinite(value).all()) for value in [*weights.values(), *gradients.values()])):
        raise ValueError("Stage2 checkpoint weights/pending gradients are incomplete or nonfinite")
    state = {"optimizer": _cpu_copy(optimizer.state_dict()), "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [], "python_rng": random.getstate()}
    staging = directory.with_name(directory.name + ".staging-" + uuid.uuid4().hex)
    staging.mkdir(parents=True, exist_ok=False)
    model.backbone.save_pretrained(staging / "adapter", safe_serialization=True)
    processor.save_pretrained(staging / "processor")
    for name, value in (("action-head.pt", _cpu_copy(model.head.state_dict())), ("live-trainable-weights.pt", weights),
                        ("pending-gradients.pt", gradients), ("training-state.pt", state)):
        torch.save(value, staging / name)
        _assert_equal(value, torch.load(staging / name, map_location="cpu", weights_only=True), name)
    parent = read(Path(config["parent_checkpoint"]["path"]) / "checkpoint.partial.json")
    metadata = {"schema_version": 1, "stage": "phase_2", "config": config, "base_model": parent["base_model"],
                "parent": config["parent_checkpoint"], "source_hashes": stage2_sources(),
                "dataset_manifest_sha256": digest(Path(config["prepared_directory"]) / "manifest.json"),
                "encoded_identity": encoded["identity"], "encoding_pins": encoded["pins"],
                "mask_pins": {row["window_id"]: row["mask_sha256"] for row in encoded["rows"]},
                "action_token": ACTION_TOKEN, "action_token_id": model.marker_id, "vector_order": VECTOR_ORDER,
                "optimizer_updates": updates, "parent_optimizer_updates": 85,
                "cursor": cursor, "selection": selection, "optimizer_parameter_names": optimizer_parameter_names(model, optimizer)}
    durable_json(staging / "stage2-checkpoint.json", metadata)
    _assert_equal(weights, {name: _cpu_copy(p) for name, p in model.named_parameters() if p.requires_grad}, "unchanged live weights")
    _assert_equal(gradients, {name: _cpu_copy(p.grad) for name, p in model.named_parameters() if p.grad is not None}, "unchanged live pending gradients")
    _assert_equal(state["optimizer"], _cpu_copy(optimizer.state_dict()), "unchanged live optimizer")
    for path in staging.rglob("*"):
        if path.is_file():
            with path.open("r+b") as stream:
                stream.flush()
                os.fsync(stream.fileno())
    manifest = {"schema_version": 1, "kind": "stage2-complete-state", "files": _inventory(staging)}
    durable_json(staging / "stage2-manifest.json", manifest)
    actual = _inventory(staging)
    actual.pop("stage2-manifest.json")
    if actual != manifest["files"]:
        raise ValueError("Stage2 checkpoint payload verification failed")
    staging.rename(directory)
    _sync_directory(directory.parent)
    return {"path": str(directory), "manifest_sha256": digest(directory / "stage2-manifest.json"),
            "optimizer_updates": updates, "cursor": cursor, "verified": True}


def _checkpoint_metadata(checkpoint, config, encoded, manifest_sha256=None):
    """Verify an own checkpoint without deserializing any training state."""
    checkpoint = Path(checkpoint)
    if manifest_sha256 is not None and digest(checkpoint / "stage2-manifest.json") != manifest_sha256:
        raise ValueError("The pinned Stage2 checkpoint manifest changed")
    manifest = read(checkpoint / "stage2-manifest.json")
    actual = _inventory(checkpoint)
    actual.pop("stage2-manifest.json")
    if manifest["kind"] != "stage2-complete-state" or actual != manifest["files"]:
        raise ValueError("The Stage2 checkpoint inventory changed")
    metadata = read(checkpoint / "stage2-checkpoint.json")
    if (metadata["source_hashes"] != stage2_sources() or metadata["config"] != config
            or metadata["parent"] != config["parent_checkpoint"] or metadata["encoded_identity"] != encoded["identity"]
            or metadata["encoding_pins"] != encoded["pins"]
            or metadata["mask_pins"] != {row["window_id"]: row["mask_sha256"] for row in encoded["rows"]}
            or metadata["dataset_manifest_sha256"] != digest(Path(config["prepared_directory"]) / "manifest.json")):
        raise ValueError("Stage2 checkpoint config, parent, sources or target masks changed")
    return metadata


def load_checkpoint(checkpoint, config, encoded, device="cuda"):
    """Own-checkpoint weight reload only; never a full-run initializer or resume."""
    from .evaluate import load_evaluation_model
    from .stage2_model import Stage2Model
    metadata = _checkpoint_metadata(checkpoint, config, encoded)
    original, processor, proof = load_evaluation_model(checkpoint, metadata, device=device)
    model = Stage2Model(original.backbone, original.head, original.marker_id, config["loss_weights"],
                        activation_offload_cpu=config["activation_offload_cpu"])
    model._evaluation_learned_names = original._evaluation_learned_names
    return model, processor, {**metadata, "weight_verification": proof}


def forward(model, batch):
    import torch
    device = next(model.parameters()).device
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext():
        return model(**batch)


def validate_stage2(model, rows, config, directory=None, epoch=None, stop_callback=None):
    import torch
    from .stage2_encoding import read_encoding
    if len(rows) != 12 or any(row["split"] != "validation" for row in rows) or sum(row["actions"] for row in rows) != 38:
        raise ValueError("Stage2 validation requires all 12 held-out windows and 38 actions")
    sums = dict.fromkeys(("text", "marker", "motor", "stop", "return", "text_correct", "text_tokens", "actions",
                          "marker_correct", "return_correct", "motor_error", "motor_values", "active_error", "active_values", "wrong_joint_entries"), 0.)
    stops = [{"correct": 0, "tp": 0, "fp": 0, "fn": 0} for _ in range(2)]
    model.eval()
    try:
        with torch.inference_mode():
            for index, row in enumerate(rows):
                if stop_callback and stop_callback():
                    return None
                if directory:
                    update_progress(directory, state="validating", epoch=epoch, validation_windows_done=index,
                                    validation_windows=12, current_window=row["window_id"])
                batch = read_encoding(row, str(next(model.parameters()).device))
                output = forward(model, batch)
                count = batch["vectors"].shape[0]
                for key in ("marker", "motor", "stop", "return"):
                    sums[key] += float(output.losses[key]) * count
                sums["text"] += float(output.losses["text"]) * output.text_tokens
                sums["text_tokens"] += output.text_tokens
                sums["text_correct"] += int(output.text_correct)
                sums["actions"] += count
                sums["marker_correct"] += int(output.marker_correct.sum())
                sums["return_correct"] += int(output.return_logits.ge(0).eq(batch["returns"].ge(.5)).sum())
                errors = (output.motors - batch["vectors"][:, :6]).abs()
                active = batch["vectors"][:, :6].abs() > 1e-10
                sums["motor_error"] += float(errors.sum())
                sums["motor_values"] += errors.numel()
                sums["active_error"] += float(errors[active].sum())
                sums["active_values"] += int(active.sum())
                sums["wrong_joint_entries"] += int(((output.motors.abs() > config["wrong_joint_threshold_radians"]) !=
                                                    (batch["vectors"][:, :6].abs() > config["wrong_joint_threshold_radians"])).sum())
                for i in range(2):
                    pred, truth = output.stop_logits[:, i].ge(0), batch["vectors"][:, i + 6].ge(.5)
                    for key, value in (("correct", pred.eq(truth)), ("tp", pred & truth), ("fp", pred & ~truth), ("fn", ~pred & truth)):
                        stops[i][key] += int(value.sum())
                del output, batch
                if stop_callback and stop_callback():
                    return None
    finally:
        model.train()
    losses = {key: sums[key] / sums["actions"] for key in ("marker", "motor", "stop", "return")}
    losses["text"] = sums["text"] / sums["text_tokens"]
    return {"windows": 12, "actions": int(sums["actions"]), "text_tokens": int(sums["text_tokens"]),
            "losses": losses, "loss": sum(config["loss_weights"][key] * value for key, value in losses.items()),
            "text_accuracy": sums["text_correct"] / sums["text_tokens"], "marker_accuracy": sums["marker_correct"] / sums["actions"],
            "return_accuracy": sums["return_correct"] / sums["actions"],
            "motor_mae_radians": sums["motor_error"] / sums["motor_values"],
            "active_motor_mae_radians": sums["active_error"] / max(1, sums["active_values"]),
            "wrong_joint_entry_fraction": sums["wrong_joint_entries"] / sums["motor_values"],
            "stop_controls": {name: {"accuracy": values["correct"] / sums["actions"],
                                      "precision": values["tp"] / max(1, values["tp"] + values["fp"]),
                                      "recall": values["tp"] / max(1, values["tp"] + values["fn"])}
                              for name, values in zip(("stop_turn", "stop_movement"), stops)}}


def _cursor(epoch, order, index=0, pending=0, loss=0., components=None, text_tokens=0, text_correct=0, phase="train"):
    return {"phase": phase, "epoch_index_zero_based": epoch, "ordered_example_ids": [row["window_id"] for row in order],
            "next_index": index, "pending_microbatches": pending,
            "accumulation_divisor": min(8, len(order) - (index - pending)), "accumulated_loss": loss,
            "component_sums": components or dict.fromkeys(("text", "marker", "motor", "stop", "return"), 0.),
            "text_tokens": text_tokens, "text_correct": text_correct, "cursor_unit": "window"}


def train(config, directory, control=None, encoded=None):
    import torch
    from .stage2_encoding import read_encoding
    from .stage2_model import build_from_parent

    if encoded is None:
        _, encoded = inspect_encodings(config)
    verify_source(config["project_root"], config["accepted_source"])
    verify_parent(config)
    require_gpu()
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    model, processor, proof = build_from_parent(config)
    optimizer = optimizer_for(model, config)
    record_initialization(directory, model, optimizer, proof, config, encoded)
    control = control or RunControl(directory)
    train_rows = [row for row in encoded["rows"] if row["split"] == "train"]
    validation_rows = [row for row in encoded["rows"] if row["split"] == "validation"]
    if len(train_rows) != 37 or len(validation_rows) != 12:
        raise ValueError("Stage2 requires 37 training and 12 validation windows")
    updates, best, best_checkpoint = 0, math.inf, None
    started = time.monotonic()

    def selection():
        return {"best_validation_loss": best if math.isfinite(best) else None,
                "best_checkpoint_path": best_checkpoint["path"] if best_checkpoint else None}

    def stop_now(cursor):
        def save(attempt):
            target = Path(directory) / f"stop-{time.time_ns()}-{attempt:03d}"
            result = save_checkpoint(target, model, processor, optimizer, config, encoded, cursor, updates, selection())
            durable_json(Path(directory) / "latest-stopped-checkpoint.json", result)
            return result
        stopped = control.save_if_requested(save, progress_callback=lambda **fields: update_progress(directory, **fields))
        if stopped:
            update_progress(directory, state="saved_and_stopped", optimizer_updates=updates,
                            cursor=cursor, training_resumed=False, test_split_used=False)
        return stopped

    def save_epoch(target, cursor, improved):
        attempt = 0
        while True:
            try:
                path = target if attempt == 0 else target.with_name(target.name + f"-retry-{attempt:03d}")
                selected = selection()
                if improved:
                    selected["best_checkpoint_path"] = str(path.resolve())
                return save_checkpoint(path, model, processor, optimizer, config, encoded, cursor, updates, selected)
            except BaseException as error:
                update_progress(directory, state="checkpoint_failed_holding", error=str(error), save_attempt=attempt + 1)
                attempt += 1
                time.sleep(1)

    for epoch in range(config["epochs"]):
        ordered = list(train_rows)
        random.Random(config["seed"] + epoch).shuffle(ordered)
        optimizer.zero_grad(set_to_none=True)
        model.train()
        cursor = _cursor(epoch, ordered)
        for index, row in enumerate(ordered):
            if stop_now(cursor):
                return {"stopped": True, "optimizer_updates": updates}
            update_progress(directory, state="training", epoch=epoch + 1, epochs=config["epochs"],
                            window_index=index, training_windows=37, current_window=row["window_id"],
                            optimizer_updates=updates, pending_microbatches=cursor["pending_microbatches"])
            batch = read_encoding(row, str(next(model.parameters()).device))
            output = forward(model, batch)
            if not bool(torch.isfinite(output.loss)):
                raise RuntimeError("Stage2 loss is not finite")
            divisor = min(8, len(ordered) - (index // 8) * 8)
            (output.loss / divisor).backward()
            cursor = _cursor(epoch, ordered, index + 1, cursor["pending_microbatches"] + 1,
                             cursor["accumulated_loss"] + float(output.loss.detach()) / divisor,
                             {key: cursor["component_sums"][key] + float(output.losses[key]) / divisor
                              for key in cursor["component_sums"]},
                             cursor["text_tokens"] + output.text_tokens,
                             cursor["text_correct"] + int(output.text_correct))
            del batch, output
            append_metric(directory, {"phase": "window", "epoch": epoch + 1, "index": index,
                                      "window_id": row["window_id"], "optimizer_updates": updates,
                                      "pending_microbatches": cursor["pending_microbatches"]})
            if stop_now(cursor):
                return {"stopped": True, "optimizer_updates": updates}
            if cursor["pending_microbatches"] == divisor:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_gradient_norm"])
                if not bool(torch.isfinite(norm)):
                    raise RuntimeError("Stage2 gradients are not finite")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                append_metric(directory, {"phase": "train", "epoch": epoch + 1, "update": updates,
                                          "loss": cursor["accumulated_loss"], "losses": cursor["component_sums"],
                                          "text_tokens": cursor["text_tokens"],
                                          "text_accuracy": cursor["text_correct"] / cursor["text_tokens"],
                                          "gradient_norm": float(norm), "elapsed_seconds": time.monotonic() - started})
                cursor = _cursor(epoch, ordered, index + 1,
                                 phase="await_validation" if index + 1 == len(ordered) else "train")
                update_progress(directory, optimizer_updates=updates, pending_microbatches=0)
        cursor = _cursor(epoch, ordered, len(ordered), phase="await_validation")
        if stop_now(cursor):
            return {"stopped": True, "optimizer_updates": updates}
        validation = validate_stage2(model, validation_rows, config, directory, epoch + 1,
                                    stop_callback=lambda: stop_now(cursor))
        if validation is None:
            return {"stopped": True, "optimizer_updates": updates}
        if not math.isfinite(validation["loss"]):
            raise RuntimeError("Stage2 validation loss is not finite")
        append_metric(directory, {"phase": "validation", "epoch": epoch + 1, **validation})
        improved = validation["loss"] < best
        stop_validation = not improved and config["early_stop_on_validation_worsening"]
        next_order = list(train_rows)
        random.Random(config["seed"] + epoch + 1).shuffle(next_order)
        next_cursor = _cursor(epoch + 1, next_order)
        if stop_validation or epoch + 1 == config["epochs"]:
            next_cursor.update(training_finished=True, completion_reason="validation_non_improvement" if stop_validation else "complete")
        prior_best = best
        if improved:
            best = validation["loss"]
        checkpoint = save_epoch(Path(directory) / f"epoch-{epoch + 1:02d}", next_cursor, improved)
        if improved:
            best_checkpoint = checkpoint
            durable_json(Path(directory) / "best-checkpoint.json", {**checkpoint, "validation": validation})
        durable_json(Path(directory) / "latest-checkpoint.json", checkpoint)
        if stop_now(next_cursor):
            return {"stopped": True, "optimizer_updates": updates}
        update_progress(directory, state="validation_stopped" if stop_validation else "epoch_complete",
                        completed_epochs=epoch + 1, optimizer_updates=updates, validation=validation,
                        best_validation_loss=best, previous_best_loss=prior_best if math.isfinite(prior_best) else None)
        if stop_validation:
            break
    if not best_checkpoint or updates > 15:
        raise RuntimeError("Stage2 did not produce a bounded validated checkpoint")
    return {"stopped": False, "best_checkpoint": best_checkpoint,
            "latest_training_checkpoint": checkpoint, "optimizer_updates": updates}


def smoke(config, directory, control=None, encoded=None):
    import torch
    from .stage2_encoding import read_encoding
    from .stage2_model import build_from_parent
    if encoded is None:
        _, encoded = inspect_encodings(config)
    verify_source(config["project_root"], config["accepted_source"])
    verify_parent(config)
    require_gpu()
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    model, processor, proof = build_from_parent(config)
    optimizer = optimizer_for(model, config)
    record_initialization(directory, model, optimizer, proof, config, encoded)
    control = control or RunControl(directory)
    row = max((row for row in encoded["rows"] if row["split"] == "train"), key=lambda row: row["tokens"])
    order = [row]

    def stop_now(cursor, updates):
        saved = control.save_if_requested(lambda attempt: save_checkpoint(
            Path(directory) / f"stop-{time.time_ns()}-{attempt:03d}", model, processor, optimizer,
            config, encoded, cursor, updates), progress_callback=lambda **kw: update_progress(directory, **kw))
        if saved:
            update_progress(directory, state="saved_and_stopped", optimizer_updates=updates)
        return saved

    if stop_now(_cursor(0, order), 0):
        return {"status": "saved_and_stopped"}
    before = _fingerprints(model)
    batch = read_encoding(row, "cuda")
    model.train()
    torch.cuda.reset_peak_memory_stats()
    result = forward(model, batch)
    if not bool(torch.isfinite(result.loss)):
        raise RuntimeError("Stage2 smoke loss is not finite")
    result.loss.backward()
    pending = _cursor(0, order, 1, 1, float(result.loss.detach()))
    if stop_now(pending, 0):
        return {"status": "saved_and_stopped"}
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_gradient_norm"])
    if not bool(torch.isfinite(norm)):
        raise RuntimeError("Stage2 smoke gradients are not finite")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    after = _fingerprints(model)
    changed = [name for name in before if before[name] != after[name]]
    if not all(any(predicate(name) for name in changed) for predicate in (
            lambda name: name.startswith("backbone."), lambda name: "trainable_tokens" in name, lambda name: name.startswith("head."))):
        raise RuntimeError("Stage2 smoke did not update language, marker and action-head weights")
    model.eval()
    with torch.inference_mode():
        prediction = forward(model, batch)
        expected = [getattr(prediction, key).detach().cpu() for key in
                    ("text_logits", "marker_logits", "motors", "stop_logits", "return_logits")]
    checkpoint = save_checkpoint(Path(directory) / "checkpoint", model, processor, optimizer, config, encoded,
                                 _cursor(0, order, 1, phase="await_validation"), 1)
    report = {"status": "PASS", "window_id": row["window_id"], "tokens": row["tokens"], "actions": row["actions"],
              "text_tokens": result.text_tokens, "loss": float(result.loss.detach()),
              "losses": {key: float(value) for key, value in result.losses.items()}, "gradient_norm": float(norm),
              "changed_parameters": changed, "checkpoint": checkpoint,
              "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()}
    del model, optimizer, prediction, result
    gc.collect()
    torch.cuda.empty_cache()
    model, processor, metadata = load_checkpoint(checkpoint["path"], config, encoded)
    model.eval()
    with torch.inference_mode():
        prediction = forward(model, batch)
        actual = [getattr(prediction, key).detach().cpu() for key in
                  ("text_logits", "marker_logits", "motors", "stop_logits", "return_logits")]
    errors = [(a - b).abs().max().item() for a, b in zip(actual, expected)]
    if any(value != 0 for value in errors):
        raise RuntimeError("Stage2 own-checkpoint explanation/marker/action reload differs")
    report.update(reload_max_absolute_errors=errors, reload_exact=True)
    durable_json(Path(directory) / "smoke-result.json", report)
    update_progress(directory, state="smoke_complete", optimizer_updates=1, result=report)
    return report


def retention(config, directory, selected, encoded, control=None, latest_training=None):
    from .validate_snapshot import verify_inputs, score_validation
    root = Path(config["project_root"])
    parent = config["parent_checkpoint"]
    context = verify_inputs(parent["path"], parent["manifest_sha256"],
                            root / config["phase1_encoded_manifest"]["path"], config["phase1_encoded_manifest"]["sha256"],
                            root / config["parent_stop_verification"]["path"], config["parent_stop_verification"]["sha256"])
    before = digest(Path(selected["path"]) / "stage2-manifest.json")
    if before != selected["manifest_sha256"]:
        raise ValueError("The selected Stage2 retention checkpoint changed")
    model, processor, metadata = load_checkpoint(selected["path"], config, encoded)
    output = Path(directory) / "phase1-validation-retention"
    output.mkdir(exist_ok=False)
    class RetentionInterrupted(Exception):
        pass

    def stop_callback():
        def verify_saved(_attempt):
            if latest_training is None:
                raise ValueError("Retention stop requires the latest durable training checkpoint")
            if (digest(config["source_config"]) != config["source_config_sha256"]
                    or verify_source(config["project_root"], config["accepted_source"]) != encoded["pins"]["source_identity"]):
                raise ValueError("Retention stop source or configuration identity changed")
            verify_parent(config)
            saved = _checkpoint_metadata(latest_training["path"], config, encoded, latest_training["manifest_sha256"])
            validate_cursor(saved["cursor"], saved["cursor"]["ordered_example_ids"], config["gradient_accumulation_steps"])
            _validate_updates(saved["cursor"], saved["optimizer_updates"], config["gradient_accumulation_steps"])
            if (saved["cursor"] != latest_training["cursor"] or saved["optimizer_updates"] != latest_training["optimizer_updates"]
                    or saved["cursor"]["pending_microbatches"]):
                raise ValueError("Retention stop does not reference the latest completed training state")
            return {**latest_training, "verified": True, "selected_best_inference_checkpoint": selected}

        if control.save_if_requested(verify_saved, progress_callback=lambda **fields: update_progress(directory, **fields)):
            raise RetentionInterrupted()
        return False

    def controlled_validation(*args, **kwargs):
        from .train import validate
        return validate(*args, **kwargs, stop_callback=stop_callback)

    try:
        options = {"validate_fn": controlled_validation} if control is not None else {}
        result = score_validation(model, context["rows"], context["config"], output, **options)
    except RetentionInterrupted:
        from .evaluate import _parameter_fingerprints
        after = _parameter_fingerprints(model, model._evaluation_learned_names)
        if after != metadata["weight_verification"]["learned_fingerprints"]:
            raise ValueError("Retention changed the selected learned weights before stopping")
        result = {"status": "saved_and_stopped", "validation_complete": False, "retention_interrupted": True,
                  "latest_training_checkpoint": latest_training, "selected_best_inference_checkpoint": selected,
                  "learned_weights_unchanged": True, "final_test_examples_used": 0}
        durable_json(output / "interrupted.json", result)
        update_progress(directory, state="saved_and_stopped", retention_interrupted=True, validation_complete=False,
                        latest_training_checkpoint=latest_training, selected_best_inference_checkpoint=selected)
        return result
    if digest(Path(selected["path"]) / "stage2-manifest.json") != before:
        raise ValueError("The selected Stage2 checkpoint changed during retention validation")
    result.update(selected_stage2_checkpoint=selected, latest_training_checkpoint=latest_training,
                  parent_checkpoint=parent, no_text_targets=True,
                  final_test_examples_used=0, validation_only=True)
    durable_json(output / "summary.json", result)
    return result


def launch(config, run_id, mode):
    """Launch one exact physical Stage2 worker, with the existing handshake protocol."""
    from .performance import physical_worker_command
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run_id):
        raise ValueError("Stage2 needs a simple unused run ID")
    runs = Path(config["runs_directory"])
    if list(runs.glob(run_id + "*")):
        raise FileExistsError("Stage2 run/launch artifacts already exist")
    control_dir = runs / (run_id + ".launch-control")
    control_dir.mkdir(parents=True, exist_ok=False)
    settings = {"run_id": run_id, "instance_id": uuid.uuid4().hex, "config_sha256": config["source_config_sha256"]}
    durable_json(control_dir / "launch-settings.json", settings)
    arguments = ["-u", "-m", "src.pretraining.stage2_train", mode, "--config", config["source_config"],
                 "--run-id", run_id, "--launch-control", str(control_dir)]
    command, environment = physical_worker_command(arguments, config["project_root"])
    environment["TRITON_CACHE_DIR"] = str(Path(config["project_root"]) / "data/pretraining/speed-cache/triton")
    with (runs / (run_id + ".stdout.log")).open("x") as out, (runs / (run_id + ".stderr.log")).open("x") as err:
        process = subprocess.Popen(command, cwd=config["project_root"], env=environment, stdin=subprocess.DEVNULL,
                                   stdout=out, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    identity = {"run_id": run_id, "pid": process.pid, "native_creation": native_creation(process.pid, getattr(process, "_handle", None)),
                "instance_id": settings["instance_id"]}
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and process.poll() is None:
        if (control_dir / "learner-identity.json").exists():
            if read(control_dir / "learner-identity.json") != identity:
                raise ValueError("Stage2 physical worker identity mismatch")
            durable_json(control_dir / "parent-accepted.json", identity)
            durable_json(runs / (run_id + ".launch.json"), {**identity, "command": mode, "config": config["source_config"]})
            return identity
        time.sleep(.02)
    raise RuntimeError("Stage2 launch did not confirm identity; no retry or process termination was performed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "inspect", "smoke", "train", "launch"))
    parser.add_argument("--config", default="config/pretraining-phase2.json")
    parser.add_argument("--run-id")
    parser.add_argument("--launch-control")
    parser.add_argument("--mode", choices=("smoke", "train"), default="train")
    args = parser.parse_args(argv)
    config = read_config(args.config)
    if args.command == "prepare":
        print(json.dumps(prepare_dataset(config["project_root"], config["prepared_directory"], config["accepted_source"]), indent=2))
        return 0
    if args.command == "inspect":
        _, encoded = inspect_encodings(config)
        print(json.dumps({key: value for key, value in encoded.items() if key != "rows"}, indent=2))
        return 0
    if not args.run_id:
        parser.error("A new Stage2 run ID is required")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", args.run_id):
        parser.error("Stage2 needs a simple unused run ID")
    if args.command == "launch":
        print(json.dumps(launch(config, args.run_id, args.mode), indent=2))
        return 0
    instance = learner_handshake(args.launch_control, args.run_id, config) if args.launch_control else None
    directory = Path(config["runs_directory"]) / args.run_id
    with exclusive_training_lock(config, args.run_id):
        directory.mkdir(parents=True, exist_ok=False)
        control = RunControl(directory, instance_id=instance)
        durable_json(directory / "run-config.json", config)
        update_progress(directory, state="verifying_inputs", command=args.command, pid=os.getpid())
        try:
            _, encoded = inspect_encodings(config)
            durable_json(directory / "encoded-dataset.json", encoded)
            if args.command == "smoke":
                result = smoke(config, directory, control, encoded)
            else:
                result = train(config, directory, control, encoded)
                if not result["stopped"]:
                    gc.collect()
                    import torch
                    torch.cuda.empty_cache()
                    result["phase1_retention"] = retention(config, directory, result["best_checkpoint"], encoded,
                                                          control=control, latest_training=result["latest_training_checkpoint"])
                    result["stopped"] = result["phase1_retention"].get("status") == "saved_and_stopped"
                    durable_json(directory / "result.json", result)
                    if not result["stopped"]:
                        update_progress(directory, state="complete", optimizer_updates=result["optimizer_updates"], test_split_used=False)
            print(json.dumps(result, indent=2), flush=True)
        except BaseException as error:
            update_progress(directory, state="failed", error_type=type(error).__name__, error=str(error))
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
