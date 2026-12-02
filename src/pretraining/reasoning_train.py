"""Explicit Phase2 reasoning/movement preparation, training and exact own-state resume.

This entrypoint never launches training merely by reading a configuration. Old
Stage2 optimizers are not resumed under the changed reasoning objective.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
import uuid

from .checkpoint import durable_json, _cpu_copy, _assert_equal, _inventory, validate_cursor, _validate_updates, optimizer_parameter_names
from .reasoning_dataset import VERSION, canonical, digest, read, prepare_dataset, load_windows


def source_hashes():
    folder = Path(__file__).parent
    return {name: digest(folder / name) for name in (
        "reasoning_train.py", "reasoning_dataset.py", "reasoning_encoding.py", "reasoning_model.py", "reasoning_format.py",
        "model.py", "encoding.py", "evaluate.py", "checkpoint.py", "control.py", "train.py", "attention.py", "runtime.py")}


def read_config(path, *, training=False):
    path = Path(path).resolve()
    config = read(path)
    if config.get("schema_version") != VERSION:
        raise ValueError("Expected explicit robot-reasoning-v1 configuration")
    root = Path(config.get("project_root", path.parent.parent)).resolve()
    def local(value):
        candidate = Path(value)
        return str((candidate if candidate.is_absolute() else root / candidate).resolve())
    for key in ("prepared_directory", "encoding_cache", "runs_directory"):
        config[key] = local(config[key])
    for episode in config["episodes"]:
        episode["directory"] = local(episode["directory"])
    for ref in config.get("manual_refs") or []:
        ref["path"] = local(ref["path"])
    parent = config.get("parent_checkpoint", {})
    if parent.get("path"):
        parent["path"] = local(parent["path"])
    config.update(project_root=str(root), source_config=str(path), source_config_sha256=digest(path),
                  implementation_hashes=source_hashes())
    if training:
        validate_training_choices(config)
    return config


def validate_training_choices(config):
    for key in ("epochs", "gradient_accumulation_steps"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError("Choose an explicit positive integer " + key + " before training")
    if type(config.get("seed")) is not int or config.get("device") not in ("cpu", "cuda"):
        raise ValueError("Choose an explicit seed and cpu/cuda device")
    for key in ("early_stop_on_validation_worsening", "gradient_checkpointing", "require_fast_gdn", "activation_offload_cpu"):
        if type(config.get(key)) is not bool:
            raise ValueError("Choose an explicit boolean " + key)
    for key in ("language", "action_head"):
        if not isinstance(config["learning_rates"].get(key), (int, float)) or not math.isfinite(config["learning_rates"][key]) or config["learning_rates"][key] <= 0:
            raise ValueError("Choose explicit finite positive learning rates")
    for key in ("text", "marker", "motor", "stop", "return"):
        value = config["loss_weights"].get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("Choose explicit finite nonnegative component loss weights")
    if config["loss_weights"]["text"] <= 0 or config["loss_weights"]["motor"] <= 0:
        raise ValueError("The requested recipe trains both reasoning and movements")
    for key in ("weight_decay", "max_gradient_norm"):
        value = config.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or key == "max_gradient_norm" and value == 0:
            raise ValueError("Choose an explicit finite " + key)
    cap = config.get("max_sequence_tokens")
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError("Optional context cap must be a positive integer or null (no chosen cap)")
    for key in ("min_pixels", "max_pixels"):
        if type(config["images"].get(key)) is not int or config["images"][key] < 1:
            raise ValueError("Choose explicit image sizes before encoding/training")
    if config["images"]["min_pixels"] > config["images"]["max_pixels"]:
        raise ValueError("Image minimum exceeds image maximum")
    if not isinstance(config.get("attention_backend"), str) or not config["attention_backend"]:
        raise ValueError("Choose the attention implementation explicitly")


def verify_parent(config):
    ref = config["parent_checkpoint"]
    if not isinstance(ref.get("path"), str) or not ref["path"] or not isinstance(ref.get("manifest_sha256"), str) or not ref["manifest_sha256"]:
        raise ValueError("Bind an actual historical parent checkpoint path and manifest SHA256")
    directory = Path(ref["path"]).resolve()
    name = ref.get("manifest_name")
    if name not in ("partial-manifest.json", "stage2-manifest.json"):
        raise ValueError("Bind a supported historical Stage1/Stage2 weight checkpoint manifest")
    if digest(directory / name) != ref["manifest_sha256"]:
        raise ValueError("Selected parent checkpoint manifest changed")
    manifest = read(directory / name)
    actual = _inventory(directory)
    actual.pop(name)
    expected_kind = "stage1-partial-checkpoint" if name == "partial-manifest.json" else "stage2-complete-state"
    if manifest.get("kind") != expected_kind or actual != manifest["files"]:
        raise ValueError("Parent checkpoint inventory changed")
    metadata = read(directory / ("checkpoint.partial.json" if name == "partial-manifest.json" else "stage2-checkpoint.json"))
    return metadata


def inspect_encodings(config):
    from .encoding import load_processor
    from .reasoning_encoding import prepare_encodings
    prepare_dataset(config)
    metadata = verify_parent(config)
    images = config["images"]
    if any(type(images.get(key)) is not int or images[key] < 1 for key in ("min_pixels", "max_pixels")) or images["min_pixels"] > images["max_pixels"]:
        raise ValueError("Choose actual image sizes before inspecting encodings")
    config_path = Path(metadata["base_model"]["snapshot_path"]) / "config.json"
    actual_hash = digest(config_path)
    expected = next((ref["sha256"] for ref in metadata["base_model"]["files"] if ref["path"] == "config.json"), None)
    if actual_hash != expected:
        raise ValueError("The actual parent model configuration changed")
    native_config = read(config_path)
    native = native_config.get("text_config", native_config).get("max_position_embeddings")
    if type(native) is not int or native < 1:
        raise ValueError("The selected model must declare its actual max_position_embeddings constraint")
    chosen = config.get("max_sequence_tokens")
    if chosen is not None and chosen > native:
        raise ValueError("Chosen context exceeds the actual model max_position_embeddings constraint")
    config["native_context"] = {"tokens": native, "path": str(config_path.resolve()), "sha256": actual_hash,
                                "field": "text_config.max_position_embeddings" if "text_config" in native_config else "max_position_embeddings"}
    processor = load_processor(metadata["base_model"]["snapshot_path"], config, Path(config["parent_checkpoint"]["path"]) / "processor")
    return processor, prepare_encodings(config, processor)


def initialize_model(config, device=None):
    from .evaluate import load_evaluation_model
    from .reasoning_model import ReasoningModel
    metadata = verify_parent(config)
    for ref in metadata["base_model"]["files"]:
        if digest(Path(metadata["base_model"]["snapshot_path"]) / ref["path"]) != ref["sha256"]:
            raise ValueError("Original base-model bytes changed")
    model_config = deepcopy(metadata["config"])
    for key in ("images", "gradient_checkpointing", "attention_backend", "require_fast_gdn", "activation_offload_cpu", "loss_weights"):
        model_config[key] = deepcopy(config[key])
    model_config["max_sequence_tokens"] = config.get("max_sequence_tokens")
    loaded = dict(metadata, config=model_config)
    original, processor, proof = load_evaluation_model(config["parent_checkpoint"]["path"], loaded, device=device or config["device"])
    model = ReasoningModel(original.backbone, original.head, original.marker_id, config["loss_weights"],
                           activation_offload_cpu=config["activation_offload_cpu"])
    names = set(original._evaluation_learned_names)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in names)
        parameter.grad = None
    config["base_model"], config["model_config"] = metadata["base_model"], model_config
    proof.update(initialization="verified_historical_weights_only_new_reasoning_objective", old_optimizer_rng_pending_loaded=False)
    return model, processor, proof


def cursor_for(epoch, order, accumulation, index=0, pending=0, loss=0., phase="train"):
    return {"phase": phase, "epoch_index_zero_based": epoch, "ordered_example_ids": [r["window_id"] for r in order],
            "next_index": index, "pending_microbatches": pending,
            "accumulation_divisor": min(accumulation, len(order) - (index - pending)), "accumulated_loss": loss}


def verify_run_inputs(config, encoded):
    """Production publication/resume guard; fixtures inject their own explicit guard."""
    from .reasoning_format import FORMAT_VERSION, reasoning_template
    if digest(config["source_config"]) != config["source_config_sha256"]:
        raise ValueError("Reasoning run configuration changed")
    prepared = Path(config["prepared_directory"])
    pins = encoded["pins"]
    if digest(prepared / "manifest.json") != pins["prepared_sha256"]:
        raise ValueError("Prepared reasoning manifest changed during the run")
    load_windows(prepared)  # Rehash selected exports and every recorded manual.
    if (pins["format_version"] != FORMAT_VERSION or pins["encoder_sha256"] != digest(Path(__file__).with_name("reasoning_encoding.py"))
            or pins["format_source_sha256"] != digest(Path(__file__).with_name("reasoning_format.py"))):
        raise ValueError("Reasoning encoder/formatter identity changed during the run")
    verify_parent(config)
    template = (Path(config["parent_checkpoint"]["path"]) / "processor/chat_template.jinja").read_text(encoding="utf-8")
    if hashlib.sha256(reasoning_template(template).encode()).hexdigest() != pins["template_sha256"]:
        raise ValueError("Reasoning template changed during the run")
    native = config["native_context"]
    if digest(native["path"]) != native["sha256"] or pins["native_context"] != native:
        raise ValueError("Actual model context configuration changed during the run")


def _verify_start_pin(config):
    if config["implementation_hashes"] != source_hashes():
        raise ValueError("Reasoning implementation changed since the start-of-run pin")


def save_checkpoint(directory, model, processor, optimizer, config, encoded, cursor, updates, selection=None, *, input_guard=None):
    """Save/reload-verify exact new-objective state, including an unfinished batch."""
    import torch
    directory = Path(directory).resolve()
    if directory.exists():
        raise FileExistsError("A reasoning checkpoint requires a new destination")
    _verify_start_pin(config)
    guard = input_guard or verify_run_inputs
    guard(config, encoded)
    accumulation = config["gradient_accumulation_steps"]
    validate_cursor(cursor, cursor["ordered_example_ids"], accumulation)
    _validate_updates(cursor, updates, accumulation)
    if config.get("source_config") and digest(config["source_config"]) != config["source_config_sha256"]:
        raise ValueError("Reasoning run configuration changed")
    weights = {n: _cpu_copy(p) for n, p in model.named_parameters() if p.requires_grad}
    gradients = {n: _cpu_copy(p.grad) for n, p in model.named_parameters() if p.grad is not None}
    if (not weights or not set(gradients).issubset(weights) or bool(gradients) != bool(cursor["pending_microbatches"])
            or any(not bool(torch.isfinite(v).all()) for v in [*weights.values(), *gradients.values()])):
        raise ValueError("Reasoning checkpoint has incomplete/nonfinite learned state")
    state = {"optimizer": _cpu_copy(optimizer.state_dict()), "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [], "python_rng": random.getstate()}
    staging = directory.with_name(directory.name + ".staging-" + uuid.uuid4().hex)
    staging.mkdir(parents=True)
    model.backbone.save_pretrained(staging / "adapter", safe_serialization=True)
    processor.save_pretrained(staging / "processor")
    for name, value in (("action-head.pt", _cpu_copy(model.head.state_dict())), ("live-trainable-weights.pt", weights),
                        ("pending-gradients.pt", gradients), ("training-state.pt", state)):
        torch.save(value, staging / name)
        _assert_equal(value, torch.load(staging / name, map_location="cpu", weights_only=True), name)
    metadata = {"schema_version": VERSION, "kind": "reasoning-complete-state", "config": deepcopy(config),
                "base_model": config.get("base_model"), "model_config": config.get("model_config"),
                "source_hashes": deepcopy(config["implementation_hashes"]), "encoded_identity": encoded["identity"], "encoding_pins": encoded["pins"],
                "action_token_id": model.marker_id, "cursor": deepcopy(cursor), "optimizer_updates": updates,
                "selection": selection or {}, "learned_names": list(weights),
                "optimizer_parameter_names": optimizer_parameter_names(model, optimizer)}
    durable_json(staging / "reasoning-checkpoint.json", metadata)
    durable_json(staging / "reasoning-manifest.json", {"schema_version": VERSION, "kind": "reasoning-complete-state", "files": _inventory(staging)})
    for path in staging.rglob("*"):
        if path.is_file():
            with path.open("r+b") as stream:
                stream.flush()
                os.fsync(stream.fileno())
    _verify_start_pin(config)
    guard(config, encoded)
    staging.rename(directory)
    verify_checkpoint(directory, input_guard=input_guard)
    return {"path": str(directory), "manifest_sha256": digest(directory / "reasoning-manifest.json"),
            "optimizer_updates": updates, "cursor": deepcopy(cursor), "verified": True}


def verify_checkpoint(directory, manifest_sha256=None, *, input_guard=None):
    directory = Path(directory).resolve()
    manifest_path = directory / "reasoning-manifest.json"
    if manifest_sha256 is not None and digest(manifest_path) != manifest_sha256:
        raise ValueError("Reasoning checkpoint manifest changed")
    manifest = read(manifest_path)
    actual = _inventory(directory)
    actual.pop("reasoning-manifest.json")
    if manifest.get("kind") != "reasoning-complete-state" or manifest.get("schema_version") != VERSION or actual != manifest["files"]:
        raise ValueError("Reasoning checkpoint payload inventory changed")
    metadata = read(directory / "reasoning-checkpoint.json")
    _verify_start_pin(metadata["config"])
    if metadata["source_hashes"] != metadata["config"]["implementation_hashes"]:
        raise ValueError("Reasoning implementation changed; exact resume requires the saved implementation")
    (input_guard or verify_run_inputs)(metadata["config"], {"identity": metadata["encoded_identity"], "pins": metadata["encoding_pins"]})
    validate_cursor(metadata["cursor"], metadata["cursor"]["ordered_example_ids"], metadata["config"]["gradient_accumulation_steps"])
    _validate_updates(metadata["cursor"], metadata["optimizer_updates"], metadata["config"]["gradient_accumulation_steps"])
    return metadata


def restore_checkpoint(checkpoint, model, optimizer, config, encoded, manifest_sha256=None, *, input_guard=None):
    """Restore only this runner's exact new objective; callable with CPU fixtures."""
    import torch
    path = Path(checkpoint)
    _verify_start_pin(config)
    (input_guard or verify_run_inputs)(config, encoded)
    metadata = verify_checkpoint(path, manifest_sha256, input_guard=input_guard)
    if (metadata["config"] != config or metadata["encoded_identity"] != encoded["identity"]
            or metadata["encoding_pins"] != encoded["pins"]):
        raise ValueError("Own resume must keep exact configuration/data/template identities")
    learned = {n: p for n, p in model.named_parameters() if p.requires_grad}
    weights = torch.load(path / "live-trainable-weights.pt", map_location="cpu", weights_only=True)
    gradients = torch.load(path / "pending-gradients.pt", map_location="cpu", weights_only=True)
    if set(learned) != set(weights) or list(learned) != metadata["learned_names"] or optimizer_parameter_names(model, optimizer) != metadata["optimizer_parameter_names"]:
        raise ValueError("Own resume learned/optimizer parameter membership changed")
    if not set(gradients).issubset(learned) or bool(gradients) != bool(metadata["cursor"]["pending_microbatches"]):
        raise ValueError("Own resume pending gradients differ from its cursor")
    with torch.no_grad():
        for name, parameter in learned.items():
            value = weights[name]
            if parameter.shape != value.shape or parameter.dtype != value.dtype or not bool(torch.isfinite(value).all()):
                raise ValueError("Own resume learned tensor changed shape/type/finiteness")
            parameter.copy_(value.to(parameter.device))
            if name in gradients:
                gradient = gradients[name]
                if parameter.shape != gradient.shape or parameter.dtype != gradient.dtype or not bool(torch.isfinite(gradient).all()):
                    raise ValueError("Own resume pending gradient changed shape/type/finiteness")
                parameter.grad = gradient.to(parameter.device)
            else:
                parameter.grad = None
    state = torch.load(path / "training-state.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        if not torch.cuda.is_available():
            raise ValueError("CUDA own-state resume requires the saved CUDA environment")
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return metadata


def forward(model, batch):
    import torch
    device = next(model.parameters()).device
    with torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext():
        return model(**batch)


def validate(model, rows, config, read_fn=None, forward_fn=None):
    import torch
    from .reasoning_encoding import read_encoding
    read_fn, forward_fn = read_fn or read_encoding, forward_fn or forward
    if not rows:
        raise ValueError("Explicit held-out validation episodes are required for selection")
    model.eval()
    losses, tokens, correct, absolute, motors = [], 0, 0, 0., 0
    with torch.inference_mode():
        for row in rows:
            batch = read_fn(row, str(next(model.parameters()).device))
            output = forward_fn(model, batch)
            losses.append(float(output.loss))
            tokens += output.text_tokens
            correct += int(output.text_correct)
            absolute += float((output.motors - batch["vectors"][:, :6]).abs().sum())
            motors += output.motors.numel()
    loss = sum(losses) / len(losses)
    if not math.isfinite(loss):
        raise ValueError("Reasoning validation produced nonfinite loss")
    return {"loss": loss, "windows": len(rows), "text_tokens": tokens, "text_correct": correct,
            "text_accuracy": correct / tokens if tokens else None,
            "motor_mae_degrees": absolute / motors * 180 / math.pi}


def train_loop(model, processor, optimizer, config, encoded, directory, *, resume_metadata=None,
               read_fn=None, forward_fn=None, validate_fn=None, control=None, input_guard=None,
               save_fn=None, sleep_fn=None):
    """Train supplied model; fixture injection verifies partial-save/step ordering."""
    import torch
    from .control import RunControl
    from .reasoning_encoding import read_encoding
    read_fn, forward_fn, validate_fn = read_fn or read_encoding, forward_fn or forward, validate_fn or validate
    save_fn, sleep_fn = save_fn or save_checkpoint, sleep_fn or time.sleep
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    control = control or RunControl(directory)
    train_rows = [r for r in encoded["rows"] if r["split"] == "train"]
    val_rows = [r for r in encoded["rows"] if r["split"] == "validation"]
    if not train_rows or not val_rows:
        raise ValueError("Explicit disjoint train and validation episodes are required")
    accumulation = config["gradient_accumulation_steps"]
    updates = resume_metadata["optimizer_updates"] if resume_metadata else 0
    selection = deepcopy(resume_metadata["selection"]) if resume_metadata else {"best_validation_loss": None, "best_checkpoint": None}
    start = resume_metadata["cursor"]["epoch_index_zero_based"] if resume_metadata else 0
    if resume_metadata and resume_metadata["cursor"].get("training_finished"):
        raise ValueError("This saved run is already finished; no automatic extra passes")

    def save(cursor, label):
        return save_fn(directory / (label + "-" + str(time.time_ns())), model, processor, optimizer,
                       config, encoded, cursor, updates, selection, input_guard=input_guard)
    def stop(cursor):
        result = control.save_if_requested(lambda attempt: save(cursor, "stop"))
        return result
    def step():
        nonlocal updates
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_gradient_norm"])
        if not bool(torch.isfinite(norm)):
            raise ValueError("Reasoning gradients are nonfinite")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        updates += 1

    for epoch in range(start, config["epochs"]):
        order = list(train_rows)
        random.Random(config["seed"] + epoch).shuffle(order)
        cursor = deepcopy(resume_metadata["cursor"]) if resume_metadata is not None and epoch == start else cursor_for(epoch, order, accumulation)
        validate_cursor(cursor, [r["window_id"] for r in order], accumulation)
        _validate_updates(cursor, updates, accumulation)
        if cursor["pending_microbatches"] == cursor["accumulation_divisor"] and cursor["pending_microbatches"]:
            step()
            cursor = cursor_for(epoch, order, accumulation, cursor["next_index"])
        model.train()
        for index in range(cursor["next_index"], len(order)):
            if stop(cursor):
                return {"stopped": True, "optimizer_updates": updates}
            batch = read_fn(order[index], str(next(model.parameters()).device))
            output = forward_fn(model, batch)
            if not bool(torch.isfinite(output.loss)):
                raise ValueError("Reasoning training loss is nonfinite")
            divisor = cursor["accumulation_divisor"]
            (output.loss / divisor).backward()
            cursor = cursor_for(epoch, order, accumulation, index + 1, cursor["pending_microbatches"] + 1,
                                cursor["accumulated_loss"] + float(output.loss.detach()) / divisor)
            if stop(cursor):
                return {"stopped": True, "optimizer_updates": updates}
            if cursor["pending_microbatches"] == cursor["accumulation_divisor"]:
                step()
                cursor = cursor_for(epoch, order, accumulation, index + 1)
            durable_json(directory / "progress.json", {"state": "training", "epoch": epoch + 1,
                "window_index": index + 1, "training_windows": len(order), "optimizer_updates": updates,
                "pending_microbatches": cursor["pending_microbatches"]})
        cursor = cursor_for(epoch, order, accumulation, len(order), phase="await_validation")
        if stop(cursor):
            return {"stopped": True, "optimizer_updates": updates}
        validation = validate_fn(model, val_rows, config)
        if not math.isfinite(validation["loss"]):
            raise ValueError("Reasoning validation loss is nonfinite")
        previous = selection["best_validation_loss"]
        improved = previous is None or validation["loss"] < previous
        stop_validation = not improved and config["early_stop_on_validation_worsening"]
        if improved:
            selection["best_validation_loss"] = validation["loss"]
        next_order = list(train_rows)
        random.Random(config["seed"] + epoch + 1).shuffle(next_order)
        cursor = cursor_for(epoch + 1, next_order, accumulation)
        if stop_validation or epoch + 1 == config["epochs"]:
            cursor.update(training_finished=True, completion_reason="validation_non_improvement" if stop_validation else "complete")
        # Keep this live model and exact training boundary until publication works.
        # Integrity failures remain failures; only actual I/O errors retry.
        while True:
            target = directory / (f"epoch-{epoch + 1:02d}-" + str(time.time_ns()))
            if improved:
                selection["best_checkpoint"] = str(target.resolve())
            try:
                checkpoint = save_fn(target, model, processor, optimizer, config, encoded, cursor, updates, selection,
                                     input_guard=input_guard)
                durable_json(directory / "latest-checkpoint.json", checkpoint)
                durable_json(directory / (f"validation-epoch-{epoch + 1:02d}.json"), validation)
                if improved:
                    durable_json(directory / "best-checkpoint.json", dict(checkpoint, validation=validation))
                break
            except OSError as error:
                try:
                    durable_json(directory / "progress.json", {"state": "checkpoint_failed_holding", "error": str(error),
                                                               "optimizer_updates": updates, "cursor": cursor})
                except OSError:
                    pass
                sleep_fn(1.)
        if stop_validation:
            break
        resume_metadata = None
    result = {"stopped": False, "optimizer_updates": updates, "selection": selection, "latest_checkpoint": checkpoint}
    durable_json(directory / "result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "inspect", "train", "resume"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--checkpoint")
    parser.add_argument("--checkpoint-sha256")
    args = parser.parse_args(argv)
    config = read_config(args.config, training=args.command in ("train", "resume"))
    if args.command == "prepare":
        print(json.dumps(prepare_dataset(config), indent=2))
        return 0
    processor, encoded = inspect_encodings(config)
    if args.command == "inspect":
        print(json.dumps(encoded, indent=2))
        return 0
    if not args.run_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id):
        parser.error("A simple explicit --run-id is required")
    if args.command == "resume" and (not args.checkpoint or not args.checkpoint_sha256):
        parser.error("Own-state resume requires --checkpoint and --checkpoint-sha256")
    import torch
    from .train import exclusive_training_lock, optimizer_for
    directory = Path(config["runs_directory"]) / args.run_id
    if directory.exists():
        raise FileExistsError("Choose a new run output directory, including for an exact resumed process")
    with exclusive_training_lock(config, args.run_id):
        if config["device"] == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("The explicitly selected CUDA device is unavailable")
        random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        model, processor, proof = initialize_model(config)
        optimizer = optimizer_for(model, config)
        restored = restore_checkpoint(args.checkpoint, model, optimizer, config, encoded, args.checkpoint_sha256) if args.command == "resume" else None
        directory.mkdir(parents=True)
        durable_json(directory / "initialization.json", proof | {"own_state_resumed": restored is not None, "old_optimizer_rng_pending_loaded": False})
        result = train_loop(model, processor, optimizer, config, encoded, directory, resume_metadata=restored)
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
