"""Bounded, project-local Stage 1 training.  This module never operates Isaac."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for attempt in range(6):
        try:
            temporary.replace(path)
            break
        except PermissionError as error:
            # Windows readers can briefly deny replacement while polling status.
            # Critical callers still receive persistent/unknown write failures.
            if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 5:
                raise
            time.sleep(min(.02 * 2**attempt, .2))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def learner_sources():
    directory = Path(__file__).parent
    return {name: sha256(directory / name)
            for name in ["dataset.py", "encoding.py", "attention.py", "model.py", "runtime.py",
                         "performance.py", "checkpoint.py", "control.py", "selection.py", "train.py", "__main__.py"]}


def read_config(path):
    path = Path(path).resolve()
    root = path.parent.parent
    config = read_json(path)
    if config["stage"] != "phase_1" or config["batch_size"] != 1:
        raise ValueError("This runner implements only Phase1, one whole trace per microbatch")
    if not 1 <= config["epochs"] <= 5:
        raise ValueError("The first authorized run permits at most five epochs")
    for key in ["model_cache", "prepared_directory", "encoding_cache", "runs_directory"]:
        location = Path(config[key])
        config[key] = str((location if location.is_absolute() else root / location).resolve())
    config["project_root"] = str(root)
    config["source_config"] = str(path)
    config["source_config_sha256"] = sha256(path)
    if config.get("source_profile") and config.get("fresh_initialization", {}).get("required") is not True:
        raise ValueError("The larger-movement source profile requires fresh initialization")
    return config


def _fresh(config):
    return bool(config.get("source_profile") or config.get("fresh_initialization", {}).get("required"))


def guard_fresh_start(config, **continuation_options):
    """Reject old-state inputs before cache, checkpoint, encoding or GPU work."""
    if not _fresh(config):
        return
    names = ("resume", "resume_partial", "compatibility_receipt", "compatibility_sha256",
             "selection_manifest", "selection_sha256", "transition_receipt", "transition_sha256", "checkpoint")
    if any(continuation_options.get(key) is not None or config.get(key) is not None for key in names):
        raise ValueError("This fresh run forbids resume, selection, compatibility and checkpoint initialization inputs")


def _fresh_snapshot(config):
    """Verify the already pinned original local model; never download or adopt one."""
    from .dataset import VerifiedFiles

    options = config["fresh_initialization"]
    if (options.get("required") is not True or config["model_id"] != "Qwen/Qwen3.5-0.8B"
            or config["model_revision"] != "2fc06364715b967f1860aea9cf38778875588b17"
            or options.get("base_tensor_sha256") != "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"):
        raise ValueError("Fresh training requires the selected original Qwen base identity")
    verified = VerifiedFiles()
    receipt = verified.ref(options["cache_source"], config["project_root"])
    source = read_json(receipt["path"])
    snapshot = Path(source["snapshot_path"]).resolve()
    if (source["model_id"] != config["model_id"] or source["revision"] != config["model_revision"]
            or snapshot.name != config["model_revision"]
            or not snapshot.is_relative_to(Path(config["model_cache"]).resolve())):
        raise ValueError("The local model receipt does not identify the original configured base")
    tensors = [item for item in source["files"] if item["path"].endswith(".safetensors")]
    if len(tensors) != 1 or tensors[0]["sha256"] != options["base_tensor_sha256"]:
        raise ValueError("The local model cache does not pin the required original base tensor")
    for ref in source["files"]:
        relative = Path(ref["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("A model cache file has an invalid snapshot-relative path")
        path = (snapshot / relative).resolve()
        # Hugging Face snapshots normally link to the shared blobs directory.
        if not path.is_relative_to(Path(config["model_cache"]).resolve()):
            raise ValueError("A model cache file leaves the configured local cache")
        if sha256(path) != ref["sha256"]:
            raise ValueError("The original local model snapshot changed; no download fallback is allowed")
    return source


def _fresh_entry(config, source):
    if _fresh(config):
        from .dataset import validate_prepared_source
        validate_prepared_source(config["project_root"], config["prepared_directory"], config["source_profile"])
        if source != _fresh_snapshot(config):
            raise ValueError("The supplied model source differs from the verified original local base")


def _seed_fresh(config):
    if _fresh(config):
        import torch
        torch.manual_seed(config["seed"])
        random.seed(config["seed"])


def record_fresh_initialization(directory, model, optimizer, config, source, train_rows):
    """Save actual new task parameters and empty Adam state before any update."""
    if not _fresh(config):
        return
    import torch

    state = optimizer.state_dict()
    pending = sum(parameter.grad is not None for parameter in model.parameters())
    if state["state"] or pending:
        raise ValueError("Fresh initialization requires an empty optimizer and no pending gradients")
    fingerprints = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            value = parameter.detach().cpu().contiguous()
            fingerprints[name] = {"shape": list(value.shape), "dtype": str(value.dtype),
                                  "sha256": hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}
    if not fingerprints:
        raise ValueError("Fresh initialization has no learned task parameters")
    ordered = list(train_rows)
    random.Random(config["seed"]).shuffle(ordered)
    receipt = {"schema_version": 1, "recorded_at_utc": now(), "pid": os.getpid(),
               "initialization": "original_local_base_and_new_task_parameters",
               "base_model_id": source["model_id"], "base_revision": source["revision"],
               "base_snapshot_path": source["snapshot_path"],
               "base_tensor_sha256": config["fresh_initialization"]["base_tensor_sha256"],
               "base_source_receipt": config["fresh_initialization"]["cache_source"],
               "source_profile_identity": read_json(Path(config["prepared_directory"]) / "manifest.json")["source_profile_identity"],
               "seed": config["seed"], "completed_epochs": 0, "epoch_index_zero_based": 0,
               "optimizer_updates": 0, "pending_microbatches": 0, "pending_gradient_parameters": pending,
               "optimizer_state_entries": len(state["state"]), "old_checkpoint_loaded": False,
               "first_epoch_training_order": [row["example_id"] for row in ordered],
               "trainable_parameter_fingerprints": fingerprints}
    save_json(Path(directory) / "fresh-initialization.json", receipt)
    update_progress(directory, state="fresh_initialized", optimizer_updates=0, completed_epochs=0,
                    pending_microbatches=0, pending_gradient_parameters=0, fresh_initialization_verified=True,
                    base_revision=source["revision"], old_checkpoint_loaded=False)


def resolve_snapshot(config):
    guard_fresh_start(config)
    if _fresh(config):
        return _fresh_snapshot(config)
    from huggingface_hub import snapshot_download

    directory = Path(config["model_cache"])
    directory.mkdir(parents=True, exist_ok=True)
    source_path = directory / "model-source.json"
    existing = read_json(source_path) if source_path.exists() else None
    if existing is not None:
        if existing["model_id"] != config["model_id"]:
            raise ValueError("The model cache pins another base model")
        selected = config["model_revision"]
        if selected is not None and selected != existing["revision"]:
            raise ValueError("The selected revision differs from the pinned original model")
        snapshot = Path(existing["snapshot_path"])
        for ref in existing["files"]:
            if sha256(snapshot / ref["path"]) != ref["sha256"]:
                raise ValueError("The original model snapshot changed")
        return existing
    # Root may have already fetched and pinned the official model during setup.
    # Adopt that exact local snapshot, without a second network request.
    setup_receipt = directory.parent / "model-source.json"
    setup = read_json(setup_receipt) if setup_receipt.exists() else None
    if setup is not None:
        if (setup["model_id"] != config["model_id"] or
                setup["revision"] != config["model_revision"]):
            raise ValueError("The downloaded model differs from the selected model/revision")
        snapshot = Path(setup["snapshot_path"])
    else:
        snapshot = Path(snapshot_download(config["model_id"], revision=config["model_revision"] or "main",
                                         cache_dir=str(directory),
                                         allow_patterns=["*.json", "*.safetensors", "*.model", "*.jinja", "*.txt"]))
    source = {"schema_version": 1, "model_id": config["model_id"], "revision": snapshot.name,
              "snapshot_path": str(snapshot.resolve()), "pinned_at_utc": now(),
              "files": [{"path": p.relative_to(snapshot).as_posix(), "sha256": sha256(p)}
                        for p in sorted(snapshot.rglob("*")) if p.is_file()]}
    save_json(source_path, source)
    return source


def inspect_encodings(config, source, progress=None, max_examples=None):
    guard_fresh_start(config)
    if _fresh(config):
        _fresh_entry(config, source)
        if max_examples is not None:
            raise ValueError("The accepted fresh source cannot use a partial encoding cache")
    from .encoding import load_processor, prepare_encodings

    processor = load_processor(source["snapshot_path"], config)
    encoded = prepare_encodings(config["prepared_directory"], config["encoding_cache"], processor,
                                config, source["revision"], progress=progress,
                                max_examples=max_examples)
    return processor, encoded


@contextmanager
def exclusive_training_lock(config, run_id):
    """Hold an OS lock for the process lifetime; no stale-PID guessing or scans."""
    directory = Path(config["runs_directory"])
    directory.mkdir(parents=True, exist_ok=True)
    handle = (directory / "training.lock").open("a+b")
    handle.seek(0)
    if handle.read(1) == b"":
        handle.write(b" ")
        handle.flush()
    handle.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        save_json(directory / "active-run.json", {"run_id": run_id, "pid": os.getpid(),
                                                   "started_at_utc": now()})
        yield
    finally:
        handle.seek(0)
        if os.name == "nt":
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def optimizer_for(model, config):
    import torch
    language = [p for p in model.backbone.parameters() if p.requires_grad]
    head = [p for p in model.head.parameters() if p.requires_grad]
    return torch.optim.AdamW([
        {"params": language, "lr": config["learning_rates"]["language"]},
        {"params": head, "lr": config["learning_rates"]["action_head"]}],
        weight_decay=config["weight_decay"])


def forward(model, batch):
    import torch
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        return model(**batch)


def update_progress(directory, **fields):
    try:
        path = Path(directory) / "progress.json"
        previous = read_json(path) if path.exists() else {}
        previous.update(fields)
        previous["updated_at_utc"] = now()
        save_json(path, previous)
    except (OSError, ValueError, TypeError) as error:
        _telemetry_warning("progress", error)


def append_metric(directory, row):
    try:
        with (Path(directory) / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"at_utc": now(), **row}, allow_nan=False) + "\n")
    except (OSError, ValueError, TypeError) as error:
        _telemetry_warning("metrics", error)


def _telemetry_warning(operation, error):
    try:
        print(f"Training telemetry warning ({operation}): {type(error).__name__}: {error}",
              file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass  # A failed log/status write must not discard the only live weights.


def validate(model, rows, config, directory=None, epoch=None, stop_callback=None):
    import torch
    from .encoding import read_encoding

    if not rows or any(row["split"] != "validation" for row in rows):
        raise ValueError("Checkpoint selection accepts only the nonempty validation split")
    model.eval()
    sums = {"loss": 0.0, "motor_absolute_error": 0.0, "active_motor_absolute_error": 0.0,
            "motor_values": 0, "active_motor_values": 0, "wrong_joint_entries": 0,
            "marker_correct": 0, "return_correct": 0, "actions": 0,
            "stop_correct": [0, 0], "stop_tp": [0, 0], "stop_fp": [0, 0], "stop_fn": [0, 0]}
    threshold = config["wrong_joint_threshold_radians"]
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            if stop_callback is not None and stop_callback():
                model.train()
                return None
            if directory:
                update_progress(directory, state="validating", epoch=epoch,
                                validation_examples_done=index - 1, validation_examples=len(rows),
                                current_example=row["example_id"])
            batch = read_encoding(row, "cuda")
            result = forward(model, batch)
            target = batch["vectors"]
            count = target.shape[0]
            errors = (result.motors - target[:, :6]).abs()
            active = target[:, :6].abs() > 1e-10
            sums["loss"] += result.loss.item() * count
            sums["motor_absolute_error"] += errors.sum().item()
            sums["active_motor_absolute_error"] += errors[active].sum().item()
            sums["motor_values"] += errors.numel()
            sums["active_motor_values"] += active.sum().item()
            sums["wrong_joint_entries"] += ((result.motors.abs() > threshold) !=
                                            (target[:, :6].abs() > threshold)).sum().item()
            predicted_stops, target_stops = result.stop_logits >= 0, target[:, 6:] >= 0.5
            for control in range(2):
                prediction, truth = predicted_stops[:, control], target_stops[:, control]
                sums["stop_correct"][control] += prediction.eq(truth).sum().item()
                sums["stop_tp"][control] += (prediction & truth).sum().item()
                sums["stop_fp"][control] += (prediction & ~truth).sum().item()
                sums["stop_fn"][control] += (~prediction & truth).sum().item()
            sums["marker_correct"] += result.marker_correct.sum().item()
            sums["return_correct"] += (result.return_logits.ge(0) == batch["returns"].ge(0.5)).sum().item()
            sums["actions"] += count
            del result, batch
            if stop_callback is not None and stop_callback():
                model.train()
                return None
    n = sums["actions"]
    report = {"examples": len(rows), "actions": n, "loss": sums["loss"] / n,
              "motor_mae_radians": sums["motor_absolute_error"] / sums["motor_values"],
              "active_motor_mae_radians": sums["active_motor_absolute_error"] / max(1, sums["active_motor_values"]),
              "wrong_joint_entry_fraction": sums["wrong_joint_entries"] / sums["motor_values"],
              "wrong_joint_threshold_radians": threshold,
              "marker_accuracy": sums["marker_correct"] / n,
              "return_accuracy": sums["return_correct"] / n,
              "stop_controls": {name: {"accuracy": sums["stop_correct"][i] / n,
                                       "precision": sums["stop_tp"][i] / max(1, sums["stop_tp"][i] + sums["stop_fp"][i]),
                                       "recall": sums["stop_tp"][i] / max(1, sums["stop_tp"][i] + sums["stop_fn"][i])}
                                for i, name in enumerate(["stop_turn", "stop_movement"])}}
    model.train()
    return report


def save_checkpoint(directory, model, processor, optimizer, config, source, dataset_hash,
                    encoded_identity, completed_epochs, updates, selection=None):
    import torch
    from .model import ACTION_TOKEN, VECTOR_ORDER

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    model.backbone.save_pretrained(str(directory / "adapter"), safe_serialization=True)
    processor.save_pretrained(str(directory / "processor"))
    torch.save(model.head.state_dict(), directory / "action-head.pt")
    torch.save({"optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
                "python_rng": random.getstate()},
               directory / "training-state.pt")
    metadata = {"schema_version": 1, "saved_at_utc": now(), "base_model": source,
                "config": config, "dataset_manifest_sha256": dataset_hash,
                "encoded_identity": encoded_identity, "completed_epochs": completed_epochs,
                "learner_source_hashes": learner_sources(),
                "optimizer_updates": updates, "action_token": ACTION_TOKEN,
                "action_token_id": model.marker_id, "vector_order": VECTOR_ORDER,
                "return_to_text": {"separate_output": True, "encoding": "binary_logit", "threshold": 0.0},
                "motor_output": "signed relative radians; no simulator execution in this runner",
                "test_split_used": False,
                "selection": selection,
                "files": [{"path": p.relative_to(directory).as_posix(), "sha256": sha256(p)}
                          for p in sorted(directory.rglob("*")) if p.is_file()]}
    save_json(directory / "checkpoint.json", metadata)
    return metadata


def load_checkpoint(directory, config, source, dataset_hash):
    import torch
    from .encoding import load_processor
    from .model import build_model

    directory = Path(directory)
    metadata = read_json(directory / "checkpoint.json")
    if metadata["dataset_manifest_sha256"] != dataset_hash:
        raise ValueError("Checkpoint and dataset splits/content differ")
    if metadata["config"] != config or metadata["base_model"] != source:
        raise ValueError("Checkpoint settings or original model revision differ")
    if metadata["learner_source_hashes"] != learner_sources():
        raise ValueError("The learner code differs from the saved checkpoint implementation")
    for ref in metadata["files"]:
        if sha256(directory / ref["path"]) != ref["sha256"]:
            raise ValueError("A saved checkpoint file changed")
    processor = load_processor(source["snapshot_path"], config, directory / "processor")
    model = build_model(source["snapshot_path"], processor, config,
                        adapter_path=directory / "adapter", head_path=directory / "action-head.pt")
    if model.marker_id != metadata["action_token_id"]:
        raise ValueError("Checkpoint action token no longer matches its saved token ID")
    optimizer = optimizer_for(model, config)
    state = torch.load(directory / "training-state.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    random.setstate(state["python_rng"])
    return model, processor, optimizer, metadata


def require_gpu():
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This selected run requires the CUDA GPU with BF16 support")


def smoke(config, source, directory, verify_reload=True):
    """One real optimizer update, followed by a saved-model reload comparison."""
    guard_fresh_start(config)
    if _fresh(config) and not verify_reload:
        raise ValueError("Fresh smoke must verify its own checkpoint reload")
    _fresh_entry(config, source)
    import torch
    from .encoding import read_encoding
    from .model import build_model

    require_gpu()
    _seed_fresh(config)
    def progress(index, total, row):
        update_progress(directory, state="encoding", encoded_examples=index, total_examples=total,
                        current_example=row["example_id"], current_tokens=row["tokens"])
    processor, encodings = inspect_encodings(config, source, progress=progress)
    # Establish memory/gradient viability using the longest TRAINING trace.
    # A validation/test trace must never receive the smoke optimizer update.
    row = max((r for r in encodings["rows"] if r["split"] == "train"), key=lambda r: r["tokens"])
    model = build_model(source["snapshot_path"], processor, config)
    optimizer = optimizer_for(model, config)
    record_fresh_initialization(directory, model, optimizer, config, source,
                                [r for r in encodings["rows"] if r["split"] == "train"])
    before = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}
    batch = read_encoding(row, "cuda")
    model.train()
    torch.cuda.reset_peak_memory_stats()
    update_progress(directory, state="smoke_forward_backward", current_example=row["example_id"], pid=os.getpid())
    result = forward(model, batch)
    if not torch.isfinite(result.loss):
        raise RuntimeError("The first real training loss is not finite")
    result.loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_gradient_norm"])
    if not torch.isfinite(gradient_norm):
        raise RuntimeError("The first real gradient is not finite")
    optimizer.step()
    changed = [name for name, p in model.named_parameters() if p.requires_grad and
               not torch.equal(before[name], p.detach().cpu())]
    evidence = {"finite_loss": float(result.loss.detach()), "gradient_norm": float(gradient_norm),
                "language_parameters_changed": [n for n in changed if n.startswith("backbone.")],
                "marker_parameters_changed": [n for n in changed if "trainable_tokens" in n],
                "action_head_parameters_changed": [n for n in changed if n.startswith("head.")],
                "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "example_id": row["example_id"], "tokens": row["tokens"],
                "trainable_summary": model.trainable_summary()}
    if not all(evidence[key] for key in ["language_parameters_changed", "marker_parameters_changed",
                                        "action_head_parameters_changed"]):
        raise RuntimeError("The optimizer did not update language, marker, and numerical-head parameters")
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode():
        predicted = forward(model, batch)
        expected = [predicted.motors.cpu(), predicted.stop_logits.cpu(), predicted.return_logits.cpu()]
        expected_marker = predicted.marker_correct.cpu()
    dataset_hash = sha256(Path(config["prepared_directory"]) / "manifest.json")
    checkpoint = Path(directory) / "checkpoint"
    save_checkpoint(checkpoint, model, processor, optimizer, config, source, dataset_hash,
                    encodings["identity"], 0, 1)
    del predicted, result, before, model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    if verify_reload:
        model, processor, optimizer, metadata = load_checkpoint(checkpoint, config, source, dataset_hash)
        model.eval()
        with torch.inference_mode():
            reloaded = forward(model, batch)
            actual = [reloaded.motors.cpu(), reloaded.stop_logits.cpu(), reloaded.return_logits.cpu()]
        evidence["reload_max_absolute_error"] = max((a - b).abs().max().item() for a, b in zip(actual, expected))
        evidence["reload_predictions_match"] = all(torch.allclose(a, b, atol=1e-5, rtol=1e-4)
                                                    for a, b in zip(actual, expected)) and torch.equal(
                                                        expected_marker, reloaded.marker_correct.cpu())
        if _fresh(config) and evidence["reload_max_absolute_error"] != 0:
            raise RuntimeError("The fresh smoke checkpoint must reload with exactly zero prediction error")
        if not evidence["reload_predictions_match"]:
            raise RuntimeError("Reloaded checkpoint predictions differ")
    evidence["status"] = "PASS"
    save_json(Path(directory) / "smoke-result.json", evidence)
    update_progress(directory, state="smoke_complete", result=evidence)
    return evidence


def train(config, source, directory, resume=None, resume_partial=None,
          compatibility_receipt=None, compatibility_sha256=None, control=None,
          selection_manifest=None, selection_sha256=None, transition_receipt=None, transition_sha256=None):
    guard_fresh_start(config, resume=resume, resume_partial=resume_partial,
                      compatibility_receipt=compatibility_receipt, compatibility_sha256=compatibility_sha256,
                      selection_manifest=selection_manifest, selection_sha256=selection_sha256,
                      transition_receipt=transition_receipt, transition_sha256=transition_sha256)
    _fresh_entry(config, source)
    selected_options = [selection_manifest, selection_sha256, transition_receipt, transition_sha256]
    if any(selected_options) and (not all(selected_options) or not resume_partial):
        raise ValueError("Selected continuation requires its exact manifest/transition SHA pins and partial checkpoint")
    import torch
    from .checkpoint import (load_partial_checkpoint, read_partial_cursor,
                             save_partial_checkpoint, validate_cursor)
    from .control import RunControl
    from .encoding import read_encoding
    from .model import build_model
    from .performance import _host_memory

    require_gpu()
    _seed_fresh(config)
    control = control or RunControl(directory)
    def progress(index, total, row):
        update_progress(directory, state="encoding", encoded_examples=index, total_examples=total,
                        current_example=row["example_id"], current_tokens=row["tokens"])
    processor, encoded = inspect_encodings(config, source, progress=progress)
    expected = (read_json(Path(config["prepared_directory"]) / "manifest.json")["source_profile_identity"]
                if _fresh(config) else {"examples": 999, "actions": 4391})
    if encoded["examples"] != expected["examples"] or encoded["actions"] != expected["actions"]:
        raise ValueError("Training must use every positive example and canonical target of its selected source")
    train_rows = [row for row in encoded["rows"] if row["split"] == "train"]
    validation_rows = [row for row in encoded["rows"] if row["split"] == "validation"]
    dataset_hash = sha256(Path(config["prepared_directory"]) / "manifest.json")
    save_json(Path(directory) / "encoded-dataset.json", encoded)
    resume_cursor = None
    retained_state = None
    if selection_manifest:
        from .selection import load_selection, load_selected_checkpoint
        if not resume_partial or resume or compatibility_receipt or compatibility_sha256:
            raise ValueError("Exact selected continuation requires only its explicit partial-checkpoint transition")
        membership = load_selection(selection_manifest, selection_sha256, encoded, dataset_hash)
        model, processor, optimizer, previous = load_selected_checkpoint(
            resume_partial, config, source, dataset_hash, encoded["identity"], membership,
            transition_receipt, transition_sha256)
        retained_state = previous["selection_state"]
        validation_ids = set(retained_state["validation_example_ids"])
        validation_rows = [row for row in validation_rows if row["example_id"] in validation_ids]
        resume_cursor = previous["cursor"]
        start_epoch, updates = resume_cursor["epoch_index_zero_based"], previous["optimizer_updates"]
        selection = previous.get("selection")
        save_json(Path(directory) / "retained-membership.json", retained_state["manifest"])
        save_json(Path(directory) / "selection-state.json", retained_state)
    elif resume_partial:
        header = read_partial_cursor(resume_partial)
        expected_order = list(train_rows)
        random.Random(config["seed"] + header["epoch_index_zero_based"]).shuffle(expected_order)
        model, processor, optimizer, previous = load_partial_checkpoint(
            resume_partial, config, source, dataset_hash, encoded["identity"],
            [row["example_id"] for row in expected_order], compatibility_receipt, compatibility_sha256)
        resume_cursor = previous["cursor"]
        start_epoch, updates = resume_cursor["epoch_index_zero_based"], previous["optimizer_updates"]
        selection = previous.get("selection")
    elif resume:
        model, processor, optimizer, previous = load_checkpoint(resume, config, source, dataset_hash)
        start_epoch, updates = previous["completed_epochs"], previous["optimizer_updates"]
        selection = previous.get("selection")
    else:
        model = build_model(source["snapshot_path"], processor, config)
        optimizer = optimizer_for(model, config)
        start_epoch, updates = 0, 0
        selection = None
        record_fresh_initialization(directory, model, optimizer, config, source, train_rows)
    save_json(Path(directory) / "trainable-parameters.json", model.trainable_summary())
    best = selection["best_validation_loss"] if selection else math.inf
    best_path = selection["best_checkpoint_path"] if selection else None
    if selection:
        save_json(Path(directory) / "best-checkpoint.json", {"path": best_path,
                                                            "validation_loss": best,
                                                            "resumed_selection": True})
    accumulation = config["gradient_accumulation_steps"]
    indexed_train = {row["example_id"]: row for row in train_rows}

    def queue_rows(epoch):
        if retained_state is not None:
            from .selection import queue_ids
            return [indexed_train[example] for example in queue_ids(retained_state, epoch)]
        ordered = list(train_rows)
        random.Random(config["seed"] + epoch).shuffle(ordered)
        return ordered

    def mark_selected(cursor):
        if retained_state is not None:
            from .selection import cursor_identity
            cursor["selected"] = cursor_identity(retained_state, cursor["epoch_index_zero_based"])
        return cursor

    started = time.monotonic()
    cuda = next(model.parameters()).device.type == "cuda"

    def synchronize():
        if cuda:
            torch.cuda.synchronize()

    def memory():
        result = _host_memory()
        if cuda:
            free, total = torch.cuda.mem_get_info()
            result.update(cuda_free_bytes=free, cuda_total_bytes=total,
                          cuda_allocated_bytes=torch.cuda.memory_allocated(),
                          cuda_reserved_bytes=torch.cuda.memory_reserved(),
                          cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated())
        return result

    backend = None
    if cuda:
        from .runtime import inspect_gdn_backend
        backend = inspect_gdn_backend()
    if resume_cursor:
        restored = {"state": "resume_restored", "cursor": resume_cursor,
                    "training_examples_done": resume_cursor["next_index"], "optimizer_updates": updates,
                    "pending_microbatches": resume_cursor["pending_microbatches"],
                    "pending_gradient_parameters": sum(p.grad is not None for p in model.parameters()),
                    "restoration_verified": previous["restoration_verified"],
                    "canonical_weights_verified": True, "portable_weights_verified": True,
                    "pending_gradients_verified": True, "optimizer_verified": True, "rng_restored_last": True,
                    "gdn_backend": backend, "memory": memory(), "pid": os.getpid(),
                    "verified_at_utc": now(), "resume_source": str(Path(resume_partial).resolve()),
                    "learner_source_hashes": learner_sources(), "compatibility_sha256": compatibility_sha256}
        if retained_state is not None:
            queue_ids = resume_cursor["ordered_example_ids"]
            restored.update(selected_continuation=True,
                            selection_manifest_sha256=retained_state["manifest_sha256"],
                            transition_sha256=retained_state["transition_sha256"],
                            inherited_optimizer_updates=81, selected_optimizer_updates=updates - 81,
                            historical_completed_microbatches=653, historical_applied_training_examples=648,
                            discarded_parent_pending_microbatches=previous["discarded_parent_pending_microbatches"],
                            initial_filtered_transition=previous["selection_transition_initial"],
                            current_accumulated_loss=resume_cursor["accumulated_loss"],
                            selected_queue_ids=queue_ids, selected_queue_length=len(queue_ids),
                            selected_queue_sha256=hashlib.sha256(json.dumps(queue_ids).encode()).hexdigest(),
                            selected_first_example=queue_ids[resume_cursor["next_index"]] if resume_cursor["next_index"] < len(queue_ids) else None,
                            selected_split_counts=retained_state["manifest"]["split_counts"],
                            original_epoch_index=resume_cursor["epoch_index_zero_based"],
                            original_epochs_remaining=config["epochs"] - resume_cursor["epoch_index_zero_based"],
                            learned_parameter_tensors=sum(p.requires_grad for p in model.parameters()),
                            learned_parameter_values=sum(p.numel() for p in model.parameters() if p.requires_grad))
        # The pre-training audit is strict and comes directly from verified live
        # state. Optional, possibly stale status files never determine correctness.
        save_json(Path(directory) / "resume-verification.json", restored)
        update_progress(directory, **restored)

    def selected():
        return {"best_validation_loss": best, "best_checkpoint_path": best_path} if math.isfinite(best) else None

    def stop_now(cursor):
        def save(attempt):
            update_progress(directory, state="saving_stop", cursor=cursor,
                            training_examples_done=cursor["next_index"], optimizer_updates=updates,
                            pending_microbatches=cursor["pending_microbatches"], save_attempt=attempt + 1)
            checkpoint = Path(directory) / f"stop-{time.time_ns()}-{attempt:03d}"
            return save_partial_checkpoint(checkpoint, model, processor, optimizer, config, source,
                                            dataset_hash, encoded["identity"], cursor, updates, selected(),
                                            selection_state=retained_state)
        stopped = control.save_if_requested(save, lambda **fields: update_progress(directory, **fields))
        if stopped:
            saved = read_json(Path(directory) / "save-stop-ack.json")["checkpoint"]
            update_progress(directory, state="saved_and_stopped", cursor=cursor,
                            training_examples_done=cursor["next_index"], optimizer_updates=updates,
                            pending_microbatches=cursor["pending_microbatches"], checkpoint_path=saved["path"],
                            stop_checkpoint=saved, test_split_used=False)
        return stopped

    def save_selected_epoch(base_path, cursor, validation_loss, improved):
        from .checkpoint import durable_json
        saved, attempt = None, 0
        while True:
            try:
                if saved is None:
                    target = base_path if attempt == 0 else base_path.with_name(base_path.name + f"-retry-{attempt:03d}")
                    chosen = str(target.resolve()) if improved else best_path
                    saved = save_partial_checkpoint(
                        target, model, processor, optimizer, config, source, dataset_hash, encoded["identity"],
                        cursor, updates, {"best_validation_loss": min(best, validation_loss), "best_checkpoint_path": chosen},
                        selection_state=retained_state, latest_pointer=None)
                # Once verified/published, retry only this small pointer write.
                durable_json(Path(directory) / "latest-checkpoint.json", saved)
                return Path(saved["path"])
            except BaseException as error:
                update_progress(directory, state="checkpoint_failed_holding", save_attempt=attempt + 1,
                                error_type=type(error).__name__, error=str(error))
                attempt += 1
                try:
                    time.sleep(1)
                except BaseException:
                    pass

    if resume_cursor and resume_cursor.get("training_finished"):
        update_progress(directory, state=resume_cursor["completion_reason"],
                        completed_epochs=resume_cursor["epoch_index_zero_based"], optimizer_updates=updates,
                        cursor=resume_cursor, test_split_used=False)
        return
    if start_epoch >= config["epochs"]:
        finished_order = queue_rows(start_epoch)
        finished_cursor = mark_selected({"phase": "train", "epoch_index_zero_based": start_epoch, "next_index": 0,
                           "ordered_example_ids": [row["example_id"] for row in finished_order],
                           "pending_microbatches": 0, "accumulation_divisor": min(accumulation, len(finished_order)),
                           "accumulated_loss": 0., "training_finished": True, "completion_reason": "complete"})
        if not stop_now(finished_cursor):
            update_progress(directory, state="complete", completed_epochs=start_epoch,
                            optimizer_updates=updates, test_split_used=False)
        return

    for epoch in range(start_epoch, config["epochs"]):
        ordered = queue_rows(epoch)
        model.train()
        ids = [row["example_id"] for row in ordered]

        def cursor_at(index, pending=0, loss=0., phase="train"):
            return mark_selected({"phase": phase, "epoch_index_zero_based": epoch, "next_index": index,
                    "ordered_example_ids": ids, "pending_microbatches": pending,
                    "accumulation_divisor": min(accumulation, len(ordered) - (index - pending)),
                    "accumulated_loss": loss})

        if resume_cursor is not None and epoch == start_epoch:
            cursor = validate_cursor(resume_cursor, ids, accumulation)
            resume_cursor = None  # Do not zero the four restored pending gradients.
        else:
            optimizer.zero_grad(set_to_none=True)
            cursor = cursor_at(0)

        def apply_update():
            nonlocal updates, cursor
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_gradient_norm"])
            if not torch.isfinite(norm):
                raise RuntimeError("Training gradients are not finite")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            append_metric(directory, {"phase": "train", "epoch": epoch + 1, "update": updates,
                                      "loss": cursor["accumulated_loss"], "gradient_norm": float(norm),
                                      "elapsed_seconds": time.monotonic() - started, **memory()})
            cursor = cursor_at(cursor["next_index"], phase="await_validation"
                               if cursor["next_index"] == len(ordered) else "train")

        if stop_now(cursor):
            return
        # A stop may have captured a complete backward group before its update.
        if cursor["pending_microbatches"] and cursor["pending_microbatches"] == cursor["accumulation_divisor"]:
            apply_update()
        for index in range(cursor["next_index"], len(ordered)):
            if stop_now(cursor):
                return
            row = ordered[index]
            update_progress(directory, state="training", epoch=epoch + 1, epochs=config["epochs"],
                            training_examples_done=index, training_examples=len(ordered),
                            optimizer_updates=updates, current_example=row["example_id"],
                            current_tokens=row["tokens"], pending_microbatches=cursor["pending_microbatches"],
                            gdn_backend=backend, memory=memory(), pid=os.getpid())
            batch = read_encoding(row, "cuda")
            synchronize()
            trace_started = time.monotonic()
            update_progress(directory, trace_phase="forward")
            output = forward(model, batch)
            synchronize()
            forward_seconds = time.monotonic() - trace_started
            if not torch.isfinite(output.loss):
                raise RuntimeError("Training loss is not finite")
            group_start = (index // accumulation) * accumulation
            divisor = min(accumulation, len(ordered) - group_start)
            update_progress(directory, trace_phase="backward", forward_seconds=forward_seconds)
            backward_started = time.monotonic()
            (output.loss / divisor).backward()
            synchronize()
            backward_seconds = time.monotonic() - backward_started
            loss = cursor["accumulated_loss"] + output.loss.detach().item() / divisor
            cursor = cursor_at(index + 1, cursor["pending_microbatches"] + 1, loss)
            del output, batch
            update_progress(directory, trace_phase="backward_complete", training_examples_done=index + 1,
                            pending_microbatches=cursor["pending_microbatches"], forward_seconds=forward_seconds,
                            backward_seconds=backward_seconds, memory=memory())
            append_metric(directory, {"phase": "trace", "epoch": epoch + 1, "index": index,
                                      "example_id": row["example_id"], "optimizer_updates": updates,
                                      "forward_seconds": forward_seconds, "backward_seconds": backward_seconds,
                                      "tokens": row["tokens"], **memory()})
            # This is the safe boundary: backward/loss accounting finished, before
            # clipping, optimizer advancement, gradient clearing, or another trace.
            if stop_now(cursor):
                return
            if cursor["pending_microbatches"] == divisor:
                apply_update()
        cursor = cursor_at(len(ordered), phase="await_validation")
        if stop_now(cursor):
            return
        validation = validate(model, validation_rows, config, directory, epoch + 1,
                              stop_callback=lambda: stop_now(cursor))
        if validation is None:
            return
        if not math.isfinite(validation["loss"]):
            raise RuntimeError("Validation loss is not finite")
        if stop_now(cursor):
            return
        append_metric(directory, {"phase": "validation", "epoch": epoch + 1, **validation})
        checkpoint = Path(directory) / f"epoch-{epoch + 1:02d}"
        improved = validation["loss"] < best
        validation_stop = not improved and config["early_stop_on_validation_worsening"]
        next_order = queue_rows(epoch + 1)
        next_cursor = mark_selected({"phase": "train", "epoch_index_zero_based": epoch + 1, "next_index": 0,
                       "ordered_example_ids": [row["example_id"] for row in next_order],
                       "pending_microbatches": 0, "accumulation_divisor": min(accumulation, len(next_order)),
                       "accumulated_loss": 0.})
        if validation_stop or epoch + 1 == config["epochs"]:
            next_cursor.update(training_finished=True,
                               completion_reason="stopped_validation_worsened" if validation_stop else "complete")
        if retained_state is not None:
            checkpoint = save_selected_epoch(checkpoint, next_cursor, validation["loss"], improved)
        else:
            selected_best = str(checkpoint.resolve()) if improved else best_path
            save_checkpoint(checkpoint, model, processor, optimizer, config, source, dataset_hash,
                            encoded["identity"], epoch + 1, updates,
                            selection={"best_validation_loss": min(best, validation["loss"]),
                                       "best_checkpoint_path": selected_best})
        selected_best = str(checkpoint.resolve()) if improved else best_path
        if improved:
            best = validation["loss"]
            best_path = selected_best
            save_json(Path(directory) / "best-checkpoint.json", {"path": str(checkpoint.resolve()),
                                                                "epoch": epoch + 1,
                                                                "validation": validation})
        # Requests arriving during epoch serialization include its committed
        # selection and the NEXT epoch; never validate the same epoch again.
        if stop_now(next_cursor):
            return
        if validation_stop:
            update_progress(directory, state="stopped_validation_worsened", completed_epochs=epoch + 1,
                            optimizer_updates=updates, latest_validation=validation, best_validation_loss=best,
                            test_split_used=False)
            return
        update_progress(directory, state="epoch_complete", completed_epochs=epoch + 1,
                        optimizer_updates=updates, latest_validation=validation)
    if stop_now(next_cursor):
        return
    update_progress(directory, state="complete", completed_epochs=config["epochs"],
                    optimizer_updates=updates, elapsed_seconds=time.monotonic() - started,
                    best_validation_loss=best, test_split_used=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "inspect", "smoke", "train", "status", "validate"])
    parser.add_argument("--config", default="config/pretraining-phase1.json")
    parser.add_argument("--run-id")
    resume_options = parser.add_mutually_exclusive_group()
    resume_options.add_argument("--resume", help="An exact epoch checkpoint; starts a new run with preserved optimizer/RNG")
    resume_options.add_argument("--resume-partial", help="An exact partial checkpoint, including pending gradients and cursor")
    parser.add_argument("--compatibility-receipt", help="Explicit pinned bridge for the one legacy stopped snapshot")
    parser.add_argument("--compatibility-sha256", help="SHA256 of the accepted legacy compatibility receipt")
    parser.add_argument("--selection-manifest", help="Exact retained whole-example membership")
    parser.add_argument("--selection-sha256", help="SHA256 of the exact retained-ID membership")
    parser.add_argument("--transition-receipt", help="Explicit source/selection bridge from the stopped 81-update parent")
    parser.add_argument("--transition-sha256", help="SHA256 of the accepted filtered-continuation transition")
    parser.add_argument("--launch-control", help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint", help="Checkpoint to evaluate on validation only")
    args = parser.parse_args(argv)
    config = read_config(args.config)
    try:
        guard_fresh_start(config, resume=args.resume, resume_partial=args.resume_partial,
                          compatibility_receipt=args.compatibility_receipt,
                          compatibility_sha256=args.compatibility_sha256,
                          selection_manifest=args.selection_manifest, selection_sha256=args.selection_sha256,
                          transition_receipt=args.transition_receipt, transition_sha256=args.transition_sha256,
                          checkpoint=args.checkpoint)
    except ValueError as error:
        parser.error(str(error))
    selected_options = [args.selection_manifest, args.selection_sha256, args.transition_receipt, args.transition_sha256]
    if any(selected_options) and (not all(selected_options) or not args.resume_partial or args.command != "train"
                                  or args.compatibility_receipt or args.compatibility_sha256):
        parser.error("Selected continuation requires all four selection/transition pins, --resume-partial, and train")
    if (args.compatibility_receipt or args.compatibility_sha256) and not args.resume_partial:
        parser.error("A compatibility bridge requires --resume-partial")
    if bool(args.compatibility_receipt) != bool(args.compatibility_sha256):
        parser.error("The compatibility receipt and SHA256 must be supplied together")
    if args.resume_partial and args.command != "train":
        parser.error("Partial resume is supported only by train")
    if args.command == "prepare":
        from .dataset import prepare_dataset
        options = {"source_profile": config["source_profile"]} if config.get("source_profile") else {}
        print(json.dumps(prepare_dataset(config["project_root"], config["prepared_directory"], **options), indent=2))
        return 0
    if args.command == "status":
        if not args.run_id:
            parser.error("status requires --run-id")
        print(json.dumps(read_json(Path(config["runs_directory"]) / args.run_id / "progress.json"), indent=2))
        return 0
    launch_instance = None
    if args.launch_control:
        if args.command not in {"train", "smoke"} or not args.run_id:
            parser.error("The launch handshake requires smoke/train and --run-id")
        from .control import learner_handshake
        launch_instance = learner_handshake(args.launch_control, args.run_id, config)
    import torch
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    source = resolve_snapshot(config)
    if args.command == "inspect":
        def show(index, total, row):
            print(json.dumps({"encoded": index, "total": total, "example_id": row["example_id"],
                              "tokens": row["tokens"]}), flush=True)
        _, result = inspect_encodings(config, source, progress=show)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
        return 0
    if args.command == "validate":
        if not args.checkpoint:
            parser.error("validate requires --checkpoint")
        require_gpu()
        _, encodings = inspect_encodings(config, source)
        dataset_hash = sha256(Path(config["prepared_directory"]) / "manifest.json")
        model, _, _, _ = load_checkpoint(args.checkpoint, config, source, dataset_hash)
        report = validate(model, [r for r in encodings["rows"] if r["split"] == "validation"], config)
        print(json.dumps(report, indent=2))
        return 0
    if not args.run_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", args.run_id):
        parser.error("smoke/train require a simple new --run-id")
    directory = Path(config["runs_directory"]) / args.run_id
    with exclusive_training_lock(config, args.run_id):
        directory.mkdir(parents=True, exist_ok=False)
        from .control import RunControl
        control = RunControl(directory, instance_id=launch_instance)
        save_json(directory / "run-config.json", config)
        save_json(directory / "base-model.json", source)
        update_progress(directory, state="starting", command=args.command, pid=os.getpid(),
                        run_id=args.run_id, dataset_manifest_sha256=sha256(
                            Path(config["prepared_directory"]) / "manifest.json"))
        try:
            if args.command == "smoke":
                result = smoke(config, source, directory)
                print(json.dumps(result, indent=2), flush=True)
            else:
                train(config, source, directory, resume=args.resume, resume_partial=args.resume_partial,
                      compatibility_receipt=args.compatibility_receipt,
                      compatibility_sha256=args.compatibility_sha256, control=control,
                      selection_manifest=args.selection_manifest, selection_sha256=args.selection_sha256,
                      transition_receipt=args.transition_receipt, transition_sha256=args.transition_sha256)
        except BaseException as error:
            update_progress(directory, state="failed", error_type=type(error).__name__, error=str(error),
                            test_split_used=False)
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
