"""Explicitly resume the authorized 85-update Phase1 save through epoch one only."""
from __future__ import annotations

import argparse
import copy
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

from .checkpoint import durable_json, validate_cursor, _validate_updates
from .control import RunControl, learner_handshake, native_creation, request_save_stop
from .train import (learner_sources, now, read_json, sha256, update_progress,
                    exclusive_training_lock)
from .validate_snapshot import verify_inputs


ROOT = Path(__file__).resolve().parents[2]
PARENT_RELATIVE = "data/pretraining/runs/stage1-large-fresh-20261113-01/stop-1794630139059844900-000"
PARENT_MANIFEST = "69f82b641bbca609621540842a04f63c29e04b36b009e2332678ca8a06d7dc74"
VERIFY_KEYS = {"checkpoint", "manifest_sha256", "encoded_manifest", "encoded_manifest_sha256",
               "stop_verification", "stop_verification_sha256"}
INITIAL_UPDATES, INITIAL_INDEX, INITIAL_PENDING = 85, 682, 2
FINAL_UPDATES, TRAIN_EXAMPLES = 99, 788


def _path(value):
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def _checked(ref):
    path = _path(ref["path"])
    if sha256(path) != ref["sha256"]:
        raise ValueError(f"Pinned file changed: {path}")
    return path


def verify_receipt(receipt_path, receipt_sha256):
    """Read-only JSON/file verification, without Torch, encoding preparation or output."""
    receipt_path = _checked({"path": str(receipt_path), "sha256": receipt_sha256})
    receipt = read_json(receipt_path)
    if receipt.get("schema_version") != 1 or receipt.get("status") != "ROOT_READY_PHASE1_FIRST_EPOCH_TAIL":
        raise ValueError("An explicit new Phase1 first-epoch receipt is required")
    run_id = receipt["run_id"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run_id):
        raise ValueError("The new run ID must be a simple directory name")
    kwargs = receipt["verify_inputs"]
    if set(kwargs) != VERIFY_KEYS or kwargs["manifest_sha256"] != PARENT_MANIFEST:
        raise ValueError("Receipt must select the exact authorized original85 parent")
    if _path(kwargs["checkpoint"]) != (ROOT / PARENT_RELATIVE).resolve():
        raise ValueError("Receipt selects another parent checkpoint")
    required = {f"src/pretraining/{name}" for name in learner_sources()}
    required |= {"src/pretraining/validate_snapshot.py", "src/pretraining/evaluate.py",
                 "src/pretraining/resume_phase1_tail.py"}
    if not required.issubset(receipt["source_hashes"]):
        raise ValueError("Receipt does not pin every reused and new implementation source")
    hashes = {str(receipt_path): receipt_sha256}
    for name, digest in receipt["source_hashes"].items():
        path = _checked({"path": name, "sha256": digest})
        hashes[str(path)] = digest
    authority = _checked(receipt["authority"])
    hashes[str(authority)] = receipt["authority"]["sha256"]
    checked_kwargs = {key: str(_path(value)) if key in {"checkpoint", "encoded_manifest", "stop_verification"}
                      else value for key, value in kwargs.items()}
    verified = verify_inputs(**checked_kwargs)
    config, metadata = verified["config"], verified["metadata"]
    checkpoint = _path(kwargs["checkpoint"])
    partial = read_json(checkpoint / "partial-state.json")
    cursor = partial["cursor"]
    if (metadata["optimizer_updates"], cursor["epoch_index_zero_based"], cursor["next_index"],
            cursor["pending_microbatches"], cursor["accumulation_divisor"], cursor["phase"]) != (85, 0, 682, 2, 8, "train"):
        raise ValueError("The saved cutoff is not the authorized85/682/two-pending boundary")
    encoded = read_json(checked_kwargs["encoded_manifest"])
    train_rows = [row for row in encoded["rows"] if row["split"] == "train"]
    ordered = list(train_rows)
    random.Random(config["seed"]).shuffle(ordered)
    ids = [row["example_id"] for row in ordered]
    validate_cursor(cursor, ids, config["gradient_accumulation_steps"])
    _validate_updates(cursor, 85, config["gradient_accumulation_steps"])
    if len(ordered) != TRAIN_EXAMPLES or ids[682] != "phase1-large-v1-single-135":
        raise ValueError("The remaining original training order changed")
    hashes.update(verified["input_hashes"])
    hashes.update({str(checkpoint / name): digest for name, digest in verified["checkpoint_inventory"].items()})
    used = ordered[682:] + verified["rows"]
    for row in used:
        path = _checked({"path": row["path"], "sha256": row["encoded_sha256"]})
        sidecar = path.with_suffix(".json")
        if read_json(sidecar) != row:
            raise ValueError(f"Encoded sidecar differs from the pinned manifest row: {sidecar}")
        hashes[str(path)], hashes[str(sidecar)] = row["encoded_sha256"], sha256(sidecar)
    run_directory = Path(config["runs_directory"]) / run_id
    if receipt.get("run_directory") and _path(receipt["run_directory"]) != run_directory.resolve():
        raise ValueError("Receipt output directory differs from its new run ID")
    return {**verified, "receipt": receipt, "receipt_path": str(receipt_path),
            "receipt_sha256": receipt_sha256, "checkpoint": str(checkpoint), "cursor": cursor,
            "encoded": encoded, "train_rows": ordered, "all_train_rows": train_rows,
            "protected_hashes": hashes, "run_directory": str(run_directory.resolve())}


class DegreeAccumulator:
    """Detached scalar totals, weighted by actual joint entries rather than traces."""

    def __init__(self, unavailable_examples=0):
        self.unavailable_examples = unavailable_examples
        self.absolute_error = self.active_absolute_error = 0.0
        self.motor_entries = self.active_motor_entries = self.actions = 0
        self.example_ids = []

    def add(self, predictions, targets, example_id):
        predicted, target = predictions.detach(), targets.detach()[:, :6]
        if predicted.shape != target.shape or predicted.ndim != 2 or predicted.shape[1] != 6:
            raise ValueError("Degree measurements require complete six-joint action predictions")
        errors = (predicted - target).abs()
        active = target.abs() > 1e-10
        self.absolute_error += errors.double().sum().item()
        self.active_absolute_error += errors[active].double().sum().item()
        self.motor_entries += errors.numel()
        self.active_motor_entries += active.sum().item()
        self.actions += target.shape[0]
        self.example_ids.append(example_id)

    def report(self):
        return {"moving_joint_mae_degrees": math.degrees(self.active_absolute_error / self.active_motor_entries)
                if self.active_motor_entries else None,
                "all_joint_mae_degrees": math.degrees(self.absolute_error / self.motor_entries)
                if self.motor_entries else None,
                "measured_examples": len(self.example_ids), "unavailable_examples": self.unavailable_examples,
                "example_ids": list(self.example_ids), "active_motor_entries": self.active_motor_entries,
                "motor_entries": self.motor_entries, "actions": self.actions,
                "target": "recorded_correct_relative_movement_commands",
                "measurement": "pre_update_training_predictions"}


def _cursor(order, index, pending=0, loss=0.0, epoch=0, phase="train"):
    return {"phase": phase, "epoch_index_zero_based": epoch, "next_index": index,
            "ordered_example_ids": [row["example_id"] for row in order],
            "pending_microbatches": pending,
            "accumulation_divisor": min(8, len(order) - (index - pending)),
            "accumulated_loss": loss}


def train_tail(model, optimizer, rows, cursor, config, *, forward_fn=None, read_fn=None,
               clip_fn=None, on_metric=None, on_progress=None, should_stop=None):
    """Execute only the saved first-epoch remainder; injectable IO permits CPU tests."""
    import torch
    from .train import forward
    from .encoding import read_encoding
    forward_fn, read_fn = forward_fn or forward, read_fn or read_encoding
    clip_fn = clip_fn or torch.nn.utils.clip_grad_norm_
    on_metric, on_progress = on_metric or (lambda row: None), on_progress or (lambda **fields: None)
    should_stop = should_stop or (lambda current, updates: False)
    cursor = copy.deepcopy(cursor)
    validate_cursor(cursor, [row["example_id"] for row in rows], 8)
    if (len(rows), cursor["epoch_index_zero_based"], cursor["next_index"], cursor["pending_microbatches"],
            config["gradient_accumulation_steps"]) != (788, 0, 682, 2, 8):
        raise ValueError("Tail execution requires the exact authorized original cutoff")
    if any(row["split"] != "train" for row in rows):
        raise ValueError("Only original training rows may enter the tail loop")
    updates, completed = INITIAL_UPDATES, 0
    degrees = DegreeAccumulator(unavailable_examples=INITIAL_PENDING)
    model.train()
    # The loader restored two pending gradients. Do not zero them here.
    for index in range(INITIAL_INDEX, TRAIN_EXAMPLES):
        if should_stop(cursor, updates):
            return {"stopped": True, "cursor": cursor, "updates": updates, "new_training_examples": completed}
        row = rows[index]
        on_progress(state="training", current_example=row["example_id"], training_examples_done=index,
                    optimizer_updates=updates, pending_microbatches=cursor["pending_microbatches"])
        batch = read_fn(row, "cuda")
        result = forward_fn(model, batch)
        if not torch.isfinite(result.loss):
            raise RuntimeError("Training loss is not finite")
        degrees.add(result.motors, batch["vectors"], row["example_id"])
        divisor = min(8, TRAIN_EXAMPLES - (index // 8) * 8)
        (result.loss / divisor).backward()
        accumulated = cursor["accumulated_loss"] + result.loss.detach().item() / divisor
        cursor = _cursor(rows, index + 1, cursor["pending_microbatches"] + 1, accumulated)
        completed += 1
        del result, batch
        on_progress(state="backward_complete", current_example=row["example_id"],
                    training_examples_done=index + 1, optimizer_updates=updates,
                    pending_microbatches=cursor["pending_microbatches"])
        if should_stop(cursor, updates):
            return {"stopped": True, "cursor": cursor, "updates": updates, "new_training_examples": completed}
        if cursor["pending_microbatches"] == divisor:
            norm = clip_fn(model.parameters(), config["max_gradient_norm"])
            if not torch.isfinite(torch.as_tensor(norm)):
                raise RuntimeError("Training gradients are not finite")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            on_metric({"phase": "train", "epoch": 1, "update": updates,
                       "loss": cursor["accumulated_loss"], "gradient_norm": float(norm),
                       **degrees.report()})
            degrees = DegreeAccumulator()
            cursor = _cursor(rows, index + 1, phase="await_validation" if index + 1 == TRAIN_EXAMPLES else "train")
            on_progress(state="update_complete", optimizer_updates=updates,
                        training_examples_done=index + 1, pending_microbatches=0, cursor=cursor)
    if (completed, updates, cursor["pending_microbatches"]) != (106, 99, 0):
        raise ValueError("The authorized first-epoch remainder did not finish exactly")
    return {"stopped": False, "cursor": cursor, "updates": updates, "new_training_examples": completed}


def _fingerprints(model, gradients=False):
    import torch
    values = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        value = parameter.grad if gradients else parameter
        if value is None:
            continue
        value = value.detach().cpu().contiguous()
        values[name] = {"shape": list(value.shape), "dtype": str(value.dtype),
                        "sha256": hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}
    return values


def state_digest(value):
    """Stable audit digest of the actual nested optimizer or random state."""
    import torch
    digest = hashlib.sha256()

    def add(item):
        digest.update(type(item).__name__.encode() + b":")
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=lambda key: (type(key).__name__, repr(key))):
                add(key)
                add(item[key])
        elif isinstance(item, (tuple, list)):
            for child in item:
                add(child)
        else:
            digest.update(repr(item).encode())
        digest.update(b";")

    add(value)
    return digest.hexdigest()


def record_restoration(model, optimizer, previous, verified, directory):
    """Persist actual equality evidence before any new forward or update."""
    import torch
    from .checkpoint import _assert_equal, _cpu_copy
    checkpoint = Path(verified["checkpoint"])
    state = torch.load(checkpoint / "training-state.pt", map_location="cpu", weights_only=True)
    weights = torch.load(checkpoint / "live-trainable-weights.pt", map_location="cpu", weights_only=True)
    pending = torch.load(checkpoint / "pending-gradients.pt", map_location="cpu", weights_only=True)
    learned = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    _assert_equal(weights, {name: _cpu_copy(value) for name, value in learned.items()}, "actual restored weights")
    _assert_equal(pending, {name: _cpu_copy(value.grad) for name, value in learned.items() if value.grad is not None},
                  "actual restored pending gradients")
    actual_optimizer = _cpu_copy(optimizer.state_dict())
    _assert_equal(state["optimizer"], actual_optimizer, "actual restored optimizer")
    _assert_equal(state["torch_rng"], torch.get_rng_state(), "actual restored CPU random state")
    _assert_equal(state["cuda_rng"], torch.cuda.get_rng_state_all(), "actual restored CUDA random state")
    _assert_equal(state["python_rng"], random.getstate(), "actual restored Python random state")
    if previous.get("restoration_verified") is not True or len(learned) != 377:
        raise ValueError("Actual loader restoration proof is incomplete")
    proof = {"status": "PASS_EXACT_ORIGINAL85_STATE_RESTORED", "at_utc": now(),
             "parent": str(checkpoint), "parent_manifest_sha256": PARENT_MANIFEST,
             "optimizer_updates": previous["optimizer_updates"], "cursor": previous["cursor"],
             "all377_weights_exact": True, "all377_pending_gradients_exact": True,
             "optimizer_exact": True, "cpu_rng_exact": True, "cuda_rng_exact": True, "python_rng_exact": True,
             "optimizer_state_sha256": state_digest(actual_optimizer),
             "cpu_rng_sha256": state_digest(torch.get_rng_state()),
             "cuda_rng_sha256": state_digest(torch.cuda.get_rng_state_all()),
             "python_rng_sha256": state_digest(random.getstate()),
             "learned_weights": _fingerprints(model), "pending_gradients": _fingerprints(model, True),
             "first_new_ids": [row["example_id"] for row in verified["train_rows"][682:688]],
             "new_training_forwards": 0, "new_optimizer_updates": 0}
    durable_json(Path(directory) / "resume-verification.json", proof)
    return proof


def validate_tail(model, rows, config, directory, stop_callback=None, validate_fn=None):
    from .train import validate
    if (len(rows) != 114 or sum(row["actions"] for row in rows) != 510
            or any(row["split"] != "validation" for row in rows)):
        raise ValueError("Tail validation requires the original114 examples and510 actions")
    before = _fingerprints(model)
    report = (validate_fn or validate)(model, rows, config, directory=directory, epoch=1,
                                      stop_callback=stop_callback)
    after = _fingerprints(model)
    if before != after:
        raise ValueError("Validation changed learned weights")
    if report is None:
        return None
    if (report["examples"], report["actions"]) != (114, 510):
        raise ValueError("Validation did not finish the original complete split")
    degrees = {"phase": "validation", "epoch": 1, "update": 99,
               "moving_joint_mae_degrees": math.degrees(report["active_motor_mae_radians"]),
               "all_joint_mae_degrees": math.degrees(report["motor_mae_radians"]),
               "examples": 114, "actions": 510, "target": "recorded_correct_relative_movement_commands",
               "parent_moving_joint_mae_degrees": 22.31986249027527,
               "zero_movement_moving_joint_mae_degrees": 22.577319587628864,
               "learned_weights_unchanged": True, "metrics": report}
    durable_json(Path(directory) / "validation-summary.json", {**degrees, "learned_weights_before": before,
                                                              "learned_weights_after": after})
    return degrees


def _append_measurement(directory, row):
    row = {"at_utc": now(), **row}
    with (Path(directory) / "degree-metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    value = row["moving_joint_mae_degrees"]
    text = f"{value:.2f} degrees" if value is not None else "no moving-target measurement"
    coverage = (f"; {row['measured_examples']} newly measured examples, "
                f"{row['unavailable_examples']} older pending examples unavailable") if row["phase"] == "train" else "; 114 validation examples"
    print(f"Update {row['update']} {row['phase']}: average moving-joint prediction error {text}{coverage}", flush=True)


def run_training(verified, directory, control):
    from .checkpoint import load_partial_checkpoint, save_partial_checkpoint
    from .train import require_gpu
    require_gpu()
    config, metadata = verified["config"], verified["metadata"]
    source = metadata["base_model"]
    model, processor, optimizer, previous = load_partial_checkpoint(
        verified["checkpoint"], config, source, metadata["dataset_manifest_sha256"], verified["encoded"]["identity"],
        [row["example_id"] for row in verified["train_rows"]])
    record_restoration(model, optimizer, previous, verified, directory)
    cursor, updates = copy.deepcopy(previous["cursor"]), previous["optimizer_updates"]
    selection = previous.get("selection")

    def stop_now(current_cursor, current_updates):
        def save(attempt):
            update_progress(directory, state="saving_stop", optimizer_updates=current_updates,
                            cursor=current_cursor, pending_microbatches=current_cursor["pending_microbatches"])
            destination = Path(directory) / f"stop-{time.time_ns()}-{attempt:03d}"
            selected = ({**selection, "best_checkpoint_path": str(destination.resolve())}
                        if selection is not None else None)
            return save_partial_checkpoint(destination,
                model, processor, optimizer, config, source, metadata["dataset_manifest_sha256"],
                verified["encoded"]["identity"], current_cursor, current_updates, selected)
        stopped = control.save_if_requested(save, lambda **fields: update_progress(directory, **fields))
        if stopped:
            update_progress(directory, state="saved_and_stopped", optimizer_updates=current_updates,
                            cursor=current_cursor, pending_microbatches=current_cursor["pending_microbatches"],
                            stop_checkpoint=read_json(Path(directory) / "save-stop-ack.json")["checkpoint"])
        return stopped

    tail = train_tail(model, optimizer, verified["train_rows"], cursor, config,
                      on_metric=lambda row: _append_measurement(directory, row),
                      on_progress=lambda **fields: update_progress(directory, **fields), should_stop=stop_now)
    cursor, updates = tail["cursor"], tail["updates"]
    if tail["stopped"] or stop_now(cursor, updates):
        return {"status": "USER_SAVE_STOP_BEFORE_FIRST_EPOCH_SCOPE_COMPLETE", **tail}
    validation = validate_tail(model, verified["rows"], config, directory,
                               stop_callback=lambda: stop_now(cursor, updates))
    if validation is None:
        return {"status": "USER_SAVE_STOP_DURING_VALIDATION", **tail}
    _append_measurement(directory, validation)
    # Validation is complete. The future-resumable save points to the next epoch,
    # but no epoch-two forward is authorized by this entrypoint.
    next_order = list(verified["all_train_rows"])
    random.Random(config["seed"] + 1).shuffle(next_order)
    cursor = _cursor(next_order, 0, epoch=1)
    selection = {"best_validation_loss": validation["metrics"]["loss"],
                 "best_checkpoint_path": None}
    update_progress(directory, state="saving_first_epoch_boundary", optimizer_updates=updates,
                    completed_epochs=1, cursor=cursor, pending_microbatches=0)
    request_save_stop(directory)
    if not stop_now(cursor, updates):
        raise RuntimeError("Planned first-epoch boundary was not saved and acknowledged")
    saved = read_json(Path(directory) / "save-stop-ack.json")["checkpoint"]
    result = {"status": "FIRST_EPOCH_COMPLETE_SAVED_AND_STOPPED", "at_utc": now(),
              "stop_reason": "authorized_first_epoch_boundary", "optimizer_updates": updates,
              "new_optimizer_updates": 14, "new_training_examples": tail["new_training_examples"],
              "validation_examples": 114, "validation_actions": 510, "epoch2_training_forwards": 0,
              "final_test_forwards": 0, "cursor": cursor, "checkpoint": saved,
              "validation": validation, "full_five_epoch_training_finished": False}
    for path, digest in verified["protected_hashes"].items():
        if sha256(path) != digest:
            raise ValueError(f"Protected original input changed during training: {path}")
    result["protected_original_files_unchanged"] = True
    durable_json(Path(directory) / "result.json", result)
    update_progress(directory, state="first_epoch_complete_saved_and_stopped", optimizer_updates=updates,
                    completed_epochs=1, cursor=cursor, checkpoint_path=saved["path"], pending_microbatches=0,
                    moving_joint_mae_degrees=validation["moving_joint_mae_degrees"], test_split_used=False)
    return result


def worker(receipt_path, receipt_sha256, launch_control):
    # Acknowledge the physical child before the expensive original-base rehash.
    # The pinned full verification still precedes lock acquisition and Torch.
    from .train import read_config
    receipt = read_json(_checked({"path": str(receipt_path), "sha256": receipt_sha256}))
    if receipt.get("status") != "ROOT_READY_PHASE1_FIRST_EPOCH_TAIL":
        raise ValueError("The worker requires the new explicit continuation receipt")
    metadata = read_json(_path(receipt["verify_inputs"]["checkpoint"]) / "checkpoint.partial.json")
    config = read_config(metadata["config"]["source_config"])
    instance = learner_handshake(launch_control, receipt["run_id"], config)
    verified = verify_receipt(receipt_path, receipt_sha256)
    config, directory = verified["config"], Path(verified["run_directory"])
    with exclusive_training_lock(config, directory.name):
        directory.mkdir(exist_ok=False)
        control = RunControl(directory, instance_id=instance)
        durable_json(directory / "run-config.json", config)
        durable_json(directory / "launch-receipt.json", verified["receipt"])
        update_progress(directory, state="restoring_original85", pid=os.getpid(), run_id=directory.name,
                        optimizer_updates=85, pending_microbatches=2, training_examples_done=682)
        try:
            result = run_training(verified, directory, control)
        except BaseException as error:
            update_progress(directory, state="failed", error_type=type(error).__name__, error=str(error))
            raise
        durable_json(directory / "worker-completion.json", {"at_utc": now(), "status": result["status"],
                                                            "identity": control.identity})
    return result


def launch(receipt_path, receipt_sha256):
    from .performance import physical_worker_command
    verified = verify_receipt(receipt_path, receipt_sha256)
    config, directory = verified["config"], Path(verified["run_directory"])
    run_id, runs = directory.name, directory.parent
    if directory.exists():
        raise FileExistsError("The training output already exists; no second launch is allowed")
    control_dir = runs / (run_id + ".launch-control")
    control_dir.mkdir(exist_ok=False)
    settings = {"run_id": run_id, "instance_id": uuid.uuid4().hex,
                "config_sha256": config["source_config_sha256"]}
    durable_json(control_dir / "launch-settings.json", settings)
    arguments = ["-u", "-m", "src.pretraining.resume_phase1_tail", "worker", "--receipt", str(_path(receipt_path)),
                 "--receipt-sha256", receipt_sha256, "--launch-control", str(control_dir)]
    command, environment = physical_worker_command(arguments, config["project_root"])
    environment["TRITON_CACHE_DIR"] = str(ROOT / "data/pretraining/speed-cache/triton")
    stdout_path, stderr_path = runs / (run_id + ".stdout.log"), runs / (run_id + ".stderr.log")
    with stdout_path.open("x", encoding="utf-8") as stdout, stderr_path.open("x", encoding="utf-8") as stderr:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=stdout, stderr=stderr,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    receipt = {"status": "starting", "run_id": run_id, "run_directory": str(directory),
               "pid": process.pid, "native_creation": native_creation(process.pid, getattr(process, "_handle", None)),
               "instance_id": settings["instance_id"], "stdout": str(stdout_path), "stderr": str(stderr_path),
               "authority_receipt": str(_path(receipt_path)), "authority_receipt_sha256": receipt_sha256}
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and process.poll() is None:
        identity_path = control_dir / "learner-identity.json"
        if identity_path.exists():
            identity = read_json(identity_path)
            expected = {key: receipt[key] for key in ("pid", "native_creation", "run_id", "instance_id")}
            if identity != expected:
                receipt["status"] = "identity_rejected"
                break
            durable_json(control_dir / "parent-accepted.json", identity)
            receipt["status"] = "learner_identity_verified"
            break
        time.sleep(.02)
    durable_json(runs / (run_id + ".launch.json"), receipt)
    if receipt["status"] != "learner_identity_verified":
        raise RuntimeError(f"The one launch was not verified; inspect its receipt without relaunching: {receipt}")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "launch", "worker"))
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--launch-control")
    args = parser.parse_args(argv)
    if args.command == "verify":
        value = verify_receipt(args.receipt, args.receipt_sha256)
        result = {"status": "PASS_READ_ONLY_TAIL_INPUTS", "run_directory": value["run_directory"],
                  "protected_files": len(value["protected_hashes"]), "new_training_examples": 106,
                  "new_optimizer_updates": 14, "validation_examples": 114, "validation_actions": 510}
    elif args.command == "launch":
        result = launch(args.receipt, args.receipt_sha256)
    else:
        if not args.launch_control:
            parser.error("worker requires the physical launch control handshake")
        result = worker(args.receipt, args.receipt_sha256, args.launch_control)
        result = {"status": result["status"], "optimizer_updates": result.get("optimizer_updates", result.get("updates")),
                  "moving_joint_mae_degrees": result.get("validation", {}).get("moving_joint_mae_degrees"),
                  "new_training_examples": result.get("new_training_examples"),
                  "checkpoint": result.get("checkpoint", {}).get("path")}
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
