"""Run exactly the authorized second Phase1 epoch from the accepted99-update save."""
from __future__ import annotations

import argparse
import copy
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
from .evaluate import _checkpoint_header
from .resume_phase1_tail import (DegreeAccumulator, _fingerprints, state_digest,
                                PARENT_RELATIVE as ORIGINAL85_RELATIVE,
                                PARENT_MANIFEST as ORIGINAL85_MANIFEST)
from .train import (learner_sources, now, read_json, sha256, update_progress,
                    exclusive_training_lock)
from .validate_snapshot import verify_inputs, confirm_learner_exit


ROOT = Path(__file__).resolve().parents[2]
PARENT_RELATIVE = "data/pretraining/runs/stage1-resume85-20261115-01/stop-1794783007948318600-000"
PARENT_MANIFEST = "970cb556b29dea9616d5992c53644089bd9ea4837a41b660c7e14bcb72c11e44"
FIRST_PASS_SOURCE = "03a3d0c473722968e14eb10a53b52bef2e98fb7cee12fdaae1fadb5bbf37419f"
VERIFY_KEYS = {"checkpoint", "manifest_sha256", "encoded_manifest", "encoded_manifest_sha256",
               "stop_verification", "stop_verification_sha256"}
PARENT_ARTIFACTS = {"result.json", "control.json", "save-stop-request.json", "save-stop-ack.json",
                    "latest-stopped-checkpoint.json", "worker-completion.json", "validation-summary.json",
                    "degree-metrics.jsonl"}
INITIAL_UPDATES, FINAL_UPDATES, TRAIN_EXAMPLES = 99, 198, 788


def _path(value):
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def _checked(ref):
    path = _path(ref["path"])
    if sha256(path) != ref["sha256"]:
        raise ValueError(f"Pinned file changed: {path}")
    return path


def verify_parent(receipt, baseline, hashes):
    """Check the accepted99 parent and its independently accepted save/exit chain."""
    parent = receipt["parent_checkpoint"]
    checkpoint = _path(parent["path"])
    if checkpoint != (ROOT / PARENT_RELATIVE).resolve() or parent["manifest_sha256"] != PARENT_MANIFEST:
        raise ValueError("The new epoch requires the exact accepted99-update checkpoint")
    metadata = _checkpoint_header(checkpoint, PARENT_MANIFEST)
    original = baseline["metadata"]
    for key in ("config", "base_model", "dataset_manifest_sha256", "encoded_identity", "learner_source_hashes"):
        if metadata[key] != original[key]:
            raise ValueError(f"Parent99 changed the original Phase1 {key}")
    partial = read_json(checkpoint / "partial-state.json")
    cursor = partial["cursor"]
    if (metadata["optimizer_updates"], metadata["completed_epochs"], cursor["epoch_index_zero_based"],
            cursor["next_index"], cursor["pending_microbatches"], cursor["accumulation_divisor"],
            cursor["accumulated_loss"], cursor["phase"], cursor.get("training_finished", False)) != (99, 1, 1, 0, 0, 8, 0.0, "train", False):
        raise ValueError("The accepted99 parent is not the clean second-epoch start")
    acceptance_path, audit_path, exit_path = [_checked(receipt[key]) for key in
                                             ("parent_acceptance", "parent_audit", "parent_exit")]
    for key, path in (("parent_acceptance", acceptance_path), ("parent_audit", audit_path), ("parent_exit", exit_path)):
        hashes[str(path)] = receipt[key]["sha256"]
    acceptance, audit, exited = read_json(acceptance_path), read_json(audit_path), read_json(exit_path)
    evidence = acceptance["actual_evidence"]
    evidence_path = Path(evidence["path"])
    evidence_path = (evidence_path if evidence_path.is_absolute() else acceptance_path.parent / evidence_path).resolve()
    if (acceptance["status"] != "FINAL_ACCEPT_BOUNDED_EXECUTION_SAVING_AND_PRESERVATION"
            or evidence_path != audit_path or evidence["sha256"] != receipt["parent_audit"]["sha256"]
            or acceptance["source_sha256"] != FIRST_PASS_SOURCE
            or (acceptance["new_training_examples"], acceptance["new_updates"], acceptance["final_updates"],
                acceptance["validation_examples"], acceptance["validation_actions"], acceptance["exit_code"]) != (106, 14, 99, 114, 510, 0)
            or acceptance["training_lock_free"] is not True):
        raise ValueError("Parent99 lacks the accepted complete first-pass execution evidence")
    if (audit["status"] != "PASS_ACTUAL_BOUNDED_FIRST_EPOCH_COMPLETION_AND_PRESERVATION"
            or audit["checkpoint_manifest_sha256"] != PARENT_MANIFEST
            or not audit["checks"] or any(value is not True for value in audit["checks"].values())
            or audit["global_lock_free"] is not True):
        raise ValueError("The independent parent99 completion audit did not pass")
    run = checkpoint.parent
    if not PARENT_ARTIFACTS.issubset(receipt["parent_artifacts"]):
        raise ValueError("The new receipt must pin the complete parent99 save/exit records")
    for name, digest in receipt["parent_artifacts"].items():
        path = Path(name)
        if path.is_absolute() or len(path.parts) != 1:
            raise ValueError("A parent artifact must be a file in its original run directory")
        path = _checked({"path": str(run / path), "sha256": digest})
        if name in audit["artifact_hashes"] and audit["artifact_hashes"][name] != digest:
            raise ValueError("A parent record differs from its independent completion audit")
        hashes[str(path)] = digest
    records = {name: read_json(run / name) for name in PARENT_ARTIFACTS if name.endswith(".json")}
    result, identity = records["result.json"], records["control.json"]
    request, ack = records["save-stop-request.json"], records["save-stop-ack.json"]
    pointer, completion = records["latest-stopped-checkpoint.json"], records["worker-completion.json"]
    expected_saved = {"path": str(checkpoint), "manifest_sha256": PARENT_MANIFEST,
                      "optimizer_updates": 99, "cursor": cursor, "verified": True}
    if (Path(identity["run_directory"]).resolve() != run or identity["run_id"] != run.name
            or request.get("identity") != identity or request.get("command") != "save-stop"
            or ack.get("identity") != identity or ack.get("status") != "saved_and_stopped"
            or ack["checkpoint"] != expected_saved or pointer != expected_saved
            or completion["identity"] != identity or completion["status"] != result["status"]
            or result["status"] != "FIRST_EPOCH_COMPLETE_SAVED_AND_STOPPED"
            or result["checkpoint"] != expected_saved or result["cursor"] != cursor
            or acceptance["checkpoint"] != expected_saved or acceptance["result_sha256"] != hashes[str(run / "result.json")]
            or (result["optimizer_updates"], result["new_training_examples"], result["new_optimizer_updates"],
                result["validation_examples"], result["validation_actions"], result["epoch2_training_forwards"],
                result["final_test_forwards"]) != (99, 106, 14, 114, 510, 0, 0)):
        raise ValueError("Parent99 result, control, request, ACK, pointer and completion do not agree")
    if (exited != audit["physical_exit"] or exited["status"] != "OBSERVED_EXACT_WORKER_EXIT"
            or exited["exit_code"] != 0
            or any(exited[key] != identity[key] for key in ("pid", "native_creation", "instance_id"))
            or any(audit["identity"][key] != identity[key] for key in ("pid", "native_creation", "instance_id", "run_id"))):
        raise ValueError("Parent99 does not have matching physical-worker exit evidence")
    confirm_learner_exit(identity)
    selection = metadata["selection"]
    if (selection["best_validation_loss"] != result["validation"]["metrics"]["loss"]
            or Path(selection["best_checkpoint_path"]).resolve() != checkpoint
            or result["validation"]["moving_joint_mae_degrees"] != 22.242568267254054):
        raise ValueError("Parent99 validation or best-checkpoint selection changed")
    for path in sorted(checkpoint.rglob("*")):
        if path.is_file():
            hashes[str(path)] = sha256(path)
    return metadata, cursor


def verify_receipt(receipt_path, receipt_sha256):
    """Read-only original-data and accepted99-parent checks; no Torch/model work."""
    receipt_path = _checked({"path": str(receipt_path), "sha256": receipt_sha256})
    receipt = read_json(receipt_path)
    if receipt.get("schema_version") != 1 or receipt.get("status") != "ROOT_READY_PHASE1_EPOCH2":
        raise ValueError("A new explicit second-epoch receipt is required")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", receipt["run_id"]):
        raise ValueError("The new run ID must be a simple directory name")
    kwargs = receipt["verify_inputs"]
    if (set(kwargs) != VERIFY_KEYS or kwargs["manifest_sha256"] != ORIGINAL85_MANIFEST
            or _path(kwargs["checkpoint"]) != (ROOT / ORIGINAL85_RELATIVE).resolve()):
        raise ValueError("Unchanged source/data verification requires the original85 snapshot")
    required = {f"src/pretraining/{name}" for name in learner_sources()}
    required |= {"src/pretraining/validate_snapshot.py", "src/pretraining/evaluate.py",
                 "src/pretraining/resume_phase1_tail.py", "src/pretraining/resume_phase1_epoch.py"}
    if (not required.issubset(receipt["source_hashes"])
            or receipt["source_hashes"]["src/pretraining/resume_phase1_tail.py"] != FIRST_PASS_SOURCE):
        raise ValueError("Every original and new dependency must be pinned, including the frozen degree helper")
    hashes = {str(receipt_path): receipt_sha256}
    for name, digest in receipt["source_hashes"].items():
        path = _checked({"path": name, "sha256": digest})
        hashes[str(path)] = digest
    authority = _checked(receipt["authority"])
    hashes[str(authority)] = receipt["authority"]["sha256"]
    checked_kwargs = {key: str(_path(value)) if key in {"checkpoint", "encoded_manifest", "stop_verification"}
                      else value for key, value in kwargs.items()}
    baseline = verify_inputs(**checked_kwargs)
    hashes.update(baseline["input_hashes"])
    original = _path(kwargs["checkpoint"])
    hashes.update({str(original / name): digest for name, digest in baseline["checkpoint_inventory"].items()})
    metadata, cursor = verify_parent(receipt, baseline, hashes)
    encoded = read_json(checked_kwargs["encoded_manifest"])
    train_rows = [row for row in encoded["rows"] if row["split"] == "train"]
    ordered = list(train_rows)
    random.Random(baseline["config"]["seed"] + 1).shuffle(ordered)
    validate_cursor(cursor, [row["example_id"] for row in ordered], 8)
    _validate_updates(cursor, 99, 8)
    if len(ordered) != 788 or ordered[0]["example_id"] != "phase1-large-v1-single-559":
        raise ValueError("The accepted seed43 training order changed")
    for row in ordered + baseline["rows"]:
        path = _checked({"path": row["path"], "sha256": row["encoded_sha256"]})
        sidecar = path.with_suffix(".json")
        if read_json(sidecar) != row:
            raise ValueError(f"Encoded sidecar differs from the pinned row: {sidecar}")
        hashes[str(path)], hashes[str(sidecar)] = row["encoded_sha256"], sha256(sidecar)
    directory = (Path(baseline["config"]["runs_directory"]) / receipt["run_id"]).resolve()
    if receipt.get("run_directory") and _path(receipt["run_directory"]) != directory:
        raise ValueError("The new run directory differs from its run ID")
    return {**baseline, "metadata": metadata, "receipt": receipt, "receipt_path": str(receipt_path),
            "receipt_sha256": receipt_sha256, "checkpoint": str(_path(receipt["parent_checkpoint"]["path"])),
            "cursor": cursor, "encoded": encoded, "train_rows": ordered, "all_train_rows": train_rows,
            "protected_hashes": hashes, "run_directory": str(directory)}


def _cursor(order, index, pending=0, loss=0.0, epoch=1, phase="train"):
    return {"phase": phase, "epoch_index_zero_based": epoch, "next_index": index,
            "ordered_example_ids": [row["example_id"] for row in order], "pending_microbatches": pending,
            "accumulation_divisor": min(8, len(order) - (index - pending)), "accumulated_loss": loss}


def train_epoch(model, optimizer, rows, cursor, config, *, forward_fn=None, read_fn=None,
                clip_fn=None, on_metric=None, on_progress=None, should_stop=None):
    """Exactly788 already prepared training traces, with the original learning rules."""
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
            config["gradient_accumulation_steps"]) != (788, 1, 0, 0, 8):
        raise ValueError("Epoch two requires the exact accepted99 clean cursor")
    if any(row["split"] != "train" for row in rows):
        raise ValueError("Only original training rows may enter epoch two")
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError("The clean99-update parent must have no pending gradients")
    updates, completed = INITIAL_UPDATES, 0
    degrees = DegreeAccumulator()
    model.train()
    for index, row in enumerate(rows):
        if should_stop(cursor, updates):
            return {"stopped": True, "cursor": cursor, "updates": updates, "new_training_examples": completed}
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
            on_metric({"phase": "train", "epoch": 2, "update": updates,
                       "loss": cursor["accumulated_loss"], "gradient_norm": float(norm), **degrees.report()})
            degrees = DegreeAccumulator()
            cursor = _cursor(rows, index + 1, phase="await_validation" if index + 1 == TRAIN_EXAMPLES else "train")
            on_progress(state="update_complete", optimizer_updates=updates,
                        training_examples_done=index + 1, pending_microbatches=0, cursor=cursor)
    if (completed, updates, cursor["pending_microbatches"]) != (788, 198, 0):
        raise ValueError("The authorized second epoch did not finish exactly")
    return {"stopped": False, "cursor": cursor, "updates": updates, "new_training_examples": completed}


def record_restoration99(model, optimizer, previous, verified, directory):
    """Record actual parent99 tensor, optimizer and random-state equality before learning."""
    import torch
    from .checkpoint import _assert_equal, _cpu_copy
    checkpoint = Path(verified["checkpoint"])
    state = torch.load(checkpoint / "training-state.pt", map_location="cpu", weights_only=True)
    weights = torch.load(checkpoint / "live-trainable-weights.pt", map_location="cpu", weights_only=True)
    pending = torch.load(checkpoint / "pending-gradients.pt", map_location="cpu", weights_only=True)
    learned = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if (pending or any(parameter.grad is not None for parameter in learned.values()) or len(learned) != 377
            or previous.get("restoration_verified") is not True or previous["optimizer_updates"] != 99
            or previous["cursor"] != verified["cursor"]):
        raise ValueError("Actual parent99 restoration did not recover its clean exact state")
    _assert_equal(weights, {name: _cpu_copy(value) for name, value in learned.items()}, "actual restored99 weights")
    actual_optimizer = _cpu_copy(optimizer.state_dict())
    _assert_equal(state["optimizer"], actual_optimizer, "actual restored99 optimizer")
    _assert_equal(state["torch_rng"], torch.get_rng_state(), "actual restored99 CPU random state")
    _assert_equal(state["cuda_rng"], torch.cuda.get_rng_state_all(), "actual restored99 CUDA random state")
    _assert_equal(state["python_rng"], random.getstate(), "actual restored99 Python random state")
    proof = {"status": "PASS_EXACT_ACCEPTED99_STATE_RESTORED", "at_utc": now(),
             "parent": str(checkpoint), "parent_manifest_sha256": PARENT_MANIFEST,
             "optimizer_updates": 99, "cursor": previous["cursor"], "all377_weights_exact": True,
             "pending_gradients_empty": True, "optimizer_exact": True, "cpu_rng_exact": True,
             "cuda_rng_exact": True, "python_rng_exact": True,
             "optimizer_state_sha256": state_digest(actual_optimizer),
             "cpu_rng_sha256": state_digest(torch.get_rng_state()),
             "cuda_rng_sha256": state_digest(torch.cuda.get_rng_state_all()),
             "python_rng_sha256": state_digest(random.getstate()), "learned_weights": _fingerprints(model),
             "pending_gradients": {}, "first_new_ids": [row["example_id"] for row in verified["train_rows"][:8]],
             "new_training_forwards": 0, "new_optimizer_updates": 0}
    durable_json(Path(directory) / "resume-verification.json", proof)
    return proof


def validate_epoch(model, rows, config, directory, stop_callback=None, validate_fn=None):
    from .train import validate
    if (len(rows) != 114 or sum(row["actions"] for row in rows) != 510
            or any(row["split"] != "validation" for row in rows)):
        raise ValueError("Epoch-two validation requires the original114 examples and510 actions")
    before = _fingerprints(model)
    report = (validate_fn or validate)(model, rows, config, directory=directory, epoch=2, stop_callback=stop_callback)
    after = _fingerprints(model)
    if before != after:
        raise ValueError("Validation changed learned weights")
    if report is None:
        return None
    if (report["examples"], report["actions"]) != (114, 510):
        raise ValueError("Validation did not finish the original complete split")
    degrees = {"phase": "validation", "epoch": 2, "update": 198,
               "moving_joint_mae_degrees": math.degrees(report["active_motor_mae_radians"]),
               "all_joint_mae_degrees": math.degrees(report["motor_mae_radians"]), "examples": 114, "actions": 510,
               "target": "recorded_correct_relative_movement_commands",
               "parent_moving_joint_mae_degrees": 22.242568267254054,
               "zero_movement_moving_joint_mae_degrees": 22.577319587628864,
               "learned_weights_unchanged": True, "metrics": report}
    durable_json(Path(directory) / "validation-summary.json", {**degrees, "learned_weights_before": before,
                                                              "learned_weights_after": after})
    return degrees


def _append_measurement(directory, row):
    with (Path(directory) / "degree-metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"at_utc": now(), **row}, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    value = row["moving_joint_mae_degrees"]
    text = f"{value:.2f} degrees" if value is not None else "no moving-target measurement"
    coverage = f"; {row['measured_examples']} examples fully measured" if row["phase"] == "train" else "; 114 validation examples"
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
    record_restoration99(model, optimizer, previous, verified, directory)
    cursor, updates = copy.deepcopy(previous["cursor"]), previous["optimizer_updates"]
    selection = copy.deepcopy(previous["selection"])
    choose_new_checkpoint = False

    def stop_now(current_cursor, current_updates):
        def save(attempt):
            update_progress(directory, state="saving_stop", optimizer_updates=current_updates,
                            cursor=current_cursor, pending_microbatches=current_cursor["pending_microbatches"])
            destination = Path(directory) / f"stop-{time.time_ns()}-{attempt:03d}"
            selected = ({**selection, "best_checkpoint_path": str(destination.resolve())}
                        if choose_new_checkpoint else copy.deepcopy(selection))
            return save_partial_checkpoint(destination, model, processor, optimizer, config, source,
                metadata["dataset_manifest_sha256"], verified["encoded"]["identity"], current_cursor,
                current_updates, selected)
        stopped = control.save_if_requested(save, lambda **fields: update_progress(directory, **fields))
        if stopped:
            update_progress(directory, state="saved_and_stopped", optimizer_updates=current_updates,
                            cursor=current_cursor, pending_microbatches=current_cursor["pending_microbatches"],
                            stop_checkpoint=read_json(Path(directory) / "save-stop-ack.json")["checkpoint"])
        return stopped

    epoch = train_epoch(model, optimizer, verified["train_rows"], cursor, config,
                        on_metric=lambda row: _append_measurement(directory, row),
                        on_progress=lambda **fields: update_progress(directory, **fields), should_stop=stop_now)
    cursor, updates = epoch["cursor"], epoch["updates"]
    if epoch["stopped"] or stop_now(cursor, updates):
        return {"status": "USER_SAVE_STOP_BEFORE_SECOND_EPOCH_SCOPE_COMPLETE", **epoch}
    validation = validate_epoch(model, verified["rows"], config, directory,
                                stop_callback=lambda: stop_now(cursor, updates))
    if validation is None:
        return {"status": "USER_SAVE_STOP_DURING_SECOND_EPOCH_VALIDATION", **epoch}
    _append_measurement(directory, validation)
    # The committed full validation permits advancing the future-resume cursor.
    next_order = list(verified["all_train_rows"])
    random.Random(config["seed"] + 2).shuffle(next_order)
    cursor = _cursor(next_order, 0, epoch=2)
    choose_new_checkpoint = validation["metrics"]["loss"] < selection["best_validation_loss"]
    if choose_new_checkpoint:
        selection = {"best_validation_loss": validation["metrics"]["loss"], "best_checkpoint_path": None}
    update_progress(directory, state="saving_second_epoch_boundary", optimizer_updates=updates,
                    completed_epochs=2, cursor=cursor, pending_microbatches=0)
    request_save_stop(directory)
    if not stop_now(cursor, updates):
        raise RuntimeError("Planned second-epoch boundary was not saved and acknowledged")
    saved = read_json(Path(directory) / "save-stop-ack.json")["checkpoint"]
    result = {"status": "SECOND_EPOCH_COMPLETE_SAVED_AND_STOPPED", "at_utc": now(),
              "stop_reason": "authorized_second_epoch_boundary", "optimizer_updates": updates,
              "new_optimizer_updates": 99, "new_training_examples": epoch["new_training_examples"],
              "validation_examples": 114, "validation_actions": 510, "epoch3_training_forwards": 0,
              "final_test_forwards": 0, "cursor": cursor, "checkpoint": saved, "validation": validation,
              "new_checkpoint_selected_as_best": choose_new_checkpoint, "full_five_epoch_training_finished": False}
    for path, digest in verified["protected_hashes"].items():
        if sha256(path) != digest:
            raise ValueError(f"Protected earlier input changed during training: {path}")
    result["protected_original_files_unchanged"] = True
    durable_json(Path(directory) / "result.json", result)
    update_progress(directory, state="second_epoch_complete_saved_and_stopped", optimizer_updates=updates,
                    completed_epochs=2, cursor=cursor, checkpoint_path=saved["path"], pending_microbatches=0,
                    moving_joint_mae_degrees=validation["moving_joint_mae_degrees"], test_split_used=False)
    return result


def worker(receipt_path, receipt_sha256, launch_control):
    from .train import read_config
    receipt = read_json(_checked({"path": str(receipt_path), "sha256": receipt_sha256}))
    if receipt.get("status") != "ROOT_READY_PHASE1_EPOCH2":
        raise ValueError("The worker requires the new explicit second-epoch receipt")
    metadata = read_json(_path(receipt["parent_checkpoint"]["path"]) / "checkpoint.partial.json")
    config = read_config(metadata["config"]["source_config"])
    instance = learner_handshake(launch_control, receipt["run_id"], config)
    verified = verify_receipt(receipt_path, receipt_sha256)
    config, directory = verified["config"], Path(verified["run_directory"])
    with exclusive_training_lock(config, directory.name):
        directory.mkdir(exist_ok=False)
        control = RunControl(directory, instance_id=instance)
        durable_json(directory / "run-config.json", config)
        durable_json(directory / "launch-receipt.json", verified["receipt"])
        update_progress(directory, state="restoring_accepted99", pid=os.getpid(), run_id=directory.name,
                        optimizer_updates=99, pending_microbatches=0, training_examples_done=0, completed_epochs=1)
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
    settings = {"run_id": run_id, "instance_id": uuid.uuid4().hex, "config_sha256": config["source_config_sha256"]}
    durable_json(control_dir / "launch-settings.json", settings)
    arguments = ["-u", "-m", "src.pretraining.resume_phase1_epoch", "worker", "--receipt", str(_path(receipt_path)),
                 "--receipt-sha256", receipt_sha256, "--launch-control", str(control_dir)]
    command, environment = physical_worker_command(arguments, config["project_root"])
    environment["TRITON_CACHE_DIR"] = str(ROOT / "data/pretraining/speed-cache/triton")
    stdout_path, stderr_path = runs / (run_id + ".stdout.log"), runs / (run_id + ".stderr.log")
    with stdout_path.open("x", encoding="utf-8") as stdout, stderr_path.open("x", encoding="utf-8") as stderr:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=stdout, stderr=stderr,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    receipt = {"status": "starting", "run_id": run_id, "run_directory": str(directory), "pid": process.pid,
               "native_creation": native_creation(process.pid, getattr(process, "_handle", None)),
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
        raise RuntimeError(f"The one launch was not verified; inspect without relaunching: {receipt}")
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
        result = {"status": "PASS_READ_ONLY_SECOND_EPOCH_INPUTS", "run_directory": value["run_directory"],
                  "protected_files": len(value["protected_hashes"]), "new_training_examples": 788,
                  "new_optimizer_updates": 99, "validation_examples": 114, "validation_actions": 510}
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
