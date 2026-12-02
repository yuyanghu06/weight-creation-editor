"""Forward-only validation of a saved cumulative Astra model on original Phase2 inputs.

No optimizer, generation, simulator client or robot is started. Model imports
remain inside execution, after configuration and immutable input verification.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time


def _read(path):
    return json.loads(Path(path).read_bytes())


def _hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _ref(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": _hash(path)}


def _resolve(root, path):
    path = Path(path)
    return (path if path.is_absolute() else Path(root) / path).resolve()


def _checked(root, reference, inventory):
    path = _resolve(root, reference["path"])
    if not reference.get("sha256") or _hash(path) != reference["sha256"]:
        raise ValueError("A pinned validation input changed: " + str(path))
    inventory[str(path)] = reference["sha256"]
    return path


def _write(path, value):
    from src.astra_loop.history.run_logs import write_new_json
    return write_new_json(path, value)


def validation_rows(encoded):
    """Select the complete original validation split, never a chosen subset."""
    rows = [deepcopy(row) for row in encoded["rows"] if row["split"] == "validation"]
    if (len(rows) != 12 or len({row["window_id"] for row in rows}) != 12
            or sum(row["actions"] for row in rows) != 38
            or sum(row["text_tokens"] for row in rows) != 1597):
        raise ValueError("Expected all12 Phase2 validation windows/38 actions/1597 explanation tokens")
    return rows


def verify_inputs(config_path, output, *, selection_verifier=None):
    """Verify saved weights and inputs without importing Torch or a model."""
    from src.astra_loop.history import RUN1_SOURCE_ROOT
    from src.astra_loop.history.checkpoint_runtime import verify_selection
    config_path = Path(config_path).resolve()
    config = _read(config_path)
    if config.get("schema_version") != 1 or config.get("kind") != "phase2-final-astra-validation":
        raise ValueError("Expected an evaluation-only final Astra validation configuration")
    root = Path(config["project_root"]).resolve()
    inventory = {str(config_path): _hash(config_path)}
    source_path = _checked(root, config["source_goal_config_ref"], inventory)
    source = _read(source_path)
    source["project_root"] = str(root)
    for path, digest in {**source.get("source_hashes", {}), **config.get("source_hashes", {})}.items():
        live = _resolve(root, path)
        if live.is_relative_to(root):
            archived = RUN1_SOURCE_ROOT / live.relative_to(root)
            if archived.is_file() and _hash(archived) == digest:
                path = archived
        _checked(root, {"path": path, "sha256": digest}, inventory)
    checked = (selection_verifier or verify_selection)(source)
    training = checked["metadata"]["config"]
    encoded_path = _checked(root, source["encoded_manifest"], inventory)
    encoded = _read(encoded_path)
    rows = validation_rows(encoded)
    for row in rows:
        _checked(root, {"path": row["path"], "sha256": row["encoded_sha256"]}, inventory)
    final_path = _checked(root, config["final_weight_version_ref"], inventory)
    manifest = _read(final_path)
    validate_overlay_manifest(manifest, None, checked["checkpoint"])
    for tensor in manifest["tensors"]:
        _checked(root, tensor["blob_ref"], inventory)
    baseline_path = _checked(root, config["baseline_validation_ref"], inventory)
    baseline = _read(baseline_path)
    if ((baseline.get("phase"), baseline.get("epoch"), baseline.get("update")) != ("validation", 7, 35)
            or baseline.get("learned_weights_unchanged") is not True):
        raise ValueError("Compare the accepted original epoch7/update35 validation")
    validate_metrics(baseline["metrics"])
    output = Path(output).resolve()
    parent = _resolve(root, config["allowed_output_parent"])
    protected = [root / name for name in ("src", "data", "config", ".git", ".agents")]
    protected += [Path(training[name]).resolve() for name in
                  ("prepared_directory", "encoding_cache", "model_cache", "runs_directory")]
    protected += [Path(checked["checkpoint"]["path"]), source_path.parent, config_path.parent]
    if output.parent != parent or any(output == item or output.is_relative_to(item) for item in protected):
        raise ValueError("Use a fresh child of the approved log folder outside protected inputs")
    if output.exists():
        raise FileExistsError("Validation output exists; it cannot be overwritten or replayed")
    checkpoint = Path(checked["checkpoint"]["path"])
    manifest_path = _checked(root, {"path": str(checkpoint / "stage2-manifest.json"),
                                   "sha256": checked["checkpoint"]["manifest_sha256"]}, inventory)
    for relative, digest in _read(manifest_path)["files"].items():
        _checked(root, {"path": str(checkpoint / relative), "sha256": digest}, inventory)
    base = checked["base_model"]
    for reference in base["files"]:
        _checked(root, {"path": str(Path(base["snapshot_path"]) / reference["path"]),
                        "sha256": reference["sha256"]}, inventory)
    return {"config": config, "config_ref": _ref(config_path), "source_goal_config_ref": _ref(source_path),
            "checked": checked, "training_config": training, "encoded_manifest_ref": _ref(encoded_path),
            "rows": rows, "overlay": manifest, "final_weight_version_ref": _ref(final_path),
            "baseline": baseline, "baseline_validation_ref": _ref(baseline_path),
            "input_inventory": inventory, "output": str(output)}


def validate_overlay_manifest(manifest, runtime_identity, checkpoint):
    if (manifest.get("kind") != "astra-complete-native-weight-version-v2"
            or manifest.get("representation") != "complete_changed_native_tensors_over_original"
            or manifest.get("final_selected") is not True
            or manifest.get("complete_cumulative_weights") is not True
            or manifest.get("original_checkpoint_modified") is not False
            or manifest.get("original_checkpoint") != checkpoint
            or not manifest.get("tensors")
            or runtime_identity is not None and manifest.get("original_weight_identity") != runtime_identity):
        raise ValueError("Final cumulative native weights must match the exact original runtime/checkpoint")
    names = [tensor["name"] for tensor in manifest["tensors"]]
    if len(set(names)) != len(names):
        raise ValueError("Saved native tensor names must be unique")
    return tuple(names)


def parameter_fingerprints(model):
    from src.pretraining.evaluate import _parameter_fingerprints
    names = tuple(name for name, _ in model.named_parameters())
    if len(names) != 850:
        raise ValueError("The selected Qwen architecture must contain its850 unique parameter tensors")
    return _parameter_fingerprints(model, names)


def apply_overlay(runtime, manifest, checkpoint, *, fingerprint_fn=None, blob_reader=None, matrix_writer=None):
    from src.astra_loop.history.inspection_tools import _array_hash
    from src.astra_loop.history.weight_versions import editable_text_parameters, read_native_blob, _write_matrix
    names = validate_overlay_manifest(manifest, runtime.identity, checkpoint)
    fingerprints = fingerprint_fn or parameter_fingerprints
    before = fingerprints(runtime.model)
    allowed = editable_text_parameters(runtime.architecture())
    loaded = []
    for tensor in manifest["tensors"]:
        values = (blob_reader or read_native_blob)(tensor, allowed)
        if _array_hash(runtime.read_weight(tensor["name"])) != tensor["original_tensor_sha256"]:
            raise ValueError("Original native tensor differs before restoring final edited weights")
        loaded.append((tensor, values))
    for tensor, values in loaded:
        name = tensor["name"]
        (matrix_writer or (lambda name, values: _write_matrix(runtime, name, values)))(name, values)
        if _array_hash(runtime.read_weight(name)) != tensor["effective_tensor_sha256"]:
            raise ValueError("The final cumulative tensor did not reload exactly")
    after = fingerprints(runtime.model)
    if set(before) != set(after) or {name for name in before if before[name] != after[name]} != set(names):
        raise ValueError("Only the exact complete selected overlay tensors may change during restoration")
    runtime._clear_positions()
    return {"original_parameter_fingerprints": before, "restored_parameter_fingerprints": after,
            "restored_tensor_names": list(names), "complete_native_tensor_count": len(names),
            "other_parameters_unchanged": True, "in_place_reload": True, "second_model_allocated": False}


def ensure_frozen_cuda(model):
    parameters = tuple(model.parameters())
    if not parameters or any(str(p.device) not in {"cuda", "cuda:0"} or p.requires_grad or p.grad is not None
                             for p in parameters):
        raise ValueError("Every evaluation parameter must be frozen with no gradients on CUDA0")
    for _, module in model.named_modules():
        mapping = getattr(module, "hf_device_map", None)
        if (getattr(module, "_hf_hook", None) is not None
                or mapping and any(str(value) not in {"0", "cuda", "cuda:0"} for value in mapping.values())):
            raise ValueError("CPU/disk offload and device hooks are not allowed")
    return {"all_parameters_cuda0": True, "all_parameters_frozen": True, "gradients_absent": True,
            "cpu_or_disk_offload": False}


def validate_metrics(metrics):
    if (metrics.get("windows"), metrics.get("actions"), metrics.get("text_tokens")) != (12, 38, 1597):
        raise ValueError("Validation must cover all12 windows/38 actions/1597 text tokens")

    def finite(value):
        if isinstance(value, dict):
            return all(finite(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return all(finite(item) for item in value)
        return not isinstance(value, (float, int)) or math.isfinite(value)

    if not finite(metrics) or set(metrics["losses"]) != {"text", "marker", "motor", "stop", "return"}:
        raise ValueError("Complete validation metrics and component losses must be finite")
    if any(metrics[key] < 0 for key in ("motor_mae_radians", "active_motor_mae_radians")):
        raise ValueError("Validation movement errors cannot be negative")
    for key in ("text_accuracy", "marker_accuracy", "return_accuracy", "wrong_joint_entry_fraction"):
        if not 0 <= metrics[key] <= 1:
            raise ValueError("Validation accuracies/fractions must be between0 and1")
    for name in ("stop_turn", "stop_movement"):
        if any(not 0 <= metrics["stop_controls"][name][key] <= 1 for key in ("accuracy", "precision", "recall")):
            raise ValueError("Both stop-control metrics must be valid fractions")
    raw_correct = metrics["text_accuracy"] * metrics["text_tokens"]
    if not math.isclose(raw_correct, round(raw_correct), rel_tol=0, abs_tol=1e-8):
        raise ValueError("Explanation accuracy must represent an integral correct count out of1597")
    return metrics


def metric_summary(metrics):
    from src.pretraining.stage2_extend10 import text_metrics
    validate_metrics(metrics)
    return {"moving_joint_mae_degrees": math.degrees(metrics["active_motor_mae_radians"]),
            "all_joint_mae_degrees": math.degrees(metrics["motor_mae_radians"]),
            **text_metrics(metrics), "marker_accuracy": metrics["marker_accuracy"],
            "return_accuracy": metrics["return_accuracy"], "stop_controls": deepcopy(metrics["stop_controls"])}


def score(runtime, rows, training_config, output, *, validator=None, model_factory=None):
    from src.pretraining import stage2_train
    if model_factory is None:
        from src.pretraining.stage2_model import Stage2Model
        model_factory = Stage2Model
    model = model_factory(runtime.model.backbone, runtime.model.head, runtime.model.marker_id,
                          training_config["loss_weights"], activation_offload_cpu=False)
    if model.backbone is not runtime.model.backbone or model.head is not runtime.model.head:
        raise ValueError("The validation wrapper must share the one loaded backbone and movement head")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    ensure_frozen_cuda(model)
    output = Path(output)
    window_directory = output / "windows"
    window_directory.mkdir(exist_ok=False)
    records = []
    original_forward = stage2_train.forward

    def recorded_forward(actual_model, batch):
        index = len(records)
        if actual_model is not model or index >= len(rows):
            raise ValueError("Validation forwarded an unexpected model or extra window")
        row = rows[index]
        result = original_forward(actual_model, batch)
        record = {"index": index, "window_id": row["window_id"], "encoded_sha256": row["encoded_sha256"],
                  "input_tokens": int(batch["model_inputs"]["input_ids"].shape[1]),
                  "actions": int(batch["vectors"].shape[0]), "text_tokens": int(result.text_tokens),
                  "text_correct": int(result.text_correct), "action_marker_id": int(model.marker_id),
                  "losses": {key: float(value) for key, value in result.losses.items()}}
        for name, tensor in (("predicted_motors", result.motors), ("predicted_stop_logits", result.stop_logits),
                             ("predicted_return_logits", result.return_logits), ("target_vectors", batch["vectors"]),
                             ("target_returns", batch["returns"]), ("marker_correct", result.marker_correct),
                             ("text_prediction_ids", result.text_logits.argmax(-1)), ("text_target_ids", batch["text_targets"]),
                             ("marker_prediction_ids", result.marker_logits.argmax(-1))):
            record[name] = tensor.detach().cpu().tolist()
        if (record["actions"] != row["actions"] or record["text_tokens"] != row["text_tokens"]
                or record["input_tokens"] != row["tokens"]):
            raise ValueError("The actual validation window lost a recorded target or input token")
        records.append(_write(window_directory / f"window-{index + 1:02d}.json", record))
        return result

    stage2_train.forward = recorded_forward
    try:
        metrics = (validator or stage2_train.validate_stage2)(model, rows, training_config, directory=output)
    finally:
        stage2_train.forward = original_forward
        model.eval()
    validate_metrics(metrics)
    if len(records) != 12:
        raise ValueError("The actual validator must record all12 completed window forwards")
    ensure_frozen_cuda(model)
    return {"metrics": metrics, "summary": metric_summary(metrics), "window_refs": records,
            "window_ids": [row["window_id"] for row in rows], "shared_backbone_and_head": True,
            "recorded_context_not_free_generation": True}


def cleanup(runtime):
    if runtime is not None:
        for name in ("model", "processor", "base", "_layers"):
            if hasattr(runtime, name):
                setattr(runtime, name, None)
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def run(config_path, output, *, input_verifier=None, runtime_loader=None, lock_factory=None,
        overlay_applier=None, scorer=None, fingerprint_fn=None, cleanup_fn=None):
    from src.astra_loop.history.checkpoint_runtime import load_runtime
    from src.pretraining.control import native_creation
    from src.pretraining.evaluate import evaluation_lock
    from src.pretraining.checkpoint import durable_json
    verified = (input_verifier or verify_inputs)(config_path, output)
    directory = Path(verified["output"])
    directory.mkdir(parents=True, exist_ok=False)
    identity = {"pid": os.getpid(), "native_creation": native_creation(os.getpid()),
                "started_at_utc": datetime.now(timezone.utc).isoformat()}
    _write(directory / "evaluation-started.json", {**identity, "config_ref": verified["config_ref"],
           "final_weight_version_ref": verified["final_weight_version_ref"],
           "scope": "one complete forward-only Phase2 validation; no training/generation/simulator/robot"})
    _write(directory / "input-provenance.json", {key: verified[key] for key in
           ("config_ref", "source_goal_config_ref", "encoded_manifest_ref", "final_weight_version_ref",
            "baseline_validation_ref", "input_inventory")})
    runtime = None
    lock_acquired = lock_released = cleanup_complete = False
    completed = False
    error_info = None
    start = time.monotonic()
    fingerprints = fingerprint_fn or parameter_fingerprints
    try:
        with (lock_factory or evaluation_lock)(verified["training_config"]["runs_directory"], directory):
            lock_acquired = True
            try:
                runtime = (runtime_loader or load_runtime)(verified["checked"], device="cuda:0")
                cuda = ensure_frozen_cuda(runtime.model)
                _write(directory / "loaded-original.json", {"identity": runtime.identity, **cuda,
                       "one_model_allocation": True, "optimizer_or_training_state_loaded": False})
                restored = (overlay_applier or apply_overlay)(runtime, verified["overlay"],
                             verified["checked"]["checkpoint"], fingerprint_fn=fingerprints)
                _write(directory / "final-overlay-restored.json", restored)
                scored = (scorer or score)(runtime, verified["rows"], verified["training_config"], directory)
                validate_metrics(scored["metrics"])
                after = fingerprints(runtime.model)
                if after != restored["restored_parameter_fingerprints"]:
                    raise ValueError("Validation changed the selected model's parameters")
                ensure_frozen_cuda(runtime.model)
                _write(directory / "post-validation-parameter-fingerprints.json", after)
                for path, digest in verified["input_inventory"].items():
                    if _hash(path) != digest:
                        raise ValueError("An immutable validation input changed during scoring: " + path)
                baseline = metric_summary(verified["baseline"]["metrics"])
                summary = metric_summary(scored["metrics"])
                comparison = {"baseline": baseline, "final_astra": summary,
                    "moving_joint_error_change_degrees": summary["moving_joint_mae_degrees"] - baseline["moving_joint_mae_degrees"],
                    "text_accuracy_change_percentage_points": 100 * (summary["text_accuracy"] - baseline["text_accuracy"]),
                    "text_correct_change": summary["text_correct"] - baseline["text_correct"],
                    "text_perplexity_change": summary["text_perplexity"] - baseline["text_perplexity"]}
                result = {"status": "PASS_COMPLETE_PHASE2_FINAL_ASTRA_VALIDATION", **identity, **scored,
                          "summary": summary, "comparison": comparison,
                          "final_weight_version_ref": verified["final_weight_version_ref"],
                          "baseline_validation_ref": verified["baseline_validation_ref"],
                          "validation_complete": True, "all850_parameters_unchanged": True,
                          "immutable_inputs_unchanged": True, "backward_or_optimizer_steps": 0,
                          "free_generation_decisions": 0, "simulator_or_robot_calls": 0,
                          "elapsed_seconds": time.monotonic() - start}
                _write(directory / "result.json", result)
                durable_json(directory / "progress.json", {"state": "complete", "validation_windows_done": 12,
                             "validation_windows": 12, "actions": 38, "text_tokens": 1597})
                completed = True
            except BaseException:
                # Let the lock context finish normally, then propagate the exact
                # evaluation error; its release status is recorded truthfully.
                error_info = sys.exc_info()
            finally:
                (cleanup_fn or cleanup)(runtime)
                runtime = None
                cleanup_complete = True
        lock_released = True
        if error_info is not None:
            raise error_info[1].with_traceback(error_info[2])
    except BaseException as error:
        _write(directory / "failure.json", {**identity, "error_type": type(error).__name__, "error": str(error),
               "validation_complete": False, "no_retry_or_fallback": True})
        raise
    finally:
        _write(directory / "evaluation-ended.json", {**identity,
               "ended_at_utc": datetime.now(timezone.utc).isoformat(), "validation_complete": completed,
               "lock_acquired": lock_acquired, "lock_context_exited": lock_released,
               "model_cleanup_completed": cleanup_complete, "physical_process_exit_requires_parent_verification": True})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    result = run(args.config, args.output)
    print(json.dumps({"status": result["status"], "summary": result["summary"]}, allow_nan=False))


if __name__ == "__main__":
    main()
