"""Forward-only comparison of matched trained examples and held-out validation.

This module never restores training state, pending gradients or random-number
state, constructs an optimizer, or performs backward.  Imports remain light
until input identities, split membership and the exclusive GPU lock are checked.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

from .checkpoint import durable_json
from .control import native_creation


EXPECTED_LEARNED_TENSORS = 377
EXPECTED_LEARNED_VALUES = 5_677_065
SOURCE_NAMES = {"dataset.py", "encoding.py", "attention.py", "model.py", "runtime.py",
                "performance.py", "checkpoint.py", "control.py", "train.py", "__main__.py"}
COMPONENTS = ("marker", "motor", "stop", "return")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _progress(output, value):
    # The same Windows status reader that was observed during training can
    # briefly deny replacement here. Keep final results/checkpoint guards strict.
    for attempt in range(6):
        try:
            durable_json(Path(output) / "progress.json", value)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 5:
                raise
            time.sleep(min(.02 * 2**attempt, .2))


def _inventory(directory):
    return {path.relative_to(directory).as_posix(): _hash(path)
            for path in sorted(Path(directory).rglob("*")) if path.is_file()}


def _checkpoint_header(checkpoint, manifest_sha256):
    checkpoint = Path(checkpoint).resolve()
    manifest_path = checkpoint / "partial-manifest.json"
    if _hash(manifest_path) != manifest_sha256:
        raise ValueError("The selected checkpoint manifest SHA256 changed")
    manifest = _read(manifest_path)
    if manifest.get("kind") != "stage1-partial-checkpoint" or manifest.get("schema_version") != 2 or len(manifest["files"]) != 13:
        raise ValueError("Expected the thirteen-payload native stopped checkpoint")
    actual = _inventory(checkpoint)
    actual.pop("partial-manifest.json")
    if actual != manifest["files"]:
        raise ValueError("The checkpoint payload inventory or hashes changed")
    return _read(checkpoint / "checkpoint.partial.json")


def validate_output_directory(output_dir, checkpoint, encoded_manifest, config=None):
    output = Path(output_dir).resolve()
    protected = [Path(checkpoint).resolve(), Path(encoded_manifest).resolve().parent, Path(__file__).resolve().parent]
    if config:
        protected.extend(Path(config[key]).resolve() for key in ["prepared_directory", "model_cache", "encoding_cache", "runs_directory"])
        protected.append(Path(config["source_config"]).resolve().parent)
    if any(output == path or output.is_relative_to(path) for path in protected):
        raise ValueError("Evaluation output must be outside the checkpoint, sources, configuration and input data")
    if output.exists():
        raise FileExistsError("Evaluation requires a new output directory")
    return output


def verify_inputs(checkpoint, manifest_sha256, encoded_manifest, encoded_manifest_sha256):
    """Read and hash input files only; never deserialize training/gradient state."""
    metadata = _checkpoint_header(checkpoint, manifest_sha256)
    config, base = metadata["config"], metadata["base_model"]
    hashes = metadata["learner_source_hashes"]
    if set(hashes) != SOURCE_NAMES or any(_hash(Path(__file__).parent / name) != digest for name, digest in hashes.items()):
        raise ValueError("The frozen ten learner sources changed")
    source_config = Path(config["source_config"]).resolve()
    current = _read(source_config)
    root = source_config.parent.parent
    for key in ["model_cache", "prepared_directory", "encoding_cache", "runs_directory"]:
        path = Path(current[key])
        current[key] = str((path if path.is_absolute() else root / path).resolve())
    current.update(project_root=str(root), source_config=str(source_config), source_config_sha256=_hash(source_config))
    if current != config:
        raise ValueError("The frozen training configuration changed")
    if config["model_id"] != base["model_id"] or config["model_revision"] != base["revision"]:
        raise ValueError("The original base identity differs from the stopped checkpoint")
    for reference in base["files"]:
        if _hash(Path(base["snapshot_path"]) / reference["path"]) != reference["sha256"]:
            raise ValueError("An original base-model file changed")
    dataset = Path(config["prepared_directory"]) / "manifest.json"
    if _hash(dataset) != metadata["dataset_manifest_sha256"]:
        raise ValueError("The prepared dataset manifest changed")
    if _hash(encoded_manifest) != encoded_manifest_sha256:
        raise ValueError("The encoded manifest SHA256 changed")
    encoded = _read(encoded_manifest)
    identity = hashlib.sha256(json.dumps(encoded["pins"], sort_keys=True).encode()).hexdigest()
    expected_pins = {"dataset_manifest_sha256": metadata["dataset_manifest_sha256"],
                     "base_revision": base["revision"], "action_token": metadata["action_token"],
                     "max_sequence_tokens": config["max_sequence_tokens"], "images": config["images"],
                     "encoding_source_sha256": hashes["encoding.py"]}
    if encoded["pins"] != expected_pins or encoded["identity"] != metadata["encoded_identity"] or identity != encoded["identity"]:
        raise ValueError("The encoded cache identity or input pins changed")
    rows = encoded["rows"]
    split_counts = Counter(row["split"] for row in rows)
    if split_counts != {"train": 826, "validation": 87, "test": 86} or len({row["example_id"] for row in rows}) != 999:
        raise ValueError("Expected the original 826/87/86 disjoint example split")
    if encoded["examples"] != 999 or encoded["actions"] != 4391 or sum(row["actions"] for row in rows) != 4391:
        raise ValueError("The original example/action counts changed")
    groups = {split: {row["group_id"] for row in rows if row["split"] == split} for split in split_counts}
    if any(groups[a] & groups[b] for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]):
        raise ValueError("The original grouped splits overlap")
    partial = _read(Path(checkpoint) / "partial-state.json")
    cursor = partial["cursor"]
    if (metadata["optimizer_updates"], metadata["completed_epochs"], cursor["epoch_index_zero_based"],
            cursor["next_index"], cursor["pending_microbatches"], cursor["accumulation_divisor"],
            config["gradient_accumulation_steps"]) != (81, 0, 0, 653, 5, 8, 8):
        raise ValueError("This evaluation is pinned to the latest 81-update, 653-trace stopped weights")
    expected_order = [row["example_id"] for row in rows if row["split"] == "train"]
    import random
    random.Random(config["seed"]).shuffle(expected_order)
    if cursor["phase"] != "train" or cursor["ordered_example_ids"] != expected_order:
        raise ValueError("The saved training order/cursor changed")
    return {"metadata": metadata, "config": config, "cursor": cursor, "rows": rows,
            "split_counts": dict(split_counts), "split_distinct_groups": {key: len(value) for key, value in groups.items()},
            "checkpoint_inventory": _inventory(Path(checkpoint)), "manifest_sha256": manifest_sha256,
            "encoded_manifest": str(Path(encoded_manifest).resolve()), "encoded_manifest_sha256": encoded_manifest_sha256}


def _family(example_id):
    match = re.match(r"^phase1-pilot-(single|sequence|coordinated)-", example_id)
    return match.group(1) if match else None


def select_cohorts(rows, cursor, updates, accumulation=8):
    """Greedy validation-ID order, one unique nearest-token match per bucket."""
    indexed = {row["example_id"]: row for row in rows}
    ordered = cursor["ordered_example_ids"]
    if len(indexed) != len(rows) or len(set(ordered)) != len(ordered) or any(
            example not in indexed or indexed[example]["split"] != "train" for example in ordered):
        raise ValueError("Training order contains duplicate, missing, validation or test examples")
    applied = cursor["next_index"] - cursor["pending_microbatches"]
    if applied != updates * accumulation or not 0 <= applied <= cursor["next_index"] <= len(ordered):
        raise ValueError("Applied optimizer updates do not match the saved training prefix")
    validation = sorted((row for row in rows if row["split"] == "validation"), key=lambda row: row["example_id"])
    if len(validation) != 87:
        raise ValueError("This comparison requires all 87 validation examples")
    candidates = defaultdict(list)
    for example in ordered[:applied]:
        row = indexed[example]
        if _family(example):
            candidates[(_family(example), row["actions"])].append(row)
    matched, pairs = [], []
    for held_out in validation:
        family = _family(held_out["example_id"])
        bucket = candidates[(family, held_out["actions"])]
        if family is None or not bucket:
            raise ValueError("No distinct applied training example matches the validation family/action count")
        chosen = min(bucket, key=lambda row: (abs(row["tokens"] - held_out["tokens"]), row["example_id"]))
        bucket.remove(chosen)
        matched.append(chosen)
        pairs.append({"validation_id": held_out["example_id"], "train_id": chosen["example_id"],
                      "family": family, "actions": held_out["actions"], "validation_tokens": held_out["tokens"],
                      "train_tokens": chosen["tokens"], "token_distance": abs(chosen["tokens"] - held_out["tokens"])})
    if {row["group_id"] for row in validation} & {row["group_id"] for row in matched}:
        raise ValueError("Matched training and validation groups overlap")
    counts = {}
    for label, selected in [("validation", validation), ("matched_train", matched)]:
        counts[label] = {"examples": len(selected), "actions": sum(row["actions"] for row in selected),
                         "distinct_groups": len({row["group_id"] for row in selected}),
                         "families": dict(Counter(_family(row["example_id"]) for row in selected)),
                         "family_action_counts": dict(Counter(f"{_family(row['example_id'])}:{row['actions']}" for row in selected))}
    return {"validation": validation, "matched_train": matched, "pairs": pairs, "counts": counts,
            "applied_train_ids": ordered[:applied], "excluded_pending_ids": ordered[applied:cursor["next_index"]],
            "unprocessed_ids": ordered[cursor["next_index"]:], "group_overlap": 0,
            "selection": "validation-ID order; same family/action count; nearest token length; training-ID tie break; without replacement"}


def _parameter_fingerprints(model, names):
    import torch
    selected = dict(model.named_parameters())
    result = {}
    for name in names:
        value = selected[name].detach().cpu().contiguous()
        result[name] = {"shape": list(value.shape), "dtype": str(value.dtype),
                        "sha256": hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}
    return result


def validate_cohorts(cohorts):
    """Reject unsafe/tampered cohorts before touching the model or encoded tensors."""
    validation, trained = cohorts["validation"], cohorts["matched_train"]
    if len(validation) != 87 or len(trained) != 87 or len(cohorts["pairs"]) != 87:
        raise ValueError("Evaluation requires exactly 87 validation and 87 matched trained examples")
    if any(row["split"] != "validation" for row in validation) or any(row["split"] != "train" for row in trained):
        raise ValueError("Only the recorded validation and training splits may be evaluated")
    val_ids, train_ids = [{row["example_id"] for row in rows} for rows in [validation, trained]]
    if len(val_ids) != 87 or len(train_ids) != 87 or val_ids & train_ids:
        raise ValueError("Evaluation example IDs must be unique and disjoint")
    applied, pending, future = [cohorts[key] for key in ["applied_train_ids", "excluded_pending_ids", "unprocessed_ids"]]
    if [len(value) for value in [applied, pending, future]] != [648, 5, 173] or len(set(applied + pending + future)) != 826:
        raise ValueError("The selected cohort does not preserve the 648 applied / 5 pending / 173 future boundary")
    if not train_ids.issubset(set(applied)) or val_ids & set(applied + pending + future):
        raise ValueError("Matched examples must come exclusively from the applied training prefix")
    if {row["group_id"] for row in validation} & {row["group_id"] for row in trained}:
        raise ValueError("Evaluation training and validation groups overlap")
    for label, selected in [("validation", validation), ("matched_train", trained)]:
        expected_counts = {"examples": len(selected), "actions": sum(row["actions"] for row in selected),
                           "distinct_groups": len({row["group_id"] for row in selected}),
                           "families": dict(Counter(_family(row["example_id"]) for row in selected)),
                           "family_action_counts": dict(Counter(f"{_family(row['example_id'])}:{row['actions']}" for row in selected))}
        if cohorts["counts"][label] != expected_counts:
            raise ValueError("Recorded cohort counts differ from the actual selected examples")
    for held_out, matched, pair in zip(validation, trained, cohorts["pairs"]):
        family = _family(held_out["example_id"])
        expected = {"validation_id": held_out["example_id"], "train_id": matched["example_id"],
                    "family": family, "actions": held_out["actions"], "validation_tokens": held_out["tokens"],
                    "train_tokens": matched["tokens"], "token_distance": abs(matched["tokens"] - held_out["tokens"])}
        if (family is None or family != _family(matched["example_id"]) or held_out["actions"] != matched["actions"]
                or pair != expected):
            raise ValueError("The saved matching pairs/family/action counts changed")
    return cohorts


def load_evaluation_model(checkpoint, metadata, device="cuda"):
    import torch
    from .encoding import load_processor
    from .model import build_model
    checkpoint = Path(checkpoint)
    processor = load_processor(metadata["base_model"]["snapshot_path"], metadata["config"], checkpoint / "processor")
    model = build_model(metadata["base_model"]["snapshot_path"], processor, metadata["config"], device=device,
                        adapter_path=checkpoint / "adapter", head_path=checkpoint / "action-head.pt")
    canonical = torch.load(checkpoint / "live-trainable-weights.pt", map_location="cpu", weights_only=True)
    learned = {name: value for name, value in model.named_parameters() if value.requires_grad}
    if (len(canonical) != EXPECTED_LEARNED_TENSORS or sum(value.numel() for value in canonical.values()) != EXPECTED_LEARNED_VALUES
            or set(learned) != set(canonical) or model.marker_id != metadata["action_token_id"]):
        raise ValueError("Learned parameter membership/count or action marker differs from the stopped weights")
    for name, parameter in learned.items():
        expected = canonical[name]
        if (expected.dtype != torch.float32 or parameter.dtype != expected.dtype or parameter.shape != expected.shape
                or not bool(torch.isfinite(expected).all()) or not torch.equal(parameter.detach().cpu(), expected)):
            raise ValueError("Portable adapter/head and canonical learned values differ")
    model._evaluation_learned_names = tuple(learned)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    return model, processor, {"learned_tensors": len(learned), "learned_values": sum(value.numel() for value in canonical.values()),
                              "portable_canonical_exact_match": True, "optimizer_updates": metadata["optimizer_updates"],
                              "learned_fingerprints": _parameter_fingerprints(model, model._evaluation_learned_names)}


def aggregate_predictions(records, threshold=.002):
    if not records:
        raise ValueError("Cannot score an empty cohort")
    actions = sum(record["actions"] for record in records)
    losses = {"example_mean": {}, "action_weighted_mean": {}}
    for component in ["total", *COMPONENTS]:
        values = [record["loss"] if component == "total" else record["losses"][component] for record in records]
        losses["example_mean"][component] = sum(values) / len(records)
        losses["action_weighted_mean"][component] = sum(value * record["actions"] for value, record in zip(values, records)) / actions
    absolute = squared = active_absolute = active_squared = 0.
    values = active_values = mismatch = marker_correct = return_correct = return_positive = predicted_returns = 0
    stops = [{"correct": 0, "tp": 0, "fp": 0, "fn": 0, "positive_labels": 0, "predicted_positive": 0} for _ in range(2)]
    for record in records:
        for i, target in enumerate(record["target_vectors"]):
            for prediction, truth in zip(record["predicted_motors"][i], target[:6]):
                error = prediction - truth
                absolute += abs(error)
                squared += error * error
                values += 1
                mismatch += int((abs(prediction) > threshold) != (abs(truth) > threshold))
                if abs(truth) > 1e-10:
                    active_absolute += abs(error)
                    active_squared += error * error
                    active_values += 1
            for control in range(2):
                predicted, truth = record["stop_logits"][i][control] >= 0, target[6 + control] >= .5
                row = stops[control]
                row["correct"] += int(predicted == truth)
                row["tp"] += int(predicted and truth)
                row["fp"] += int(predicted and not truth)
                row["fn"] += int(not predicted and truth)
                row["positive_labels"] += int(truth)
                row["predicted_positive"] += int(predicted)
            truth = record["returns"][i] >= .5
            predicted = record["return_logits"][i] >= 0
            return_positive += int(truth)
            predicted_returns += int(predicted)
            return_correct += int(predicted == truth)
            marker_correct += int(record["marker_correct"][i])
    stop_metrics = {}
    for name, row in zip(["stop_turn", "stop_movement"], stops):
        stop_metrics[name] = {**row, "negative_labels": actions - row["positive_labels"], "accuracy": row["correct"] / actions,
                              "precision": row["tp"] / row["predicted_positive"] if row["predicted_positive"] else None,
                              "recall": row["tp"] / row["positive_labels"] if row["positive_labels"] else None}
    return {"examples": len(records), "actions": actions, "distinct_groups": len({row["group_id"] for row in records}),
            "losses": losses, "motor": {"mae_radians": absolute / values, "rmse_radians": math.sqrt(squared / values),
            "active_mae_radians": active_absolute / active_values if active_values else None,
            "active_rmse_radians": math.sqrt(active_squared / active_values) if active_values else None,
            "activity_mismatch_fraction": mismatch / values, "activity_threshold_radians": threshold,
            "values": values, "active_values": active_values}, "stops": stop_metrics,
            "return": {"accuracy": return_correct / actions, "correct": return_correct, "positive_labels": return_positive,
                       "negative_labels": actions - return_positive, "predicted_positive": predicted_returns},
            "known_marker_accuracy": marker_correct / actions, "marker_correct": marker_correct}


def _forward(model, batch):
    import torch
    device = next(model.parameters()).device
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext():
        return model(**batch)


def score_cohorts(model, cohorts, config, output_dir, read_batch=None, forward_fn=None):
    validate_cohorts(cohorts)
    import torch
    if read_batch is None:
        from .encoding import read_encoding
        read_batch = read_encoding
    forward_fn = forward_fn or _forward
    output = Path(output_dir)
    model.eval()
    names = getattr(model, "_evaluation_learned_names", tuple(name for name, p in model.named_parameters() if p.requires_grad))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    before = _parameter_fingerprints(model, names)
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    records = []
    with (output / "predictions.jsonl").open("x", encoding="utf-8") as stream, torch.inference_mode():
        for cohort in ["validation", "matched_train"]:
            for index, row in enumerate(cohorts[cohort], 1):
                _progress(output, {"state": "evaluating", "cohort": cohort, "cohort_example": index,
                             "cohort_examples": len(cohorts[cohort]), "examples_done": len(records),
                             "example_id": row["example_id"], "tokens": row["tokens"], "pid": os.getpid()})
                read_started = time.perf_counter()
                batch = read_batch(row, str(device))
                if cuda:
                    torch.cuda.synchronize(device)
                read_seconds = time.perf_counter() - read_started
                started = time.perf_counter()
                result = forward_fn(model, batch)
                if cuda:
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                record = {"cohort": cohort, "example_id": row["example_id"], "group_id": row["group_id"],
                          "family": _family(row["example_id"]), "tokens": row["tokens"], "actions": row["actions"],
                          "loss": float(result.loss), "losses": {key: float(result.losses[key]) for key in COMPONENTS},
                          "predicted_motors": result.motors.detach().cpu().tolist(),
                          "target_vectors": batch["vectors"].detach().cpu().tolist(),
                          "stop_logits": result.stop_logits.detach().cpu().tolist(),
                          "return_logits": result.return_logits.detach().cpu().tolist(),
                          "returns": batch["returns"].detach().cpu().tolist(),
                          "marker_correct": result.marker_correct.detach().cpu().tolist(),
                          "input_read_seconds": read_seconds, "forward_seconds": elapsed}
                count = record["actions"]
                if (count < 1 or any(len(record[key]) != count for key in ["predicted_motors", "target_vectors", "stop_logits", "return_logits", "returns", "marker_correct"])
                        or any(len(value) != 6 for value in record["predicted_motors"])
                        or any(len(value) != 8 for value in record["target_vectors"])
                        or any(len(value) != 2 for value in record["stop_logits"])):
                    raise ValueError("Encoded action counts/output shapes differ from the pinned row")
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                records.append(record)
                del result, batch
        stream.flush()
        os.fsync(stream.fileno())
    after = _parameter_fingerprints(model, names)
    if before != after or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError("Forward-only evaluation changed learned parameters or left gradients")
    summaries = {}
    threshold = config["wrong_joint_threshold_radians"]
    for cohort in ["validation", "matched_train"]:
        selected = [row for row in records if row["cohort"] == cohort]
        summary = aggregate_predictions(selected, threshold)
        summary["by_family"] = {family: aggregate_predictions([row for row in selected if row["family"] == family], threshold)
                                for family in sorted({row["family"] for row in selected})}
        summary["by_group"] = {group: aggregate_predictions([row for row in selected if row["group_id"] == group], threshold)
                               for group in sorted({row["group_id"] for row in selected})}
        summaries[cohort] = summary
    comparison = {}
    for weighting in ["example_mean", "action_weighted_mean"]:
        trained, held_out = [summaries[key]["losses"][weighting]["total"] for key in ["matched_train", "validation"]]
        comparison[weighting] = {"validation_minus_matched_train_loss": held_out - trained,
                                "validation_to_matched_train_loss_ratio": held_out / trained if trained else None}
    return {"cohorts": summaries, "comparison": comparison, "examples_scored": len(records),
            "learned_weights_unchanged": True, "learned_fingerprints_before": before,
            "learned_fingerprints_after": after, "forward_only": True,
            "limitations": ["This one-checkpoint matched comparison cannot establish an overfitting trend.",
                            "Recorded prior actions and tool results are supplied as history (teacher forcing); the model is not choosing that history.",
                            "Marker accuracy uses only recorded positive action-marker positions; false marker starts elsewhere are not tested.",
                            "This dataset's return targets are all 1; accuracy does not test negative return-to-text switches.",
                            "No autonomous robot task, simulator movement or Phase 2 performance is evaluated."]}


@contextmanager
def evaluation_lock(runs_directory, output_dir):
    handle = (Path(runs_directory) / "training.lock").open("a+b")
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
        durable_json(Path(output_dir) / "evaluation-owner.json", {"pid": os.getpid(),
                     "native_creation": native_creation(os.getpid()), "lock_path": str(Path(runs_directory) / "training.lock")})
        yield
    finally:
        handle.seek(0)
        if os.name == "nt":
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["checkpoint", "manifest-sha256", "encoded-manifest", "encoded-manifest-sha256", "output-dir"]:
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    metadata = _checkpoint_header(args.checkpoint, args.manifest_sha256)
    output = validate_output_directory(args.output_dir, args.checkpoint, args.encoded_manifest, metadata["config"])
    output.mkdir(parents=True, exist_ok=False)
    identity = {"pid": os.getpid(), "native_creation": native_creation(os.getpid()),
                "started_at_utc": datetime.now(timezone.utc).isoformat(), "evaluation_source_sha256": _hash(__file__)}
    durable_json(output / "identity.json", identity)
    _progress(output, {"state": "verifying_inputs", **identity})
    try:
        with evaluation_lock(metadata["config"]["runs_directory"], output):
            context = verify_inputs(args.checkpoint, args.manifest_sha256, args.encoded_manifest, args.encoded_manifest_sha256)
            cohorts = select_cohorts(context["rows"], context["cursor"], context["metadata"]["optimizer_updates"],
                                     context["config"]["gradient_accumulation_steps"])
            durable_json(output / "cohorts.json", cohorts)
            for row in [*cohorts["matched_train"], *cohorts["validation"]]:
                if _hash(row["path"]) != row["encoded_sha256"]:
                    raise ValueError("A selected encoded example changed")
            durable_json(output / "verified-inputs.json", {key: value for key, value in context.items() if key != "rows"})
            _progress(output, {"state": "loading_frozen_model", **identity})
            model, processor, learned = load_evaluation_model(args.checkpoint, context["metadata"])
            durable_json(output / "learned-weights-verification.json", learned)
            report = score_cohorts(model, cohorts, context["config"], output)
            after = verify_inputs(args.checkpoint, args.manifest_sha256, args.encoded_manifest, args.encoded_manifest_sha256)
            if context["checkpoint_inventory"] != after["checkpoint_inventory"]:
                raise ValueError("Stopped checkpoint files changed during evaluation")
            report.update(status="completed", checkpoint=str(Path(args.checkpoint).resolve()),
                          checkpoint_manifest_sha256=args.manifest_sha256, checkpoint_files_unchanged=True,
                          optimizer_updates=81, applied_training_examples=648, excluded_pending_examples=5,
                          unprocessed_training_examples=173, final_test_examples_used=0,
                          cohort_counts=cohorts["counts"], split_counts=context["split_counts"],
                          split_distinct_groups=context["split_distinct_groups"], group_overlap=0,
                          learned_weights=learned, **identity)
            durable_json(output / "summary.json", report)
            _progress(output, {"state": "complete", "examples_scored": report["examples_scored"], **identity})
    except BaseException as error:
        durable_json(output / "failure.json", {"status": "failed", "type": type(error).__name__, "error": str(error), **identity})
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
