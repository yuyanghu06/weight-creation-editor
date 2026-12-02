"""Validate the stopped large-movement weights without restoring training state."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random

from .checkpoint import durable_json, validate_cursor, _validate_updates
from .control import native_creation
from .dataset import validate_prepared_source
from .evaluate import (_checkpoint_header, _hash, _inventory, _parameter_fingerprints,
                       _progress, evaluation_lock, load_evaluation_model,
                       validate_output_directory)
from .train import learner_sources, read_config, require_gpu, resolve_snapshot, validate


def _read(path):
    return json.loads(Path(path).read_bytes())


def confirm_learner_exit(identity):
    """Inspect only the saved learner identity; never stop or scan processes."""
    try:
        creation = native_creation(identity["pid"])
    except OSError as error:
        if isinstance(error, (FileNotFoundError, ProcessLookupError)) or getattr(error, "winerror", None) == 87:
            return
        raise
    if creation == identity["native_creation"]:
        raise ValueError("The stopped learner is still present; validation cannot start")


def select_validation_rows(rows):
    """Select the entire accepted validation split, without reading other tensors."""
    counts = Counter(row["split"] for row in rows)
    ids = [row["example_id"] for row in rows]
    if (counts != {"train": 788, "validation": 114, "test": 80}
            or len(set(ids)) != 982 or sum(row["actions"] for row in rows) != 4266):
        raise ValueError("Expected the complete accepted 982-example, 4,266-label split")
    groups = {split: {row["group_id"] for row in rows if row["split"] == split} for split in counts}
    if any(groups[a] & groups[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Training, validation and final-test groups overlap")
    selected = sorted((row for row in rows if row["split"] == "validation"), key=lambda row: row["example_id"])
    if sum(row["actions"] for row in selected) != 510:
        raise ValueError("All 114 validation examples must supply their complete 510 actions")
    return selected


def verify_inputs(checkpoint, manifest_sha256, encoded_manifest, encoded_manifest_sha256,
                  stop_verification, stop_verification_sha256):
    """Verify files and JSON metadata only, before Torch or weight loading."""
    checkpoint = Path(checkpoint).resolve()
    metadata = _checkpoint_header(checkpoint, manifest_sha256)
    config = read_config(metadata["config"]["source_config"])
    if config != metadata["config"] or learner_sources() != metadata["learner_source_hashes"]:
        raise ValueError("The frozen eleven learner sources or training configuration changed")
    if not config.get("source_profile") or config.get("fresh_initialization", {}).get("required") is not True:
        raise ValueError("Validation requires this run's accepted larger-movement source profile")
    root = Path(config["project_root"])
    hashes = {}

    def checked(path, digest=None):
        path = Path(path)
        path = (path if path.is_absolute() else root / path).resolve()
        actual = _hash(path)
        if digest is not None and actual != digest:
            raise ValueError(f"Validation input changed: {path}")
        hashes[str(path)] = actual
        return path

    stop = _read(checked(stop_verification, stop_verification_sha256))
    if (stop.get("status") != "PASS_SAVED_PAUSED_SNAPSHOT_VERIFIED"
            or stop.get("exact_native_learner_exited") is not True
            or Path(stop["checkpoint_path"]).resolve() != checkpoint
            or stop["checkpoint_manifest"]["sha256"] != manifest_sha256):
        raise ValueError("The selected snapshot is not the independently verified completed save-stop")
    if checked(stop["checkpoint_manifest"]["path"], manifest_sha256) != checkpoint / "partial-manifest.json":
        raise ValueError("The stop receipt pins another snapshot manifest")
    run = checkpoint.parent
    identity = stop["exact_identity"]
    if Path(identity["run_directory"]).resolve() != run or identity["run_id"] != run.name:
        raise ValueError("The stopped learner identity belongs to another run")
    if _read(checked(run / "control.json")) != identity:
        raise ValueError("The saved run control identity changed")
    ack_path = checked(stop["ack"]["path"], stop["ack"]["sha256"])
    request_path = checked(stop["request"]["path"], stop["request"]["sha256"])
    if ack_path != run / "save-stop-ack.json" or request_path != run / "save-stop-request.json":
        raise ValueError("The save-stop receipt references another run")
    ack, request = _read(ack_path), _read(request_path)
    pointer = _read(checked(run / "latest-stopped-checkpoint.json"))
    if (ack.get("status") != "saved_and_stopped" or ack.get("identity") != identity
            or request.get("identity") != identity or request.get("command") != "save-stop"
            or ack["checkpoint"].get("verified") is not True or pointer != ack["checkpoint"]
            or Path(pointer["path"]).resolve() != checkpoint or pointer["manifest_sha256"] != manifest_sha256):
        raise ValueError("ACK, latest stopped pointer and selected snapshot do not agree")
    confirm_learner_exit(identity)
    source = resolve_snapshot(config)
    if source != metadata["base_model"]:
        raise ValueError("The original local base identity changed")
    for ref in source["files"]:
        checked(Path(source["snapshot_path"]) / ref["path"], ref["sha256"])
    checked(config["source_config"], config["source_config_sha256"])
    checked(root / config["fresh_initialization"]["cache_source"]["path"],
            config["fresh_initialization"]["cache_source"]["sha256"])
    for name, digest in metadata["learner_source_hashes"].items():
        checked(Path(__file__).parent / name, digest)
    checked(Path(__file__).parent / "evaluate.py")
    checked(__file__)
    prepared = Path(config["prepared_directory"])
    checked(prepared / "manifest.json", metadata["dataset_manifest_sha256"])
    profile = validate_prepared_source(root, prepared, config["source_profile"])
    if (profile["examples"], profile["actions"]) != (982, 4266):
        raise ValueError("The stopped weights reference another accepted dataset")
    prepared_manifest = _read(prepared / "manifest.json")
    checked(prepared / "traces.jsonl", prepared_manifest["traces_sha256"])
    checked(root / config["source_profile"]["accepted_source"]["path"],
            config["source_profile"]["accepted_source"]["sha256"])
    for ref in profile["references"].values():
        checked(ref["path"], ref["sha256"])
    encoded_manifest = checked(encoded_manifest, encoded_manifest_sha256)
    encoded = _read(encoded_manifest)
    expected_pins = {"dataset_manifest_sha256": metadata["dataset_manifest_sha256"],
                     "base_revision": source["revision"], "action_token": metadata["action_token"],
                     "max_sequence_tokens": config["max_sequence_tokens"], "images": config["images"],
                     "encoding_source_sha256": metadata["learner_source_hashes"]["encoding.py"]}
    encoded_identity = hashlib.sha256(json.dumps(expected_pins, sort_keys=True).encode()).hexdigest()
    if (encoded["pins"] != expected_pins or encoded["identity"] != encoded_identity
            or encoded["identity"] != metadata["encoded_identity"]
            or (encoded["examples"], encoded["actions"]) != (982, 4266)
            or sorted(row["example_id"] for row in encoded["rows"]) != profile["positive_example_ids"]):
        raise ValueError("The encoded cache identity or accepted source membership changed")
    rows = select_validation_rows(encoded["rows"])
    for split in ("train", "validation", "test"):
        if sorted(row["example_id"] for row in encoded["rows"] if row["split"] == split) != sorted(prepared_manifest["split_ids"][split]):
            raise ValueError("Encoded and prepared whole-example split assignments differ")
    for row in rows:
        checked(row["path"], row["encoded_sha256"])
    order = [row["example_id"] for row in encoded["rows"] if row["split"] == "train"]
    partial = _read(checked(checkpoint / "partial-state.json"))
    cursor = partial["cursor"]
    random.Random(config["seed"] + cursor["epoch_index_zero_based"]).shuffle(order)
    validate_cursor(cursor, order, config["gradient_accumulation_steps"])
    _validate_updates(cursor, metadata["optimizer_updates"], config["gradient_accumulation_steps"])
    if (pointer["cursor"] != cursor or pointer["optimizer_updates"] != metadata["optimizer_updates"]
            or stop["optimizer_updates"] != metadata["optimizer_updates"]
            or stop["completed_backwards"] != cursor["next_index"]
            or stop["pending_microbatches"] != cursor["pending_microbatches"]
            or stop["applied_training_examples"] != cursor["next_index"] - cursor["pending_microbatches"]):
        raise ValueError("The stopped checkpoint counters differ from the verified save-stop")
    return {"metadata": metadata, "config": config, "rows": rows,
            "split_counts": {"train": 788, "validation": 114, "test": 80},
            "checkpoint_inventory": _inventory(checkpoint), "input_hashes": hashes,
            "stopped_identity": identity, "optimizer_updates": metadata["optimizer_updates"],
            "excluded_pending_microbatches": cursor["pending_microbatches"],
            "validation_examples": 114, "validation_actions": 510}


def score_validation(model, rows, config, output_dir, validate_fn=None):
    """Reuse the existing validation loop with all parameters frozen."""
    if (len(rows) != 114 or any(row["split"] != "validation" for row in rows)
            or len({row["example_id"] for row in rows}) != 114
            or sum(row["actions"] for row in rows) != 510):
        raise ValueError("Only all 114 validation examples and their 510 actions may be scored")
    import torch

    names = getattr(model, "_evaluation_learned_names", tuple(name for name, p in model.named_parameters() if p.requires_grad))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    model.eval()
    before = _parameter_fingerprints(model, names)
    try:
        with torch.inference_mode():
            report = (validate_fn or validate)(model, rows, config, directory=output_dir)
    finally:
        # The shared training validator restores train mode for its original caller.
        model.eval()
    after = _parameter_fingerprints(model, names)
    if before != after or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError("Validation changed learned parameters or left gradients")
    if report is None or (report["examples"], report["actions"]) != (114, 510):
        raise ValueError("Validation did not complete all 114 examples and 510 actions")
    json.dumps(report, allow_nan=False)
    return {"metrics": report, "forward_only": True, "learned_weights_unchanged": True,
            "learned_fingerprints_before": before, "learned_fingerprints_after": after,
            "validation_examples": 114, "validation_actions": 510,
            "training_examples_used": 0, "final_test_examples_used": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "manifest-sha256", "encoded-manifest", "encoded-manifest-sha256",
                 "stop-verification", "stop-verification-sha256", "output-dir"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    metadata = _checkpoint_header(args.checkpoint, args.manifest_sha256)
    output = validate_output_directory(args.output_dir, args.checkpoint, args.encoded_manifest, metadata["config"])
    root = Path(metadata["config"]["project_root"])
    if any(output.is_relative_to(root / "data" / phase) for phase in ("phase_1", "phase_2")):
        raise ValueError("Validation output must stay outside original demonstration folders")
    output.mkdir(parents=True, exist_ok=False)
    identity = {"pid": os.getpid(), "native_creation": native_creation(os.getpid()),
                "started_at_utc": datetime.now(timezone.utc).isoformat(), "validation_source_sha256": _hash(__file__)}
    durable_json(output / "identity.json", identity)
    _progress(output, {"state": "verifying_inputs", **identity})
    try:
        with evaluation_lock(metadata["config"]["runs_directory"], output):
            context = verify_inputs(args.checkpoint, args.manifest_sha256, args.encoded_manifest,
                                    args.encoded_manifest_sha256, args.stop_verification,
                                    args.stop_verification_sha256)
            durable_json(output / "verified-inputs.json", {key: value for key, value in context.items() if key != "rows"})
            durable_json(output / "validation-rows.json", context["rows"])
            _progress(output, {"state": "loading_frozen_weights", **identity})
            require_gpu()
            model, processor, learned = load_evaluation_model(args.checkpoint, context["metadata"])
            durable_json(output / "learned-weights-verification.json", learned)
            report = score_validation(model, context["rows"], context["config"], output)
            after = verify_inputs(args.checkpoint, args.manifest_sha256, args.encoded_manifest,
                                  args.encoded_manifest_sha256, args.stop_verification,
                                  args.stop_verification_sha256)
            if context["checkpoint_inventory"] != after["checkpoint_inventory"] or context["input_hashes"] != after["input_hashes"]:
                raise ValueError("Stopped snapshot, source files or validation inputs changed")
            report.update(status="complete", checkpoint=str(Path(args.checkpoint).resolve()),
                          checkpoint_manifest_sha256=args.manifest_sha256,
                          optimizer_updates=context["optimizer_updates"],
                          excluded_pending_microbatches=context["excluded_pending_microbatches"],
                          snapshot_and_inputs_unchanged=True, learned_weights=learned,
                          split_counts=context["split_counts"], training_resumed=False,
                          limitations=["This validation result alone does not establish an overfitting trend.",
                                       "Recorded action history is supplied; this is not an autonomous robot run.",
                                       "Marker scores cover known action positions and return labels are all positive."], **identity)
            durable_json(output / "summary.json", report)
            _progress(output, {"state": "complete", "validation_examples_done": 114,
                               "validation_actions": 510, **identity})
    except BaseException as error:
        durable_json(output / "failure.json", {"type": type(error).__name__, "error": str(error), **identity})
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
