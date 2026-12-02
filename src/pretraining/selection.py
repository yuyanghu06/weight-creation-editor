"""One exact retained-ID manifest and the bounded 81-update continuation bridge."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_selection(path, expected_sha256, encoded, dataset_hash):
    if _hash(path) != expected_sha256:
        raise ValueError("The exact retained-ID selection manifest changed")
    manifest = _read(path)
    if manifest.get("schema_version") != 1 or manifest.get("kind") != "phase1-exact-retained-membership":
        raise ValueError("Unrecognized retained-ID selection manifest")
    rows = encoded["rows"]
    indexed = {row["example_id"]: row for row in rows}
    if (encoded["examples"] != 999 or encoded["actions"] != 4391 or len(indexed) != 999
            or sum(row["actions"] for row in rows) != 4391
            or Counter(row["split"] for row in rows) != {"train": 826, "validation": 87, "test": 86}):
        raise ValueError("Selection requires the unchanged full 999-example / 4391-action source")
    if manifest["dataset_manifest_sha256"] != dataset_hash or manifest["encoded_identity"] != encoded["identity"]:
        raise ValueError("Selection dataset/encoding identity differs from the original source")
    ids = manifest["retained_ids"]
    if not isinstance(ids, list) or len(set(ids)) != len(ids) or any(example not in indexed for example in ids):
        raise ValueError("Retained IDs must be unique whole examples in the original source")
    counts = {split: sum(indexed[example]["split"] == split for example in ids)
              for split in ["train", "validation", "test"]}
    if counts != manifest["split_counts"] or not counts["train"] or not counts["validation"]:
        raise ValueError("Retained split counts changed or training/validation is empty")
    groups = {split: {row["group_id"] for row in rows if row["split"] == split}
              for split in ["train", "validation", "test"]}
    if any(groups[a] & groups[b] for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]):
        raise ValueError("Original grouped splits overlap")
    return {"manifest": manifest, "manifest_sha256": expected_sha256, "rows": rows}


def verify_transition(parent_directory, config, source, dataset_hash, encoded_identity,
                      membership, receipt_path, receipt_sha256):
    """Explicitly bridge this one native parent; no ordinary guard is relaxed."""
    from .checkpoint import _verify_inventory
    from .train import learner_sources
    if not receipt_path or not receipt_sha256 or _hash(receipt_path) != receipt_sha256:
        raise ValueError("Filtered continuation requires an exact pinned transition receipt")
    receipt = _read(receipt_path)
    if receipt.get("schema_version") != 1 or receipt.get("kind") != "phase1-filtered-continuation":
        raise ValueError("Unrecognized filtered-continuation transition receipt")
    parent = Path(parent_directory).resolve()
    if parent != Path(receipt["parent_directory"]).resolve():
        raise ValueError("Transition receipt pins another parent checkpoint")
    if _hash(parent / "partial-manifest.json") != receipt["parent_manifest_sha256"]:
        raise ValueError("The exact parent checkpoint manifest changed")
    manifest = _read(parent / "partial-manifest.json")
    if manifest.get("kind") != "stage1-partial-checkpoint" or manifest.get("schema_version") != 2 or len(manifest["files"]) != 13:
        raise ValueError("The parent must remain the original fourteen-file native checkpoint")
    _verify_inventory(parent, manifest["files"], excluded=["partial-manifest.json"])
    metadata, partial = _read(parent / "checkpoint.partial.json"), _read(parent / "partial-state.json")
    current_sources = learner_sources()
    parent_sources = metadata["learner_source_hashes"]
    if (len(parent_sources) != 10 or set(current_sources) != set(parent_sources) | {"selection.py"}
            or parent_sources != receipt["parent_learner_source_hashes"]
            or current_sources != receipt["current_learner_source_hashes"]):
        raise ValueError("Parent/current source pins differ from the explicit selection transition")
    allowed_changes = {"train.py", "checkpoint.py", "control.py"}
    if any(parent_sources[name] != current_sources[name] for name in parent_sources if name not in allowed_changes):
        raise ValueError("Selection transition cannot change model, losses, encoding or numerical behavior")
    if config != metadata["config"] or config != receipt["parent_config"] or config != receipt["current_config"]:
        raise ValueError("Filtered continuation must preserve the complete original training configuration")
    if (source != metadata["base_model"] or source != receipt["base_model"]
            or dataset_hash != metadata["dataset_manifest_sha256"] or dataset_hash != receipt["dataset_manifest_sha256"]
            or encoded_identity != metadata["encoded_identity"] or encoded_identity != receipt["encoded_identity"]
            or membership["manifest_sha256"] != receipt["selection_manifest_sha256"]):
        raise ValueError("Parent base/data/encoding/exact selection identity changed")
    cursor = partial["cursor"]
    if (metadata["optimizer_updates"], metadata["completed_epochs"], cursor["epoch_index_zero_based"],
            cursor["next_index"], cursor["pending_microbatches"], cursor["accumulation_divisor"],
            config["gradient_accumulation_steps"], config["epochs"]) != (81, 0, 0, 653, 5, 8, 8, 5):
        raise ValueError("The transition is limited to the exact 81-update / 653-complete / 5-pending parent")
    if partial["optimizer_parameter_names"] != receipt["parent_optimizer_parameter_names"]:
        raise ValueError("Parent optimizer ordered parameter names changed")
    expected = [row["example_id"] for row in membership["rows"] if row["split"] == "train"]
    random.Random(config["seed"]).shuffle(expected)
    if cursor["phase"] != "train" or cursor["ordered_example_ids"] != expected:
        raise ValueError("The original 826-example parent training order changed")
    return metadata, partial, receipt


def build_selection_state(membership, parent_cursor, seed, accumulation, transition_receipt, transition_sha):
    if (parent_cursor["phase"], parent_cursor["epoch_index_zero_based"], parent_cursor["next_index"],
            parent_cursor["pending_microbatches"], parent_cursor["accumulation_divisor"], accumulation) != ("train", 0, 653, 5, 8, 8):
        raise ValueError("Selected queues must begin at the exact original 648-applied boundary")
    retained = set(membership["manifest"]["retained_ids"])
    rows = membership["rows"]
    original_train = [row["example_id"] for row in rows if row["split"] == "train"]
    expected = list(original_train)
    random.Random(seed).shuffle(expected)
    if parent_cursor["ordered_example_ids"] != expected or len(expected) != 826:
        raise ValueError("Selected queues require the original pinned 826-example order")
    queues = [[example for example in expected[648:] if example in retained]]
    for epoch in range(1, 5):
        ordered = list(original_train)
        random.Random(seed + epoch).shuffle(ordered)
        queues.append([example for example in ordered if example in retained])
    offsets = [81]
    for queue in queues:
        offsets.append(offsets[-1] + math.ceil(len(queue) / accumulation))
    return {"schema_version": 1, "manifest": membership["manifest"],
            "manifest_sha256": membership["manifest_sha256"], "transition_receipt": transition_receipt,
            "transition_sha256": transition_sha, "parent_manifest_sha256": transition_receipt["parent_manifest_sha256"],
            "inherited_optimizer_updates": 81, "parent_completed_microbatches": 653,
            "parent_applied_prefix": 648, "discarded_parent_pending_microbatches": 5,
            "accumulation": accumulation, "epoch_limit": 5, "queues": queues, "queue_update_offsets": offsets,
            "validation_example_ids": [row["example_id"] for row in rows if row["split"] == "validation" and row["example_id"] in retained],
            "test_example_ids": [row["example_id"] for row in rows if row["split"] == "test" and row["example_id"] in retained]}


def queue_ids(state, epoch):
    if 0 <= epoch < state["epoch_limit"]:
        return state["queues"][epoch]
    if epoch == state["epoch_limit"]:
        return []  # A completed five-epoch cursor is terminal, never another pass.
    raise ValueError("Selected epoch exceeds the original five-epoch scope")


def cursor_identity(state, epoch):
    return {"manifest_sha256": state["manifest_sha256"], "transition_sha256": state["transition_sha256"],
            "parent_manifest_sha256": state["parent_manifest_sha256"], "inherited_optimizer_updates": 81,
            "queue_update_offset": state["queue_update_offsets"][epoch]}


def validate_selected_cursor(state, cursor, updates, accumulation):
    from .checkpoint import validate_cursor
    epoch = cursor["epoch_index_zero_based"]
    ordered = queue_ids(state, epoch)
    validate_cursor(cursor, ordered, accumulation)
    if cursor.get("selected") != cursor_identity(state, epoch) or accumulation != state["accumulation"]:
        raise ValueError("Selected cursor/selection/transition/update offset changed")
    completed_groups = math.ceil((cursor["next_index"] - cursor["pending_microbatches"]) / accumulation)
    if updates != state["queue_update_offsets"][epoch] + completed_groups:
        raise ValueError("Selected optimizer update count differs from the inherited offset and queue cursor")
    if epoch == state["epoch_limit"] and not cursor.get("training_finished"):
        raise ValueError("No fresh sixth epoch is permitted")
    return cursor


def load_selected_checkpoint(directory, config, source, dataset_hash, encoded_identity, membership,
                             transition_receipt, transition_sha256):
    from .checkpoint import _restore_partial_payload, _verify_inventory
    from .train import learner_sources
    receipt = _read(transition_receipt)
    parent_directory = receipt["parent_directory"]
    parent_metadata, parent_partial, receipt = verify_transition(
        parent_directory, config, source, dataset_hash, encoded_identity, membership, transition_receipt, transition_sha256)
    state = build_selection_state(membership, parent_partial["cursor"], config["seed"],
                                  config["gradient_accumulation_steps"], receipt, transition_sha256)
    directory = Path(directory).resolve()
    initial = directory == Path(parent_directory).resolve()
    if initial:
        ids = queue_ids(state, 0)
        cursor = {"phase": "train", "epoch_index_zero_based": 0, "next_index": 0, "ordered_example_ids": ids,
                  "pending_microbatches": 0, "accumulation_divisor": min(len(ids), config["gradient_accumulation_steps"]),
                  "accumulated_loss": 0., "selected": cursor_identity(state, 0)}
        metadata, partial = parent_metadata, {**parent_partial, "cursor": cursor}
    else:
        manifest = _read(directory / "partial-manifest.json")
        if manifest.get("kind") != "stage1-selected-partial-checkpoint" or manifest.get("schema_version") != 3:
            raise ValueError("Filtered continuation requires an explicit selected checkpoint format")
        _verify_inventory(directory, manifest["files"], excluded=["partial-manifest.json"])
        metadata, partial = _read(directory / "checkpoint.partial.json"), _read(directory / "partial-state.json")
        if _read(directory / "selection-state.json") != state:
            raise ValueError("Saved exact membership, transition, queues or update offsets changed")
        if (metadata["config"] != config or metadata["base_model"] != source
                or metadata["learner_source_hashes"] != learner_sources()
                or metadata["dataset_manifest_sha256"] != dataset_hash or metadata["encoded_identity"] != encoded_identity):
            raise ValueError("Selected checkpoint source/config/base/data/encoding pins changed")
        cursor = partial["cursor"]
    validate_selected_cursor(state, cursor, metadata["optimizer_updates"], config["gradient_accumulation_steps"])
    if metadata["completed_epochs"] != cursor["epoch_index_zero_based"]:
        raise ValueError("Selected cursor and original epoch accounting differ")
    model, processor, optimizer, restored = _restore_partial_payload(
        directory, config, source, metadata, partial, discard_pending=initial)
    restored.update(selection_state=state, selection_transition_initial=initial,
                    inherited_optimizer_updates=81, discarded_parent_pending_microbatches=5 if initial else 0)
    return model, processor, optimizer, restored
