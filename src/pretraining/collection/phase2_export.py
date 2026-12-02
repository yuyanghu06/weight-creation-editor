"""Export positive Phase 2 vectors and their separate chronological text links."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

from . import records
from .batch import atomic_json
from .export import _vector


def _serialize(attempt):
    source = Path(__file__).resolve().parents[2] / "data-parser" / "phase2.py"
    spec = importlib.util.spec_from_file_location("phase2_training_serializer", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.serialize_attempt(attempt)


def export_phase2(config_path, output_directory, sequence_path, index_path) -> dict:
    config_path = Path(config_path).resolve()
    config = records.read_json(config_path)
    if config.get("phase2_execution_mode") != "astra_goal":
        raise ValueError("Phase 2 export requires the explicit astra_goal configuration")
    root = Path(config["project_root"]).resolve()

    def project_path(value):
        path = Path(value)
        return (path if path.is_absolute() else root / path).resolve()

    data_root = project_path(config["data_root"])
    output_directory, sequence_path, index_path = map(lambda value: Path(value).resolve(),
                                                     (output_directory, sequence_path, index_path))
    destinations = (sequence_path, index_path)
    if sequence_path == index_path:
        raise ValueError("Sequence and index files must have separate destinations")
    if any(path == output_directory or path.is_relative_to(output_directory) for path in destinations):
        raise ValueError("Text, sequence and audit links must stay outside the pure-vector directory")
    originals = (data_root / "phase_1", data_root / "phase_2")
    if any(path == data_root or any(path == original or path.is_relative_to(original)
                                   for original in originals)
           for path in (output_directory, *destinations)):
        raise ValueError("Exports must not overwrite original Phase 1 or Phase 2 collection data")
    if any(path.is_relative_to(output_directory) for path in (config_path,)):
        raise ValueError("The numerical directory must be dedicated to exported vectors")
    manifest_path = project_path(config["batch_manifest_path"])
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != config["batch_manifest_sha256"]:
        raise ValueError("The pinned Phase 2 export manifest changed")
    manifest = records.read_json(manifest_path)
    items = manifest["examples"]
    identities = [records._id(item["example_id"]) for item in items]
    if not identities or len(set(identities)) != len(identities):
        raise ValueError("The Phase 2 export manifest must contain distinct examples")
    if len(items) != config.get("budget", {}).get("max_examples", len(items)):
        raise ValueError("Final Phase 2 export requires the whole pinned example scope")
    source_paths = {config_path, manifest_path}
    source_paths.update(project_path(item["request_path"]) for item in items)
    vector_path = output_directory / "vectors.jsonl"
    if any(path in source_paths for path in (vector_path, *destinations)):
        raise ValueError("Export files must not overwrite pinned collection configuration or requests")
    if config.get("phase1_handoff_ref"):
        handoff = records.read_json(records._verify_reference(config["phase1_handoff_ref"]))
        if "all1000_data_baseline_ref" not in handoff:
            raise ValueError("Phase 2 export requires the completed-1,000 Phase 1 protection baseline")
        baseline = records.read_json(records._verify_reference(handoff["all1000_data_baseline_ref"]))
        if baseline.get("example_count") != 1000 or baseline.get("file_count") != len(baseline["files"]):
            raise ValueError("The completed Phase 1 protection inventory changed")
        protected = {project_path(item["path"]) for item in baseline["files"]}
        if any(path in protected for path in (vector_path, *destinations)):
            raise ValueError("Exports must not overwrite protected completed Phase 1 files")
    rows, links, demonstrations, excluded = [], [], [], []
    for item in items:
        example_id = records._id(item["example_id"])
        request_path = project_path(item["request_path"])
        if hashlib.sha256(request_path.read_bytes()).hexdigest() != item["request_sha256"]:
            raise ValueError("A pinned Phase 2 export request changed")
        request = records.read_json(request_path)
        if request.get("phase") != "phase_2" or request.get("example_id") != example_id:
            raise ValueError("The Phase 2 manifest contains a different phase or identity")
        example = data_root / "phase_2" / example_id
        if not (example / "final/record.json").is_file():
            raise ValueError("Final Phase 2 export requires every pinned example finalized: " + example_id)
        records.check_example(example)
        record = records.read_json(example / "final/record.json")
        if record["request_ref"]["sha256"] != item["request_sha256"]:
            raise ValueError("Saved Phase 2 record differs from its pinned request: " + example_id)
        attempt = example / "raw" / records._id(record["selected_attempt"])
        serialized = _serialize(attempt)
        if (record.get("outcome") != "successful" or record.get("positive_target") is not True
                or serialized["has_uncertain_execution"] or not serialized["quality"]["complete"]):
            excluded.append({"example_id": example_id,
                             "reason": ("uncertain_execution" if serialized["has_uncertain_execution"]
                                        else "explanation_quality" if not serialized["quality"]["complete"]
                                        else record.get("outcome", "not_positive")),
                             "outcome": record.get("outcome"), "quality": serialized["quality"]})
            continue
        saved_path = records._verify_reference(record["phase2_sequence_ref"])
        if saved_path != example / "final/phase2-sequence.json" or records.read_json(saved_path) != serialized:
            raise ValueError("Saved Phase 2 sequence differs from the selected attempt")
        first_line = len(rows) + 1
        split_group = record.get("split_group", example_id)
        for target in serialized["vector_links"]:
            rows.append(_vector(target["vector"]))
            links.append({"line": len(rows), "example_id": example_id,
                          "attempt_id": record["selected_attempt"], "split_group": split_group,
                          "vector_index": target["vector_index"],
                          "event_sequence": target["event_sequence"], "turn_id": target["turn_id"],
                          "input_ref": record["input_ref"], "request_ref": record["request_ref"],
                          "source_refs": target["source_refs"], "attempt_path": str(attempt)})
        demonstration = deepcopy(serialized)
        demonstration.pop("vectors")
        demonstration.pop("vector_links")
        demonstration.update(split_group=split_group, attempt_path=str(attempt),
                             input_ref=record["input_ref"], request_ref=record["request_ref"],
                             vector_line_start=first_line, vector_line_count=len(serialized["vectors"]))
        for entry in demonstration["sequence"]:
            if "vector_index" in entry:
                entry["vector_line"] = first_line + entry["vector_index"] - 1
        demonstrations.append(demonstration)
    vector_content = b"".join((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
                              for row in rows)
    sequence_content = b"".join((json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
                                for value in demonstrations)
    if output_directory.exists() and any(path.name != "vectors.jsonl" for path in output_directory.iterdir()):
        raise ValueError("The pure-vector output directory contains other files")
    output_directory.mkdir(parents=True, exist_ok=True)
    vector_path.write_bytes(vector_content)
    sequence_path.parent.mkdir(parents=True, exist_ok=True)
    sequence_path.write_bytes(sequence_content)
    index = {"schema_version": 1, "phase": "phase_2", "manifest_path": str(manifest_path),
             "manifest_sha256": config["batch_manifest_sha256"],
             "vector_path": str(vector_path), "vector_sha256": hashlib.sha256(vector_content).hexdigest(),
             "sequence_path": str(sequence_path), "sequence_sha256": hashlib.sha256(sequence_content).hexdigest(),
             "finalized_examples": len(items), "collection_complete": True,
             "positive_examples": len(demonstrations), "vectors": len(rows),
             "excluded": excluded, "links": links,
             "split_rule": "Keep each whole demonstration and split_group together before making windows."}
    atomic_json(index_path, index)
    return {key: value for key, value in index.items() if key not in ("links", "excluded")} | {
        "index_path": str(index_path), "excluded_examples": len(excluded)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--sequence-path", required=True)
    parser.add_argument("--index-path", required=True)
    arguments = parser.parse_args(argv)
    print(json.dumps(export_phase2(arguments.config, arguments.output_directory,
                                  arguments.sequence_path, arguments.index_path), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
