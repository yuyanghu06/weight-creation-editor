"""Export checked successful targets as eight-number arrays, with a separate index."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from . import records


def _vector(value):
    if not isinstance(value, list) or len(value) != 8:
        raise ValueError("Every exported target must have exactly eight entries")
    motors = value[:6]
    if any(isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number)
           for number in motors):
        raise ValueError("Joint entries must be finite numbers")
    controls = value[6:]
    if any(number not in (False, True, 0, 1) for number in controls):
        raise ValueError("Stop controls must be zero or one")
    if any(motors) and any(controls):
        raise ValueError("Movement and controls cannot occur in one target")
    return [*motors, *[int(number) for number in controls]]


def export_vectors(config_path, output_directory, index_path) -> dict:
    config_path = Path(config_path).resolve()
    config = records.read_json(config_path)
    root = Path(config["project_root"]).resolve()
    output_directory, index_path = Path(output_directory).resolve(), Path(index_path).resolve()
    if index_path == output_directory or index_path.is_relative_to(output_directory):
        raise ValueError("The input/audit index must stay outside the pure-vector directory")
    data_root = Path(config["data_root"])
    data_root = data_root if data_root.is_absolute() else root / data_root
    for phase in ("phase_1", "phase_2"):
        originals = (data_root / phase).resolve()
        if output_directory == originals or output_directory.is_relative_to(originals):
            raise ValueError("Training exports must not be written into original example folders")
        if index_path == originals or index_path.is_relative_to(originals):
            raise ValueError("The input/audit index must not overwrite original example data")
    manifest_path = Path(config["batch_manifest_path"])
    manifest_path = manifest_path if manifest_path.is_absolute() else root / manifest_path
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != config["batch_manifest_sha256"]:
        raise ValueError("The pinned export manifest has changed")
    manifest = records.read_json(manifest_path)
    rows, links, excluded = [], [], []
    checked_examples = 0
    for item in manifest["examples"]:
        example_id = records._id(item["example_id"])
        request_path = Path(item["request_path"])
        request_path = request_path if request_path.is_absolute() else root / request_path
        if hashlib.sha256(request_path.read_bytes()).hexdigest() != item["request_sha256"]:
            raise ValueError("A pinned export request has changed")
        request = records.read_json(request_path)
        if request.get("phase") != "phase_1":
            raise ValueError("This export accepts only the selected Phase 1 examples")
        example = data_root / "phase_1" / example_id
        if not (example / "final/record.json").exists():
            excluded.append({"example_id": example_id, "reason": "not_finalized"})
            continue
        records.check_example(example)
        record = records.read_json(example / "final/record.json")
        if record.get("outcome") != "successful" or record.get("positive_target") is not True:
            excluded.append({"example_id": example_id, "reason": record.get("outcome", "not_positive")})
            continue
        targets = records.read_json(example / "final/targets.json")
        if targets.get("has_uncertain_execution") is not False:
            raise ValueError("An uncertain execution cannot enter the positive vector export")
        checked_examples += 1
        for position, target in enumerate(targets["targets"], 1):
            rows.append(_vector(target["vector"]))
            links.append({"line": len(rows), "example_id": example_id, "target_index": position,
                          "input_ref": record["input_ref"], "request_ref": record["request_ref"],
                          "event_sequence": target["event_sequence"], "turn_id": target["turn_id"],
                          "source_refs": target["source_refs"],
                          "attempt_path": str(example / "raw" / record["selected_attempt"])})
    content = b"".join((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode() for row in rows)
    output_directory.mkdir(parents=True, exist_ok=True)
    vector_path = output_directory / "vectors.jsonl"
    # The dedicated folder contains only numeric targets; all audit fields live elsewhere.
    if any(path.name != "vectors.jsonl" for path in output_directory.iterdir()):
        raise ValueError("The pure-vector output directory contains other files")
    vector_path.write_bytes(content)
    index = {"schema_version": 1, "vector_path": str(vector_path),
             "vector_sha256": hashlib.sha256(content).hexdigest(),
             "manifest_path": str(manifest_path), "manifest_sha256": config["batch_manifest_sha256"],
             "positive_examples": checked_examples, "vectors": len(rows), "excluded": excluded,
             "inputs": "Instructions, original images and measured state remain in the separate input references below.",
             "links": links}
    from .batch import atomic_json
    atomic_json(index_path, index)
    return {"vector_path": str(vector_path), "index_path": str(index_path),
            "positive_examples": checked_examples, "vectors": len(rows), "excluded": len(excluded),
            "vector_sha256": index["vector_sha256"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--index-path", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(export_vectors(args.config, args.output_directory, args.index_path), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
