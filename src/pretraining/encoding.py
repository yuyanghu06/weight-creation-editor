"""Encode saved whole demonstrations without truncating action supervision."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .model import ACTION_TOKEN


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_processor(snapshot, config, checkpoint_processor=None):
    from transformers import AutoProcessor
    location = checkpoint_processor or snapshot
    processor = AutoProcessor.from_pretrained(
        str(location), local_files_only=True,
        size={"shortest_edge": config["images"]["min_pixels"],
              "longest_edge": config["images"]["max_pixels"]})
    processor.tokenizer.add_special_tokens({"extra_special_tokens": [ACTION_TOKEN]},
                                           replace_extra_special_tokens=False)
    processor.tokenizer.padding_side = "right"
    return processor


def encode_trace(processor, trace, max_tokens):
    # The template reads only image paths explicitly supplied by the saved trace.
    encoded = processor.apply_chat_template(trace["messages"], tokenize=True,
                                            add_generation_prompt=False, enable_thinking=False,
                                            return_dict=True, return_tensors="pt")
    model_inputs = {k: v for k, v in encoded.items() if isinstance(v, torch.Tensor)}
    ids = model_inputs["input_ids"]
    if ids.shape[0] != 1:
        raise ValueError("The initial runner accepts exactly one whole demonstration per microbatch")
    length = ids.shape[1]
    if length > max_tokens:
        raise ValueError(f"{trace['example_id']} has {length} tokens, exceeding {max_tokens}; nothing was truncated")
    marker_id = processor.tokenizer.convert_tokens_to_ids(ACTION_TOKEN)
    positions = ids[0].eq(marker_id).nonzero(as_tuple=False).flatten()
    if positions.numel() != len(trace["actions"]) or positions.numel() == 0 or positions.min() < 1:
        raise ValueError(f"{trace['example_id']}: action markers do not align one-to-one with saved labels")
    return {"model_inputs": model_inputs, "marker_positions": positions,
            "vectors": torch.tensor([a["vector"] for a in trace["actions"]], dtype=torch.float32),
            "returns": torch.tensor([a["return_to_text"] for a in trace["actions"]], dtype=torch.float32)}


def cache_identity(prepared_directory, snapshot_revision, config):
    content = {"dataset_manifest_sha256": file_hash(Path(prepared_directory) / "manifest.json"),
               "base_revision": snapshot_revision, "action_token": ACTION_TOKEN,
               "max_sequence_tokens": config["max_sequence_tokens"], "images": config["images"],
               "encoding_source_sha256": file_hash(__file__)}
    identity = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    return identity, content


def prepare_encodings(prepared_directory, cache_directory, processor, config, revision,
                      progress=None, max_examples=None):
    from .dataset import load_traces
    prepared_directory, cache_directory = Path(prepared_directory), Path(cache_directory)
    identity, pins = cache_identity(prepared_directory, revision, config)
    directory = cache_directory / identity
    directory.mkdir(parents=True, exist_ok=True)
    traces = load_traces(prepared_directory)
    if max_examples is not None:
        traces = traces[:max_examples]
    rows = []
    for index, trace in enumerate(traces, 1):
        path = directory / (trace["example_id"] + ".pt")
        source_digest = hashlib.sha256(json.dumps(trace, sort_keys=True).encode()).hexdigest()
        meta_path = path.with_suffix(".json")
        cached = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        if not (path.exists() and cached and cached["trace_sha256"] == source_digest
                and cached["encoded_sha256"] == file_hash(path)):
            value = encode_trace(processor, trace, config["max_sequence_tokens"])
            torch.save(value, path)
            cached = {"example_id": trace["example_id"], "group_id": trace["group_id"],
                      "split": trace["split"], "trace_sha256": source_digest,
                      "tokens": value["model_inputs"]["input_ids"].shape[1],
                      "actions": len(trace["actions"]), "encoded_sha256": file_hash(path),
                      "path": str(path.resolve())}
            write_json(meta_path, cached)
        rows.append(cached)
        if progress is not None:
            progress(index, len(traces), cached)
    result = {"schema_version": 1, "identity": identity, "pins": pins, "examples": len(rows),
              "actions": sum(row["actions"] for row in rows),
              "max_tokens": max(row["tokens"] for row in rows), "rows": rows}
    # A partial smoke cache must never masquerade as the complete dataset cache.
    name = "manifest.json" if max_examples is None else "smoke-manifest.json"
    write_json(directory / name, result)
    return result


def read_encoding(row, device):
    if file_hash(row["path"]) != row["encoded_sha256"]:
        raise ValueError("A prepared tensor cache changed after encoding")
    value = torch.load(row["path"], map_location="cpu", weights_only=True)
    value["model_inputs"] = {k: v.to(device) for k, v in value["model_inputs"].items()}
    for key in ("marker_positions", "vectors", "returns"):
        value[key] = value[key].to(device)
    return value
