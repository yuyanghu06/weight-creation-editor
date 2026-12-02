"""Encode Stage2 windows with exact assistant-only explanation supervision."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .dataset import ACTION_TOKEN
from .stage2_dataset import digest, load_windows, read, verify_source


def training_template(original):
    """Add in-memory generation spans without changing rendered text or token IDs."""
    generation = ("{% if message.stage2_supervise|default(false) %}{% generation %}"
                  "{{- content }}{% endgeneration %}{% else %}{{- content }}{% endif %}")
    patched = original
    for header in ("'<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n'",
                   "'<|im_start|>' + message.role + '\\n'"):
        old = "{{- " + header + " + content }}"
        if patched.count(old) != 1:
            raise ValueError("The pinned assistant template boundary changed")
        patched = patched.replace(old, "{{- " + header + " }}" + generation)
    return patched


def encode_window(processor, window, max_tokens):
    import torch

    original = processor.chat_template
    patched = training_template(original)
    kwargs = dict(tokenize=True, add_generation_prompt=False, enable_thinking=False,
                  return_dict=True, return_tensors="pt")
    baseline = processor.apply_chat_template(window["messages"], chat_template=original, **kwargs)
    encoded = processor.apply_chat_template(window["messages"], chat_template=patched,
                                             return_assistant_tokens_mask=True, **kwargs)
    ids = encoded["input_ids"]
    if ids.shape[0] != 1 or ids.shape[1] > max_tokens:
        raise ValueError(f"{window['window_id']}: whole window exceeds the token cap; nothing was truncated")
    for key, value in baseline.items():
        if isinstance(value, torch.Tensor) and (key not in encoded or not torch.equal(value, encoded[key])):
            raise ValueError("In-memory text masks changed the multimodal input IDs/images")
    mask = torch.as_tensor(encoded["assistant_masks"], dtype=torch.bool).reshape(ids.shape)
    marker_id = processor.tokenizer.convert_tokens_to_ids(ACTION_TOKEN)
    marker_mask = ids.eq(marker_id) & mask
    positions = marker_mask[0].nonzero(as_tuple=False).flatten()
    text_positions = (mask[0] & ~ids[0].eq(marker_id)).nonzero(as_tuple=False).flatten()
    if len(positions) != len(window["actions"]) or not len(text_positions) or min(positions.min(), text_positions.min()) < 1:
        raise ValueError("Assistant text and action targets do not match their saved window")
    forbidden = {processor.tokenizer.convert_tokens_to_ids(token) for token in (
        "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>")}
    if any(bool(mask[0, index]) for index, token in enumerate(ids[0].tolist()) if token in forbidden):
        raise ValueError("Supplied context or template scaffolding entered the explanation loss")
    segments, segment = [], []
    for token, selected in zip(ids[0].tolist(), mask[0].tolist()):
        if selected and token != marker_id:
            segment.append(token)
        elif segment:
            segments.append(processor.tokenizer.decode(segment, skip_special_tokens=False))
            segment = []
    if segment:
        segments.append(processor.tokenizer.decode(segment, skip_special_tokens=False))
    if segments != window["explanations"]:
        raise ValueError("Supervised tokens do not decode to the original verbatim explanations")
    return {"model_inputs": {key: value for key, value in encoded.items()
                             if isinstance(value, torch.Tensor) and key != "assistant_masks"},
            "marker_positions": positions, "text_positions": text_positions,
            "text_targets": ids[0].index_select(0, text_positions),
            "vectors": torch.tensor([action["vector"] for action in window["actions"]], dtype=torch.float32),
            "returns": torch.tensor([action["return_to_text"] for action in window["actions"]], dtype=torch.float32)}


def prepare_encodings(config, processor):
    import torch
    from .checkpoint import durable_json

    prepared = Path(config["prepared_directory"])
    manifest = read(prepared / "manifest.json")
    source = verify_source(config["project_root"], config["accepted_source"])
    if source != manifest["source_identity"]:
        raise ValueError("Accepted Stage2 source changed before encoding")
    pins = {"prepared_manifest_sha256": digest(prepared / "manifest.json"), "source_identity": source,
            "parent": config["parent_checkpoint"], "model_revision": config["model_revision"],
            "max_sequence_tokens": config["max_sequence_tokens"], "images": config["images"],
            "template_sha256": hashlib.sha256(processor.chat_template.encode()).hexdigest(),
            "training_template_sha256": hashlib.sha256(training_template(processor.chat_template).encode()).hexdigest(),
            "encoder_sha256": digest(__file__), "mask_policy": "verbatim_target_assistant_text_only_marker_separate_causal_shift_one"}
    identity = hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()
    directory = Path(config["encoding_cache"]) / identity
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for window in load_windows(prepared):
        path = directory / (window["window_id"] + ".pt")
        window_hash = hashlib.sha256(json.dumps(window, sort_keys=True).encode()).hexdigest()
        meta = path.with_suffix(".json")
        cached = read(meta) if meta.exists() else None
        if not (path.exists() and cached and cached["window_sha256"] == window_hash and digest(path) == cached["encoded_sha256"]):
            value = encode_window(processor, window, config["max_sequence_tokens"])
            torch.save(value, path)
            cached = {"window_id": window["window_id"], "example_id": window["example_id"], "group_id": window["group_id"],
                      "split": window["split"], "window_sha256": window_hash, "tokens": value["model_inputs"]["input_ids"].shape[1],
                      "actions": len(window["actions"]), "text_tokens": value["text_positions"].numel(),
                      "mask_sha256": hashlib.sha256(value["text_positions"].numpy().tobytes() + value["marker_positions"].numpy().tobytes()).hexdigest(),
                      "path": str(path.resolve()), "encoded_sha256": digest(path)}
            durable_json(meta, cached)
        rows.append(cached)
    if (len(rows) != 49 or sum(row["actions"] for row in rows) != 141
            or sum(row["split"] == "train" for row in rows) != 37
            or sum(row["actions"] for row in rows if row["split"] == "train") != 103
            or sum(row["text_tokens"] for row in rows) < 141):
        raise ValueError("Encoded Stage2 windows lost an action or explanation target")
    result = {"schema_version": 1, "identity": identity, "pins": pins, "windows": len(rows), "actions": 141,
              "text_tokens": sum(row["text_tokens"] for row in rows), "max_tokens": max(row["tokens"] for row in rows), "rows": rows}
    durable_json(directory / "manifest.json", result)
    return result


def read_encoding(row, device):
    import torch
    if digest(row["path"]) != row["encoded_sha256"]:
        raise ValueError("A Stage2 tensor or target mask changed")
    value = torch.load(row["path"], map_location="cpu", weights_only=True)
    value["model_inputs"] = {key: item.to(device) for key, item in value["model_inputs"].items()}
    for key in ("marker_positions", "text_positions", "text_targets", "vectors", "returns"):
        value[key] = value[key].to(device)
    return value
