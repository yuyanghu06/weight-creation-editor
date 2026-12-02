"""Versioned reasoning/movement masks with supplied markers excluded from language loss."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .model import ACTION_TOKEN
from .reasoning_dataset import canonical, digest, read, load_windows


def encode_window(processor, window, max_tokens=None, *, native_max_tokens=None):
    import torch
    from .reasoning_format import reasoning_template
    options = dict(tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt")
    def encode(**kwargs):
        return processor.apply_chat_template(window["messages"], **options, **kwargs)
    plain = encode(chat_template=reasoning_template(processor.chat_template))
    text = encode(chat_template=reasoning_template(processor.chat_template, supervise=True), return_assistant_tokens_mask=True)
    action = encode(chat_template=reasoning_template(processor.chat_template, action_mask=True), return_assistant_tokens_mask=True)
    ids = plain["input_ids"]
    native = native_max_tokens if native_max_tokens is not None else getattr(processor.tokenizer, "model_max_length", None)
    if type(native) is not int or native < 1:
        raise ValueError("Bind the actual model context length before encoding")
    if max_tokens is not None and max_tokens > native:
        raise ValueError("Chosen context exceeds the actual model max_position_embeddings constraint")
    effective = native if max_tokens is None else max_tokens
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] > effective:
        raise ValueError("Full reasoning episode exceeds the actual/configured context; nothing was truncated")
    for other in (text, action):
        for key, value in plain.items():
            if isinstance(value, torch.Tensor) and (key not in other or not torch.equal(value, other[key])):
                raise ValueError("Reasoning supervision changed rendered multimodal input")
    marker_id = processor.tokenizer.convert_tokens_to_ids(ACTION_TOKEN)
    text_mask = torch.as_tensor(text["assistant_masks"], dtype=torch.bool).reshape(ids.shape)[0]
    action_mask = torch.as_tensor(action["assistant_masks"], dtype=torch.bool).reshape(ids.shape)[0]
    positions = (action_mask & ids[0].eq(marker_id)).nonzero(as_tuple=False).flatten()
    generated = (text_mask & ids[0].eq(marker_id)).nonzero(as_tuple=False).flatten()
    words = (text_mask & ~ids[0].eq(marker_id)).nonzero(as_tuple=False).flatten()
    if (positions.numel() != len(window["actions"]) or not positions.numel() or positions.min() < 1
            or generated.numel() != sum(a["mode"] == "reasoning" for a in window["actions"])):
        raise ValueError("Reasoning/action positions differ from the recorded groups")
    supplied = [int(p) for p, a in zip(positions, window["actions"]) if a["mode"] == "motor"]
    if any(bool(text_mask[p]) for p in supplied):
        raise ValueError("Controller-supplied markers entered language supervision")
    return {"model_inputs": {k: v for k, v in plain.items() if isinstance(v, torch.Tensor)},
            "action_positions": positions, "generated_marker_positions": generated,
            "text_positions": words, "text_targets": ids[0].index_select(0, words),
            "vectors": torch.tensor([a["vector"] for a in window["actions"]], dtype=torch.float32),
            "returns": torch.tensor([a["return_to_text"] for a in window["actions"]], dtype=torch.float32)}


def prepare_encodings(config, processor):
    import torch
    from .checkpoint import durable_json
    from .reasoning_format import reasoning_template, FORMAT_VERSION
    prepared = Path(config["prepared_directory"])
    pins = {"format_version": FORMAT_VERSION, "prepared_sha256": digest(prepared / "manifest.json"),
            "template_sha256": hashlib.sha256(reasoning_template(processor.chat_template).encode()).hexdigest(),
            "encoder_sha256": digest(__file__), "format_source_sha256": digest(Path(__file__).with_name("reasoning_format.py")),
            "max_sequence_tokens": config.get("max_sequence_tokens"), "native_context": config.get("native_context"),
            "images": config["images"]}
    identity = hashlib.sha256(canonical(pins).encode()).hexdigest()
    directory = Path(config["encoding_cache"]) / identity
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for window in load_windows(prepared):
        name = hashlib.sha256(window["window_id"].encode()).hexdigest()
        path, meta = directory / (name + ".pt"), directory / (name + ".json")
        whash = hashlib.sha256(canonical(window).encode()).hexdigest()
        cached = read(meta) if meta.exists() else None
        if not (path.exists() and cached and cached["window_sha256"] == whash and digest(path) == cached["encoded_sha256"]):
            value = encode_window(processor, window, config.get("max_sequence_tokens"),
                                  native_max_tokens=config.get("native_context", {}).get("tokens"))
            torch.save(value, path)
            cached = {"window_id": window["window_id"], "example_id": window["example_id"], "split": window["split"],
                      "window_sha256": whash, "path": str(path.resolve()), "encoded_sha256": digest(path),
                      "tokens": value["model_inputs"]["input_ids"].shape[1], "actions": len(window["actions"]),
                      "text_tokens": value["text_positions"].numel(), "generated_markers": value["generated_marker_positions"].numel()}
            durable_json(meta, cached)
        rows.append(cached)
    result = {"schema_version": FORMAT_VERSION, "identity": identity, "pins": pins, "rows": rows}
    durable_json(directory / "manifest.json", result)
    return result


def read_encoding(row, device):
    import torch
    if digest(row["path"]) != row["encoded_sha256"]:
        raise ValueError("A reasoning tensor/target mask changed")
    value = torch.load(row["path"], map_location="cpu", weights_only=True)
    return {key: {k: v.to(device) for k, v in item.items()} if key == "model_inputs" else item.to(device)
            for key, item in value.items()}
