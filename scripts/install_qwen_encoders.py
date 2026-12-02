"""Download only the Qwen3.5-0.8B input weights used by the controller."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
MODEL_URL = f"https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/{REVISION}"
SHARD_NAME = "model.safetensors-00001-of-00001.safetensors"
SHARD_SIZE = 1_746_942_600
HEADER_END = 59_848
HEADER_SHA256 = "b30e0e919db8a7d195d077a74673d1075e43bc55aece77656e075d95b5dcdf0d"
TEXT_WEIGHT = "model.language_model.embed_tokens.weight"
VISION_PREFIX = "model.visual."
DEFAULT_OUTPUT = Path("models/qwen3.5-0.8b-encoders")

# Offsets are absolute and the end is exclusive. Each digest covers only that span.
WEIGHT_SPANS = {
    (70_216, 508_629_576): "3247e63f0f265462e2fba5316dfb2819941ea8ed62ab5b2c4904e4aab5b9d7aa",
    (1_504_851_080, 1_706_036_872): "5ff8e75a475a39c94dd49d6adf43574a0b3c6ed1ba1ce291fb8d077c6a4e22eb",
}
SUPPORT_FILES = {
    "config.json": "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "LICENSE": "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a",
}


def download(name, destination, expected_hash, *, span=None):
    headers = {"Accept-Encoding": "identity"}
    if span is not None:
        start, end = span
        headers["Range"] = f"bytes={start}-{end - 1}"
    request = Request(f"{MODEL_URL}/{name}", headers=headers)
    digest = hashlib.sha256()
    with urlopen(request, timeout=60) as response:
        if span is not None:
            expected_range = f"bytes {start}-{end - 1}/{SHARD_SIZE}"
            if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                raise ValueError(f"Hugging Face did not return the requested range {expected_range}")
            remaining = end - start
        else:
            remaining = None
        while remaining is None or remaining > 0:
            chunk = response.read(1024 * 1024 if remaining is None else min(1024 * 1024, remaining))
            if not chunk:
                break
            destination.write(chunk)
            digest.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    if remaining not in (None, 0) or digest.hexdigest() != expected_hash:
        raise ValueError(f"Downloaded bytes did not match the pinned revision for {name}")


def encoder_header(source):
    # SafeTensors starts with an 8-byte header length, followed by JSON.
    # Tensor offsets in that JSON are relative to the start of its binary payload.
    payload_start = 8 + struct.unpack_from("<Q", source)[0]
    tensors = json.loads(source[8:payload_start])
    selected = {
        name: tensor for name, tensor in tensors.items()
        if name == TEXT_WEIGHT or name.startswith(VISION_PREFIX)
    }
    header = {}
    spans = []
    offset = 0
    for name, tensor in sorted(selected.items(), key=lambda item: item[1]["data_offsets"]):
        start, end = tensor["data_offsets"]
        source_start, source_end = start + payload_start, end + payload_start
        if spans and spans[-1][1] == source_start:
            spans[-1] = (spans[-1][0], source_end)
        else:
            spans.append((source_start, source_end))
        next_offset = offset + end - start
        header[name] = {**tensor, "data_offsets": [offset, next_offset]}
        offset = next_offset
    if spans != list(WEIGHT_SPANS):
        raise ValueError("Retained tensors do not match the pinned source ranges")
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    return struct.pack("<Q", len(encoded)) + encoded


def install(output):
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Install directory already exists: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staged = Path(temporary) / "snapshot"
        staged.mkdir()
        source_header = io.BytesIO()
        download(SHARD_NAME, source_header, HEADER_SHA256, span=(0, HEADER_END))
        with (staged / "model.safetensors").open("wb") as weights:
            weights.write(encoder_header(source_header.getvalue()))
            for span, digest in WEIGHT_SPANS.items():
                size_mb = (span[1] - span[0]) / 1_000_000
                print(f"Downloading {size_mb:.1f} MB of encoder weights...", flush=True)
                download(SHARD_NAME, weights, digest, span=span)
        for name, digest in SUPPORT_FILES.items():
            with (staged / name).open("wb") as destination:
                download(name, destination, digest)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Install directory already exists: {output}")
        staged.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help=f"Local install directory (default: {DEFAULT_OUTPUT})")
    args = parser.parse_args()
    try:
        output = install(args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not install Qwen encoders: {exc}\n")
    print(f"Installed Qwen encoders in {output}")


if __name__ == "__main__":
    main()
