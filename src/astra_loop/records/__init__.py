"""Verified file references and durable experiment records."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import uuid


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def reference(path):
    return {"path": str(Path(path).resolve()), "sha256": digest(path)}


def write_record(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return reference(path)


def resolve(root, value):
    path = Path(value)
    return (path if path.is_absolute() else Path(root) / path).resolve()


def checked_reference(ref):
    path = Path(ref["path"]).resolve()
    if digest(path) != ref["sha256"]:
        raise ValueError("A saved file differs from its recorded identity")
    return path


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError("Use a simple nonempty identifier")
    return value


def durable_record(path, value):
    """Publish one immutable record only after its complete bytes reach disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    staging = path.with_name(f".{path.name}-{uuid.uuid4().hex}.tmp")
    with staging.open("x", encoding="utf-8") as stream:
        stream.write(canonical(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    staging.rename(path)
