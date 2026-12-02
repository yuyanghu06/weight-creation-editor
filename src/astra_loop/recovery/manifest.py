"""Atomically save a study's restart information and verify its file references."""

import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


SCHEMA_VERSION = 1


def sha256_value(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def checked_file_reference(ref, directory=None):
    if not isinstance(ref, dict) or not _nonempty(ref.get("path")) or not sha256_value(ref.get("sha256")):
        raise ValueError("A resume file reference requires a path and a SHA-256 hash")
    path = Path(ref["path"])
    if not path.is_absolute():
        if directory is None:
            raise ValueError("Load relative file references through ResumeStore")
        path = directory / path
    path = path.resolve()
    try:
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as error:
        raise ValueError(f"Cannot read a file referenced by the resume record: {path}") from error
    if actual != ref["sha256"].lower():
        raise ValueError(f"A file referenced by the resume record changed: {path}")
    return {**ref, "path": str(path)}


def checked_model(manifest):
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != SCHEMA_VERSION):
        raise ValueError("Unsupported Astra resume schema")
    model = manifest.get("model")
    if (not isinstance(model, dict) or not _nonempty(model.get("version_id"))
            or "manifest_ref" not in model or not sha256_value(model.get("state_sha256"))):
        raise ValueError("A resume record requires a model version, snapshot reference and weight checksum")
    checkpoint = model.get("original_checkpoint")
    if (not isinstance(checkpoint, dict) or not _nonempty(checkpoint.get("path"))
            or not sha256_value(checkpoint.get("manifest_sha256"))):
        raise ValueError("A resume record must identify the original checkpoint and its manifest hash")
    return model


def _verify_binding_refs(value, directory):
    if isinstance(value, list):
        for item in value:
            _verify_binding_refs(item, directory)
    elif isinstance(value, dict):
        if "path" in value and "sha256" in value:
            checked_file_reference(value, directory)
        for item in value.values():
            _verify_binding_refs(item, directory)


def _json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


class ResumeStore:
    """One atomic resume file for the study identified by the supplied binding."""

    def __init__(self, path, binding):
        if not isinstance(binding, dict):
            raise ValueError("A resume store requires a study binding")
        self.path = Path(path).resolve()
        self._binding_bytes = _json_bytes(binding)

    def _check(self, manifest):
        model = checked_model(manifest)
        if _json_bytes(manifest.get("binding")) != self._binding_bytes:
            raise ValueError("The resume record belongs to a different study configuration")
        if not isinstance(manifest.get("progress"), dict) or not isinstance(manifest.get("simulator"), dict):
            raise ValueError("A resume record requires experiment progress and simulator details")
        _verify_binding_refs(manifest["binding"], self.path.parent)
        if model["manifest_ref"] is not None:
            model["manifest_ref"] = checked_file_reference(model["manifest_ref"], self.path.parent)
        return manifest

    def load(self):
        """Read the record and verify the study binding and saved weight reference."""
        manifest = json.loads(self.path.read_bytes())
        _json_bytes(manifest)
        return self._check(manifest)

    def save(self, *, model, progress, simulator):
        """Replace the resume file only after its complete new contents are durable."""
        manifest = {"schema_version": SCHEMA_VERSION, "binding": json.loads(self._binding_bytes),
                    "model": model, "progress": progress, "simulator": simulator}
        payload = _json_bytes(manifest)
        self._check(json.loads(payload))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None
        try:
            with NamedTemporaryFile(mode="wb", dir=self.path.parent, prefix=f".{self.path.name}.",
                                    suffix=".tmp", delete=False) as stream:
                temp_path = Path(stream.name)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_path, self.path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
        return {"path": str(self.path), "sha256": hashlib.sha256(payload).hexdigest()}
