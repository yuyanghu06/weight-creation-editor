"""Immutable controller architectures, exact float32 weights, and direct edits."""
from collections.abc import Mapping
from pathlib import Path
import os
import uuid

from ..records import checked_reference, durable_record, identifier, read_json, reference


def _has_explicit_feedforward_depth(spec):
    return isinstance(spec, Mapping) and "feedforward_layer_count" in spec


def _network(spec):
    if _has_explicit_feedforward_depth(spec):
        from . import controller_network_deep as network
    else:
        from . import controller_network as network
    return network


def _implementation_refs(spec):
    source = Path(__file__)
    base = reference(source.with_name("controller_network.py"))
    if _has_explicit_feedforward_depth(spec):
        return {
            "implementation_ref": reference(source.with_name("controller_network_deep.py")),
            "base_implementation_ref": base,
        }
    return {"implementation_ref": base}


def _attributed_origin(legacy_kind, kind, arguments, **details):
    model = arguments.get("author_model")
    if model is None:
        return {"kind": legacy_kind, **details}
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Supply a nonempty author model when recording controller authorship")
    return {"kind": kind, "author_model": model, **details}


class ControllerStore:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def layout(spec):
        return dict(_network(spec).controller_schema(spec))

    @staticmethod
    def _read_source(arguments):
        import torch
        from safetensors.torch import load_file

        sources = [name for name in ("weights", "weights_ref") if name in arguments]
        if len(sources) > 1:
            raise ValueError("Supply inline weights or one verified SafeTensors file")
        if not sources:
            return {}
        if sources[0] == "weights_ref":
            return load_file(str(checked_reference(arguments["weights_ref"])), device="cpu")
        weights = arguments["weights"]
        if not isinstance(weights, dict):
            raise ValueError("Inline weights map parameter names to arrays")
        return {name: torch.tensor(values, dtype=torch.float32) for name, values in weights.items()}

    @staticmethod
    def _check(layout, tensors):
        import torch

        if set(layout) != set(tensors):
            missing, extra = set(layout) - tensors.keys(), tensors.keys() - layout
            raise ValueError(f"Supply the complete declared weight set. Missing {sorted(missing)}, extra {sorted(extra)}")
        for name, shape in layout.items():
            tensor = tensors[name]
            if tensor.dtype != torch.float32 or tuple(tensor.shape) != tuple(shape):
                raise ValueError(f"{name} requires float32 and shape {tuple(shape)}")
            if not torch.isfinite(tensor).all().item():
                raise ValueError(f"{name} contains a nonfinite weight")

    def _save(self, version_id, spec, tensors, origin):
        from math import prod
        from safetensors.torch import save_file

        version_id = identifier(version_id)
        final = self.directory / version_id
        if final.exists():
            raise ValueError("Choose a fresh immutable controller version ID")
        layout = self.layout(spec)
        self._check(layout, tensors)
        staging = self.directory / f".{version_id}-{uuid.uuid4().hex}.tmp"
        staging.mkdir()
        weights_path = staging / "weights.safetensors"
        save_file({name: tensor.contiguous() for name, tensor in tensors.items()}, str(weights_path))
        with weights_path.open("rb+") as stream:
            os.fsync(stream.fileno())
        weights_ref = {**reference(weights_path), "path": str(final / weights_path.name)}
        manifest = {
            "schema_version": 1, "version_id": version_id, "architecture": spec,
            "shapes": {name: list(shape) for name, shape in layout.items()},
            "controller_parameter_count": sum(prod(shape) for shape in layout.values()),
            "dtype": "float32", "weights_ref": weights_ref, "origin": origin,
            **_implementation_refs(spec),
        }
        durable_record(staging / "version.json", manifest)
        staging.rename(final)
        return {**manifest, "manifest_ref": reference(final / "version.json")}

    def create(self, arguments):
        origin = _attributed_origin("astra_supplied", "agent_supplied", arguments,
                                    source_ref=arguments.get("weights_ref"))
        if "evidence" in arguments:
            origin["evidence"] = arguments["evidence"]
        return self._save(arguments["version_id"], arguments["architecture"], self._read_source(arguments), origin)

    def describe(self, version_id):
        directory = self.directory / identifier(version_id)
        path = directory / "version.json"
        manifest = read_json(path)
        if (manifest.get("schema_version") != 1 or manifest.get("version_id") != version_id
                or Path(manifest["weights_ref"]["path"]).resolve() != directory / "weights.safetensors"):
            raise ValueError("Saved controller version identity differs")
        checked_reference(manifest["weights_ref"])
        implementation = _implementation_refs(manifest["architecture"])
        if any(manifest.get(name) != ref for name, ref in implementation.items()):
            raise ValueError("The controller implementation differs from the one saved with this version")
        return {**manifest, "manifest_ref": reference(path)}

    def list(self):
        return [self.describe(path.name) for path in sorted(self.directory.iterdir())
                if path.is_dir() and not path.name.startswith(".")]

    @staticmethod
    def _tensors(manifest):
        from safetensors.torch import load_file

        return load_file(str(checked_reference(manifest["weights_ref"])), device="cpu")

    @staticmethod
    def _entry(tensors, location):
        name, index = location["tensor"], location["index"]
        value = tensors[name]
        if (not isinstance(index, list) or len(index) != value.ndim
                or any(type(part) is not int or not 0 <= part < size for part, size in zip(index, value.shape))):
            raise ValueError(f"Invalid index for {name} with shape {tuple(value.shape)}")
        return value[tuple(index)]

    def read(self, version_id, locations):
        manifest = self.describe(version_id)
        tensors = self._tensors(manifest)
        return [{"tensor": loc["tensor"], "index": loc["index"],
                 "value": self._entry(tensors, loc).item()} for loc in locations]

    def edit(self, arguments):
        import math

        base = self.describe(arguments["base_version_id"])
        updated = self._tensors(base)
        replacements = self._read_source(arguments)
        if replacements.keys() - updated.keys():
            raise ValueError("An edit may only replace a declared controller tensor")
        updated.update(replacements)
        for edit in arguments.get("entries", []):
            value = edit["value"]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("An individual weight edit needs a finite number")
            self._entry(updated, edit).fill_(value)
        origin = _attributed_origin("astra_edit", "agent_edit", arguments, base_ref=base["manifest_ref"],
                                    source_ref=arguments.get("weights_ref"), evidence=arguments.get("evidence"))
        return self._save(arguments["version_id"], base["architecture"], updated, origin)

    def materialize(self, manifest, *, device):
        spec = manifest["architecture"]
        return _network(spec).load_controller(spec, self._tensors(manifest), device=device)
