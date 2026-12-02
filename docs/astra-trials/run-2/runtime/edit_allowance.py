"""Run 2's approved 0.02% allowance, measured against one original checkpoint.

After five original-model trials, Astra seals two language blocks from their
recorded evidence. Only ordinary parameters in that same pair may then change.
MLP outputs are an inspection preference, not a separate matrix restriction.
Adapters, movement head and all other parameters stay fixed. Original native
tensors are streamed to an immutable CPU store so
later experiments can count against B0 rather than their incoming edited model.
This module does not load a model, run inference or start any service.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

from .benchmark_contract import KNOWN_MODEL_STOP_REASONS


ALLOWANCE_KIND = "run2-original-edit-allowance-v1"
SNAPSHOT_KIND = "run2-bounded-native-language-edit-v1"
SCOPE = "ordinary-language-block-parameters"
DENOMINATOR = 5000
LAYER_SELECTION_KIND = "run2-evidence-selected-two-language-blocks-v1"
BASELINE_TRIALS = frozenset((11, 12, 57, 59, 102))
_LANGUAGE = re.compile(r"^backbone\.base_model\.model\.model\.language_model\.layers\.(\d+)\.")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": _digest(path)}


def _write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return _reference(path)


def _fingerprint(value):
    import torch
    value = value.detach().cpu().contiguous()
    return {"shape": list(value.shape), "dtype": str(value.dtype),
            "sha256": hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}


def _eligible(name):
    return bool(_LANGUAGE.match(name)) and not any(
        "lora" in part.lower() or "adapter" in part.lower() for part in name.split("."))


def _inventory(model):
    """Keep all names while counting tied Parameter objects exactly once."""
    grouped, aliases = {}, {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        if name in aliases:
            raise ValueError("The model repeats a parameter name")
        item = grouped.setdefault(id(parameter), {"name": name, "parameter": parameter, "aliases": []})
        item["aliases"].append(name)
        aliases[name] = item["name"]
    parameters, descriptions = {}, {}
    for item in grouped.values():
        name, value = item["name"], item["parameter"]
        eligible = all(_eligible(alias) for alias in item["aliases"])
        if eligible and str(value.dtype) not in {"torch.bfloat16", "torch.float32"}:
            raise ValueError("Editable language parameters must preserve native BF16 or float32")
        parameters[name] = value
        descriptions[name] = {"aliases": item["aliases"], "shape": list(value.shape),
            "dtype": str(value.dtype), "numel": value.numel(), "eligible": eligible}
    if not parameters:
        raise ValueError("An actual loaded model parameter inventory is required")
    return parameters, descriptions, aliases


@dataclass(frozen=True)
class PreparedEdit:
    """In-memory native candidate; apply recomputes its count and fingerprints."""

    replacements: dict
    complete_snapshot: bool
    receipt: dict
    source_state_sha256: str
    allowance_manifest_ref: dict
    replacement_fingerprints: dict
    layer_selection_ref: dict | None = None

    @property
    def proposed_changed_scalars(self):
        return self.receipt["current_changed_scalars"]


class EditAllowance:
    """One model instance, one immutable B0 reference, no per-goal replenishment."""

    @classmethod
    def attach(cls, model, original_checkpoint: dict, store: Path):
        import torch
        if (not isinstance(original_checkpoint, dict) or not original_checkpoint.get("path")
                or not original_checkpoint.get("manifest_sha256")):
            raise ValueError("Bind the verified original checkpoint path and manifest hash")
        self = cls()
        self.model, self.original_checkpoint = model, deepcopy(original_checkpoint)
        self.store = Path(store).resolve()
        self.parameters, self.inventory, self.aliases = _inventory(model)
        self.unique_model_scalar_count = sum(item["numel"] for item in self.inventory.values())
        self.maximum_changed_scalars = self.unique_model_scalar_count // DENOMINATOR
        self.version_id, self._unverified_reason = "baseline", None
        self.cumulative_snapshot_ref, self._snapshot_state_sha256 = None, None
        self.layer_selection_ref, self.selected_layer_indices = None, None
        self.actual_layer_indices = sorted({int(match.group(1)) for name in self.aliases
            if (match := _LANGUAGE.match(name))})
        fingerprints = {}
        for name, parameter in self.parameters.items():
            if not bool(torch.isfinite(parameter.detach()).all()):
                raise ValueError("The verified original model must contain finite parameters")
            fingerprints[name] = _fingerprint(parameter)
        manifest_path = self.store / "allowance-manifest.json"
        if self.store.exists():
            if not manifest_path.is_file():
                raise ValueError("The original allowance store is incomplete; it cannot be recreated in place")
            manifest = json.loads(manifest_path.read_bytes())
            expected = {"schema_version": 1, "kind": ALLOWANCE_KIND,
                "original_checkpoint": self.original_checkpoint, "scope": SCOPE,
                "layer_selection_policy": LAYER_SELECTION_KIND,
                "fraction": {"numerator": 1, "denominator": DENOMINATOR},
                "unique_model_scalar_count": self.unique_model_scalar_count,
                "maximum_changed_scalars": self.maximum_changed_scalars,
                "inventory": self.inventory, "original_fingerprints": fingerprints}
            if any(manifest.get(key) != value for key, value in expected.items()):
                raise ValueError("Attach the same verified B0 model before applying incoming edits")
        else:
            self.store.mkdir(parents=True, exist_ok=False)
            originals = self.store / "originals"
            originals.mkdir()
            tensors = {}
            for name, parameter in self.parameters.items():
                if self.inventory[name]["eligible"]:
                    path = originals / (hashlib.sha256(name.encode()).hexdigest() + ".pt")
                    torch.save(parameter.detach().cpu().contiguous(), path)
                    tensors[name] = {"path": path.relative_to(self.store).as_posix(), "sha256": _digest(path)}
            manifest = {"schema_version": 1, "kind": ALLOWANCE_KIND,
                "original_checkpoint": self.original_checkpoint, "scope": SCOPE,
                "layer_selection_policy": LAYER_SELECTION_KIND,
                "fraction": {"numerator": 1, "denominator": DENOMINATOR},
                "unique_model_scalar_count": self.unique_model_scalar_count,
                "maximum_changed_scalars": self.maximum_changed_scalars,
                "inventory": self.inventory, "original_fingerprints": fingerprints,
                "original_tensors": tensors}
            _write_json(manifest_path, manifest)
        self.manifest, self.manifest_ref = manifest, _reference(manifest_path)
        self._verify_store()
        # Counts are zero here by design: attach is performed before overlays.
        self.audit_current()
        return self

    def _verify_store(self):
        if self._unverified_reason is not None:
            raise RuntimeError("The model state is unverified after an edit failure: " + self._unverified_reason)
        if _digest(self.manifest_ref["path"]) != self.manifest_ref["sha256"]:
            raise ValueError("The immutable original allowance manifest changed")
        expected = {name for name, item in self.inventory.items() if item["eligible"]}
        if set(self.manifest.get("original_tensors", {})) != expected:
            raise ValueError("Original native tensor membership differs from the eligible inventory")
        for item in self.manifest["original_tensors"].values():
            path = (self.store / item["path"]).resolve()
            if not path.is_relative_to(self.store) or _digest(path) != item["sha256"]:
                raise ValueError("An immutable original native tensor changed")
        self._verify_layer_selection()

    def _read_ref(self, supplied):
        if (not isinstance(supplied, dict) or not isinstance(supplied.get("path"), str)
                or not isinstance(supplied.get("sha256"), str) or not supplied["path"]
                or not supplied["sha256"] or not Path(supplied["path"]).is_file()
                or _digest(supplied["path"]) != supplied["sha256"]):
            raise ValueError("A layer-selection evidence reference changed or is missing")
        return Path(supplied["path"])

    def _validate_baseline_refs(self, baseline_result_refs):
        if not isinstance(baseline_result_refs, list) or len(baseline_result_refs) != len(BASELINE_TRIALS):
            raise ValueError("Seal layers using the five distinct completed original-model trial records")
        seen_paths, seen_trials = set(), set()
        original_state = hashlib.sha256(_canonical(self.manifest["original_fingerprints"]).encode()).hexdigest()
        for supplied in baseline_result_refs:
            path = self._read_ref(supplied).resolve()
            if str(path) in seen_paths:
                raise ValueError("Each original-model baseline result must be distinct")
            seen_paths.add(str(path))
            result = json.loads(path.read_bytes())
            if not isinstance(result, dict):
                raise ValueError("A baseline reference must identify a completed trial result")
            trial = result.get("trial_id")
            if type(trial) is not int or trial not in BASELINE_TRIALS or trial in seen_trials:
                raise ValueError("Layer selection requires exactly trials 11, 12, 57, 59 and 102")
            seen_trials.add(trial)
            checkpoint = result.get("checkpoint", {})
            if not isinstance(checkpoint, dict):
                raise ValueError("A baseline trial must identify its original checkpoint")
            checkpoint = checkpoint.get("checkpoint", checkpoint)
            if checkpoint != self.original_checkpoint:
                raise ValueError("A baseline trial belongs to another original checkpoint")
            for field in ("starting_edit_allowance_audit", "ending_edit_allowance_audit"):
                audit = result.get(field, {})
                if (not isinstance(audit, dict) or audit.get("original_checkpoint") != self.original_checkpoint
                        or audit.get("allowance_manifest_ref") != self.manifest_ref
                        or type(audit.get("current_changed_scalars")) is not int
                        or audit.get("current_changed_scalars") != 0
                        or audit.get("protected_components_unchanged") is not True
                        or audit.get("within_allowance") is not True
                        or audit.get("unique_model_scalar_count") != self.unique_model_scalar_count
                        or audit.get("maximum_changed_scalars") != self.maximum_changed_scalars
                        or audit.get("current_state_sha256") != original_state
                        or audit.get("layer_selection_ref") is not None
                        or audit.get("selected_layer_indices") is not None
                        or audit.get("editing_enabled") is not False):
                    raise ValueError("A baseline must start and finish at verified B0 before layer selection")
            end = result.get("end_source")
            metric = result.get("evaluator", {})
            observation = result.get("last_available_observation", {})
            if (not isinstance(metric, dict) or not isinstance(observation, dict)
                    or end not in {"qwen_stop", "official_evaluator", "model_no_action"}
                    or metric.get("trial_id") != trial or metric.get("end_source") != end
                    or type(metric.get("official_success")) is not bool
                    or type(metric.get("objects_in_bin")) is not int
                    or not 0 <= metric["objects_in_bin"] <= 4
                    or metric.get("object_count") != 4
                    or observation.get("status") != "confirmed"):
                raise ValueError("Interrupted, unknown or unscored trials cannot select editing layers")
            expected_score = ("cached_pre_autoreset_bin_progress" if end == "official_evaluator"
                              else "current_official_diagnostics")
            expected_timing = "pre_terminal_step" if end == "official_evaluator" else "current_explicit_step"
            if metric.get("score_source") != expected_score or observation.get("frame_timing") != expected_timing:
                raise ValueError("A baseline score/observation must preserve its actual terminal provenance")
            if end == "model_no_action" and (not isinstance(result.get("model_stop_reason"), str)
                    or result["model_stop_reason"] not in KNOWN_MODEL_STOP_REASONS
                    or metric.get("model_stop_reason") != result["model_stop_reason"]):
                raise ValueError("A known model failure must preserve its actual no-action stop reason")
        if seen_trials != BASELINE_TRIALS:
            raise ValueError("The original-model baseline set is incomplete")

    def _validate_selection(self, selection):
        if not isinstance(selection, dict):
            raise ValueError("The sealed layer selection must be an identified evidence record")
        indices = selection.get("selected_layer_indices")
        if (selection.get("schema_version") != 1 or selection.get("kind") != LAYER_SELECTION_KIND
                or selection.get("original_checkpoint") != self.original_checkpoint
                or selection.get("allowance_manifest_ref") != self.manifest_ref
                or not isinstance(indices, list) or len(indices) != 2
                or any(type(index) is not int or index not in self.actual_layer_indices for index in indices)
                or indices != sorted(set(indices))):
            raise ValueError("The sealed layer pair or its original-model identity differs")
        self._validate_baseline_refs(selection.get("baseline_result_refs"))
        analysis = self._read_ref(selection.get("analysis_ref"))
        if not analysis.read_bytes().strip():
            raise ValueError("Layer selection requires the actual nonempty analysis record")

    def _verify_layer_selection(self):
        path, witness = self.store / "layer-selection.json", self.store / "layer-selection-ref.json"
        if not path.exists() and not witness.exists():
            if self.layer_selection_ref is not None:
                raise ValueError("The sealed layer-selection records were removed")
            return
        if not path.is_file() or not witness.is_file():
            raise ValueError("The immutable layer-selection record is incomplete")
        stored = json.loads(witness.read_bytes())
        current_ref = _reference(path)
        if stored != {"kind": LAYER_SELECTION_KIND, "layer_selection_ref": current_ref}:
            raise ValueError("The immutable sealed layer-selection record changed")
        if self.layer_selection_ref is not None and self.layer_selection_ref != current_ref:
            raise ValueError("The sealed pair cannot be replaced or reselected")
        selection = json.loads(path.read_bytes())
        self._validate_selection(selection)
        self.layer_selection_ref = current_ref
        self.selected_layer_indices = list(selection["selected_layer_indices"])

    def _selected_parameter(self, name):
        return self.selected_layer_indices is not None and self.inventory[name]["eligible"] and all(
            (match := _LANGUAGE.match(alias)) and int(match.group(1)) in self.selected_layer_indices
            for alias in self.inventory[name]["aliases"])

    def seal_layers(self, layer_indices, baseline_result_refs, analysis_ref):
        self._verify_store()
        if self.layer_selection_ref is not None:
            raise ValueError("The two language blocks are already sealed for this entire batch")
        if (not isinstance(layer_indices, list) or len(layer_indices) != 2
                or any(type(index) is not int or index not in self.actual_layer_indices for index in layer_indices)
                or len(set(layer_indices)) != 2):
            raise ValueError("Select exactly two distinct actual language-block indices")
        audit = self.audit_current()
        selection = {"schema_version": 1, "kind": LAYER_SELECTION_KIND,
            "original_checkpoint": deepcopy(self.original_checkpoint),
            "allowance_manifest_ref": deepcopy(self.manifest_ref),
            "selected_layer_indices": sorted(layer_indices),
            "baseline_result_refs": deepcopy(baseline_result_refs), "analysis_ref": deepcopy(analysis_ref),
            "original_model_audit_state_sha256": audit["current_state_sha256"]}
        self._validate_selection(selection)
        ref = _write_json(self.store / "layer-selection.json", selection)
        _write_json(self.store / "layer-selection-ref.json", {"kind": LAYER_SELECTION_KIND, "layer_selection_ref": ref})
        self._verify_layer_selection()
        return {**selection, "layer_selection_ref": deepcopy(self.layer_selection_ref), "editing_enabled": True}

    def _original(self, name):
        import torch
        item = self.manifest["original_tensors"][name]
        value = torch.load(self.store / item["path"], map_location="cpu", weights_only=True)
        if _fingerprint(value) != self.manifest["original_fingerprints"][name]:
            raise ValueError("Original native tensor values differ from B0")
        return value

    def _current(self):
        self._verify_store()
        parameters, inventory, aliases = _inventory(self.model)
        if inventory != self.inventory or aliases != self.aliases:
            raise ValueError("The loaded model parameter inventory or alias structure changed")
        self.parameters = parameters
        fingerprints, counts = {}, {}
        import torch
        for name, parameter in parameters.items():
            if not bool(torch.isfinite(parameter.detach()).all()):
                raise ValueError("The current model contains a nonfinite parameter")
            fingerprints[name] = _fingerprint(parameter)
            if self.inventory[name]["eligible"]:
                counts[name] = int(torch.count_nonzero(parameter.detach().cpu() != self._original(name)))
            elif fingerprints[name] != self.manifest["original_fingerprints"][name]:
                raise ValueError("A protected parameter differs from the original checkpoint: " + name)
        return fingerprints, counts

    def _receipt(self, fingerprints, counts, *, version_id=None, parent_version_id=None):
        total = sum(counts.values())
        state_sha256 = hashlib.sha256(_canonical(fingerprints).encode()).hexdigest()
        return {"schema_version": 1, "original_checkpoint": deepcopy(self.original_checkpoint),
            "allowance_manifest_ref": deepcopy(self.manifest_ref),
            "scope": SCOPE, "fraction": {"numerator": 1, "denominator": DENOMINATOR},
            "selected_layer_indices": deepcopy(self.selected_layer_indices),
            "layer_selection_ref": deepcopy(self.layer_selection_ref),
            "editing_enabled": self.layer_selection_ref is not None,
            "denominator_rule": "all unique loaded model scalar parameters; tied aliases once",
            "counting_rule": "native scalar entries currently different from the original checkpoint",
            "unique_model_scalar_count": self.unique_model_scalar_count,
            "maximum_changed_scalars": self.maximum_changed_scalars,
            "current_changed_scalars": total, "remaining_changed_scalars": self.maximum_changed_scalars - total,
            "within_allowance": total <= self.maximum_changed_scalars,
            "per_tensor_difference_counts": deepcopy(counts), "protected_components_unchanged": True,
            "version_id": self.version_id if version_id is None else version_id,
            "parent_version_id": parent_version_id,
            "current_state_sha256": state_sha256,
            "cumulative_snapshot_ref": deepcopy(self.cumulative_snapshot_ref)
                if self._snapshot_state_sha256 == state_sha256 else None,
            "parameters": {name: {**deepcopy(item), "fingerprint": deepcopy(fingerprints[name]),
                "original_fingerprint": deepcopy(self.manifest["original_fingerprints"][name])}
                for name, item in self.inventory.items()}}

    def audit_current(self):
        fingerprints, counts = self._current()
        receipt = self._receipt(fingerprints, counts)
        if any(count and not self._selected_parameter(name) for name, count in counts.items()):
            raise ValueError("Only the sealed two language blocks may differ from B0; seal layers before editing")
        if not receipt["within_allowance"]:
            raise ValueError("The current model exceeds the shared 0.02% original-checkpoint allowance")
        return receipt

    def prepare(self, replacements: dict, *, complete_snapshot=False):
        return self._prepare(replacements, complete_snapshot=complete_snapshot)

    def _prepare(self, replacements: dict, *, complete_snapshot=False, allow_original_restore=False):
        import torch
        self._verify_store()
        if self.layer_selection_ref is None and not allow_original_restore:
            raise ValueError("Seal two language blocks from the five B0 trials before preparing any candidate")
        if type(complete_snapshot) is not bool or not isinstance(replacements, dict):
            raise ValueError("Supply named native tensors and an explicit complete-snapshot boolean")
        current_fingerprints, current_counts = self._current()
        source_state = hashlib.sha256(_canonical(current_fingerprints).encode()).hexdigest()
        converted = {}
        for supplied_name, supplied in replacements.items():
            name = self.aliases.get(supplied_name)
            if name is None or not self.inventory[name]["eligible"]:
                raise ValueError("Only ordinary language-block weights may be edited: " + str(supplied_name))
            if not self._selected_parameter(name) and not allow_original_restore:
                raise ValueError("The candidate escapes the batch's sealed two language blocks")
            if name in converted:
                raise ValueError("Name a shared parameter only once, without duplicate aliases")
            original = self._original(name)
            value = torch.as_tensor(supplied).detach().cpu()
            if list(value.shape) != self.inventory[name]["shape"] or not bool(torch.isfinite(value).all()):
                raise ValueError("Edited native tensor shape or finite values differ: " + name)
            value = value.to(dtype=original.dtype).contiguous().clone()
            if not bool(torch.isfinite(value).all()):
                raise ValueError("Edited values are nonfinite after native conversion: " + name)
            converted[name] = value
        proposed_fingerprints, counts = deepcopy(current_fingerprints), deepcopy(current_counts)
        if complete_snapshot:
            for name in counts:
                counts[name] = 0
                proposed_fingerprints[name] = deepcopy(self.manifest["original_fingerprints"][name])
        for name, value in converted.items():
            counts[name] = int(torch.count_nonzero(value != self._original(name)))
            proposed_fingerprints[name] = _fingerprint(value)
        receipt = self._receipt(proposed_fingerprints, counts)
        if any(count and not self._selected_parameter(name) for name, count in counts.items()):
            raise ValueError("The resulting model escapes the sealed two language blocks")
        if not receipt["within_allowance"]:
            raise ValueError("Candidate exceeds the shared 0.02% original-checkpoint allowance before application")
        receipt.update(complete_snapshot=complete_snapshot, selected_canonical_names=sorted(converted),
                       source_current_state_sha256=source_state)
        return PreparedEdit(converted, complete_snapshot, receipt, source_state,
            deepcopy(self.manifest_ref), {name: _fingerprint(value) for name, value in converted.items()},
            deepcopy(self.layer_selection_ref))

    def apply(self, prepared: PreparedEdit, version_id: str):
        return self._apply(prepared, version_id)

    def _apply(self, prepared: PreparedEdit, version_id: str, *, allow_original_restore=False):
        import torch
        self._verify_store()
        if self.layer_selection_ref is None and not allow_original_restore:
            raise ValueError("Seal two language blocks from the five B0 trials before applying any candidate")
        if not isinstance(prepared, PreparedEdit) or not isinstance(version_id, str) or not version_id:
            raise ValueError("Apply one prepared edit with an identified version")
        if prepared.allowance_manifest_ref != self.manifest_ref:
            raise ValueError("The prepared edit belongs to another original allowance")
        if prepared.layer_selection_ref != self.layer_selection_ref:
            raise ValueError("The prepared edit belongs to another sealed layer selection")
        fingerprints, current_counts = self._current()
        current_state = hashlib.sha256(_canonical(fingerprints).encode()).hexdigest()
        if current_state != prepared.source_state_sha256:
            raise ValueError("The model changed after this candidate was prepared")
        if {name: _fingerprint(value) for name, value in prepared.replacements.items()} != prepared.replacement_fingerprints:
            raise ValueError("Prepared native candidate tensors changed")
        checked = self._prepare(prepared.replacements, complete_snapshot=prepared.complete_snapshot,
                                allow_original_restore=allow_original_restore)
        writes = dict(checked.replacements)
        if prepared.complete_snapshot:
            for name, count in current_counts.items():
                if count and name not in writes:
                    writes[name] = self._original(name)
        parent = self.version_id
        try:
            with torch.no_grad():
                for name, value in writes.items():
                    self.parameters[name].copy_(value.to(self.parameters[name].device))
            actual_fingerprints, actual_counts = self._current()
            receipt = self._receipt(actual_fingerprints, actual_counts, version_id=version_id, parent_version_id=parent)
            if (receipt["current_state_sha256"] != checked.receipt["current_state_sha256"]
                    or receipt["current_changed_scalars"] != checked.receipt["current_changed_scalars"]
                    or not receipt["within_allowance"]):
                raise ValueError("Applied model differs from its validated native candidate")
        except BaseException as error:
            self._unverified_reason = f"{type(error).__name__}: {error}"
            raise RuntimeError("Edit application left an unverified model; reload verified B0 before continuing") from error
        self.version_id = version_id
        receipt.update(verified=True, unselected_unchanged=True, complete_snapshot=prepared.complete_snapshot,
                       selected_canonical_names=sorted(writes))
        return receipt

    def snapshot(self, destination: Path, version_id: str):
        import torch
        receipt = self.audit_current()
        if not isinstance(version_id, str) or not version_id:
            raise ValueError("A snapshot requires an identified version")
        destination = Path(destination).resolve()
        destination.mkdir(parents=True, exist_ok=False)
        changed = {name: parameter.detach().cpu().contiguous().clone()
            for name, parameter in self.parameters.items()
            if receipt["per_tensor_difference_counts"].get(name, 0)}
        weights = destination / "weights.pt"
        torch.save(changed, weights)
        after = self.audit_current()
        if after["current_state_sha256"] != receipt["current_state_sha256"]:
            raise ValueError("The model changed while its cumulative snapshot was being saved")
        manifest = {"schema_version": 1, "kind": SNAPSHOT_KIND, "complete_snapshot": True,
            "original_checkpoint": deepcopy(self.original_checkpoint),
            "allowance_manifest_ref": deepcopy(self.manifest_ref), "version_id": version_id,
            "layer_selection_ref": deepcopy(self.layer_selection_ref),
            "selected_layer_indices": deepcopy(self.selected_layer_indices),
            "parent_version_id": self.version_id, "weights": _reference(weights),
            "tensors": {name: _fingerprint(value) for name, value in changed.items()}, "audit": receipt}
        result = _write_json(destination / "edit-manifest.json", manifest)
        self.cumulative_snapshot_ref = deepcopy(result)
        self._snapshot_state_sha256 = receipt["current_state_sha256"]
        return result

    def restore(self, manifest_ref: dict, version_id: str):
        import torch
        self._verify_store()
        path = Path(manifest_ref["path"]).resolve()
        if _digest(path) != manifest_ref["sha256"]:
            raise ValueError("The cumulative snapshot manifest changed")
        manifest = json.loads(path.read_bytes())
        if (manifest.get("schema_version") != 1 or manifest.get("kind") != SNAPSHOT_KIND
                or manifest.get("complete_snapshot") is not True
                or manifest.get("original_checkpoint") != self.original_checkpoint
                or manifest.get("allowance_manifest_ref") != self.manifest_ref):
            raise ValueError("The complete cumulative snapshot belongs to another original model/allowance")
        weights = Path(manifest["weights"]["path"]).resolve()
        if not weights.is_relative_to(path.parent) or _digest(weights) != manifest["weights"]["sha256"]:
            raise ValueError("The cumulative snapshot native payload changed")
        values = torch.load(weights, map_location="cpu", weights_only=True)
        if not isinstance(values, dict) or set(values) != set(manifest["tensors"]):
            raise ValueError("The cumulative snapshot tensor membership differs")
        if any(_fingerprint(value) != manifest["tensors"][name] for name, value in values.items()):
            raise ValueError("The cumulative snapshot native tensor identity differs")
        # Saved counts are evidence only. Recompute from native payloads/B0.
        prepared = self._prepare(values, complete_snapshot=True, allow_original_restore=True)
        if prepared.proposed_changed_scalars and (
                manifest.get("layer_selection_ref") != self.layer_selection_ref
                or manifest.get("selected_layer_indices") != self.selected_layer_indices):
            raise ValueError("An edited snapshot must match this batch's immutable sealed layer pair")
        receipt = self._apply(prepared, version_id, allow_original_restore=True)
        self.cumulative_snapshot_ref = deepcopy(manifest_ref)
        self._snapshot_state_sha256 = receipt["current_state_sha256"]
        receipt.update(cumulative_snapshot_ref=deepcopy(manifest_ref),
                       source_snapshot_version_id=manifest["version_id"])
        return receipt
