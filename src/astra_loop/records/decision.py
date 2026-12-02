"""Freeze the exact inputs, model outputs and observations for each decision."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import re

from . import reference, write_record


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return {"invalid_number": repr(value)}
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


class DecisionLog:
    """Own a fresh output folder, with copied inputs and linked actual feedback."""

    def __init__(self, output_directory, run_id, model_identity, version_id="baseline"):
        self.directory = Path(output_directory).resolve()
        project = Path(__file__).resolve().parents[3]
        protected = [project / "data" / name for name in ("phase_1", "phase_2", "pretraining")]
        protected += [project / "src", project / "config", project / "docs" / "manual"]
        if any(self.directory.is_relative_to(path) for path in protected):
            raise ValueError("Decision records must stay outside original sources, data and checkpoints")
        self.directory.mkdir(parents=True, exist_ok=False)
        self.run_id, self.version_id = run_id, version_id
        self.model_identity = deepcopy(model_identity)
        self.sequence, self._decisions, self._feedback = 0, {}, {}
        self.run_ref = write_record(self.directory / "run.json", {"run_id": run_id, "version_id": version_id,
                       "model_identity": self.model_identity, "created_at_utc": datetime.now(timezone.utc).isoformat()})

    def start_decision(self, decision_id, live_input):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", decision_id):
            raise ValueError("A decision needs a simple unused identifier")
        directory = self.directory / decision_id
        directory.mkdir(exist_ok=False)
        inputs = directory / "inputs"
        inputs.mkdir()
        saved, replacements, snapshots = deepcopy(live_input), {}, []
        for category in ("manuals", "images"):
            for index, source in enumerate(live_input["provenance"][category], 1):
                path = Path(source["path"])
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != source["sha256"]:
                    raise ValueError("A live source changed before its decision was recorded")
                target = inputs / f"{category}-{index:02d}{path.suffix}"
                with target.open("xb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                replacements[str(path.resolve())] = str(target)
                snapshots.append({"original": deepcopy(source), "snapshot": reference(target)})
        for message in saved["messages"]:
            for item in message["content"]:
                if item["type"] == "image":
                    item["image"] = replacements[item["image"]]
        saved["provenance"]["snapshots"] = snapshots
        input_ref = write_record(directory / "input.json", saved)
        self.sequence += 1
        return {"directory": directory, "input": saved, "input_ref": input_ref,
                "decision_id": decision_id, "sequence": self.sequence}

    def finish_decision(self, context, result, captures):
        import numpy as np
        arrays = []
        for index, capture in enumerate(captures):
            value = capture["values"].detach().cpu().clone()
            source_dtype = str(value.dtype)
            if source_dtype == "torch.bfloat16":
                value = value.float()
            array = value.numpy().copy()
            path = context["directory"] / f"activation-{index:03d}.npy"
            with path.open("xb") as stream:
                np.save(stream, array, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            arrays.append({**{key: deepcopy(val) for key, val in capture.items() if key != "values"},
                           "run_id": self.run_id, "decision_id": context["decision_id"], "version_id": self.version_id,
                           "input_ref": context["input_ref"], "model_ref": self.run_ref,
                           "source_dtype": source_dtype, "stored_dtype": str(array.dtype), "shape": list(array.shape),
                           "array_ref": reference(path)})
        record = {**_json_safe(result), "run_id": self.run_id, "version_id": self.version_id,
                  "decision_id": context["decision_id"], "sequence": context["sequence"],
                  "turn_id": context["input"]["turn_id"], "model_identity": self.model_identity,
                  "input_ref": context["input_ref"], "activations": arrays,
                  "recorded_at_utc": datetime.now(timezone.utc).isoformat()}
        ref = write_record(context["directory"] / "decision.json", record)
        self._decisions[context["decision_id"]] = (record, ref)
        return {**record, "decision_ref": ref, "raw_head": deepcopy(result.get("raw_head"))}

    def record_feedback(self, decision_id, result):
        decision, decision_ref = self._decisions[decision_id]
        if decision["stop_reason"] != "action_marker" or decision_id in self._feedback:
            raise ValueError("Feedback requires one actual emitted action and cannot be recorded twice")
        self.sequence += 1
        value = {"run_id": self.run_id, "version_id": self.version_id, "decision_id": decision_id,
                 "turn_id": decision["turn_id"], "sequence": self.sequence, "decision_ref": decision_ref,
                 "result": deepcopy(result)}
        ref = write_record(self.directory / decision_id / "feedback.json", value)
        self._feedback[decision_id] = ref
        return ref

    def history_for_turn(self, turn_id):
        return [{"decision_ref": ref, "feedback_ref": self._feedback[decision_id]}
                for decision_id, (record, ref) in self._decisions.items()
                if record["turn_id"] == turn_id and decision_id in self._feedback]
