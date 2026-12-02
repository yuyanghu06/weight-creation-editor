"""Persistent typed Astra weight-edit requests on one Run 2 Qwen allocation."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from runtime.benchmark_contract import TRIAL_IDS, KNOWN_MODEL_STOP_REASONS, canonical, digest, load_config, load_trials, read_json, reference, resolve, write_record
from runtime.checkpoint_loader import attach_allowance, load_checkpoint, require_allowance
from runtime.qwen_bridge import run_trial, runtime_class
from runtime.simulator_client import MailboxClient
from runtime.trial_limits import APPROVED_LIMITS, checked_limits
from src.astra_loop.recovery import ResumeStore, restore_model
from src.pretraining.control import native_creation


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError("Use a simple nonempty identifier")
    return value


def audit_summary(audit):
    keys = ("current_changed_scalars", "maximum_changed_scalars", "unique_model_scalar_count",
            "per_tensor_difference_counts", "protected_components_unchanged", "original_checkpoint",
            "allowance_manifest_ref", "version_id", "current_state_sha256", "cumulative_snapshot_ref",
            "selected_layer_indices", "layer_selection_ref", "editing_enabled")
    return {key: deepcopy(audit[key]) for key in keys if key in audit}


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


class EditRunner:
    """One cumulative model, five task ledgers and runner-counted CPU analysis."""
    METHODS = {"status", "architecture", "export_weights", "read_activations", "prepare_candidate",
        "apply_candidate", "restore_version", "save_snapshot", "run_trial", "cancel_trial", "seal_layers", "analysis", "finish_task", "finish", "close"}

    def __init__(self, runtime, client, trials, manual_refs, directory, *, trial_fn=None, experiment_limits=None,
                 clock=time.monotonic, resume_store=None, resume=False, simulator_identity=None,
                 fresh_simulator=False):
        self.runtime, self.client, self.trials, self.manual_refs = runtime, client, trials, deepcopy(manual_refs)
        self.allowance = require_allowance(runtime)
        self.limits = checked_limits(APPROVED_LIMITS if experiment_limits is None else experiment_limits)
        self.clock = clock
        self.counts = {str(trial): {"python_executions": 0, "model_tests": 0} for trial in TRIAL_IDS}
        self.phase, self.assigned_task_id = "baselines", None
        self.baseline_result_refs, self.task_handoffs = [], []
        self.task_incoming, self.final_comparison_results = None, []
        self.directory = Path(directory).resolve()
        self.trial_fn = trial_fn or run_trial
        self.lock, self.cancel = threading.RLock(), threading.Event()
        self.ledger, self.candidates, self.trials_completed = {}, {}, []
        self.admitted_run_ids = set()
        self.active, self.closed, self.finished, self.blocked = None, False, False, False
        self.sequence, self.last_trial = 0, None
        self.simulator_unknown = False
        self.resume_store, self.simulator_identity = resume_store, deepcopy(simulator_identity)
        self.saved_model, self.committed_reply = None, None
        self.candidate_records = {}
        self.last_audit = audit_summary(self.allowance.audit_current())
        if resume:
            if resume_store is None:
                raise ValueError("Resuming requires a saved runner manifest")
            self._restore(fresh_simulator)
            return
        self.directory.mkdir(parents=True, exist_ok=False)
        if self.last_audit.get("current_changed_scalars") != 0 or self.last_audit.get("layer_selection_ref") is not None:
            raise ValueError("A new Run 2 batch must start at unedited, unsealed B0; existing batches cannot refill their counters")
        self.architecture_ref = write_record(self.directory / "architecture.json", runtime.architecture())
        write_record(self.directory / "startup.json", {"checkpoint": runtime.identity,
            "version_id": runtime.version_id, "edit_allowance": self.last_audit,
            "simulator_started_by_runner": False, "numerical_analysis": "counted separate CPU process on exported files",
            "experiment_limits": self.limits, "counts": self.counts})
        self._record_batch("startup")
        self._publish_resume()

    def _publish_resume(self):
        if self.resume_store is None:
            return
        state_sha256 = self.last_audit["current_state_sha256"]
        version_id = self.runtime.version_id
        if not self.blocked and (self.saved_model is None or
                (version_id, state_sha256) != (self.saved_model["version_id"], self.saved_model["state_sha256"])):
            payload = None
            if self.saved_model is not None or self.last_audit["current_changed_scalars"] != 0:
                destination = self.directory / "resume-models" / uuid.uuid4().hex
                payload = self.allowance.snapshot(destination, version_id)
                weights = read_json(payload["path"])["weights"]
                for ref in (weights, payload):
                    with Path(ref["path"]).open("r+b") as stream:
                        os.fsync(stream.fileno())
            self.saved_model = {"original_checkpoint": self.runtime.identity["checkpoint"],
                "version_id": version_id, "manifest_ref": payload, "state_sha256": state_sha256}
        if self.saved_model is None:
            raise ValueError("No verified model version is available to save")
        progress = {**self._batch_state(), "active": deepcopy(self.active), "last_trial": deepcopy(self.last_trial),
            "completed_trials": deepcopy(self.trials_completed), "admitted_run_ids": sorted(self.admitted_run_ids),
            "finished": self.finished, "closed": self.closed, "weight_state_unknown": self.blocked,
            "layer_selection_ref": self.last_audit.get("layer_selection_ref"),
            "final_snapshot": getattr(self, "final_snapshot", None), "architecture_ref": self.architecture_ref,
            "candidate_records": self.candidate_records, "committed_reply": self.committed_reply}
        result = (self.last_trial or {}).get("result") or {}
        self.resume_store.save(model=self.saved_model, progress=progress, simulator={
            "identity": self.simulator_identity, "unknown": self.simulator_unknown,
            "last_result_ref": result.get("result_ref"),
            "last_available_observation": result.get("last_available_observation")})

    def _restore(self, fresh_simulator):
        manifest = self.resume_store.load()
        progress, simulator = manifest["progress"], manifest["simulator"]
        if progress["limits"] != self.limits or set(progress["counts"]) != set(self.counts):
            raise ValueError("Saved trial allowances differ from this runner's approved limits")
        self.saved_model = manifest["model"]
        restore_model(manifest, original_checkpoint=self.runtime.identity["checkpoint"],
                      restore_version=self.allowance.restore, audit_current=self.allowance.audit_current)
        self.runtime.version_id = self.saved_model["version_id"]
        self.last_audit = audit_summary(self.allowance.audit_current())
        self.counts, self.phase, self.assigned_task_id = progress["counts"], progress["phase"], progress["assigned_task_id"]
        self.baseline_result_refs, self.task_handoffs = progress["baseline_result_refs"], progress["task_handoffs"]
        self.task_incoming, self.final_comparison_results = progress["incoming"], progress["final_comparison_results"]
        self.last_trial, self.trials_completed = progress["last_trial"], progress["completed_trials"]
        self.admitted_run_ids = set(progress["admitted_run_ids"])
        self.finished, self.final_snapshot = progress["finished"], progress["final_snapshot"]
        self.architecture_ref = progress["architecture_ref"]
        self.candidate_records, self.committed_reply = progress["candidate_records"], progress["committed_reply"]
        self._restore_request_ledger()
        previous_active = progress["active"]
        if previous_active is not None:
            self.last_trial = {"ok": False, **previous_active, "error": {"type": "InterruptedTrial",
                "message": "The recorded trial was still active at restart. It remains charged and its outcome is unknown."},
                "trial_records": str(self.directory / "trials" / previous_active["run_id"])}
            self.trials_completed.append(deepcopy(previous_active))
            self.admitted_run_ids.add(previous_active["run_id"])
            path = self.directory / "trial-completions" / f"{previous_active['run_id']}.json"
            if path.exists():
                path = path.with_name(f"{previous_active['run_id']}-interrupted.json")
            if not path.exists():
                durable_record(path, self.last_trial)
        elif self.last_trial is not None:
            path = self.directory / "trial-completions" / (self.last_trial["run_id"] + ".json")
            if not path.exists():
                durable_record(path, self.last_trial)
        self.simulator_unknown = bool(simulator["unknown"] or previous_active is not None)
        prior_identity = simulator["identity"] or {}
        attached_identity = self.simulator_identity or {}
        different_session = (prior_identity.get("session_id") != attached_identity.get("session_id")
                             and bool(attached_identity.get("session_id")))
        if self.simulator_unknown and fresh_simulator and different_session:
            self.simulator_unknown = False
        elif self.simulator_unknown:
            # Keep the suspect worker's identity until an independent fresh session is verified.
            self.simulator_identity = simulator["identity"]
        if self.phase == "investigation" and self.last_audit.get("layer_selection_ref"):
            ref = self.last_audit["layer_selection_ref"]
            selection = read_json(ref["path"])
            if selection["baseline_result_refs"] != self.baseline_result_refs:
                raise ValueError("The saved layer selection conflicts with the five recorded baselines")
            self._start_correction()
        elif self.phase in {"correction", "final_comparison", "finished"}:
            saved_selection = progress["layer_selection_ref"]
            if not saved_selection or self.last_audit.get("layer_selection_ref") != saved_selection:
                raise ValueError("Saved correction progress requires the same sealed layer selection")
        elif self.phase == "baselines" and self.last_audit.get("layer_selection_ref"):
            raise ValueError("The layer selection conflicts with saved baseline progress")
        self._record_batch("resumed")
        durable_record(self.directory / "restarts" / (uuid.uuid4().hex + ".json"), {
            "interrupted_trial": previous_active, "previous_simulator": simulator,
            "attached_simulator": attached_identity, "simulator_state_unknown": self.simulator_unknown,
            "previous_weight_state_unknown": progress["weight_state_unknown"], "previous_runner_closed": progress["closed"],
            "restored_model": self.saved_model,
            "counts": self.counts, "replayed_request_ids": []})
        self._publish_resume()

    def _restore_request_ledger(self):
        committed_sequence = self.committed_reply["sequence"] if self.committed_reply else None
        for location in sorted((self.directory / "requests").glob("*")):
            number = int(location.name)
            self.sequence = max(self.sequence, number)
            path = location / "request.json"
            if not path.exists():
                continue
            request = read_json(path)
            reply_path = location / "reply.json"
            if reply_path.exists():
                reply = read_json(reply_path)
                if number == committed_sequence and reply != self.committed_reply["reply"]:
                    raise ValueError("Saved reply differs from the committed runner state")
            elif number == committed_sequence:
                reply = self.committed_reply["reply"]
                durable_record(reply_path, reply)
            else:
                reply = self._interrupted_request(request)
                durable_record(reply_path, reply)
            request_id = request["request_id"]
            if reply["request_id"] != request_id or request_id in self.ledger:
                raise ValueError("Saved request and reply identities differ")
            self.ledger[request_id] = (canonical(request), reply)
        if self.committed_reply and self.committed_reply["reply"]["request_id"] not in self.ledger:
            raise ValueError("The committed runner request record is missing")

    @staticmethod
    def _interrupted_request(request):
        return {"request_id": request["request_id"], "ok": False, "error": {"type": "InterruptedRequest",
            "message": "This request had no confirmed reply at restart and was not replayed."}}

    def retain_pending_request(self, request):
        """Record an old mailbox submission without performing its operation."""
        request_id = identifier(request.get("request_id"))
        fingerprint = canonical(request)
        if request_id in self.ledger:
            previous, reply = self.ledger[request_id]
            if previous != fingerprint:
                raise ValueError("Saved mailbox request differs from the runner's request record")
            return reply
        self.sequence += 1
        location = self.directory / "requests" / f"{self.sequence:06d}"
        reply = self._interrupted_request(request)
        durable_record(location / "request.json", request)
        durable_record(location / "reply.json", reply)
        self.ledger[request_id] = (fingerprint, reply)
        return reply

    def _batch_state(self):
        return {"phase": self.phase, "assigned_task_id": self.assigned_task_id, "counts": deepcopy(self.counts),
            "limits": deepcopy(self.limits), "baseline_result_refs": deepcopy(self.baseline_result_refs),
            "task_handoffs": deepcopy(self.task_handoffs), "incoming": deepcopy(self.task_incoming),
            "final_comparison_results": deepcopy(self.final_comparison_results)}

    def _record_batch(self, label):
        directory = self.directory / "batch-state"
        serial = len(list(directory.glob("*.json"))) if directory.exists() else 0
        return write_record(directory / f"{serial:06d}-{label}.json", self._batch_state())

    def _reserve(self, kind, task_id, request_id, *, trial=None):
        counts = self.counts[str(task_id)]
        if counts[kind] >= self.limits[kind]:
            raise ValueError("The assigned task has no remaining " + kind)
        number = counts[kind] + 1
        counts[kind] = number
        if trial is not None:
            self.active = trial
            self.admitted_run_ids.add(trial["run_id"])
        self._publish_resume()
        write_record(self.directory / "reservations" / str(task_id) / kind / f"{number:06d}.json",
            {"task_id": task_id, "kind": kind, "number": number, "request_id": request_id,
             "phase": self.phase, "refunded_on_failure": False})
        self._record_batch("reserve")

    def _start_correction(self):
        self.phase, self.assigned_task_id = "correction", TRIAL_IDS[0]
        destination = self.directory / "task-incoming" / str(self.assigned_task_id)
        if self.resume_store is not None and destination.exists():
            destination = destination.with_name(f"{self.assigned_task_id}-{uuid.uuid4().hex}")
        manifest = self.allowance.snapshot(destination, self.runtime.version_id)
        self.task_incoming = {"task_id": self.assigned_task_id, "version_id": self.runtime.version_id, "manifest_ref": manifest}
        self._record_batch("correction-start")

    def _status(self):
        return {"version_id": self.runtime.version_id, "active_trial": deepcopy(self.active),
            "last_trial": deepcopy(self.last_trial), "completed_trials": deepcopy(self.trials_completed),
            "finished": self.finished, "closed": self.closed, "weight_state_unknown": self.blocked,
            "simulator_state_unknown": self.simulator_unknown,
            "edit_allowance": deepcopy(self.last_audit), "candidates": list(self.candidate_records),
            "layer_selection": {key: deepcopy(self.last_audit.get(key)) for key in
                ("selected_layer_indices", "layer_selection_ref", "editing_enabled")},
            "selected_final_snapshot": getattr(self, "final_snapshot", None), **self._batch_state()}

    def dispatch(self, request):
        request_id = identifier(request.get("request_id"))
        method, arguments = request.get("method"), request.get("arguments", {})
        fingerprint = canonical(request)
        with self.lock:
            if request_id in self.ledger:
                previous, reply = self.ledger[request_id]
                if previous != fingerprint:
                    raise ValueError("A request ID cannot be reused for different work")
                return deepcopy(reply)
            self.sequence += 1
            location = self.directory / "requests" / f"{self.sequence:06d}"
            durable_record(location / "request.json", request)
            try:
                if method not in self.METHODS:
                    raise ValueError("Unknown typed Run 2 editing operation")
                if self.closed:
                    raise ValueError("This editing runner is closed")
                if self.active is not None and method not in {"status", "cancel_trial"}:
                    raise ValueError("A trial is running; only status or cancel_trial is available")
                if self.blocked and method not in {"status", "close"}:
                    raise ValueError("The weight state is unknown; Root must inspect the preserved failure")
                if self.finished and method not in {"status", "architecture", "export_weights", "read_activations", "close"}:
                    raise ValueError("The selected final version is frozen")
                if self.phase == "final_comparison" and method not in {"status", "architecture", "export_weights", "read_activations", "run_trial", "cancel_trial", "save_snapshot", "finish", "close"}:
                    raise ValueError("Final comparison uses frozen cumulative weights")
                result = self._operation(method, arguments, request_id)
                reply = {"request_id": request_id, "ok": True, "result": result}
            except Exception as error:
                if method in {"apply_candidate", "restore_version"}:
                    try:
                        current = audit_summary(self.allowance.audit_current())
                        if current.get("current_state_sha256") != self.last_audit.get("current_state_sha256"):
                            self.blocked = True
                    except Exception:
                        self.blocked = True
                reply = {"request_id": request_id, "ok": False,
                    "error": {"type": type(error).__name__, "message": str(error), "weight_state_unknown": self.blocked}}
            self.committed_reply = {"sequence": self.sequence, "reply": deepcopy(reply)}
            self._publish_resume()
            durable_record(location / "reply.json", reply)
            self.ledger[request_id] = (fingerprint, deepcopy(reply))
            return reply

    def _operation(self, method, arguments, request_id):
        if method == "status":
            return self._status()
        if method == "architecture":
            return {"architecture_ref": self.architecture_ref}
        if method == "seal_layers":
            if self.phase != "investigation" or arguments["baseline_result_refs"] != self.baseline_result_refs:
                raise ValueError("Use this runner's five original baseline records before selecting layers")
            receipt = self.allowance.seal_layers(arguments["layer_indices"], arguments["baseline_result_refs"], arguments["analysis_ref"])
            self.last_audit = audit_summary(self.allowance.audit_current())
            self._start_correction()
            return {"selection": receipt, "edit_allowance": self.last_audit}
        if method == "analysis":
            return self._analysis(arguments, request_id)
        if method == "export_weights":
            import torch
            parameters = dict(self.runtime.model.named_parameters(remove_duplicate=False))
            names = arguments["names"]
            if not names or any(name not in parameters for name in names):
                raise ValueError("Name actual model parameters to export")
            directory = self.directory / "exports" / request_id
            directory.mkdir(parents=True)
            exports = []
            for index, name in enumerate(names):
                value = parameters[name].detach().cpu().clone()
                path = directory / f"tensor-{index:06d}.pt"
                torch.save(value, path)
                exports.append({"name": name, "shape": list(value.shape), "dtype": str(value.dtype), "tensor_ref": reference(path)})
            return {"version_id": self.runtime.version_id, "weights": exports}
        if method == "read_activations":
            run_id, decision_id = identifier(arguments["run_id"]), identifier(arguments["decision_id"])
            path = self.directory / "trials" / run_id / decision_id / "decision.json"
            decision = read_json(path)
            return {"decision_ref": reference(path), "version_id": decision["version_id"], "activations": decision["activations"]}
        if method == "prepare_candidate":
            candidate_id = identifier(arguments["candidate_id"])
            if candidate_id in self.candidate_records:
                raise ValueError("A candidate identifier is immutable")
            prepared = self._prepare_candidate(arguments)
            ref = write_record(self.directory / "candidates" / candidate_id / "prepared.json", prepared.receipt)
            self.candidates[candidate_id] = prepared
            self.candidate_records[candidate_id] = {"arguments": deepcopy(arguments), "receipt_ref": ref,
                                                    "source_state_sha256": prepared.source_state_sha256}
            return {"candidate_id": candidate_id, "receipt": prepared.receipt, "receipt_ref": ref}
        if method == "apply_candidate":
            candidate_id = arguments["candidate_id"]
            candidate = self.candidates.get(candidate_id)
            if candidate is None:
                old = self.candidate_records[candidate_id]
                if old["source_state_sha256"] != self.last_audit["current_state_sha256"]:
                    raise ValueError("The model changed after this candidate was prepared")
                candidate = self._prepare_candidate(old["arguments"])
                ref = old["receipt_ref"]
                if (digest(ref["path"]) != ref["sha256"] or
                        candidate.receipt["current_state_sha256"] != read_json(ref["path"])["current_state_sha256"]):
                    raise ValueError("Saved candidate differs from its prepared native values")
            version_id = identifier(arguments["version_id"])
            proof = self.allowance.apply(candidate, version_id)
            self.runtime.version_id = version_id
            self.last_audit = audit_summary(self.allowance.audit_current())
            return {"proof": proof, "edit_allowance": self.last_audit}
        if method == "restore_version":
            version_id = identifier(arguments["version_id"])
            proof = self.allowance.restore(arguments["manifest_ref"], version_id)
            self.runtime.version_id = version_id
            self.last_audit = audit_summary(self.allowance.audit_current())
            return {"proof": proof, "edit_allowance": self.last_audit}
        if method == "finish_task":
            if self.simulator_unknown:
                raise ValueError("An unknown simulator result cannot complete a task")
            if self.phase != "correction" or arguments.get("trial_id") != self.assigned_task_id:
                raise ValueError("Finish only the currently assigned correction task")
            explanation = arguments.get("explanation")
            if not isinstance(explanation, str) or not explanation.strip():
                raise ValueError("Record Astra's findings and selection explanation")
            self.last_audit = audit_summary(self.allowance.audit_current())
            destination = self.directory / "task-selected" / str(self.assigned_task_id)
            handoff_path = self.directory / "task-handoffs" / f"{self.assigned_task_id}.json"
            if self.resume_store is not None and (destination.exists() or handoff_path.exists()):
                destination = destination.with_name(f"{self.assigned_task_id}-{request_id}")
                handoff_path = handoff_path.with_name(f"{self.assigned_task_id}-{request_id}.json")
            manifest = self.allowance.snapshot(destination, self.runtime.version_id)
            handoff = {"task_id": self.assigned_task_id, "incoming": deepcopy(self.task_incoming),
                "selected_version_id": self.runtime.version_id, "selected_manifest_ref": manifest,
                "explanation": explanation, "counts": deepcopy(self.counts[str(self.assigned_task_id)])}
            handoff["handoff_ref"] = write_record(handoff_path, handoff)
            self.task_handoffs.append(handoff)
            index = TRIAL_IDS.index(self.assigned_task_id)
            if index + 1 == len(TRIAL_IDS):
                self.phase = "final_comparison"
                self.task_incoming = None
            else:
                self.assigned_task_id = TRIAL_IDS[index + 1]
                self.task_incoming = {"task_id": self.assigned_task_id, "version_id": self.runtime.version_id, "manifest_ref": manifest}
            self._record_batch("task-finished")
            return {"handoff": handoff, **self._batch_state()}
        if method in {"save_snapshot", "finish"}:
            if method == "finish" and self.simulator_unknown:
                raise ValueError("An unknown simulator result cannot complete the batch")
            if method == "finish" and self.phase != "final_comparison":
                raise ValueError("Finish the five correction tasks before freezing the batch")
            self.last_audit = audit_summary(self.allowance.audit_current())
            manifest = self.allowance.snapshot(self.directory / "snapshots" / request_id, self.runtime.version_id)
            if method == "finish":
                self.final_snapshot, self.finished = manifest, True
                self.phase = "finished"
                self._record_batch("finished")
            return {"manifest_ref": manifest, "version_id": self.runtime.version_id,
                    "edit_allowance": self.last_audit, "finished": self.finished,
                    "final_comparison_missing_trial_ids": [trial for trial in TRIAL_IDS if trial not in self.final_comparison_results]}
        if method == "run_trial":
            if self.simulator_unknown:
                raise ValueError("An earlier simulator reply is unknown; Root must resolve the recorded operation before another trial")
            run_id = identifier(arguments["run_id"])
            trial_id = arguments["trial_id"]
            if trial_id not in self.trials or run_id in self.admitted_run_ids or (self.directory / "trials" / run_id).exists():
                raise ValueError("Use a fixed assigned trial and a fresh run ID")
            self.last_audit = audit_summary(self.allowance.audit_current())
            if self.phase == "baselines":
                if trial_id != TRIAL_IDS[len(self.baseline_result_refs)] or self.last_audit.get("current_changed_scalars") != 0:
                    raise ValueError("Run the next fixed original baseline on unchanged B0")
                charged_task = trial_id
            elif self.phase in {"correction", "final_comparison"}:
                charged_task = self.assigned_task_id
            else:
                raise ValueError("Inspect the five original trials and seal two layers before correction tests")
            trial = {"run_id": run_id, "trial_id": trial_id, "version_id": self.runtime.version_id,
                "charged_task_id": charged_task, "phase": self.phase}
            self._reserve("model_tests", charged_task, request_id, trial=trial)
            self.cancel.clear()
            task = threading.Thread(target=self._trial, args=(deepcopy(self.active),), name="run2-qwen-trial", daemon=False)
            self.trial_thread = task
            task.start()
            return {"accepted": True, **self.active}
        if method == "cancel_trial":
            if self.active is None or arguments.get("run_id") != self.active["run_id"]:
                raise ValueError("Cancellation must name the currently running trial")
            self.cancel.set()
            return {"run_id": self.active["run_id"], "cooperative_cancellation_requested": True,
                    "current_gpu_operation_interruptible": False}
        if method == "close":
            self.closed = True
            return {"closed": True, "simulator_stop_requested": False}
        raise ValueError("Unknown operation")

    def _prepare_candidate(self, arguments):
        import torch
        replacements = {}
        for item in arguments["tensors"]:
            name, ref = item["name"], item["tensor_ref"]
            if name in replacements or digest(ref["path"]) != ref["sha256"]:
                raise ValueError("Candidate input identity differs or repeats a parameter")
            value = torch.load(ref["path"], map_location="cpu", weights_only=True)
            if not isinstance(value, torch.Tensor):
                raise ValueError("A candidate file must contain one numerical tensor")
            replacements[name] = value
        return self.allowance.prepare(replacements, complete_snapshot=arguments.get("complete_snapshot", False))

    def _analysis(self, arguments, request_id):
        if self.phase not in {"investigation", "correction"}:
            raise ValueError("Numerical investigation starts after the five original baseline tasks")
        code = arguments.get("code")
        if not isinstance(code, str):
            raise ValueError("Supply one Python code string")
        self._reserve("python_executions", self.assigned_task_id, request_id)
        directory = self.directory / "analysis" / request_id
        directory.mkdir(parents=True)
        inputs, originals = {}, {}
        for item in arguments.get("inputs", []):
            name, supplied = item["name"], item["tensor_ref"]
            if name in inputs or digest(supplied["path"]) != supplied["sha256"]:
                raise ValueError("Analysis input names must be distinct and hash-verified")
            inputs[name] = deepcopy(supplied)
        weight_names = arguments.get("weight_names", [])
        if weight_names:
            weights = self._operation("export_weights", {"names": weight_names}, request_id)
            for item in weights["weights"]:
                name = item["name"]
                if name in inputs:
                    raise ValueError("An analysis input repeats a current weight name")
                inputs[name] = item["tensor_ref"]
                # The immutable allowance store contains original CPU copies for
                # ordinary language weights, including all 24 investigable layers.
                original = self.allowance.manifest["original_tensors"].get(name)
                if original is None:
                    raise ValueError("An original CPU copy is unavailable for this protected weight")
                originals[name] = {"path": str((self.allowance.store / original["path"]).resolve()), "sha256": original["sha256"]}
        submission = write_record(directory / "submission.json", {"code": code, "inputs": inputs,
            "originals": originals, "task_id": self.assigned_task_id, "version_id": self.runtime.version_id})
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        with (directory / "launcher-stdout.txt").open("x", encoding="utf-8") as out, (directory / "launcher-stderr.txt").open("x", encoding="utf-8") as err:
            completed = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("analysis_worker.py")), submission["path"]],
                cwd=directory, env=environment, stdout=out, stderr=err,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        path = directory / "result.json"
        if not path.is_file():
            raise RuntimeError("The counted CPU analysis process ended without a result; inspect its saved launcher output")
        result = read_json(path)
        return {**result, "analysis_ref": reference(path), "submission_ref": submission,
            "task_id": self.assigned_task_id, "counts": deepcopy(self.counts[str(self.assigned_task_id)]),
            "helper_exit_code": completed.returncode}

    def _known_baseline(self, result, trial_id):
        if result.get("trial_id") != trial_id or result.get("end_source") not in {"qwen_stop", "official_evaluator", "model_no_action"}:
            return False
        metric = result.get("evaluator", {})
        if (metric.get("trial_id") != trial_id or type(metric.get("official_success")) is not bool
                or type(metric.get("objects_in_bin")) is not int or not 0 <= metric["objects_in_bin"] <= 4
                or metric.get("object_count") != 4 or result.get("last_available_observation", {}).get("status") != "confirmed"):
            return False
        if result.get("end_source") == "model_no_action" and result.get("model_stop_reason") not in KNOWN_MODEL_STOP_REASONS:
            return False
        return all(result.get(key, {}).get("current_changed_scalars") == 0 for key in
            ("starting_edit_allowance_audit", "ending_edit_allowance_audit")) and bool(result.get("result_ref"))

    def _trial(self, assigned):
        try:
            result = self.trial_fn(self.runtime, self.client, self.trials, assigned["trial_id"], self.manual_refs,
                self.directory / "trials" / assigned["run_id"], stop_event=self.cancel, run_id=assigned["run_id"],
                timeout_seconds=self.limits["wall_seconds"], clock=self.clock)
            outcome = {"ok": True, "result": result, "run_id": assigned["run_id"]}
        except BaseException as error:
            outcome = {"ok": False, "error": {"type": type(error).__name__, "message": str(error)}, **assigned}
        with self.lock:
            self.simulator_unknown = bool(getattr(self.client, "uncertain", False))
            self.last_trial = outcome
            self.trials_completed.append(deepcopy(assigned))
            self.active = None
            try:
                self.last_audit = audit_summary(self.allowance.audit_current())
            except Exception:
                self.blocked = True
            if (assigned["phase"] == "baselines" and outcome["ok"] and not self.simulator_unknown
                    and self._known_baseline(outcome["result"], assigned["trial_id"])):
                candidate_refs = [*self.baseline_result_refs, outcome["result"]["result_ref"]]
                try:
                    if len(candidate_refs) == len(TRIAL_IDS):
                        self.allowance._validate_baseline_refs(candidate_refs)
                    self.baseline_result_refs = candidate_refs
                    if len(candidate_refs) == len(TRIAL_IDS):
                        self.phase, self.assigned_task_id = "investigation", TRIAL_IDS[0]
                except Exception as error:
                    outcome["baseline_qualification_error"] = {"type": type(error).__name__, "message": str(error)}
            if assigned["phase"] == "final_comparison" and outcome["ok"] and outcome["result"].get("end_source") in {"qwen_stop", "official_evaluator", "model_no_action"}:
                if assigned["trial_id"] not in self.final_comparison_results:
                    self.final_comparison_results.append(assigned["trial_id"])
            self._publish_resume()
            durable_record(self.directory / "trial-completions" / (assigned["run_id"] + ".json"), outcome)
            self._record_batch("trial-completed")


def serve_runner(runner, mailbox_directory, *, resume=False):
    directory = Path(mailbox_directory).resolve()
    requests, replies = directory / "requests", directory / "replies"
    requests.mkdir(exist_ok=resume)
    replies.mkdir(exist_ok=resume)
    ready = directory / "ready.json"
    if resume:
        if ready.exists():
            archive = runner.directory / "restarts" / (uuid.uuid4().hex + "-ready.json")
            ready.rename(archive)
        for path in sorted(requests.glob("*.json")):
            target = replies / path.name
            if not target.exists():
                reply = runner.retain_pending_request(read_json(path))
                durable_record(target, reply)
    durable_record(ready, {"protocol": "run2-edit-mailbox-v1", "pid": os.getpid(),
        "runner_records": str(runner.directory), "checkpoint": runner.runtime.identity,
        "edit_allowance": runner.last_audit, "model_loaded_once": True,
        "resumed": resume, "resume_manifest": str(directory / "resume.json"),
        "simulator_state_unknown": runner.simulator_unknown,
        "layer_selection": {key: deepcopy(runner.last_audit.get(key)) for key in
            ("selected_layer_indices", "layer_selection_ref", "editing_enabled")},
        **runner._batch_state()})
    while not runner.closed:
        pending = [path for path in requests.glob("*.json") if not (replies / path.name).exists()]
        if not pending:
            time.sleep(.05)
            continue
        for path in sorted(pending):
            reply = runner.dispatch(read_json(path))
            target = replies / path.name
            durable_record(target, reply)
            if runner.closed:
                break


@contextmanager
def claim_allowance(store):
    """Keep one process in the same allowance until it exits, even after restart."""
    store.parent.mkdir(parents=True, exist_ok=True)
    path = store.with_name(f".{store.name}.runner.lock")
    with path.open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("This allowance already has a live weight editor") from error
        yield


def verified_worker_process(pid, birth):
    if not isinstance(birth, str) or not birth:
        return False
    try:
        if os.name != "nt":
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
            return state != "Z" and native_creation(pid) == birth
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            exit_code = wintypes.DWORD()
            return (bool(kernel.GetExitCodeProcess(handle, ctypes.byref(exit_code))) and exit_code.value == 259
                    and native_creation(pid, handle) == birth)
        finally:
            kernel.CloseHandle(handle)
    except OSError:
        return False


def attached_simulator(client, config):
    ready = client.ready
    session_id, pid = ready.get("session_id"), ready.get("pid")
    records = (client.directory / "worker-records").resolve()
    info = ready.get("info", {})
    if (not isinstance(session_id, str) or not session_id or type(pid) is not int or pid <= 0
            or not records.is_dir() or ready.get("worker_records") != str(records)
            or info.get("benchmark_commit") != config["benchmark"]["commit"]
            or info.get("trials") != list(TRIAL_IDS)):
        raise ValueError("Attach to the ready simulator for the selected Run 2 benchmark and trial set")
    birth = ready.get("native_creation")
    live = verified_worker_process(pid, birth)
    if birth is not None and not live:
        raise ValueError("The ready record's Isaac worker is no longer running with that process identity")
    identity = {"session_id": session_id, "pid": pid, "native_creation": birth, "directory": str(client.directory),
                "ready_ref": reference(client.directory / "ready.json")}
    fresh = (live and not any((client.directory / "requests").glob("*.json"))
             and not any((records / "requests").glob("*")))
    return identity, fresh


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("serve", "request"))
    parser.add_argument("--config")
    parser.add_argument("--session-directory")
    parser.add_argument("--runner-directory", required=True)
    parser.add_argument("--method")
    parser.add_argument("--arguments-file")
    parser.add_argument("--request-id")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "request":
        if not args.method or args.resume:
            raise ValueError("Choose a typed editing operation")
        arguments = read_json(args.arguments_file) if args.arguments_file else {}
        with MailboxClient(args.runner_directory, protocol="run2-edit-mailbox-v1") as client:
            result = client.request(args.method, arguments, request_id=args.request_id)
        print(json.dumps(result, indent=2))
        return 0
    if not args.config or not args.session_directory:
        raise ValueError("Serving requires explicit configuration and existing simulator session")
    config = load_config(args.config)
    limits = checked_limits(config.get("experiment_limits"))
    sys.path.insert(0, config["project_root"])
    if not config.get("checkpoint") or not config.get("manual_refs") or not config.get("edit_allowance"):
        raise ValueError("Bind the delivered B0 checkpoint, training manuals and approved shared edit allowance before startup")
    directory = Path(args.runner_directory).resolve()
    allowed = (Path(__file__).resolve().parents[1], Path(config["project_root"]) / "data" / "astra_runs")
    if not any(directory != root and directory.is_relative_to(root) for root in allowed):
        raise ValueError("Choose an editing-runner directory under data/astra_runs or Run 2")
    allowance_store = resolve(config["project_root"], config["edit_allowance"]["store"])
    binding = allowance_store / "batch-runner-binding.json"
    selected = config["checkpoint"]
    settings = config.get("inference") or {}
    with claim_allowance(allowance_store):
        if args.resume:
            if ((binding.exists() and read_json(binding).get("runner_directory") != str(directory))
                    or not (directory / "resume.json").is_file()):
                raise ValueError("Resume requires the original runner directory and its matching allowance binding")
        elif binding.exists():
            raise ValueError("This shared allowance already belongs to a run. Resume it to preserve its counts")
        else:
            directory.mkdir(parents=True, exist_ok=False)
        benchmark = config["benchmark"]
        episodes, layouts = benchmark["episodes_jsonl"], benchmark["layouts_jsonl"]
        trials = load_trials(episodes, layouts)
        inputs = [reference(episodes), reference(layouts), *config["manual_refs"]]
        bound = {"runner_directory": str(directory), "configuration_ref": reference(args.config), "input_refs": inputs}
        if args.resume:
            bound["allowance_manifest_ref"] = reference(allowance_store / "allowance-manifest.json")
            store = ResumeStore(directory / "resume.json", bound)
            store.load()
        with MailboxClient(args.session_directory) as client:
            simulator, fresh_simulator = attached_simulator(client, config)
            model, processor, proof = load_checkpoint(resolve(config["project_root"], selected["path"]), selected["manifest_sha256"], device="cuda:0")
            runtime = runtime_class()(model, processor, proof, max_new_tokens=settings.get("max_new_tokens"), context_limit=settings.get("context_limit"))
            # Resume restores from the last published native version after binding original B0.
            attach_allowance(runtime, config if not args.resume else {**config, "incoming_weight_version_ref": None})
            if not args.resume:
                bound["allowance_manifest_ref"] = reference(allowance_store / "allowance-manifest.json")
                store = ResumeStore(directory / "resume.json", bound)
            runner = EditRunner(runtime, client, trials, config["manual_refs"], directory / "runner-records", experiment_limits=limits,
                resume_store=store, resume=args.resume, simulator_identity=simulator, fresh_simulator=fresh_simulator)
            if not binding.exists():
                durable_record(binding, {"runner_directory": str(directory), "pid": os.getpid(), "counters_refilled_on_restart": False})
            serve_runner(runner, directory, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
