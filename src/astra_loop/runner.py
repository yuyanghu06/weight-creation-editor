"""Run Astra's controller or legacy Qwen requests against a verified Isaac session."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import threading
import time
import uuid

from .configuration import load_config
from .model.checkpoint import attach_allowance, load_checkpoint, tensor_fingerprint
from .records import (canonical, checked_reference, durable_record, identifier, read_json,
                      reference, resolve, write_record)
from .recovery import ResumeStore, restore_model
from .simulator.isaac.client import MailboxClient, attached_simulator
from .simulator.scenes import load_scenes
from .tools.weight_editing import read_candidate_tensors
from .tools.weight_viewing import export_weights, read_activations, run_analysis
from .trials.execute import run_trial
from .trials.limits import checked_limits

RUNNER_PROTOCOL = "astra-edit-mailbox-v1"


def audit_summary(audit):
    keys = ("current_changed_scalars", "maximum_changed_scalars", "unique_model_scalar_count",
            "per_tensor_difference_counts", "protected_components_unchanged", "original_checkpoint",
            "allowance_manifest_ref", "version_id", "current_state_sha256", "cumulative_snapshot_ref",
            "selected_layer_indices", "layer_selection_ref", "editing_enabled")
    return {key: deepcopy(audit[key]) for key in keys if key in audit}


class EditRunner:
    """Keep one model loaded and execute the next request chosen by Astra."""

    METHODS = {"status", "architecture", "list_scenes", "load_scene", "read_result",
               "export_weights", "read_activations", "prepare_candidate", "apply_candidate",
               "restore_version", "save_snapshot", "run_trial", "cancel_trial", "seal_layers",
               "analysis", "finish", "close"}

    def __init__(self, runtime, client, scenes, manual_refs, directory, *, trial_fn=None,
                 experiment_limits=None, clock=time.monotonic, resume_store=None, resume=False,
                 simulator_identity=None, fresh_simulator=False, require_edit_evidence=False, budget_ids=None):
        self.runtime, self.client, self.scenes = runtime, client, scenes
        self.manual_refs = deepcopy(manual_refs)
        self.directory = Path(directory).resolve()
        self.allowance = getattr(runtime, "edit_allowance", None)
        self.require_edit_evidence = require_edit_evidence
        self.limits = checked_limits(experiment_limits)
        budgets = list(scenes) if budget_ids is None else budget_ids
        self.counts = {identifier(str(key)): {"python_executions": 0, "model_tests": 0} for key in budgets}
        self.trial_fn, self.clock = trial_fn or run_trial, clock
        self.lock, self.cancel = threading.RLock(), threading.Event()
        self.ledger, self.candidates, self.candidate_records, self.completed = {}, {}, {}, {}
        self.admitted_run_ids = set()
        self.active = self.last_trial = self.last_scene = self.final_snapshot = None
        self.finished = self.closed = self.blocked = self.simulator_unknown = False
        self.sequence, self.committed_reply, self.saved_model = 0, None, None
        self.resume_store, self.simulator_identity = resume_store, deepcopy(simulator_identity)
        self.read_only_audit = self._original_audit() if self.allowance is None else None
        self.last_audit = self._audit()
        if resume:
            if resume_store is None:
                raise ValueError("Resuming requires the original saved runner directory")
            self._restore(fresh_simulator)
            return
        self.directory.mkdir(parents=True, exist_ok=False)
        self.architecture_ref = write_record(self.directory / "architecture.json", runtime.architecture())
        write_record(self.directory / "startup.json", {
            "checkpoint": runtime.identity, "version_id": runtime.version_id,
            "experiment_limits": self.limits, "counts": self.counts,
            "scenes": [{"trial_id": key, "scene_ref": item["scene_ref"]} for key, item in scenes.items()],
            "edit_allowance": self.last_audit})
        self._publish_resume()

    def _original_audit(self):
        weights = {name: tensor_fingerprint(parameter)
                   for name, parameter in self.runtime.model.named_parameters()}
        return {"version_id": self.runtime.version_id, "original_checkpoint": self.runtime.identity["checkpoint"],
                "current_state_sha256": sha256(canonical(weights).encode()).hexdigest(),
                "current_changed_scalars": 0, "editing_enabled": False}

    def _audit(self):
        return audit_summary(self.allowance.audit_current()) if self.allowance is not None else deepcopy(self.read_only_audit)

    def _require_editing(self):
        if self.allowance is None:
            raise ValueError("This study config does not supply an approved edit policy")
        return self.allowance

    def _publish_resume(self):
        if self.resume_store is None:
            return
        state_hash = self.last_audit["current_state_sha256"]
        if not self.blocked and (self.saved_model is None or
                (self.runtime.version_id, state_hash) != (self.saved_model["version_id"], self.saved_model["state_sha256"])):
            snapshot = None
            if self.allowance is not None and (self.saved_model is not None or self.last_audit["current_changed_scalars"]):
                snapshot = self.allowance.snapshot(self.directory / "resume-models" / uuid.uuid4().hex, self.runtime.version_id)
            self.saved_model = {"original_checkpoint": self.runtime.identity["checkpoint"],
                "version_id": self.runtime.version_id, "manifest_ref": snapshot, "state_sha256": state_hash}
        progress = {"limits": self.limits, "counts": self.counts, "active": self.active,
                    "last_trial": self.last_trial, "completed": self.completed, "last_scene": self.last_scene,
                    "admitted_run_ids": sorted(self.admitted_run_ids), "finished": self.finished,
                    "final_snapshot": self.final_snapshot, "architecture_ref": self.architecture_ref,
                    "candidate_records": self.candidate_records, "committed_reply": self.committed_reply,
                    "layer_selection_ref": self.last_audit.get("layer_selection_ref")}
        self.resume_store.save(model=self.saved_model, progress=progress,
            simulator={"identity": self.simulator_identity, "unknown": self.simulator_unknown})

    def _restore(self, fresh_simulator):
        manifest = self.resume_store.load()
        progress, simulator = manifest["progress"], manifest["simulator"]
        if progress["limits"] != self.limits or set(progress["counts"]) != set(self.counts):
            raise ValueError("Saved budgets differ from the configured study")
        self.saved_model = manifest["model"]
        if self.saved_model["manifest_ref"] is not None:
            self._require_editing()
        restore_model(manifest, original_checkpoint=self.runtime.identity["checkpoint"],
                      restore_version=self.allowance.restore if self.allowance is not None else None,
                      audit_current=self._audit)
        self.runtime.version_id = self.saved_model["version_id"]
        self.last_audit = self._audit()
        saved_selection = progress["layer_selection_ref"]
        actual_selection = self.last_audit.get("layer_selection_ref")
        if saved_selection and saved_selection != actual_selection:
            raise ValueError("The sealed layer scope changed since the run was saved")
        self.counts, self.completed = progress["counts"], progress["completed"]
        self.last_trial, self.last_scene = progress["last_trial"], progress["last_scene"]
        self.admitted_run_ids = set(progress["admitted_run_ids"])
        self.finished, self.final_snapshot = progress["finished"], progress["final_snapshot"]
        self.architecture_ref = progress["architecture_ref"]
        checked_reference(self.architecture_ref)
        self.candidate_records, self.committed_reply = progress["candidate_records"], progress["committed_reply"]
        self._restore_request_ledger()
        active = progress["active"]
        self.simulator_unknown = bool(simulator["unknown"] or active)
        prior = simulator["identity"] or {}
        current = self.simulator_identity or {}
        if self.simulator_unknown and fresh_simulator and current.get("session_id") and current.get("session_id") != prior.get("session_id"):
            self.simulator_unknown = False
        elif self.simulator_unknown:
            self.simulator_identity = simulator["identity"]
        if active:
            self.last_trial = {"ok": False, **active, "error": {"type": "InterruptedTrial",
                "message": "The interrupted trial stays charged and its outcome is unknown."}}
            self.completed[active["run_id"]] = self.last_trial
        durable_record(self.directory / "restarts" / (uuid.uuid4().hex + ".json"),
            {"interrupted_trial": active, "previous_simulator": simulator, "attached_simulator": current,
             "simulator_state_unknown": self.simulator_unknown, "restored_model": self.saved_model,
             "counts": self.counts, "replayed_request_ids": []})
        self._publish_resume()
        if self.last_trial:
            self._save_outcome(self.last_trial["run_id"], self.last_trial)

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

    def _status(self):
        return {"version_id": self.runtime.version_id, "active_trial": deepcopy(self.active),
                "last_trial": deepcopy(self.last_trial), "completed_trials": list(deepcopy(self.completed).values()),
                "last_scene": deepcopy(self.last_scene), "counts": deepcopy(self.counts), "limits": self.limits,
                "finished": self.finished, "closed": self.closed, "weight_state_unknown": self.blocked,
                "simulator_state_unknown": self.simulator_unknown, "edit_allowance": deepcopy(self.last_audit),
                "candidates": list(self.candidate_records), "selected_final_snapshot": self.final_snapshot}

    def _budget(self, value=None):
        if value is None and len(self.counts) == 1:
            return next(iter(self.counts))
        key = str(value)
        if key not in self.counts:
            raise ValueError("Choose a configured task_id to charge for this request")
        return key

    def _reserve(self, kind, task_id, request_id, *, trial=None):
        counts = self.counts[task_id]
        maximum = self.limits.get(kind)
        if maximum is not None and counts[kind] >= maximum:
            raise ValueError("This task has no remaining " + kind)
        counts[kind] += 1
        if trial:
            self.active = trial
            self.admitted_run_ids.add(trial["run_id"])
        self._publish_resume()
        durable_record(self.directory / "reservations" / task_id / kind / f"{counts[kind]:06d}.json",
                       {"task_id": task_id, "kind": kind, "number": counts[kind], "request_id": request_id})

    def _scene(self, trial_id):
        if type(trial_id) is not int or trial_id not in self.scenes:
            raise ValueError("Choose a scene in this study's configuration")
        return self.scenes[trial_id]

    def _load_scene(self, scene, request_id):
        if self.simulator_unknown:
            raise ValueError("Attach a different verified live Isaac session after unknown execution")
        self.simulator_unknown = True
        self._publish_resume()
        observation = self.client.request("load_scene", {"scene_ref": scene["scene_ref"]})
        if observation.get("reset_identity", {}).get("scene_ref") != scene["scene_ref"]:
            raise ValueError("Isaac did not confirm the selected saved scene")
        self.last_scene = write_record(self.directory / "scene-loads" / (request_id + ".json"), observation)
        self.simulator_unknown = False
        return {"scene_ref": scene["scene_ref"], "observation_ref": self.last_scene}

    def _prepare_candidate(self, arguments):
        return self._require_editing().prepare(read_candidate_tensors(arguments["tensors"]),
                                               complete_snapshot=arguments.get("complete_snapshot", False))

    def _save_outcome(self, run_id, outcome):
        path = self.directory / "trial-completions" / (run_id + ".json")
        if not path.exists():
            durable_record(path, outcome)

    def _trial(self, assigned):
        try:
            result = self.trial_fn(self.runtime, self.client, self.scenes[assigned["trial_id"]],
                assigned["trial_id"], self.manual_refs, self.directory / "trials" / assigned["run_id"],
                stop_event=self.cancel, run_id=assigned["run_id"], timeout_seconds=self.limits.get("wall_seconds"),
                clock=self.clock, allowance=self.allowance)
            outcome = {"ok": True, **assigned, "result": result}
        except BaseException as error:
            outcome = {"ok": False, **assigned, "error": {"type": type(error).__name__, "message": str(error)}}
        with self.lock:
            self.simulator_unknown = bool(getattr(self.client, "uncertain", False))
            self.last_trial = self.completed[assigned["run_id"]] = outcome
            self.active = None
            try:
                self.last_audit = self._audit()
            except Exception:
                self.blocked = True
            self._publish_resume()
            self._save_outcome(assigned["run_id"], outcome)

    def _operation(self, method, arguments, request_id):
        if method == "status":
            return self._status()
        if method == "architecture":
            return {"architecture_ref": self.architecture_ref}
        if method == "list_scenes":
            return {"scenes": [{"trial_id": key, "scene_ref": scene["scene_ref"],
                                "instruction": scene["episode"]["instruction"]} for key, scene in self.scenes.items()]}
        if method == "load_scene":
            return self._load_scene(self._scene(arguments["trial_id"]), request_id)
        if method == "read_result":
            run_id = identifier(arguments["run_id"])
            outcome = self.completed[run_id]
            path = self.directory / "trial-completions" / (run_id + ".json")
            if read_json(path) != outcome:
                raise ValueError("The saved trial record differs from its committed outcome")
            return {"outcome": deepcopy(outcome), "record_ref": reference(path)}
        if method == "analysis":
            if not isinstance(arguments.get("code"), str):
                raise ValueError("Supply one Python code string")
            task_id = self._budget(arguments.get("task_id"))
            self._reserve("python_executions", task_id, request_id)
            result = run_analysis(self.runtime, self.directory / "analysis" / request_id,
                                  arguments, task_id=task_id, allowance=self.allowance)
            return {**result, "counts": deepcopy(self.counts[task_id])}
        if method == "export_weights":
            return export_weights(self.runtime, self.directory / "exports" / request_id, arguments["names"])
        if method == "read_activations":
            return read_activations(self.directory / "trials", identifier(arguments["run_id"]),
                                    identifier(arguments["decision_id"]))
        if method == "seal_layers":
            allowance = self._require_editing()
            supplied = arguments.get("baseline_result_refs", [])
            completed_refs = [outcome["result"].get("result_ref") for outcome in self.completed.values() if outcome["ok"]]
            if any(ref not in completed_refs for ref in supplied):
                raise ValueError("Selection evidence must name completed original attempts from this study")
            receipt = allowance.seal_layers(arguments["layer_indices"], supplied, arguments.get("analysis_ref"))
            self.last_audit = self._audit()
            return {"selection": receipt, "edit_allowance": self.last_audit}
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
            allowance = self._require_editing()
            candidate_id = identifier(arguments["candidate_id"])
            candidate = self.candidates.get(candidate_id)
            if candidate is None:
                old = self.candidate_records[candidate_id]
                if old["source_state_sha256"] != self.last_audit["current_state_sha256"]:
                    raise ValueError("The model changed after this candidate was prepared")
                candidate = self._prepare_candidate(old["arguments"])
                if candidate.receipt["current_state_sha256"] != read_json(checked_reference(old["receipt_ref"]))["current_state_sha256"]:
                    raise ValueError("Saved candidate differs from its prepared native values")
            if self.require_edit_evidence:
                evidence = arguments.get("evidence") or {}
                if (not all(isinstance(evidence.get(key), str) and evidence[key].strip()
                            for key in ("failure", "expected_improvement")) or not evidence.get("evidence_refs")):
                    raise ValueError("Record the failure, evidence and expected improvement before applying an edit")
                for ref in evidence["evidence_refs"]:
                    checked_reference(ref)
            version = identifier(arguments["version_id"])
            proof = allowance.apply(candidate, version)
            self.runtime.version_id = version
            self.last_audit = self._audit()
            return {"proof": proof, "edit_allowance": self.last_audit}
        if method == "restore_version":
            version = identifier(arguments["version_id"])
            proof = self._require_editing().restore(arguments["manifest_ref"], version)
            self.runtime.version_id = version
            self.last_audit = self._audit()
            return {"proof": proof, "edit_allowance": self.last_audit}
        if method in {"save_snapshot", "finish"}:
            if method == "finish" and self.simulator_unknown:
                raise ValueError("An unknown simulator outcome cannot complete the study")
            snapshot = None
            if self.allowance is not None:
                snapshot = self.allowance.snapshot(self.directory / "snapshots" / request_id, self.runtime.version_id)
            proof = {"manifest_ref": snapshot, "version_id": self.runtime.version_id,
                     "original_checkpoint": self.runtime.identity["checkpoint"], "edit_allowance": self._audit(),
                     "label": arguments.get("label"), "explanation": arguments.get("explanation")}
            proof["snapshot_ref"] = write_record(self.directory / "version-records" / (request_id + ".json"), proof)
            if method == "finish":
                self.final_snapshot, self.finished = proof, True
            return {**proof, "finished": self.finished}
        if method == "run_trial":
            if self.simulator_unknown:
                raise ValueError("Attach a different verified live Isaac session after unknown execution")
            run_id, trial_id = identifier(arguments["run_id"]), arguments["trial_id"]
            self._scene(trial_id)
            if run_id in self.admitted_run_ids or (self.directory / "trials" / run_id).exists():
                raise ValueError("Choose a fresh run_id")
            task_id = self._budget(arguments.get("task_id", trial_id))
            self.last_audit = self._audit()
            trial = {"run_id": run_id, "trial_id": trial_id, "version_id": self.runtime.version_id,
                     "charged_task_id": task_id}
            self._reserve("model_tests", task_id, request_id, trial=trial)
            self.cancel.clear()
            self.trial_thread = threading.Thread(target=self._trial, args=(deepcopy(self.active),), daemon=False)
            self.trial_thread.start()
            return {"accepted": True, **trial}
        if method == "cancel_trial":
            if not self.active or arguments.get("run_id") != self.active["run_id"]:
                raise ValueError("Cancellation must name the running trial")
            self.cancel.set()
            return {"run_id": self.active["run_id"], "cooperative_cancellation_requested": True}
        if method == "close":
            self.closed = True
            return {"closed": True, "simulator_stop_requested": False}
        raise ValueError("Unknown operation")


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
                    raise ValueError("Unknown Astra runner operation")
                if self.closed:
                    raise ValueError("This editing runner is closed")
                if self.active is not None and method not in {"status", "cancel_trial"}:
                    raise ValueError("A trial is running; only status or cancel_trial is available")
                if self.blocked and method not in {"status", "close"}:
                    raise ValueError("The weight state is unknown; Root must inspect the preserved failure")
                if self.finished and method not in {"status", "architecture", "export_weights", "read_activations", "list_scenes", "read_result", "close"}:
                    raise ValueError("The selected final version is frozen")
                result = self._operation(method, arguments, request_id)
                reply = {"request_id": request_id, "ok": True, "result": result}
            except Exception as error:
                if method in {"apply_candidate", "restore_version"}:
                    try:
                        current = self._audit()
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
    durable_record(ready, {"protocol": RUNNER_PROTOCOL, "pid": os.getpid(),
        "runner_records": str(runner.directory), "checkpoint": runner.runtime.identity,
        "edit_allowance": runner.last_audit, "model_loaded_once": True,
        "resumed": resume, "resume_manifest": str(directory / "resume.json"),
        "simulator_state_unknown": runner.simulator_unknown,
        "layer_selection": {key: deepcopy(runner.last_audit.get(key)) for key in
            ("selected_layer_indices", "layer_selection_ref", "editing_enabled")},
        "counts": runner.counts, "limits": runner.limits})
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


def _selected_checkpoint(args, config, directory):
    selected = config.get("checkpoint") or {}
    if isinstance(selected, str):
        selected = {"path": selected}
    if args.model_path:
        return {"path": str(Path(args.model_path).resolve()), "manifest_sha256": args.model_sha256}
    if args.model_sha256:
        raise ValueError("--model-sha256 requires --model-path")
    if args.resume:
        return read_json(directory / "resume.json")["binding"]["selected_model"]
    if not selected.get("path"):
        raise ValueError("Supply --model-path or the checkpoint path in the study config")
    return {"path": str(resolve(config["project_root"], selected["path"])),
            "manifest_sha256": selected.get("manifest_sha256")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("serve", "serve-controller", "request"))
    parser.add_argument("--config")
    parser.add_argument("--session-directory")
    parser.add_argument("--runner-directory", required=True)
    parser.add_argument("--model-path", help="Load weights from this checkpoint directory or compatible file")
    parser.add_argument("--model-sha256")
    parser.add_argument("--encoder-snapshot", help="Local Qwen 800M input-component snapshot for serve-controller")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--method")
    parser.add_argument("--arguments-file")
    parser.add_argument("--request-id")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "serve-controller":
        from .controller_runner import start_controller

        return start_controller(args, RUNNER_PROTOCOL, claim_allowance)
    if args.encoder_snapshot:
        parser.error("--encoder-snapshot belongs to serve-controller")
    if args.command == "request":
        if not args.method or args.resume:
            raise ValueError("Choose an Astra runner request method")
        arguments = read_json(args.arguments_file) if args.arguments_file else {}
        with MailboxClient(args.runner_directory, protocol=RUNNER_PROTOCOL) as client:
            client.check_worker = client.ready.get("mode") == "controller"
            result = client.request(args.method, arguments, request_id=args.request_id)
        print(json.dumps(result, indent=2))
        return 0
    if not args.config or not args.session_directory:
        raise ValueError("Specify the study config and an existing Isaac session")
    config = load_config(args.config)
    directory = Path(args.runner_directory).resolve()
    selected = _selected_checkpoint(args, config, directory)
    scenes = load_scenes(config)
    manuals = config.get("manual_refs", [])
    settings = config.get("inference") or {}
    policy = config.get("edit_allowance") or {}
    store_path = resolve(config["project_root"], policy["store"]) if policy.get("store") else directory
    binding = {"runner_directory": str(directory), "configuration_ref": reference(config["config_path"]),
               "inputs": [*manuals, *(scene["scene_ref"] for scene in scenes.values())], "selected_model": selected}
    with claim_allowance(store_path):
        owner = store_path / "batch-runner-binding.json"
        if owner.exists() and (not args.resume or read_json(owner).get("runner_directory") != str(directory)):
            raise ValueError("This allowance belongs to an existing run. Resume that saved directory.")
        if not args.resume:
            directory.mkdir(parents=True, exist_ok=False)
        store = ResumeStore(directory / "resume.json", binding)
        if args.resume:
            store.load()
        with MailboxClient(args.session_directory) as client:
            simulator, fresh_simulator = attached_simulator(client, config, scenes)
            from .model.runtime import WeightRuntime
            model, processor, proof = load_checkpoint(selected["path"], selected["manifest_sha256"], device=args.device)
            runtime = WeightRuntime(model, processor, proof, max_new_tokens=settings.get("max_new_tokens"),
                                    context_limit=settings.get("context_limit"))
            attach_allowance(runtime, {**config, "incoming_weight_version_ref": None} if args.resume else config)
            runner = EditRunner(runtime, client, scenes, manuals, directory / "runner-records",
                experiment_limits=config.get("experiment_limits"), resume_store=store, resume=args.resume,
                simulator_identity=simulator, fresh_simulator=fresh_simulator,
                require_edit_evidence=policy.get("require_edit_evidence", False), budget_ids=config.get("budget_ids"))
            if not owner.exists():
                durable_record(owner, {"runner_directory": str(directory)})
            serve_runner(runner, directory, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
