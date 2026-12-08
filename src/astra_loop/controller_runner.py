"""Serve the Astra-written controller study through the shared file mailbox."""
from collections import deque
from copy import deepcopy
import math
import os
from pathlib import Path
import threading
import time
import uuid

from src.pretraining.control import native_creation

from .configuration import load_config
from .model.controller_store import ControllerStore
from .records import canonical, checked_reference, durable_record, identifier, read_json, reference, resolve
from .simulator.isaac.client import attached_simulator, controller_client, mailbox_request_id
from .simulator.scenes import load_scenes


SCENES = {11, 12, 57, 59, 102}


def _resume_binding(binding):
    encoder = binding["embeddings"]
    if "retained_weights_sha256" not in encoder:
        return binding
    # The retained tensor digest covers the names, shapes, dtypes and bytes.
    # A single encoder-only shard can supply the same tensors as an indexed snapshot.
    content = {name: value for name, value in encoder.items()
               if name not in {"snapshot", "configuration", "index", "processor_files"}}
    content["configuration"] = encoder["configuration"]["sha256"]
    content["processor_files"] = {name: ref["sha256"] for name, ref in encoder["processor_files"].items()}
    return {**binding, "embeddings": content}


class ControllerRunner:
    METHODS = {
        "status", "list_scenes", "architecture", "create_controller", "edit_controller",
        "list_controllers", "inspect_controller", "read_weights", "select_controller",
        "preview_controller", "run_trial", "stop_trial", "skip_turn", "read_result", "close",
    }
    WHILE_RUNNING = {"status", "list_scenes", "read_result", "stop_trial", "skip_turn"}

    def __init__(self, embeddings, client, scenes, directory, *, device, simulator_identity,
                 configuration_ref, resume=False, trial_fn=None):
        from .trials.controller_trial import run_controller_trial

        self.embeddings, self.client, self.scenes = embeddings, client, scenes
        self.directory, self.device = Path(directory).resolve(), device
        self.simulator = deepcopy(simulator_identity)
        self.trial_fn = trial_fn or run_controller_trial
        self.lock = threading.RLock()
        self.active = self.thread = self.selected = None
        self.interventions, self.closed, self.simulator_unknown = deque(), False, False
        self.directory.mkdir(parents=True, exist_ok=resume)
        self.store = ControllerStore(self.directory / "controllers")
        self.binding = {"configuration_ref": configuration_ref, "embeddings": embeddings.identity,
                        "scenes": {str(key): scene["scene_ref"] for key, scene in scenes.items()}}
        startup = self.directory / "study.json"
        if resume:
            if _resume_binding(read_json(startup)) != _resume_binding(self.binding):
                raise ValueError("Resume needs the same study config, encoder contents and saved scenes")
            self._recover_trials()
            selected = self.directory / "selected.json"
            if selected.exists():
                choice = read_json(selected)
                self.selected = self._describe(choice["version_id"])
                if choice["manifest_ref"] != self.selected["manifest_ref"]:
                    raise ValueError("The selected controller manifest changed since the last session")
        else:
            durable_record(startup, self.binding)

    def _runs(self):
        return self.directory / "trials"

    def _recover_trials(self):
        for admission in self._runs().glob("*/admission.json"):
            attempt = read_json(admission)
            outcome_path = admission.with_name("outcome.json")
            result_path = admission.parent / "execution" / "result.json"
            if outcome_path.exists():
                outcome = read_json(outcome_path)
                if outcome.get("simulator_state_unknown") and attempt["simulator"] == self.simulator:
                    raise ValueError("Attach a different verified simulator session after an unconfirmed movement")
                continue
            if result_path.is_file():
                result = read_json(result_path)
                if result.get("simulator_state_unknown") and attempt["simulator"] == self.simulator:
                    raise ValueError("Attach a different verified simulator session after an unconfirmed movement")
                durable_record(outcome_path, {
                    **attempt, "ok": result.get("end_source") != "runner_error", "result": result, "result_ref": reference(result_path),
                    "simulator_state_unknown": result.get("simulator_state_unknown", False),
                })
                continue
            if attempt["simulator"] == self.simulator:
                raise ValueError("An interrupted trial needs a different verified simulator session before resume")
            durable_record(outcome_path, {**attempt, "ok": False, "interrupted": True,
                                          "simulator_state_unknown": True, "automatic_replay": False})

    def _describe(self, version_id):
        manifest = self.store.describe(version_id)
        encoder_count = self.embeddings.parameter_count
        return {**manifest, "retained_weight_count": encoder_count,
                "total_system_parameter_count": manifest["controller_parameter_count"] + encoder_count}

    def _version(self, arguments):
        if "version_id" in arguments:
            return self._describe(arguments["version_id"])
        if self.selected is None:
            raise ValueError("Select or supply an immutable controller version")
        previous = self.selected
        selected = self._describe(previous["version_id"])
        if selected["manifest_ref"] != previous["manifest_ref"]:
            raise ValueError("The selected controller manifest changed")
        return selected

    def _select(self, manifest):
        destination = self.directory / "selected.json"
        staging = self.directory / f".selection-{uuid.uuid4().hex}.json"
        durable_record(staging, {"version_id": manifest["version_id"], "manifest_ref": manifest["manifest_ref"]})
        staging.replace(destination)
        self.selected = manifest
        return manifest

    def _drain_interventions(self):
        with self.lock:
            commands = list(self.interventions)
            self.interventions.clear()
            return commands

    def _trial(self, admission, manifest, tolerance, directory):
        model_identity = {**manifest, "embeddings": self.embeddings.identity}
        try:
            model = self.store.materialize(manifest, device=self.device)
            execution = directory / "execution"
            recovery = {"allow_stall_recovery": True} if admission["allow_stall_recovery"] else {}
            if admission["stall_tolerance_radians"]:
                recovery["stall_tolerance_radians"] = admission["stall_tolerance_radians"]
            result = self.trial_fn(model, self.embeddings, self.client, self.scenes[admission["trial_id"]],
                admission["instruction"], execution, arrival_tolerance=tolerance,
                take_interventions=self._drain_interventions, model_identity=model_identity, run_id=admission["run_id"],
                **recovery)
            result_path = execution / "result.json"
            if result_path.exists():
                result_ref = reference(result_path)
            else:
                durable_record(result_path, result)
                result_ref = reference(result_path)
            outcome = {**admission, "ok": result.get("end_source") != "runner_error",
                       "result": result, "result_ref": result_ref,
                       "simulator_state_unknown": bool(result.get("simulator_state_unknown") or self.client.uncertain)}
        except Exception as error:
            outcome = {**admission, "ok": False, "error": {"type": type(error).__name__, "message": str(error)},
                       "simulator_state_unknown": bool(self.client.uncertain)}
        with self.lock:
            self.simulator_unknown = outcome["simulator_state_unknown"]
            outcome["unapplied_interventions"] = list(self.interventions)
            self.interventions.clear()
            try:
                durable_record(directory / "outcome.json", outcome)
            except OSError:
                # Admission remains on disk and a restart must reconcile it before movement.
                self.closed = True
                raise
            finally:
                self.active = None

    def _start_trial(self, arguments):
        from .trials.controller_trial import checked_stall_tolerance

        if self.simulator_unknown or self.client.uncertain:
            raise ValueError("Attach a different verified simulator session after an unconfirmed movement")
        run_id, trial_id = identifier(arguments["run_id"]), arguments["trial_id"]
        if type(trial_id) is not int or trial_id not in self.scenes:
            raise ValueError("Select one of the saved SO-101 Bench scenes")
        instruction = arguments["instruction"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Supply the task instruction Astra wants the controller to receive")
        tolerance = arguments["arrival_tolerance_radians"]
        if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Supply the approved positive arrival tolerance in radians")
        allow_stall_recovery = arguments.get("allow_stall_recovery", False)
        if type(allow_stall_recovery) is not bool:
            raise ValueError("allow_stall_recovery must be a JSON boolean")
        stall_tolerance = checked_stall_tolerance(arguments.get("stall_tolerance_radians", 0.0))
        if "stall_tolerance_radians" in arguments and not allow_stall_recovery:
            raise ValueError("stall_tolerance_radians requires allow_stall_recovery")
        manifest = self._version(arguments)
        directory = self._runs() / run_id
        directory.mkdir(parents=True, exist_ok=False)
        admission = {"run_id": run_id, "trial_id": trial_id, "version_id": manifest["version_id"],
                     "manifest_ref": manifest["manifest_ref"], "instruction": instruction,
                     "arrival_tolerance_radians": tolerance, "allow_stall_recovery": allow_stall_recovery,
                     "stall_tolerance_radians": stall_tolerance,
                     "simulator": self.simulator}
        durable_record(directory / "admission.json", admission)
        self.active = admission
        self.thread = threading.Thread(target=self._trial, args=(admission, manifest, tolerance, directory))
        self.thread.start()
        return {"accepted": True, **admission}

    def _intervene(self, method, arguments, request_id):
        if self.active is None or arguments["run_id"] != self.active["run_id"]:
            raise ValueError("Name the currently running trial")
        issuer = arguments["issuer"]
        if not isinstance(issuer, str) or not issuer.strip():
            raise ValueError("Identify who requested the intervention")
        command = {"action": "stop" if method == "stop_trial" else "skip", "request_id": request_id,
                   "issuer": issuer}
        path = self._runs() / self.active["run_id"] / "requested-interventions" / f"{request_id}.json"
        durable_record(path, command)
        self.interventions.append(command)
        return {"accepted": True, "run_id": self.active["run_id"], "intervention_ref": reference(path), **command}

    def _operate(self, method, arguments, request_id):
        if method == "status":
            return {"mode": "controller", "active": self.active, "selected": self.selected,
                    "simulator_state_unknown": self.simulator_unknown or self.client.uncertain, "operations": sorted(self.METHODS),
                    "embeddings": self.embeddings.identity}
        if method == "list_scenes":
            return {"scenes": [{"trial_id": key, "scene_ref": value["scene_ref"],
                                "instruction": value["episode"]["instruction"]} for key, value in self.scenes.items()]}
        if method == "architecture":
            return {"shapes": {name: list(shape)
                               for name, shape in self.store.layout(arguments["architecture"]).items()}, "dtype": "float32"}
        if method == "create_controller":
            return self._describe(self.store.create(arguments)["version_id"])
        if method == "edit_controller":
            return self._describe(self.store.edit(arguments)["version_id"])
        if method == "list_controllers":
            return {"versions": self.store.list()}
        if method == "inspect_controller":
            return self._version(arguments)
        if method == "read_weights":
            manifest = self._version(arguments)
            return {"weights_ref": manifest["weights_ref"],
                    "entries": self.store.read(manifest["version_id"], arguments.get("locations", []))}
        if method == "select_controller":
            return self._select(self._describe(arguments["version_id"]))
        if method == "preview_controller":
            import torch

            model = self.store.materialize(self._version(arguments), device=self.device)
            with torch.inference_mode():
                text = self.embeddings.encode_text(arguments["instruction"])
                images = self.embeddings.encode_images(arguments["image_refs"])
                output = model(text, images, arguments["joint_angles"])
            if output.shape != (8,) or not torch.isfinite(output).all().item():
                raise ValueError("The controller must return eight finite outputs")
            return {"outputs": output.cpu().tolist()}
        if method == "run_trial":
            return self._start_trial(arguments)
        if method in {"stop_trial", "skip_turn"}:
            return self._intervene(method, arguments, request_id)
        if method == "read_result":
            path = self._runs() / identifier(arguments["run_id"]) / "outcome.json"
            outcome = read_json(path)
            if outcome.get("result_ref"):
                checked_reference(outcome["result_ref"])
            return {"outcome": outcome, "record_ref": reference(path)}
        self.closed = True
        return {"closed": True}

    def saved_reply(self, request):
        path = self.directory / "receipts" / f"{mailbox_request_id(request['request_id'])}.json"
        if not path.exists():
            return None
        saved = read_json(path)
        if canonical(saved["request"]) != canonical(request):
            raise ValueError("The request ID already belongs to another operation")
        return saved["reply"]

    def dispatch(self, request):
        request_id = request.get("request_id") if isinstance(request, dict) else None
        try:
            mailbox_request_id(request_id)
            canonical(request)
        except (TypeError, ValueError) as error:
            return self._failure(request_id, error)
        method, arguments = request.get("method"), request.get("arguments", {})
        with self.lock:
            try:
                prior = self.saved_reply(request)
            except ValueError as error:
                return self._failure(request_id, error)
            if prior is not None:
                return prior
            try:
                if method not in self.METHODS or not isinstance(arguments, dict):
                    raise ValueError("Choose a documented controller operation with JSON object arguments")
                if self.closed or self.active is not None and method not in self.WHILE_RUNNING:
                    raise ValueError("The controller service is closing or a trial is active. Use status or intervene")
                result = self._operate(method, arguments, request_id)
                reply = {"request_id": request_id, "ok": True, "result": result}
            except Exception as error:
                reply = self._failure(request_id, error)
            durable_record(self.directory / "receipts" / f"{request_id}.json", {"request": request, "reply": reply})
            return reply

    @staticmethod
    def _failure(request_id, error):
        return {"request_id": request_id, "ok": False, "error": {"type": type(error).__name__, "message": str(error)}}

    def interrupt_for_shutdown(self):
        with self.lock:
            if self.active is not None:
                self.interventions.append({"action": "stop", "issuer": "runner_shutdown",
                                           "request_id": uuid.uuid4().hex})
        if self.thread is not None:
            self.thread.join()


def _mailbox_reply(runner, path, *, resume=False):
    try:
        request_id = mailbox_request_id(path.stem)
        request = read_json(path)
        if not isinstance(request, dict) or request.get("request_id") != request_id:
            raise ValueError("Request ID must match its mailbox file")
        if resume:
            prior = runner.saved_reply(request)
            failure = RuntimeError("The request was interrupted and was not automatically replayed")
            return prior or runner._failure(request_id, failure)
        return runner.dispatch(request)
    except (OSError, ValueError, TypeError) as error:
        return runner._failure(path.stem, error)


def serve_controller(runner, protocol, *, resume=False):
    directory = runner.directory
    requests, replies = directory / "requests", directory / "replies"
    requests.mkdir(exist_ok=resume)
    replies.mkdir(exist_ok=resume)
    ready = directory / "ready.json"
    if resume and ready.exists():
        ready.rename(directory / f"previous-ready-{uuid.uuid4().hex}.json")
    if resume:
        for path in requests.glob("*.json"):
            destination = replies / path.name
            if not destination.exists():
                durable_record(destination, _mailbox_reply(runner, path, resume=True))
    durable_record(ready, {"protocol": protocol, "mode": "controller", "pid": os.getpid(),
                           "native_creation": native_creation(os.getpid()), "operations": sorted(runner.METHODS),
                           "simulator": runner.simulator, "embeddings": runner.embeddings.identity})
    try:
        while not runner.closed:
            for path in sorted(requests.glob("*.json")):
                destination = replies / path.name
                if not destination.exists():
                    durable_record(destination, _mailbox_reply(runner, path))
                if runner.closed:
                    break
            if not runner.closed:
                time.sleep(.05)
    finally:
        runner.interrupt_for_shutdown()


def start_controller(args, protocol, claim_directory):
    if not args.config or not args.session_directory:
        raise ValueError("Supply the verified study config and a ready Isaac session")
    if args.model_path or args.model_sha256:
        raise ValueError("Use --encoder-snapshot and create_controller for the small-controller study")
    config = load_config(args.config)
    snapshot = args.encoder_snapshot or (config.get("controller") or {}).get("encoder_snapshot")
    if not snapshot:
        raise ValueError("Supply a local Qwen 800M snapshot with --encoder-snapshot")
    scenes = load_scenes(config)
    if set(scenes) != SCENES or any(len(scene["episode"]["objects"]) != 4 for scene in scenes.values()):
        raise ValueError("Use saved four-object scenes 11, 12, 57, 59 and 102")
    directory = Path(args.runner_directory).resolve()
    session_dir = Path(args.session_directory).resolve()
    original = Path.home() / "Documents" / "qwen-800m-robot"
    if directory.is_relative_to(original.resolve()) or session_dir.is_relative_to(original.resolve()):
        raise ValueError("Use new study output and Isaac session directories outside the original Qwen project")
    with claim_directory(directory), controller_client(session_dir) as client:
        simulator, _ = attached_simulator(client, config, scenes)
        worker_info = client.ready["info"]
        if not worker_info.get("controller_half_speed_supported") or not worker_info.get("camera_recording_supported"):
            raise ValueError("Attach the updated Isaac worker with half-speed movement and both-camera recording")
        from .model.controller_inputs import RetainedEmbeddings

        source = Path(args.encoder_snapshot).resolve() if args.encoder_snapshot else resolve(config["project_root"], snapshot)
        embeddings = RetainedEmbeddings(source, device=args.device)
        runner = ControllerRunner(embeddings, client, scenes, directory, device=args.device,
                                  simulator_identity=simulator, configuration_ref=reference(config["config_path"]),
                                  resume=args.resume)
        serve_controller(runner, protocol, resume=args.resume)
    return 0
