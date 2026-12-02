"""Cooperative save-and-stop requests and a physical-Python training launcher."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

from .checkpoint import durable_json


def native_creation(pid, handle=None):
    """Read one known process identity; never scan or terminate processes."""
    if os.name != "nt":
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    owned = handle is None
    process = kernel.OpenProcess(0x1000, False, pid) if owned else handle
    if not process:
        raise ctypes.WinError(ctypes.get_last_error())
    values = [wintypes.FILETIME() for _ in range(4)]
    try:
        if not kernel.GetProcessTimes(process, *(ctypes.byref(value) for value in values)):
            raise ctypes.WinError(ctypes.get_last_error())
        return str((values[0].dwHighDateTime << 32) | values[0].dwLowDateTime)
    finally:
        if owned:
            kernel.CloseHandle(process)


class RunControl:
    def __init__(self, run_directory, instance_id=None):
        self.directory = Path(run_directory).resolve()
        self.identity = {"schema_version": 1, "run_id": self.directory.name,
                         "run_directory": str(self.directory), "pid": os.getpid(),
                         "native_creation": native_creation(os.getpid()),
                         "instance_id": instance_id or uuid.uuid4().hex}
        path = self.directory / "control.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing != self.identity:
                raise ValueError("This run already belongs to a different learner identity")
        else:
            durable_json(path, self.identity)

    def requested(self):
        path = self.directory / "save-stop-request.json"
        if not path.exists():
            return False
        try:
            request = json.loads(path.read_text(encoding="utf-8"))
            if request.get("identity") != self.identity or request.get("command") != "save-stop":
                raise ValueError("Save-stop request belongs to another run instance")
            return True
        except (OSError, ValueError, TypeError, AttributeError) as error:
            self.last_request_error = f"{type(error).__name__}: {error}"
            return False  # Invalid control input must never unwind live training.

    def save_if_requested(self, save_callback, progress_callback=None, retry_seconds=1):
        """After a request, failures hold the same live state and retry; never advance."""
        if not self.requested():
            if getattr(self, "last_request_error", None) and progress_callback is not None:
                try:
                    progress_callback(control_error=self.last_request_error)
                except BaseException:
                    pass
            return False
        attempt = 0
        saved = None
        while True:
            try:
                if saved is None:
                    candidate = save_callback(attempt)
                    if candidate.get("verified") is not True:
                        raise ValueError("The stop checkpoint has not been durably verified")
                    saved = candidate
                durable_json(self.directory / "save-stop-ack.json",
                             {"identity": self.identity, "status": "saved_and_stopped", "checkpoint": saved})
                return True
            except BaseException as error:
                if progress_callback is not None:
                    try:
                        progress_callback(state="save_failed_holding", save_attempt=attempt + 1,
                                          error_type=type(error).__name__, error=str(error))
                    except BaseException:
                        pass  # Even a full/unavailable disk must not tear down live weights.
                attempt += 1
                try:
                    time.sleep(retry_seconds)
                except BaseException:
                    pass


def request_save_stop(run_directory):
    directory = Path(run_directory).resolve()
    identity = json.loads((directory / "control.json").read_text(encoding="utf-8"))
    if identity["run_directory"] != str(directory) or identity["run_id"] != directory.name:
        raise ValueError("Run control identity pins another directory")
    if native_creation(identity["pid"]) != identity["native_creation"]:
        raise ValueError("The learner process identity no longer matches this run")
    request = {"schema_version": 1, "command": "save-stop", "identity": identity,
               "request_id": uuid.uuid4().hex}
    path = directory / "save-stop-request.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("identity") != identity or existing.get("command") != "save-stop":
            raise ValueError("An existing stop request pins another run instance")
        return existing
    durable_json(path, request)
    return request


def learner_handshake(control_directory, run_id, config):
    """Called before Torch imports. The launcher verifies this physical PID."""
    from .train import sha256
    directory = Path(control_directory).resolve()
    settings = json.loads((directory / "launch-settings.json").read_text(encoding="utf-8"))
    if settings["run_id"] != run_id or settings["config_sha256"] != sha256(config["source_config"]):
        raise ValueError("The learner launch settings/config identity changed")
    identity = {"pid": os.getpid(), "native_creation": native_creation(os.getpid()),
                "run_id": run_id, "instance_id": settings["instance_id"]}
    durable_json(directory / "learner-identity.json", identity)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        accepted = directory / "parent-accepted.json"
        if accepted.exists():
            if json.loads(accepted.read_text(encoding="utf-8")) != identity:
                raise ValueError("The launcher did not accept this exact learner identity")
            return identity["instance_id"]
        time.sleep(.02)
    raise TimeoutError("The launcher did not acknowledge the physical learner identity")


def launch(config_path, run_id, command="train", resume=None, resume_partial=None,
           compatibility_receipt=None, compatibility_sha256=None, selection_manifest=None,
           selection_sha256=None, transition_receipt=None, transition_sha256=None):
    from .performance import physical_worker_command
    from .train import read_config
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run_id):
        raise ValueError("RunId must be a simple new folder name")
    selected_options = [selection_manifest, selection_sha256, transition_receipt, transition_sha256]
    if any(selected_options) and (not all(selected_options) or not resume_partial or command != "train"
                                  or compatibility_receipt or compatibility_sha256):
        raise ValueError("Selected launch requires the exact manifest/transition pins and partial checkpoint")
    config = read_config(config_path)
    runs = Path(config["runs_directory"])
    runs.mkdir(parents=True, exist_ok=True)
    directory = runs / run_id
    if directory.exists():
        raise FileExistsError("The run directory already exists")
    control = runs / (run_id + ".launch-control")
    control.mkdir(exist_ok=False)
    settings = {"run_id": run_id, "instance_id": uuid.uuid4().hex,
                "config_sha256": config["source_config_sha256"]}
    durable_json(control / "launch-settings.json", settings)
    arguments = ["-u", "-m", "src.pretraining", command, "--config", config["source_config"],
                 "--run-id", run_id, "--launch-control", str(control)]
    for flag, value in [("--resume", resume), ("--resume-partial", resume_partial),
                        ("--compatibility-receipt", compatibility_receipt),
                        ("--compatibility-sha256", compatibility_sha256),
                        ("--selection-manifest", selection_manifest), ("--selection-sha256", selection_sha256),
                        ("--transition-receipt", transition_receipt), ("--transition-sha256", transition_sha256)]:
        if value:
            arguments.extend([flag, str(value)])
    worker_command, environment = physical_worker_command(arguments, config["project_root"])
    environment["TRITON_CACHE_DIR"] = str(Path(config["project_root"]) / "data/pretraining/speed-cache/triton")
    stdout_path, stderr_path = runs / (run_id + ".stdout.log"), runs / (run_id + ".stderr.log")
    with stdout_path.open("x", encoding="utf-8") as stdout, stderr_path.open("x", encoding="utf-8") as stderr:
        process = subprocess.Popen(worker_command, cwd=config["project_root"], env=environment,
                                   stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    receipt = {"run_id": run_id, "pid": process.pid,
               "native_creation": native_creation(process.pid, getattr(process, "_handle", None)),
               "instance_id": settings["instance_id"], "run_directory": str(directory),
               "command": command, "config": config["source_config"],
               "stdout": str(stdout_path), "stderr": str(stderr_path), "status": "starting"}
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and process.poll() is None:
        identity_path = control / "learner-identity.json"
        if identity_path.exists():
            identity = json.loads(identity_path.read_text(encoding="utf-8"))
            expected = {key: receipt[key] for key in ["pid", "native_creation", "run_id", "instance_id"]}
            if identity != expected:
                receipt["status"] = "identity_rejected"
                break
            durable_json(control / "parent-accepted.json", identity)
            receipt["status"] = "learner_identity_verified"
            break
        time.sleep(.02)
    durable_json(runs / (run_id + ".launch.json"), receipt)
    if receipt["status"] != "learner_identity_verified":
        # An unacknowledged child times itself out before importing Torch. Never
        # impose a benchmark timeout or kill a learner that may hold new weights.
        raise RuntimeError(f"Learner identity was not verified: {receipt}")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stop = commands.add_parser("request-save-stop")
    stop.add_argument("--run-directory", required=True)
    start = commands.add_parser("launch")
    start.add_argument("--config", required=True)
    start.add_argument("--run-id", required=True)
    start.add_argument("--training-command", choices=["train", "smoke"], default="train")
    for flag in ["resume", "resume-partial", "compatibility-receipt", "compatibility-sha256",
                 "selection-manifest", "selection-sha256", "transition-receipt", "transition-sha256"]:
        start.add_argument("--" + flag)
    args = parser.parse_args(argv)
    if args.command == "request-save-stop":
        result = request_save_stop(args.run_directory)
    else:
        result = launch(args.config, args.run_id, args.training_command, args.resume, args.resume_partial,
                        args.compatibility_receipt, args.compatibility_sha256, args.selection_manifest,
                        args.selection_sha256, args.transition_receipt, args.transition_sha256)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
