"""Start Isaac and the controller runner, then publish their verified identities."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from src.pretraining.control import native_creation

from .configuration import load_config
from .records import durable_record, read_json, reference, resolve
from .runner import RUNNER_PROTOCOL
from .simulator.isaac.client import attached_simulator, controller_client, verified_worker_process
from .simulator.isaac.direct import DIRECT_PROTOCOL
from .simulator.scenes import load_scenes


PROJECT = Path(__file__).resolve().parents[2]
WORKER = "src.astra_loop.simulator.isaac.worker"
RUNNER = "src.astra_loop.runner"


def _process_rows():
    """Read process relationships and identify existing Isaac workers."""
    if os.name == "nt":
        # Return process IDs and a match flag, not other processes' command lines.
        script = r"""
$ErrorActionPreference = 'Stop'
$rows = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%.exe' OR Name LIKE 'isaac%.exe'" | ForEach-Object {
    @{pid=$_.ProcessId; parent=$_.ParentProcessId; isaac=(
        $_.Name -like 'isaac*.exe' -or
        $_.CommandLine -match 'src\.astra_loop\.simulator\.isaac\.worker|isaac_worker\.py|AppLauncher'
    )}
})
ConvertTo-Json -InputObject $rows -Compress
"""
        result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                                capture_output=True, text=True, check=True,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        return json.loads(result.stdout)
    rows = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            args = (entry / "cmdline").read_bytes().split(b"\0")
            parent = int((entry / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        rows.append({"pid": int(entry.name), "parent": parent,
                     "isaac": any(arg == WORKER.encode() or arg.endswith(b"/isaac_worker.py") for arg in args)})
    return rows


def _descendants(pid, rows):
    children = {}
    for row in rows:
        children.setdefault(row["parent"], []).append(row["pid"])
    seen, pending = {pid}, [pid]
    result = []
    while pending:
        for child in children.get(pending.pop(), ()):
            if child not in seen:
                seen.add(child)
                pending.append(child)
                result.append(child)
    return result


def _start(argv, logs, name):
    output = logs / f"{name}.stdout.log"
    error = logs / f"{name}.stderr.log"
    with output.open("xb") as stdout, error.open("xb") as stderr:
        process = subprocess.Popen(argv, cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return process, error


def _wait_ready(path, process, protocol, error_log):
    while (exit_code := process.poll()) is None:
        try:
            ready = read_json(path)
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(.1)
            continue
        if not isinstance(ready, dict):
            raise RuntimeError(f"The ready record is not a JSON object: {path}")
        pid = ready.get("pid")
        if (ready.get("protocol") != protocol or type(pid) is not int or pid <= 0
                or not verified_worker_process(pid, ready.get("native_creation"))):
            raise RuntimeError(f"The ready record does not identify a live {protocol} process: {path}")
        # A Windows virtual environment may start its actual Python as a child.
        if pid != process.pid and pid not in _descendants(process.pid, _process_rows()):
            raise RuntimeError(f"The ready process was not started by this launcher: {path}")
        return ready
    raise RuntimeError(f"Process exited during startup with code {exit_code}. Read {error_log}")


def _stop_windows_children(process):
    # Stop children of our live Python redirector using their exact process handles.
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.TerminateProcess.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    for pid in reversed(_descendants(process.pid, _process_rows())):
        try:
            birth = native_creation(pid)
        except OSError:
            continue
        handle = kernel.OpenProcess(0x1001, False, pid)
        if not handle:
            continue
        try:
            if (native_creation(pid, handle) == birth and process.poll() is None
                    and pid in _descendants(process.pid, _process_rows())):
                if not kernel.TerminateProcess(handle, 1):
                    raise ctypes.WinError(ctypes.get_last_error())
        finally:
            kernel.CloseHandle(handle)


def _stop_owned(process):
    if process is None or process.poll() is not None:
        return
    try:
        if os.name == "nt":
            _stop_windows_children(process)
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()


def _runner_command(config, session, runner, device, site_packages):
    python = [sys.executable, "-B"]
    if site_packages is None:
        launch = ["-m", RUNNER]
    else:
        entry = (
            "import runpy,sys; root,site=sys.argv[1:3]; del sys.argv[1:3];"
            "sys.path.insert(0,root); sys.path.append(site);"
            f"runpy.run_module({RUNNER!r},run_name='__main__')"
        )
        launch = ["-I", "-X", "utf8", "-c", entry, str(PROJECT), str(site_packages)]
    return [*python, *launch, "serve-controller", "--config", config, "--session-directory", str(session),
            "--runner-directory", str(runner), "--device", device]


def launch_controller_study(config_path, session_directory, runner_directory, *, device="cuda:0",
                            runner_site_packages=None, startup_directory=None, reuse_isaac=False):
    config = load_config(config_path)
    scenes = load_scenes(config)
    session, runner = Path(session_directory).resolve(), Path(runner_directory).resolve()
    logs = (Path(startup_directory).resolve() if startup_directory is not None
            else runner.with_name(f"{runner.name}-startup"))
    original = (Path.home() / "Documents" / "qwen-800m-robot").resolve()
    directories = (session, runner, logs)
    if any(path.is_relative_to(original) for path in directories):
        raise ValueError("Use startup, simulator and runner directories outside the original Qwen project")
    if any(left.is_relative_to(right) for index, left in enumerate(directories)
           for other, right in enumerate(directories) if index != other):
        raise ValueError("Choose separate startup, simulator session and runner directories")
    if runner.exists() or logs.exists() or session.exists() != reuse_isaac:
        raise ValueError("Use fresh startup and runner directories and either a fresh session or --reuse-isaac")
    executable = config["simulator"].get("python_executable")
    if not executable or not Path(executable).is_file():
        raise ValueError("Bind the verified Isaac Python in the controller study config")
    snapshot = (config.get("controller") or {}).get("encoder_snapshot")
    if not snapshot or not (resolve(config["project_root"], snapshot) / "config.json").is_file():
        raise ValueError("Bind the local retained Qwen snapshot in the controller study config")
    if runner_site_packages is not None:
        runner_site_packages = Path(runner_site_packages).resolve(strict=True)
        if not runner_site_packages.is_dir():
            raise ValueError("The runner package path must be a directory")
    if not reuse_isaac:
        existing = [row["pid"] for row in _process_rows() if row["isaac"]]
        if existing:
            raise RuntimeError(f"Isaac is already running (PIDs {existing}). Identify its session before starting another")

    logs.mkdir(parents=True, exist_ok=False)
    worker_process = runner_process = None
    try:
        if not reuse_isaac:
            worker_process, worker_error = _start(
                [executable, "-B", "-m", WORKER, "--config", config["config_path"], "--direct-session", str(session)],
                logs, "isaac",
            )
            _wait_ready(session / "ready.json", worker_process, DIRECT_PROTOCOL, worker_error)
        with controller_client(session) as client:
            simulator, _ = attached_simulator(client, config, scenes)
            if not all(client.ready["info"].get(capability) for capability in (
                    "controller_half_speed_supported", "camera_recording_supported")):
                raise ValueError("Use the current Isaac worker with half-speed movement and both camera recordings")
        runner_process, runner_error = _start(
            _runner_command(config["config_path"], session, runner, device, runner_site_packages),
            logs, "runner",
        )
        runner_ready = _wait_ready(runner / "ready.json", runner_process, RUNNER_PROTOCOL, runner_error)
        if (runner_ready.get("mode") != "controller" or runner_ready.get("simulator") != simulator
                or not verified_worker_process(simulator["pid"], simulator["native_creation"])):
            raise RuntimeError("The controller runner is not bound to the verified Isaac session")
        result = {"simulator": simulator,
                  "runner": {"pid": runner_ready["pid"], "native_creation": runner_ready["native_creation"],
                             "directory": str(runner), "ready_ref": reference(runner / "ready.json")},
                  "config_ref": reference(config["config_path"]), "logs_directory": str(logs),
                  "reused_isaac": reuse_isaac}
        receipt = logs / "startup.json"
        durable_record(receipt, result)
        return {**result, "startup_ref": reference(receipt)}
    except BaseException:
        for process in (runner_process, worker_process):
            try:
                _stop_owned(process)
            except (OSError, subprocess.SubprocessError) as error:
                print(f"Could not clean up an owned startup process: {error}", file=sys.stderr)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--session-directory", required=True)
    parser.add_argument("--runner-directory", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runner-site-packages")
    parser.add_argument("--startup-directory")
    parser.add_argument("--reuse-isaac", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(launch_controller_study(
        args.config, args.session_directory, args.runner_directory, device=args.device,
        runner_site_packages=args.runner_site_packages, startup_directory=args.startup_directory,
        reuse_isaac=args.reuse_isaac,
    ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
