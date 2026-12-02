"""Worker-owned startup/reuse of the unchanged local Isaac service."""

import base64
import json
from pathlib import Path
import subprocess
import time

from tools import CurlTransport, TransportError, run_preflight

_sleep = time.sleep
_monotonic = time.monotonic


def _powershell_json(script, *, require_json=False):
    completed = subprocess.run(["powershell.exe", "-NoProfile", "-Command", script],
                               capture_output=True, text=True, check=True)
    text = completed.stdout.strip()
    if require_json and not text:
        raise RuntimeError("Process inspection returned no JSON result")
    return json.loads(text) if text else None


def _process_info(pid):
    process_id = int(pid)
    return _powershell_json(
        "$ErrorActionPreference = 'Stop'; "
        f"try {{ $taskProcess = Get-Process -Id {process_id} -ErrorAction Stop }} "
        "catch { if ($_.FullyQualifiedErrorId -eq "
        "'NoProcessFoundForGivenId,Microsoft.PowerShell.Commands.GetProcessCommand') "
        "{ 'null'; exit 0 }; throw }; "
        f"$taskNative = Get-CimInstance Win32_Process -Filter 'ProcessId = {process_id}' -ErrorAction Stop; "
        "if ($null -eq $taskNative) { throw 'Process metadata disappeared during identity lookup' }; "
        "[pscustomobject]@{pid=$taskProcess.Id;creation_time=$taskProcess.StartTime.ToUniversalTime().ToFileTimeUtc().ToString();"
        "started_at_utc=$taskProcess.StartTime.ToUniversalTime().ToString('o');name=$taskProcess.ProcessName;"
        "parent_pid=$taskNative.ParentProcessId} | ConvertTo-Json -Compress", require_json=True)


def _listeners(port):
    data = _powershell_json(
        f"$taskListeners = @(Get-NetTCPConnection -State Listen -LocalPort {int(port)} -ErrorAction SilentlyContinue); "
        "@($taskListeners | ForEach-Object { "
        "$taskProcess = Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue; "
        "if ($null -ne $taskProcess) { [pscustomobject]@{pid=$taskProcess.Id;"
        "creation_time=$taskProcess.StartTime.ToUniversalTime().ToFileTimeUtc().ToString();"
        "started_at_utc=$taskProcess.StartTime.ToUniversalTime().ToString('o');"
        "name=$taskProcess.ProcessName;port=$_.LocalPort;address=$_.LocalAddress} } }) | ConvertTo-Json -Compress")
    return [] if data is None else data if isinstance(data, list) else [data]


def _spawn_component(role, spec, config, evidence_dir):
    from .batch import atomic_json

    script_key = "worker_script" if role == "worker" else "api_script"
    launch = {"script": str(Path(config[script_key]).resolve()),
              "api_project": str(Path(config["api_project"]).resolve())}
    if role == "worker":
        launch.update(isaac_root=str(Path(config["isaac_root"]).resolve()), stage=spec["stage"]["path"],
                      robot_prim=spec["robot_prim"],
                      cameras=[name + "=" + camera["prim_path"] for name, camera in spec["cameras"].items()])
    else:
        launch["api_port"] = config["api_port"]
    launch_path = evidence_dir / ("launch-isaac-" + role + ".json")
    launch_path.write_text(json.dumps(launch, indent=2) + "\n", encoding="utf-8")
    quoted_path = str(launch_path).replace("'", "''")
    command = ("$ErrorActionPreference = 'Stop'; $taskLaunch = Get-Content -LiteralPath '" + quoted_path
               + "' -Raw | ConvertFrom-Json; Set-Location -LiteralPath $taskLaunch.api_project; ")
    if role == "worker":
        command += ("& $taskLaunch.script -IsaacRoot $taskLaunch.isaac_root -Stage $taskLaunch.stage "
                    "-RobotPrim $taskLaunch.robot_prim -Camera @($taskLaunch.cameras); exit $LASTEXITCODE")
    else:
        command += "& $taskLaunch.script -Port $taskLaunch.api_port; exit $LASTEXITCODE"
    encoded = base64.b64encode(command.encode("utf-16-le")).decode("ascii")
    flags = (getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
             | getattr(subprocess, "CREATE_NO_WINDOW", 0))
    stdout_path = evidence_dir / ("isaac-" + role + ".stdout.log")
    stderr_path = evidence_dir / ("isaac-" + role + ".stderr.log")
    with stdout_path.open("ab") as stdout, stderr_path.open("ab") as stderr:
        process = subprocess.Popen(["powershell.exe", "-NoProfile", "-EncodedCommand", encoded],
                                   cwd=launch["api_project"], stdin=subprocess.DEVNULL,
                                   stdout=stdout, stderr=stderr, creationflags=flags, close_fds=True)
    diagnostic_path = evidence_dir / ("launch-isaac-" + role + "-diagnostic.json")
    diagnostic = {"schema_version": 1, "component": role, "popen_pid": process.pid,
                  "popen_returncode": process.poll(), "identity_lookup_status": "not_started",
                  "identity": None, "launch_spec_path": str(launch_path),
                  "stdout_path": str(stdout_path), "stderr_path": str(stderr_path)}
    atomic_json(diagnostic_path, diagnostic)
    try:
        identity = _process_info(process.pid)
    except Exception as error:
        diagnostic.update(identity_lookup_status="error", popen_returncode=process.poll(),
                          error={"type": type(error).__name__, "message": str(error)})
        atomic_json(diagnostic_path, diagnostic)
        raise
    diagnostic.update(identity_lookup_status="confirmed" if identity is not None else "absent",
                      identity=identity, popen_returncode=process.poll())
    atomic_json(diagnostic_path, diagnostic)
    if identity is None:
        raise RuntimeError("Isaac launcher process identity could not be confirmed; inspect " + str(stderr_path))
    return {**identity, "role": "isaac_" + role + "_launcher", "stdout_path": str(stdout_path),
            "stderr_path": str(stderr_path), "launch_spec_path": str(launch_path),
            "launch_diagnostic_path": str(diagnostic_path)}


def _owned_listener(listener, launcher):
    current = _process_info(listener["pid"])
    seen = set()
    while current and current["pid"] not in seen:
        seen.add(current["pid"])
        if current["pid"] == launcher["pid"]:
            return current["creation_time"] == launcher["creation_time"]
        parent = current.get("parent_pid")
        current = _process_info(parent) if parent else None
    return False


def _probe_ready(spec):
    try:
        result = CurlTransport(spec["base_url"], timeout_seconds=3).request("GET", "/v1/state").data
        return isinstance(result, dict) and "backend" in result
    except TransportError:
        return False


def _preflight(spec, output):
    return run_preflight(CurlTransport(spec["base_url"], timeout_seconds=30), spec, output)


def ensure_isaac(environment_spec_path: Path, startup_config: dict, evidence_dir: Path):
    """Reuse a matching service or launch only missing components, without movement."""
    spec_path = Path(environment_spec_path).resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    config = startup_config
    evidence = Path(evidence_dir).resolve()
    evidence.mkdir(parents=True, exist_ok=False)
    receipt_path = evidence / "isaac-processes.json"
    result = {"ready": False, "preflight_report": str(evidence / "preflight/report.json"),
              "owned_processes": [], "reused_processes": [], "environment_spec_path": str(spec_path)}

    def save():
        receipt_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    try:
        if config["worker_port"] != 8766:
            raise ValueError("The unchanged Isaac worker uses port 8766")
        from urllib.parse import urlsplit
        parsed = urlsplit(spec["base_url"])
        if parsed.hostname not in {"127.0.0.1", "localhost"} or parsed.port != config["api_port"]:
            raise ValueError("Saved Isaac API origin does not match startup configuration")
        for key in ("api_project", "isaac_root", "worker_script", "api_script"):
            if not Path(config[key]).exists():
                raise ValueError("Required existing Isaac path is missing: " + config[key])
        ports = {"worker": config["worker_port"], "api": config["api_port"]}
        initial = {role: _listeners(port) for role, port in ports.items()}
        for role, listeners in initial.items():
            if any(item["address"] not in {"127.0.0.1", "::1"} for item in listeners):
                raise RuntimeError("Existing " + role + " listener is not loopback-only; it was not changed")
            for item in listeners:
                result["reused_processes"].append({**item, "role": "isaac_" + role + "_listener"})
        save()
        launchers = {}
        for role in ("worker", "api"):
            if not initial[role]:
                # Check immediately before launch as well as at startup.
                appeared = _listeners(ports[role])
                if appeared:
                    result["reused_processes"].extend({**item, "role": "isaac_" + role + "_listener"} for item in appeared)
                    continue
                launchers[role] = _spawn_component(role, spec, config, evidence)
                result["owned_processes"].append(launchers[role])
                save()
        deadline = _monotonic() + config["startup_timeout_seconds"]
        final_listeners = None
        while _monotonic() < deadline:
            final_listeners = {role: _listeners(port) for role, port in ports.items()}
            if all(final_listeners.values()) and _probe_ready(spec):
                break
            for launcher in launchers.values():
                identity = _process_info(launcher["pid"])
                if identity is None or identity["creation_time"] != launcher["creation_time"]:
                    raise RuntimeError("An owned Isaac launcher exited during startup; inspect its saved logs")
            _sleep(0.5)
        else:
            raise RuntimeError("Isaac startup timed out; no component was relaunched or replaced")
        for role, listeners in final_listeners.items():
            for listener in listeners:
                if listener["address"] not in {"127.0.0.1", "::1"}:
                    raise RuntimeError("Isaac listener is not loopback-only")
                item = {**listener, "role": "isaac_" + role + "_listener"}
                if role in launchers and _owned_listener(listener, launchers[role]):
                    result["owned_processes"].append(item)
                elif not any(existing.get("pid") == item["pid"] and existing.get("creation_time") == item["creation_time"]
                             and existing.get("port") == item["port"] for existing in result["reused_processes"]):
                    result["reused_processes"].append(item)
        save()
        report = _preflight(spec, evidence / "preflight")
        if report.get("ready") is not True:
            raise RuntimeError("Existing Isaac setup does not match: " + "; ".join(report.get("errors", ["preflight failed"])))
        result["ready"] = True
        result["process_receipt"] = str(receipt_path)
        save()
        return result
    except Exception as error:
        result["error"] = str(error)
        save()
        raise RuntimeError(str(error) + "; startup evidence: " + str(receipt_path)) from error
