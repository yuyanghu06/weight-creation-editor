"""Bounded fresh-model forward/backward diagnostics; never trains or resumes.

The parent uses only the standard library.  Each invocation owns one physical
Python child, verifies its PID before it imports Torch, and kills/waits only that
child if its whole-job time limit expires.  Synthetic text inputs measure a
small model diagnostic, not throughput on the saved multimodal demonstrations.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

from .runtime import inspect_gdn_backend


def _now():
    return datetime.now(timezone.utc).isoformat()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def physical_worker_command(arguments, project_root):
    """Use the real interpreter: Windows venv redirectors can hide a second PID."""
    root = Path(project_root).resolve()
    executable = Path(getattr(sys, "_base_executable", sys.executable)).resolve()
    paths = [root, Path(sys.prefix) / "Lib" / "site-packages",
             root / "data" / "pretraining" / "env" / "Lib" / "site-packages"]
    # On non-Windows, keep the invoking environment's package directory too.
    if os.name != "nt":
        import sysconfig
        paths.insert(1, Path(sysconfig.get_path("purelib")))
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(str(p) for p in paths if p.exists()))
    env.update(PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false")
    # A physical interpreter reports its base installation to sysconfig.  Point
    # this child at the invoking venv's bundled Windows compiler/CUDA toolkit.
    triton = Path(sys.prefix) / "Lib" / "site-packages" / "triton"
    compiler = triton / "runtime" / "tcc" / "tcc.exe"
    cuda = triton / "backends" / "nvidia"
    if os.name == "nt" and compiler.is_file() and (cuda / "bin" / "ptxas.exe").is_file():
        env["CC"], env["CUDA_PATH"] = str(compiler), str(cuda)
    return [str(executable), "-s", *map(str, arguments)], env


def report_worker_identity(output_dir):
    """Handshake before heavy imports; the parent must acknowledge this exact PID."""
    directory = Path(output_dir)
    _write_json(directory / "worker-identity.json", {"pid": os.getpid(), "at_utc": _now()})
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        accepted = directory / "parent-accepted.json"
        if accepted.exists():
            if json.loads(accepted.read_text(encoding="utf-8"))["pid"] != os.getpid():
                raise RuntimeError("The benchmark parent did not accept this worker PID")
            return
        time.sleep(0.02)
    raise TimeoutError("The benchmark parent did not acknowledge the worker identity")


def run_owned_worker(command, output_dir, timeout_seconds=120, env=None):
    """Run one disposable child in a NEW directory, bounded to at most 120 seconds.

    This helper is also testable with a tiny identity/sleep fixture.  It never
    searches for, terminates, or adopts any other process.
    """
    if not 0 < timeout_seconds <= 120:
        raise ValueError("Benchmark timeout must be greater than zero and at most 120 seconds")
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    result = {"schema_version": 1, "started_at_utc": _now(), "command": list(map(str, command)),
              "timeout_seconds": timeout_seconds, "status": "starting", "pid": None}
    worker = None
    try:
        with (directory / "stdout.log").open("w", encoding="utf-8") as stdout, \
                (directory / "stderr.log").open("w", encoding="utf-8") as stderr:
            worker = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                      stdout=stdout, stderr=stderr,
                                      creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            result["pid"] = worker.pid
            _write_json(directory / "process.json", result)
            identity_verified = False
            while worker.poll() is None:
                identity = directory / "worker-identity.json"
                if not identity_verified and identity.exists():
                    observed = json.loads(identity.read_text(encoding="utf-8"))["pid"]
                    if observed != worker.pid:
                        result.update(status="identity_rejected", observed_worker_pid=observed)
                        break
                    identity_verified = True
                    result["identity_verified"] = True
                    _write_json(directory / "parent-accepted.json", {"pid": worker.pid})
                if time.monotonic() - started >= timeout_seconds:
                    result["status"] = "timed_out"
                    break
                time.sleep(0.02)
            if worker.poll() is None:
                worker.kill()
            worker.wait()
            if result["status"] == "starting":
                result["status"] = "completed" if worker.returncode == 0 and identity_verified else "failed"
            result["exit_code"] = worker.returncode
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if worker is not None and worker.poll() is None:
            worker.kill()
            worker.wait()
        result.update(ended_at_utc=_now(), elapsed_seconds=time.monotonic() - started,
                      owned_process_exited=worker is None or worker.poll() is not None)
        result["artifact_sha256"] = {name: _sha256(directory / name)
                                     for name in ["result.json", "events.jsonl", "stdout.log", "stderr.log"]
                                     if (directory / name).is_file()}
        _write_json(directory / "process.json", result)
    return result


def _host_memory():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Status(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong) for name in
                ["total", "free", "page_total", "page_free", "virtual_total", "virtual_free", "extended"]]

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ["peak_rss", "rss", "quota_peak_paged", "quota_paged", "quota_peak_nonpaged",
                 "quota_nonpaged", "pagefile", "peak_pagefile", "private"]]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        status = Status()
        status.length = ctypes.sizeof(status)
        if not kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"host_free_bytes": status.free, "host_total_bytes": status.total,
                "host_rss_bytes": counters.rss, "host_peak_rss_bytes": counters.peak_rss,
                "host_private_bytes": counters.private}
    # Read-only Linux fallback for the independent CPU timeout tests.
    meminfo = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    pages = Path("/proc/self/statm").read_text().split()
    return {"host_free_bytes": int(meminfo["MemAvailable"].split()[0]) * 1024,
            "host_total_bytes": int(meminfo["MemTotal"].split()[0]) * 1024,
            "host_rss_bytes": int(pages[1]) * os.sysconf("SC_PAGE_SIZE")}


def _memory(torch_module=None):
    result = _host_memory()
    if torch_module is not None and torch_module.cuda.is_available():
        free, total = torch_module.cuda.mem_get_info()
        result.update(gpu_free_bytes=free, gpu_total_bytes=total,
                      gpu_allocated_bytes=torch_module.cuda.memory_allocated(),
                      gpu_reserved_bytes=torch_module.cuda.memory_reserved(),
                      gpu_peak_allocated_bytes=torch_module.cuda.max_memory_allocated(),
                      gpu_peak_reserved_bytes=torch_module.cuda.max_memory_reserved())
    return result


class DiagnosticLog:
    def __init__(self, directory):
        self.directory, self.torch, self.timings = Path(directory), None, {}

    def event(self, phase, state, **fields):
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"at_utc": _now(), "phase": phase, "state": state,
                                     **fields}, allow_nan=False) + "\n")
            stream.flush()

    @contextmanager
    def phase(self, name):
        # Emit first, so even a blocked device-memory query has a known phase.
        self.event(name, "start")
        self.event(name, "memory_before", memory=_memory(self.torch))
        started = time.perf_counter()
        try:
            if self.torch is not None:
                self.torch.cuda.synchronize()
            yield
            if self.torch is not None:
                self.torch.cuda.synchronize()
        except BaseException as error:
            self.event(name, "error", elapsed_seconds=time.perf_counter() - started,
                       error=f"{type(error).__name__}: {error}")
            raise
        self.timings[name] = time.perf_counter() - started
        self.event(name, "end", elapsed_seconds=self.timings[name], memory=_memory(self.torch))


def _local_base(config):
    receipt = Path(config["model_cache"]) / "model-source.json"
    if not receipt.is_file():
        raise ValueError("Profiling requires the existing pinned local base receipt; downloading is disabled")
    source = json.loads(receipt.read_text(encoding="utf-8"))
    if source["model_id"] != config["model_id"] or source["revision"] != config["model_revision"]:
        raise ValueError("The existing local base receipt differs from the selected model/revision")
    snapshot = Path(source["snapshot_path"])
    for item in source["files"]:
        if _sha256(snapshot / item["path"]) != item["sha256"]:
            raise ValueError(f"The original base file changed: {item['path']}")
    return source, {"receipt_path": str(receipt), "receipt_sha256": _sha256(receipt),
                    "model_id": source["model_id"], "revision": source["revision"], "files": source["files"]}


def _synthetic_batch(torch, tokenizer, marker_id, length):
    text_ids = tokenizer.encode("The robot follows the saved movement instruction. ", add_special_tokens=False)
    if not text_ids or marker_id in text_ids:
        raise ValueError("Could not construct ordinary text-only diagnostic input")
    ids = torch.tensor((text_ids * (length // len(text_ids) + 1))[:length], dtype=torch.long).unsqueeze(0)
    positions = torch.tensor([length // 4, length // 2, length - 2], dtype=torch.long)
    ids[0, positions] = marker_id
    vectors = torch.zeros((3, 8), dtype=torch.float32)
    vectors[0, 4], vectors[1, 6], vectors[2, 7] = 0.01, 1, 1
    return {"model_inputs": {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
            "marker_positions": positions, "vectors": vectors,
            "returns": torch.tensor([0., 0., 1.])}


def _batch_identity(batch):
    digest = hashlib.sha256()
    for name, value in sorted({**batch["model_inputs"], **{k: v for k, v in batch.items()
                                                        if k != "model_inputs"}}.items()):
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), str(value.dtype))).encode())
        digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def _gradient_summary(torch, model):
    groups = {"language": {"tensors": 0, "nonzero_tensors": 0}, "head": {"tensors": 0, "nonzero_tensors": 0}}
    missing, nonfinite = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            missing.append(name)
            continue
        if not bool(torch.isfinite(parameter.grad).all()):
            nonfinite.append(name)
        group = groups["head" if name.startswith("head.") else "language"]
        group["tensors"] += 1
        group["nonzero_tensors"] += int(bool(torch.count_nonzero(parameter.grad)))
    result = {"groups": groups, "missing": missing, "nonfinite": nonfinite}
    if missing or nonfinite or any(group["nonzero_tensors"] == 0 for group in groups.values()):
        raise ValueError(f"The fresh diagnostic did not produce finite language/head gradients: {result}")
    return result


def run_diagnostic(args):
    """Worker-only fresh forward/backward. No optimizer or checkpoint is created."""
    directory = Path(args.output_dir).resolve()
    report_worker_identity(directory)
    log = DiagnosticLog(directory)
    report = {"schema_version": 1, "pid": os.getpid(), "started_at_utc": _now(),
              "kind": "synthetic_text_only_fresh_model_diagnostic", "mode": args.mode,
              "tokens": args.length, "training_throughput": False, "optimizer_steps": 0,
              "saved_learned_weights_loaded": False, "status": "running"}
    try:
        with log.phase("imports"):
            import torch
            from .encoding import load_processor
            from .model import build_model
            from .train import read_config
        if not torch.cuda.is_available():
            raise RuntimeError("This bounded model diagnostic requires CUDA")
        log.torch = torch
        with log.phase("resource_guard"):
            memory = _memory(torch)
            # Leave room for the base's CPU deserialization and CUDA activations.
            if memory["host_free_bytes"] < 6 * 1024**3 or memory["gpu_free_bytes"] < 6 * 1024**3:
                raise RuntimeError("Profiling requires at least 6 GiB free host RAM and 6 GiB free GPU memory")
        with log.phase("source_and_base_hashes"):
            config = read_config(args.config)
            source, base_identity = _local_base(config)
            report.update(config_path=config["source_config"], config_sha256=config["source_config_sha256"],
                          base=base_identity, sources={name: _sha256(Path(__file__).parent / name)
                          for name in ["model.py", "runtime.py", "performance.py", "attention.py", "encoding.py", "train.py"]})
            report["seed"] = config["seed"]
            config["activation_offload_cpu"] = args.mode == "offload"
            config["require_fast_gdn"] = args.require_fast_gdn or config.get("require_fast_gdn", False)
            report["effective_config"] = config
            random.seed(config["seed"])
            torch.manual_seed(config["seed"])
            torch.cuda.manual_seed_all(config["seed"])
            report["runtime"] = {"python": sys.version, "torch": torch.__version__,
                                 "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                                 "gdn": inspect_gdn_backend()}
            report["runtime"]["packages"] = {}
            for package in ["transformers", "peft", "torch", "fla-core", "triton-windows", "einops"]:
                try:
                    report["runtime"]["packages"][package] = importlib.metadata.version(package)
                except importlib.metadata.PackageNotFoundError:
                    report["runtime"]["packages"][package] = None
            if config["require_fast_gdn"] and not report["runtime"]["gdn"]["is_fast_gdn"]:
                raise ValueError("Fast GDN was required, but the actual selected callable is the reference")
            _write_json(directory / "result.json", report)
        with log.phase("processor_load"):
            processor = load_processor(source["snapshot_path"], config)
        with log.phase("base_deserialization_and_fresh_adapters"):
            model = build_model(source["snapshot_path"], processor, config, device="cpu")
            model.train()
            report["trainable"] = model.trainable_summary()
        with log.phase("model_transfer"):
            model.to("cuda")
        with log.phase("synthetic_input"):
            batch = _synthetic_batch(torch, processor.tokenizer, model.marker_id, args.length)
            report["input"] = {"sha256": _batch_identity(batch), "actions": 3, "images": 0,
                               "description": "Repeated ordinary text with three synthetic action labels; no saved trace was truncated"}
        with log.phase("input_transfer"):
            batch = {"model_inputs": {key: value.to("cuda") for key, value in batch["model_inputs"].items()},
                     **{key: value.to("cuda") for key, value in batch.items() if key != "model_inputs"}}
        torch.cuda.reset_peak_memory_stats()
        with log.phase("forward"):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(**batch)
        with log.phase("output_validation"):
            tensors = [outputs.loss, outputs.motors, outputs.stop_logits, outputs.return_logits]
            if not all(bool(torch.isfinite(value).all()) for value in tensors):
                raise ValueError("The fresh diagnostic produced a nonfinite loss or output")
            report["loss"] = float(outputs.loss.detach())
            report["losses"] = {key: float(value) for key, value in outputs.losses.items()}
        with log.phase("backward"):
            outputs.loss.backward()
        with log.phase("gradient_validation"):
            report["gradients"] = _gradient_summary(torch, model)
        report.update(status="passed", final_memory=_memory(torch))
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    finally:
        report.update(ended_at_utc=_now(), timings_seconds=log.timings)
        _write_json(directory / "result.json", report)
    return 0 if report["status"] == "passed" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/pretraining-phase1.json")
    parser.add_argument("--output-dir", required=True, help="A new, disposable diagnostic output directory")
    parser.add_argument("--length", type=int, choices=[2048, 4096, 8192], default=2048)
    parser.add_argument("--mode", choices=["baseline", "offload"], default="baseline")
    parser.add_argument("--timeout-seconds", type=float, default=120)
    parser.add_argument("--require-fast-gdn", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not 0 < args.timeout_seconds <= 120:
        parser.error("--timeout-seconds must be greater than zero and at most 120")
    if args.worker:
        return run_diagnostic(args)
    root = Path(__file__).resolve().parents[2]
    worker_args = ["-m", "src.pretraining.performance", "--worker", "--config", str(Path(args.config).resolve()),
                   "--output-dir", str(Path(args.output_dir).resolve()), "--length", str(args.length),
                   "--mode", args.mode, "--timeout-seconds", str(args.timeout_seconds)]
    if args.require_fast_gdn:
        worker_args.append("--require-fast-gdn")
    command, env = physical_worker_command(worker_args, root)
    env["TRITON_CACHE_DIR"] = str(Path(args.output_dir).resolve() / "triton-cache")
    result = run_owned_worker(command, args.output_dir, args.timeout_seconds, env)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
