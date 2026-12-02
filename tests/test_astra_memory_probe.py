"""Independent CPU-only checks for the one-decision memory probe.

No tensor/model/GPU, subprocess, network, listener or simulator is used here.
All launch and inference boundaries use disposable stdlib fixtures.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import itertools
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

from src.astra_loop import memory_probe
from src.astra_loop.run_logs import canonical, reference


NOW = datetime(2026, 11, 16, 19, 0, tzinfo=timezone.utc)
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return reference(path)


def png_bytes(width=2, height=2):
    def chunk(kind, value):
        return struct.pack(">I", len(value)) + kind + value + struct.pack(">I", zlib.crc32(kind + value))
    rows = b"".join(b"\x00" + b"\x12\x34\x56" * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


class FakeParameter:
    def __init__(self, *, device="cuda:0", shape=(2, 3), dtype="torch.bfloat16"):
        self.shape, self.dtype, self.device = shape, dtype, device
        self.requires_grad = False
        self.grad = None
        self._version = 0


class FakeModel:
    def __init__(self):
        self.parameter = FakeParameter()
        self.buffer = FakeParameter(shape=(2,), dtype="torch.float32")

    def named_parameters(self):
        return [("language.weight", self.parameter)]

    def named_buffers(self):
        return [("constant", self.buffer)]

    def modules(self):
        return [self]

    def named_modules(self):
        return [("", self)]


class FakeCUDA:
    """Deterministic counters distinguish load peaks from decision peaks."""
    def __init__(self, events):
        self.events = events
        self.available = True
        self.allocated = self.reserved = 0
        self.peak_allocated = self.peak_reserved = 0

    def is_available(self):
        return self.available

    def synchronize(self, *args, **kwargs):
        self.events.append("cuda:synchronize")

    def reset_peak_memory_stats(self, *args, **kwargs):
        self.events.append("cuda:reset")
        self.peak_allocated, self.peak_reserved = self.allocated, self.reserved

    def memory_allocated(self, *args, **kwargs):
        return self.allocated

    def memory_reserved(self, *args, **kwargs):
        return self.reserved

    def max_memory_allocated(self, *args, **kwargs):
        return self.peak_allocated

    def max_memory_reserved(self, *args, **kwargs):
        return self.peak_reserved

    def empty_cache(self):
        self.events.append("cuda:empty")
        self.reserved = self.allocated

    def set_measurement(self, allocated, reserved, peak_allocated, peak_reserved):
        self.allocated, self.reserved = allocated, reserved
        self.peak_allocated, self.peak_reserved = peak_allocated, peak_reserved


class FakeRuntime:
    def __init__(self, events, cuda, *, stop_reason="eos", error=None, on_decide=None):
        self.events, self.cuda = events, cuda
        self.model = FakeModel()
        self.identity = {"checkpoint": {"path": "fixture-only", "manifest_sha256": "a" * 64}}
        self.version_id = "baseline"
        self.stop_reason, self.error, self.on_decide = stop_reason, error, on_decide
        self.inputs = []

    def architecture(self):
        return {"language_layer_count": 24, "layers": [],
                "action_head": {"editable": False, "input_width": 1024, "hidden_width": 256,
                                "output_width": 9, "motor_scale": 0.05}}

    def decide(self, live_input, log, decision_id):
        self.events.append("decide")
        self.inputs.append(deepcopy(live_input))
        self.cuda.set_measurement(180, 220, 310, 390)
        if self.on_decide is not None:
            self.on_decide(self)
        if self.error is not None:
            raise self.error
        context = log.start_decision(decision_id, live_input)
        return log.finish_decision(context, {
            "stop_reason": self.stop_reason, "generated_text": "fixture natural text",
            "prompt_tokens": 31, "generated_tokens": 4, "raw_head": None,
            "parameters_unchanged": True, "cache_retained_between_decisions": False
        }, [])


class ProbeFixture:
    def __init__(self, directory):
        self.root = Path(directory).resolve()
        self.root.mkdir(parents=True)
        self.events = []
        self.cuda = FakeCUDA(self.events)
        self.runtime = FakeRuntime(self.events, self.cuda)
        self.lock_active = False
        self.lock_error = None
        self.load_error = None
        self.clock = itertools.count(0, 0.25)
        self.ram_sequence = itertools.count(1)
        self.config_path = self.root / "config/probe.json"
        self.ready_path = self.root / "receipts/root-ready.json"
        self.output = self.root / "logs/memory-one"
        self.preflight = self.root / "observations/fresh-preflight"
        self.preflight.mkdir(parents=True)

        sources = {}
        for name in sorted(memory_probe.REQUIRED_SOURCES):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("disposable source pin: " + name, encoding="utf-8")
            sources[name] = reference(target)["sha256"]
        stage = self.root / memory_probe.SCENE_PATH
        stage.parent.mkdir(parents=True, exist_ok=True)
        stage.write_text("#usda 1.0\n# disposable metadata fixture only\n", encoding="utf-8")
        self.manual_refs = []
        for name in sorted(memory_probe.MANUAL_NAMES):
            target = self.root / "docs/manual" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("Original fixture manual: " + name, encoding="utf-8")
            self.manual_refs.append(reference(target))
        self.spec = {
            "base_url": "http://127.0.0.1:8765", "robot_prim": "/World/Robot",
            "stage": reference(stage), "joint_order": JOINTS,
            "joint_limits": {name: {"lower": -2.0, "upper": 2.0} for name in JOINTS},
            "cameras": {name: {"prim_path": "/World/" + name, "width": 2, "height": 2}
                        for name in ("front", "wrist")},
            "manual_refs": deepcopy(self.manual_refs), "assets": []
        }
        spec_ref = write_json(self.root / memory_probe.SPEC_PATH, self.spec)
        self.state = {
            "backend": "isaac", "running": False, "robot_prim": "/World/Robot", "frame": "joint-local",
            "simulation_time": 17.5, "cameras": ["front", "wrist"], "units": "radian",
            "joints": [{"name": name, "unit": "radian", "controllable": True,
                        "position": index / 10, "velocity": 0.0, "lower": -2.0, "upper": 2.0,
                        "max_command_speed": 1.0} for index, name in enumerate(JOINTS)]
        }
        routes = ["/v1/state", "/v1/runtime-info", "/v1/scene-manifest",
                  "/v1/cameras/front", "/v1/cameras/wrist", "/v1/state"]
        self.report = {"schema_version": 1, "ready": True, "errors": [], "unchanged_paused_state": True,
                       "created_at": (NOW - timedelta(seconds=2)).isoformat(),
                       "environment_spec_sha256": hashlib.sha256(canonical(self.spec).encode()).hexdigest(),
                       "raw_refs": [], "image_refs": []}
        for index, route in enumerate(routes, 1):
            request = self.preflight / f"raw/{index:03d}.request.json"
            response = self.preflight / f"raw/{index:03d}.response.json"
            request.parent.mkdir(exist_ok=True)
            request.write_bytes(b"")  # Actual CurlTransport GET payload bytes.
            if route == "/v1/state":
                reply = deepcopy(self.state)
            elif route.startswith("/v1/cameras/"):
                camera = route.rsplit("/", 1)[1]
                image = png_bytes()
                reply = {"name": camera, "mime_type": "image/png", "data_base64": base64.b64encode(image).decode(),
                         "simulation_time": self.state["simulation_time"]}
                image_path = self.preflight / f"images/{camera}.png"
                image_path.parent.mkdir(exist_ok=True)
                image_path.write_bytes(image)
                self.report["image_refs"].append({"camera": camera, "path": f"images/{camera}.png",
                    "raw_response_ref": response.relative_to(self.preflight).as_posix(),
                    "simulation_time": self.state["simulation_time"]})
            elif route == "/v1/runtime-info":
                reply = {"backend": "isaac", "packages": {"isaacsim": {"runtime_version":
                         {"status": "available", "value": "fixture-version"}}}}
            else:
                reply = {"backend": "isaac", "stage": {"root_layer": reference(stage),
                         "local_configured_stage": str(stage)}}
            write_json(response, reply)
            self.report["raw_refs"].append({"path": route,
                "request_raw_ref": request.relative_to(self.preflight).as_posix(),
                "response_raw_ref": response.relative_to(self.preflight).as_posix()})
        self.report["starting_state_raw_ref"] = self.report["raw_refs"][0]["response_raw_ref"]
        self.report["ending_state_raw_ref"] = self.report["raw_refs"][-1]["response_raw_ref"]
        write_json(self.preflight / "report.json", self.report)
        checkpoint = self.root / "saved-checkpoint"
        manifest_ref = write_json(checkpoint / "stage2-manifest.json", {"fixture": "metadata-only"})
        (checkpoint / "unchanged-portable.fixture").write_bytes(b"not a tensor file")
        snapshot = self.root / "base-model-fixture"
        base_ref = write_json(snapshot / "config.json", {"metadata": True})
        self.checked = {"checkpoint": {"path": str(checkpoint), "manifest_sha256": manifest_ref["sha256"]},
                        "metadata": {"config": {"runs_directory": str(self.root / "shared-runs")},
                                     "base_model": {"snapshot_path": str(snapshot),
                                                    "files": [{"path": "config.json", "sha256": base_ref["sha256"]}]}}}
        self.runtime.identity = {"checkpoint": deepcopy(self.checked["checkpoint"]), "weight_only": True,
                                 "training_state_deserialized": False}
        self.config = {"schema_version": 1, "kind": "astra-memory-probe", "project_root": str(self.root),
                       "experiment_id": "memory-fixture", "output_directory": str(self.output),
                       "freshness_seconds": 60, "source_hashes": sources,
                       "environment_spec": spec_ref, "scene": reference(stage),
                       "manual_refs": deepcopy(self.manual_refs), "checkpoint": deepcopy(self.checked["checkpoint"])}
        for key in ("checkpoint_acceptance", "training_config", "encoded_manifest", "architecture_facts"):
            self.config[key] = write_json(self.root / f"metadata/{key}.json", {"fixture": key})
        self.config["instruction_source"] = write_json(
            self.root / "data/phase_2/phase2-push-target-008/request.json",
            {"example_id": memory_probe.SCENE_ID, "instruction": "Push the observed block to the target.",
             "teacher_history": ["THIS MUST NEVER ENTER THE INPUT"], "old_observations": ["stale"]})
        self.refresh_inputs()

    def refresh_inputs(self):
        self.config["preflight_report"] = reference(self.preflight / "report.json")
        self.config["preflight_inventory"] = {
            path.relative_to(self.preflight).as_posix(): reference(path)["sha256"]
            for path in sorted(self.preflight.rglob("*")) if path.is_file()}
        self.repin()

    def repin(self):
        config_ref = write_json(self.config_path, self.config)
        self.ready = {"schema_version": 1, "status": memory_probe.READY_STATUS, "scope": memory_probe.SCOPE,
                      "experiment_id": self.config["experiment_id"], "config_sha256": config_ref["sha256"],
                      "source_hashes": deepcopy(self.config["source_hashes"]),
                      "created_at_utc": (NOW - timedelta(seconds=1)).isoformat(),
                      "decisions": 1, "robot_requests": 0, "candidate_edits": 0}
        self.ready_ref = write_json(self.ready_path, self.ready)

    def change_report(self, change):
        change(self.report)
        write_json(self.preflight / "report.json", self.report)
        self.refresh_inputs()

    def selection(self, config):
        self.events.append("selection")
        return self.checked

    @contextmanager
    def lock(self, runs, output):
        self.events.append("lock:attempt")
        if self.lock_error:
            raise self.lock_error
        assert runs == self.checked["metadata"]["config"]["runs_directory"]
        assert Path(output) == self.output
        self.lock_active = True
        self.events.append("lock:enter")
        try:
            yield
        finally:
            self.events.append("lock:exit")
            self.lock_active = False

    def load(self, checked, *, device):
        assert self.lock_active and checked is self.checked and device == "cuda"
        self.events.append("load")
        self.cuda.set_measurement(100, 140, 220, 280)
        if self.load_error:
            raise self.load_error
        return self.runtime

    def cleanup(self, resources, cuda):
        assert self.lock_active
        self.events.append("cleanup")
        resources.clear()
        cuda.set_measurement(0, 0, cuda.peak_allocated, cuda.peak_reserved)
        cuda.empty_cache()

    def run(self, **overrides):
        args = {"selection_fn": self.selection, "load_fn": self.load, "lock_factory": self.lock,
                "cuda": self.cuda, "ram_fn": lambda: {"available": True, "working_set_bytes": 1000 + next(self.ram_sequence),
                                                      "private_bytes": 2000},
                "cleanup_fn": self.cleanup, "identity_fn": lambda: {"pid": -42, "native_creation": "fixture", "instance_id": "cpu"},
                "clock_fn": lambda: next(self.clock), "now_fn": lambda: NOW}
        args.update(overrides)
        ref = memory_probe.run(self.config_path, self.ready_path, self.ready_ref["sha256"], **args)
        return json.loads(Path(ref["path"]).read_bytes()), ref

    def result(self):
        return json.loads((self.output / "result.json").read_bytes())

    def snapshot(self):
        return {str(path.relative_to(self.root)): reference(path)["sha256"]
                for path in self.root.rglob("*") if path.is_file() and not path.is_relative_to(self.output)}


class MemoryProbeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="astra-memory-cpu-")
        self.root = Path(self.temp.name)
        self.index = itertools.count()
        self.torch_was_loaded = "torch" in sys.modules
        self.no_process = patch("subprocess.run", side_effect=AssertionError("No subprocess is permitted in CPU tests"))
        self.no_network = patch("socket.socket", side_effect=AssertionError("No network is permitted in CPU tests"))
        self.no_process.start()
        self.no_network.start()

    def tearDown(self):
        self.no_process.stop()
        self.no_network.stop()
        self.assertEqual("torch" in sys.modules, self.torch_was_loaded, "CPU fixtures must not import a model/tensor library")
        self.temp.cleanup()

    def fixture(self):
        return ProbeFixture(self.root / f"case-{next(self.index)}")

    def test_actual_preflight_schema_builds_fresh_input_and_preserves_all_sources(self):
        f = self.fixture()
        before = f.snapshot()
        result, ref = f.run()
        self.assertEqual(result["status"], "COMPLETE_ONE_SHOT_MEMORY_PROBE")
        self.assertEqual((result["decisions"], result["robot_requests"], result["candidate_edits"]), (1, 0, 0))
        self.assertEqual(f.events.count("load"), 1)
        self.assertEqual(f.events.count("decide"), 1)
        self.assertEqual(f.events.count("cleanup"), 1)
        self.assertLess(f.events.index("lock:enter"), f.events.index("load"))
        self.assertLess(f.events.index("load"), f.events.index("decide"))
        self.assertLess(f.events.index("decide"), f.events.index("cleanup"))
        self.assertLess(f.events.index("cleanup"), f.events.index("lock:exit"))
        self.assertEqual(before, f.snapshot())
        self.assertTrue(result["files_unchanged"])
        self.assertTrue(result["parameter_metadata_unchanged"])
        self.assertTrue(result["model_parameters_cuda0"])
        self.assertTrue(result["no_cpu_or_disk_offload"])
        self.assertEqual(reference(Path(ref["path"]))["sha256"], ref["sha256"])
        live, = f.runtime.inputs
        self.assertEqual([message["role"] for message in live["messages"]], ["system", "user"])
        self.assertEqual(live["provenance"]["history"], [])
        self.assertIsNone(live["provenance"]["boundary_feedback"])
        self.assertEqual(live["observation"]["state"], f.state)
        self.assertEqual([row["camera"] for row in live["provenance"]["images"]], ["front", "wrist"])
        serialized = json.dumps(live)
        self.assertNotIn("THIS MUST NEVER ENTER", serialized)
        for manual in f.manual_refs:
            self.assertIn(Path(manual["path"]).read_text(), serialized)
        decision = json.loads(Path(result["decision_ref"]["path"]).read_bytes())
        saved_input = json.loads(Path(decision["input_ref"]["path"]).read_bytes())
        self.assertEqual(len(saved_input["provenance"]["snapshots"]), 5)
        self.assertTrue((f.output / "lock-released.json").exists())

    def test_load_and_decision_peaks_are_separate_and_cleanup_is_reported(self):
        f = self.fixture()
        result, _ = f.run()
        memory = result["memory"]
        self.assertEqual(set(memory), {"before_load", "load", "decision", "after_cleanup"})
        self.assertEqual(memory["before_load"]["allocated_bytes"], 0)
        self.assertEqual((memory["load"]["peak_allocated_bytes"], memory["load"]["peak_reserved_bytes"]), (220, 280))
        self.assertEqual((memory["decision"]["peak_allocated_bytes"], memory["decision"]["peak_reserved_bytes"]), (310, 390))
        self.assertEqual((memory["after_cleanup"]["allocated_bytes"], memory["after_cleanup"]["reserved_bytes"]), (0, 0))
        self.assertEqual(f.events.count("cuda:reset"), 2)
        self.assertLess(f.events.index("cuda:reset"), f.events.index("load"))
        self.assertEqual([memory[phase]["ram"]["working_set_bytes"] for phase in
                         ("before_load", "load", "decision", "after_cleanup")], [1001, 1002, 1003, 1004])
        self.assertGreaterEqual(result["elapsed_seconds"], 0)
        self.assertIn("not maximum-context capacity or reload fit", result["limitations"][0])

    def test_eos_or_token_cap_does_not_force_head_or_a_second_decision(self):
        for reason in ("eos", "new_token_cap"):
            with self.subTest(reason=reason):
                f = self.fixture()
                f.runtime.stop_reason = reason
                result, _ = f.run()
                self.assertEqual(result["stop_reason"], reason)
                self.assertFalse(result["head_present"])
                self.assertEqual(result["activation_arrays"], 0)
                self.assertEqual(f.events.count("decide"), 1)

    def test_tampered_source_receipt_inventory_and_checkpoint_refuse_before_load(self):
        for kind in ("source", "receipt", "png", "checkpoint", "manual"):
            with self.subTest(kind=kind):
                f = self.fixture()
                if kind == "source":
                    (f.root / next(iter(f.config["source_hashes"]))).write_bytes(b"tampered")
                elif kind == "receipt":
                    f.ready["robot_requests"] = 1
                    f.ready_ref = write_json(f.ready_path, f.ready)
                elif kind == "png":
                    (f.preflight / "images/front.png").write_bytes(b"tampered")
                elif kind == "checkpoint":
                    Path(f.checked["checkpoint"]["path"], "stage2-manifest.json").write_bytes(b"tampered")
                else:
                    Path(f.manual_refs[0]["path"]).write_bytes(b"tampered")
                with self.assertRaises((ValueError, KeyError)):
                    f.run()
                self.assertNotIn("load", f.events)
                self.assertNotIn("lock:enter", f.events)
                self.assertFalse(f.output.exists())

    def test_changed_paused_state_camera_time_and_non_get_paths_are_rejected(self):
        for kind in ("state", "time", "route", "image-link", "ready"):
            with self.subTest(kind=kind):
                f = self.fixture()
                if kind == "state":
                    state = deepcopy(f.state)
                    state["joints"][0]["position"] += 0.1
                    write_json(f.preflight / f.report["ending_state_raw_ref"], state)
                elif kind == "time":
                    raw_path = f.preflight / f.report["image_refs"][0]["raw_response_ref"]
                    raw = json.loads(raw_path.read_bytes())
                    raw["simulation_time"] += 1
                    write_json(raw_path, raw)
                elif kind == "route":
                    f.report["raw_refs"][1]["path"] = "/v1/motors"
                elif kind == "image-link":
                    f.report["image_refs"][0]["raw_response_ref"] = f.report["raw_refs"][4]["response_raw_ref"]
                else:
                    f.report["ready"] = False
                write_json(f.preflight / "report.json", f.report)
                f.refresh_inputs()  # Even a consistently re-pinned invalid observation must fail.
                with self.assertRaises(ValueError):
                    f.run()
                self.assertNotIn("load", f.events)
                self.assertFalse(f.output.exists())

    def test_stale_future_out_of_order_or_unzoned_receipts_refuse(self):
        for kind in ("stale", "future", "out-of-order", "no-zone"):
            with self.subTest(kind=kind):
                f = self.fixture()
                times = {"stale": NOW - timedelta(seconds=100), "future": NOW + timedelta(seconds=1),
                         "out-of-order": NOW - timedelta(seconds=3)}
                f.ready["created_at_utc"] = times[kind].isoformat() if kind != "no-zone" else "2026-11-16T18:59:59"
                f.ready_ref = write_json(f.ready_path, f.ready)
                with self.assertRaises(ValueError):
                    f.run()
                self.assertNotIn("load", f.events)

    def test_shared_lock_failure_and_consumed_attempt_never_load_or_replay(self):
        f = self.fixture()
        f.lock_error = RuntimeError("fixture shared model lock busy")
        with self.assertRaisesRegex(RuntimeError, "lock busy"):
            f.run()
        result = f.result()
        self.assertEqual(result["decisions"], 0)
        self.assertTrue(result["error"]["no_retry"])
        self.assertNotIn("load", f.events)
        f.lock_error = None
        with self.assertRaises(FileExistsError):
            f.run()
        self.assertNotIn("load", f.events)

    def test_load_or_inference_out_of_memory_cleans_up_once_and_has_no_retry(self):
        for phase in ("load", "decision"):
            with self.subTest(phase=phase):
                f = self.fixture()
                error = RuntimeError("fixture CUDA out of memory")
                if phase == "load":
                    f.load_error = error
                else:
                    f.runtime.error = error
                before = f.snapshot()
                with self.assertRaisesRegex(RuntimeError, "without retry"):
                    f.run()
                result = f.result()
                self.assertEqual(result["status"], "FAILED_ONE_SHOT_MEMORY_PROBE")
                self.assertEqual(result["error"]["phase"], phase)
                self.assertEqual(result["decisions"], int(phase == "decision"))
                self.assertTrue(result["error"]["no_retry"])
                self.assertEqual(f.events.count("load"), 1)
                self.assertEqual(f.events.count("decide"), int(phase == "decision"))
                self.assertEqual(f.events.count("cleanup"), 1)
                self.assertLess(f.events.index("cleanup"), f.events.index("lock:exit"))
                self.assertEqual(result["memory"]["after_cleanup"]["allocated_bytes"], 0)
                self.assertEqual(before, f.snapshot())
                with self.assertRaises(FileExistsError):
                    f.run()
                self.assertEqual(f.events.count("load"), 1)

    def test_no_cuda_or_cpu_disk_device_hook_and_gradient_state_are_rejected(self):
        for kind in ("no-cuda", "cpu", "other-device", "offload-map", "offload-hook", "gradient", "trainable"):
            with self.subTest(kind=kind):
                f = self.fixture()
                if kind == "no-cuda":
                    f.cuda.available = False
                elif kind == "cpu":
                    f.runtime.model.parameter.device = "cpu"
                elif kind == "other-device":
                    f.runtime.model.parameter.device = "cuda:1"
                elif kind == "offload-map":
                    f.runtime.model.hf_device_map = {"one": "cuda:0", "two": "disk"}
                elif kind == "offload-hook":
                    f.runtime.model._hf_hook = object()
                elif kind == "gradient":
                    f.runtime.model.parameter.grad = object()
                else:
                    f.runtime.model.parameter.requires_grad = True
                with self.assertRaisesRegex(RuntimeError, "without retry"):
                    f.run()
                result = f.result()
                self.assertEqual(result["decisions"], 0)
                self.assertNotIn("decide", f.events)
                self.assertEqual(f.events.count("load"), int(kind != "no-cuda"))
                self.assertEqual(f.events.count("cleanup"), 1)

    def test_changed_parameter_version_or_protected_checkpoint_fails_preservation(self):
        for kind in ("parameter", "checkpoint"):
            with self.subTest(kind=kind):
                f = self.fixture()
                def mutate(runtime):
                    if kind == "parameter":
                        runtime.model.parameter._version += 1
                    else:
                        Path(f.checked["checkpoint"]["path"], "unchanged-portable.fixture").write_bytes(b"changed")
                f.runtime.on_decide = mutate
                with self.assertRaisesRegex(RuntimeError, "without retry"):
                    f.run()
                result = f.result()
                self.assertEqual(result["decisions"], 1)
                if kind == "checkpoint":
                    self.assertFalse(result["files_unchanged"])
                else:
                    self.assertFalse(result["parameter_metadata_unchanged"])
                self.assertEqual(f.events.count("cleanup"), 1)

    def test_runtime_cache_buffer_without_version_can_change_without_changing_weights(self):
        f = self.fixture()
        del f.runtime.model.buffer._version
        def update_cache(runtime):
            runtime.model.buffer = FakeParameter(shape=(1, 2, 4))
            del runtime.model.buffer._version
        f.runtime.on_decide = update_cache
        result, _ = f.run()
        self.assertEqual(result["status"], "COMPLETE_ONE_SHOT_MEMORY_PROBE")
        self.assertTrue(result["parameter_metadata_unchanged"])

    def test_prior_history_or_missing_head_observer_blocks_decision(self):
        f = self.fixture()
        from src.astra_loop.model_runtime import prepare_live_input
        def stale(*args, **kwargs):
            live = prepare_live_input(*args, **kwargs)
            live["messages"].append({"role": "assistant", "content": [{"type": "text", "text": "old teacher"}]})
            return live
        with self.assertRaisesRegex(RuntimeError, "no teacher/history"):
            f.run(prepare_fn=stale)
        self.assertNotIn("decide", f.events)
        f = self.fixture()
        f.runtime.architecture = lambda: {"language_layer_count": 24}
        with self.assertRaisesRegex(RuntimeError, "head observation is missing"):
            f.run()
        self.assertNotIn("decide", f.events)

    def test_default_checkpoint_boundary_is_single_weights_only_loader_with_head_support(self):
        f = self.fixture()
        from src.astra_loop import checkpoint_runtime
        with patch.object(checkpoint_runtime, "verify_selection", side_effect=f.selection) as selection, \
                patch.object(checkpoint_runtime, "load_runtime", side_effect=f.load) as loader:
            result, _ = f.run(selection_fn=None, load_fn=None)
        self.assertEqual(selection.call_count, 1)
        loader.assert_called_once_with(f.checked, device="cuda")
        self.assertEqual(result["status"], "COMPLETE_ONE_SHOT_MEMORY_PROBE")

    def test_rejected_checkpoint_selection_fails_before_output_lock_or_loader(self):
        f = self.fixture()
        def reject(_config):
            raise ValueError("fixture latest epoch8 is not accepted best7/update35")
        with self.assertRaisesRegex(ValueError, "not accepted best7"):
            f.run(selection_fn=reject)
        self.assertNotIn("load", f.events)
        self.assertNotIn("lock:enter", f.events)
        self.assertFalse(f.output.exists())

    def test_cli_exposes_only_pinned_config_receipt_arguments(self):
        with patch.object(memory_probe, "run", return_value={"path": "fixture", "sha256": "b" * 64}) as run, \
                patch("builtins.print"):
            self.assertEqual(memory_probe.main(["--config", "cfg", "--ready", "ready", "--ready-sha256", "sha"]), 0)
        run.assert_called_once_with("cfg", "ready", "sha")
        with patch.object(memory_probe, "run") as run, patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                memory_probe.main(["--config", "cfg", "--ready", "ready", "--ready-sha256", "sha", "--retry"])
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
