"""Exercise the reusable runner and simulator contract with disposable CPU fixtures."""

from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from src.astra_loop import runner as runner_module
from src.astra_loop.model import checkpoint as checkpoint_module
from src.astra_loop.model import runtime as runtime_module
from src.astra_loop.simulator.isaac.client import MAILBOX_PROTOCOL, MailboxClient, checked_reply
from src.astra_loop.simulator.isaac.worker import BenchmarkWorker
from src.astra_loop.simulator.joint_targets import USD_JOINTS, measured_state
from src.astra_loop.simulator.scenes import load_scenes
from src.pretraining.control import native_creation


START = (0.125, -0.25, 0.375, -0.5, 0.625, -0.75)
DELTA = (0.5, 0.125, -0.25, 0.375, 0.0, 0.5)
TARGETS = [before + change for before, change in zip(START, DELTA)]
BENCHMARK_COMMIT = "disposable-offline-benchmark"
EDITABLE_TENSOR = "backbone.base_model.model.model.language_model.layers.0.mlp.down_proj.weight"


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return reference(path)


def make_scene(path, trial_id, item):
    task = f"Place the {item} in the bin."
    return write_json(path, {"schema_version": 1, "trial_id": trial_id,
        "episode": {"trial_id": trial_id, "instruction": task, "objects": [item]},
        "layout": {"trial_id": trial_id, "instruction": task, "task_family": "bin",
                   "objects": [{"name": item, "position": [0.125, -0.25, 0.5]}]},
        "robot_start_radians": dict(zip(USD_JOINTS, START))})


class FixtureModel(nn.Module):
    marker_id = 912

    def __init__(self):
        super().__init__()
        scope = self
        for segment in ("backbone", "base_model", "model", "model", "language_model"):
            child = nn.Module()
            setattr(scope, segment, child)
            scope = child
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.down_proj = nn.Linear(2, 2, dtype=torch.bfloat16)
        scope.layers = nn.ModuleList([layer])
        self.head = nn.Linear(2, 9)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.fill_(1.0078125)


def write_checkpoint(root):
    base = root / "base"
    base_ref = write_json(base / "config.json", {"fixture": "base model"})
    directory = root / "delivered"
    model = FixtureModel()
    learned = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    write_json(directory / "reasoning-checkpoint.json", {"kind": "reasoning-complete-state",
        "schema_version": "robot-reasoning-v1", "config": {"schema_version": "robot-reasoning-v1"},
        "model_config": {}, "base_model": {"snapshot_path": str(base),
                                             "files": [{"path": "config.json", "sha256": base_ref["sha256"]}]},
        "learned_names": list(learned), "action_token_id": model.marker_id})
    torch.save(learned, directory / "live-trainable-weights.pt")
    torch.save(model.head.state_dict(), directory / "action-head.pt")
    write_json(directory / "adapter/adapter_config.json", {"fixture": "adapter"})
    (directory / "adapter/adapter_model.safetensors").write_bytes(b"CPU adapter fixture")
    write_json(directory / "processor/processor_config.json", {"fixture": "processor"})
    (directory / "training-state.pt").write_bytes(b"Opaque fixture training bytes, never deserialized.")
    files = {path.relative_to(directory).as_posix(): reference(path)["sha256"]
             for path in directory.rglob("*") if path.is_file()}
    return write_json(directory / "reasoning-manifest.json", {"kind": "reasoning-complete-state",
        "schema_version": "robot-reasoning-v1", "files": files})


class FixtureRuntime:
    """Supply two model decisions while the production trial code handles movement and logging."""

    version_id = "baseline"

    def __init__(self, model, processor, identity, **settings):
        self.model, self.identity = model, identity
        self.tasks = []

    def architecture(self):
        return {"fixture": "scripted CPU decisions"}

    def start_session(self, manual_refs, task, observation, observation_root, run_id):
        self.manual_refs, self.observation = manual_refs, observation
        self.tasks.append(task)
        self.move = True

    def prepare_session_input(self, log):
        images = self.observation["image_refs"]
        content = [{"type": "text", "text": self.tasks[-1]}]
        content += [{"type": "image", "image": image["path"]} for image in images]
        return {"turn_id": self.observation["turn_id"], "messages": [{"role": "user", "content": content}],
                "observation": self.observation, "provenance": {"manuals": self.manual_refs, "images": images}}

    def decide(self, live_input, log, decision_id, *, stop_event=None):
        context = log.start_decision(decision_id, live_input)
        head = {"motors": list(DELTA) if self.move else [0.0] * 6,
                "stop_logits": [-1.0, -1.0 if self.move else 1.0], "return_logit": -1.0}
        self.move = False
        return log.finish_decision(context, {"stop_reason": "action_marker", "raw_head": head}, [])

    def record_session_feedback(self, feedback, observation=None, **references):
        if observation is not None:
            self.observation = observation


class FixtureBackend:
    def __init__(self):
        self.loaded_scenes, self.steps = [], []

    def info(self):
        return {"device": "cpu", "benchmark_commit": BENCHMARK_COMMIT}

    def load_scene(self, scene):
        self.loaded_scenes.append(deepcopy(scene))
        self.positions = [scene["robot_start_radians"][joint] for joint in USD_JOINTS]
        return self.observe()

    def observe(self):
        frame = np.zeros((6, 8, 3), dtype=np.uint8)
        return {"state": measured_state(USD_JOINTS, self.positions, [0.0] * 6, [(-2.0, 2.0)] * 6),
                "images": {"overhead": frame, "wrist": frame}, "evaluator": {"fixture_steps": len(self.steps)}}

    def step_absolute(self, targets):
        self.steps.append(list(targets))
        self.positions = list(targets)
        return self.observe()

    def stop_snapshot(self):
        return self.observe()


class FixtureClient:
    uncertain = False

    def __init__(self, directory, scenes):
        self.directory, self.calls = directory, []
        self.backend = FixtureBackend()
        self.worker = BenchmarkWorker(self.backend, directory / "worker-records", scenes)
        self.ready = {"protocol": MAILBOX_PROTOCOL, "session_id": "cpu-smoke", "pid": os.getpid(),
                      "native_creation": native_creation(os.getpid()), "worker_records": str(self.worker.directory),
                      "info": self.worker.info()}
        write_json(directory / "ready.json", self.ready)

    def request(self, method, arguments=None, *, request_id=None):
        self.calls.append((method, deepcopy(arguments or {})))
        request_id = request_id or f"transport-{len(self.calls)}"
        response = self.worker.dispatch({"request_id": request_id, "method": method, "arguments": arguments or {}})
        return checked_reply(response, request_id)


def request(runner, request_id, method, **arguments):
    return runner.dispatch({"request_id": request_id, "method": method, "arguments": arguments})


class ActiveRunnerSmokeTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        manual = self.root / "manual.txt"
        manual.write_text("Disposable reference for the CPU smoke test.", encoding="utf-8")
        self.manual = reference(manual)

    def wait_for_trial(self, runner):
        runner.trial_thread.join(20)
        self.assertFalse(runner.trial_thread.is_alive())
        reply = request(runner, f"status-{runner.sequence}", "status")
        self.assertTrue(reply["ok"], reply)
        outcome = reply["result"]["last_trial"]
        self.assertTrue(outcome["ok"], outcome)
        return outcome["result"]

    def test_cli_explicit_checkpoint_saved_scene_one_step_and_exact_resume(self):
        trial_id = 201
        scene = make_scene(self.root / "lift-scene.json", trial_id, "blue puck")
        selected = write_checkpoint(self.root / "model-fixture")
        limits = {"model_tests": 1, "python_executions": 3, "wall_seconds": 41}
        config = {"schema_version": 1, "project_root": str(self.root), "scene_refs": [scene],
                  "checkpoint": {"path": "wrong-config-default"}, "manual_refs": [self.manual],
                  "experiment_limits": limits, "benchmark": {"commit": BENCHMARK_COMMIT},
                  "edit_allowance": {"scope": "ordinary-language-block-parameters", "store": "original-weights",
                                     "fraction_numerator": 1,
                                     "fraction_denominator": sum(value.numel() for value in FixtureModel().parameters()),
                                     "editable_layer_indices": [0]}}
        weights_path = str(Path(selected["path"]).with_name("live-trainable-weights.pt"))
        config_ref = write_json(self.root / "study.json", config)
        scenes = load_scenes(config)
        client = FixtureClient(self.root / "simulator", scenes)
        output = self.root / "data/astra_runs/single-scene"
        loaded, tensor_reads, saved = [], [], {}
        actual_loader = checkpoint_module.load_checkpoint

        def build_model(snapshot, processor, options, *, device, **paths):
            self.assertEqual(device, "cpu")
            return FixtureModel()

        def tensor_loader(path, **kwargs):
            tensor_reads.append(Path(path).name)
            return torch.load(path, **kwargs)

        def deliver(path, manifest_sha256=None, *, device):
            model, processor, identity = actual_loader(path, manifest_sha256, device=device, model_builder=build_model,
                processor_loader=lambda *args: object(), tensor_loader=tensor_loader)
            loaded.append(model)
            self.assertEqual(identity["checkpoint"]["manifest_sha256"], selected["sha256"])
            self.assertEqual(identity["selected_path"], weights_path)
            self.assertTrue(identity["portable_canonical_exact_match"])
            return model, processor, identity

        def serve(runner, directory, *, resume=False):
            arguments = {"trial_id": trial_id, "run_id": "puck-first"}
            if not resume:
                self.assertTrue(request(runner, "scenes", "list_scenes")["ok"])
                preloaded = request(runner, "load", "load_scene", trial_id=trial_id)
                self.assertTrue(preloaded["ok"], preloaded)
                saved["admission"] = request(runner, "try-puck", "run_trial", **arguments)
                self.assertTrue(saved["admission"]["ok"], saved["admission"])
                saved["outcome"] = self.wait_for_trial(runner)
                self.assertEqual(saved["outcome"]["scene_ref"], scene)
                self.assertEqual(saved["outcome"]["wall_timeout_seconds"], 41)
                self.assertEqual(saved["outcome"]["movement_dispatches"], 1)
                self.assertEqual(saved["outcome"]["end_source"], "qwen_stop")
                self.assertEqual(len(saved["outcome"]["decision_refs"]), 2)
                value = dict(runner.runtime.model.named_parameters())[EDITABLE_TENSOR].detach().clone()
                value.view(-1)[0] = 1.015625
                tensor = self.root / "edited-tensor.pt"
                torch.save(value, tensor)
                prepared = request(runner, "prepare", "prepare_candidate", candidate_id="single-native-change",
                                   tensors=[{"name": EDITABLE_TENSOR, "tensor_ref": reference(tensor)}])
                self.assertTrue(prepared["ok"], prepared)
                applied = request(runner, "apply", "apply_candidate", candidate_id="single-native-change",
                                  version_id="puck-edit")
                self.assertTrue(applied["ok"], applied)
                self.assertEqual(applied["result"]["edit_allowance"]["current_changed_scalars"], 1)
                saved["expected_native_bits"] = value.view(torch.int16).clone()
                self.assertTrue(request(runner, "close-clean", "close")["ok"])
            else:
                original_reply = request(runner, "try-puck", "run_trial", **arguments)
                self.assertEqual(original_reply, saved["admission"])
                recovered = request(runner, "read-puck", "read_result", run_id="puck-first")
                self.assertTrue(recovered["ok"], recovered)
                self.assertEqual(recovered["result"]["outcome"]["result"], saved["outcome"])
                status = request(runner, "resumed-puck", "status")["result"]
                self.assertEqual(status["last_trial"]["result"], saved["outcome"])
                self.assertEqual(status["version_id"], "puck-edit")
                self.assertEqual(status["edit_allowance"]["current_changed_scalars"], 1)
                actual = dict(runner.runtime.model.named_parameters())[EDITABLE_TENSOR].detach().view(torch.int16)
                self.assertTrue(torch.equal(actual, saved["expected_native_bits"]))
                self.assertEqual(status["counts"][str(trial_id)]["model_tests"], 1)
                blocked = request(runner, "try-again", "run_trial", trial_id=trial_id, run_id="puck-second")
                self.assertFalse(blocked["ok"], blocked)
                self.assertEqual(request(runner, "after-refusal", "status")["result"]["counts"], status["counts"])

        arguments = ["serve", "--config", config_ref["path"], "--session-directory", str(client.directory),
                     "--runner-directory", str(output), "--device", "cpu"]
        with patch.object(runner_module, "MailboxClient", return_value=nullcontext(client)), \
             patch.object(runner_module, "serve_runner", side_effect=serve), \
             patch.object(runtime_module, "WeightRuntime", FixtureRuntime), \
             patch.object(runner_module, "load_checkpoint", side_effect=deliver):
            selected_arguments = ["--model-path", weights_path, "--model-sha256", selected["sha256"]]
            self.assertEqual(runner_module.main([*arguments, *selected_arguments]), 0)
            self.assertEqual(runner_module.main([*arguments, "--resume"]), 0)

        self.assertEqual(len(loaded), 2)
        self.assertIsNot(loaded[0], loaded[1])
        self.assertEqual(tensor_reads, ["live-trainable-weights.pt", "action-head.pt"] * 2)
        self.assertEqual(client.backend.loaded_scenes[0]["layout"]["objects"],
                         [{"name": "blue puck", "position": [0.125, -0.25, 0.5]}])
        self.assertEqual([scene_loaded["scene_ref"] for scene_loaded in client.backend.loaded_scenes], [scene, scene])
        self.assertEqual([arguments for method, arguments in client.calls if method == "step_absolute"], [{"targets": TARGETS}])
        self.assertEqual(client.backend.steps, [TARGETS])
        self.assertFalse(torch.cuda.is_initialized())

    def test_same_runner_accepts_run2_scene_choices_in_the_callers_order(self):
        catalog_order = (11, 12, 57, 59, 102)
        call_order = (57, 102, 11, 59, 12)
        refs = [make_scene(self.root / f"scene-{trial_id}.json", trial_id, f"fixture object {trial_id}")
                for trial_id in catalog_order]
        scenes = load_scenes({"scene_refs": refs, "selected_trial_ids": list(catalog_order)})
        client = FixtureClient(self.root / "simulator", scenes)
        original = write_json(self.root / "original.json", {"fixture": "no real model"})
        runtime = FixtureRuntime(FixtureModel(), object(),
                                 {"checkpoint": {"path": original["path"], "manifest_sha256": original["sha256"]}})
        runner = runner_module.EditRunner(runtime, client, scenes, [self.manual], self.root / "records",
                                          experiment_limits={"model_tests": 2})
        for trial_id in call_order:
            run_id = f"chosen-{trial_id}"
            admitted = request(runner, run_id, "run_trial", trial_id=trial_id, run_id=run_id)
            self.assertTrue(admitted["ok"], admitted)
            self.assertEqual(self.wait_for_trial(runner)["trial_id"], trial_id)
        self.assertEqual([scene["episode"]["trial_id"] for scene in client.backend.loaded_scenes], list(call_order))
        self.assertEqual(len(client.backend.steps), len(call_order))
        self.assertIs(runner.runtime, runtime)

    def test_file_mailbox_lists_runs_reads_receipts_and_closes(self):
        trial_id = 622
        scene_ref = make_scene(self.root / "mailbox-scene.json", trial_id, "yellow cube")
        scenes = load_scenes({"scene_refs": [scene_ref]})
        simulator = FixtureClient(self.root / "simulator", scenes)
        original = write_json(self.root / "original.json", {"fixture": "mailbox CPU model"})
        runtime = FixtureRuntime(FixtureModel(), object(),
            {"checkpoint": {"path": original["path"], "manifest_sha256": original["sha256"]}})
        mailbox = self.root / "mailbox"
        runner = runner_module.EditRunner(runtime, simulator, scenes, [self.manual], mailbox / "runner-records")
        errors = []

        def serve():
            try:
                runner_module.serve_runner(runner, mailbox)
            except Exception as error:
                errors.append(error)

        server = threading.Thread(target=serve, name="cpu-file-mailbox", daemon=True)
        expired = threading.Event()
        timer = threading.Timer(10, expired.set)
        timer.start()
        server.start()
        try:
            while not (mailbox / "ready.json").exists() and server.is_alive() and not expired.is_set():
                time.sleep(0.01)
            self.assertTrue((mailbox / "ready.json").exists(), errors)
            with MailboxClient(mailbox, protocol=runner_module.RUNNER_PROTOCOL, stop_event=expired) as client:
                available = client.request("list_scenes", request_id="list")
                self.assertEqual([item["trial_id"] for item in available["scenes"]], [trial_id])
                arguments = {"trial_id": trial_id, "run_id": "mailbox-attempt"}
                admitted = client.request("run_trial", arguments, request_id="try")
                runner.trial_thread.join(10)
                self.assertFalse(runner.trial_thread.is_alive())
                reply = client.request("read_result", {"run_id": "mailbox-attempt"}, request_id="read")
                self.assertEqual(reply["outcome"]["result"]["scene_ref"], scene_ref)
                self.assertEqual(reply["outcome"]["result"]["movement_dispatches"], 1)
                self.assertEqual(client.request("run_trial", arguments, request_id="try"), admitted)
                with self.assertRaisesRegex(ValueError, "belongs to another operation"):
                    client.request("status", request_id="try")
                self.assertEqual(json.loads((mailbox / "replies/try.json").read_bytes())["result"], admitted)
                self.assertTrue(client.request("close", request_id="close")["closed"])
        finally:
            timer.cancel()
            runner.closed = True
            server.join(5)
        self.assertFalse(server.is_alive())
        self.assertEqual(errors, [])
        self.assertFalse((mailbox / "controller.lock").exists())
        self.assertEqual(simulator.backend.steps, [TARGETS])


if __name__ == "__main__":
    unittest.main()
