"""Independent reasoning weight-runner checks with disposable CPU fixtures.

The real goal/robot executor, log and session use an in-process fake transport.
The tiny backbone and scripted numerical head establish software behavior only;
no trained model, simulator, listener, real network or robot is used.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from transformers.utils.chat_template_utils import _compile_jinja_template

from src.astra_loop import goal_runner as goal
from src.astra_loop.model_runtime import InferenceRuntime
from src.astra_loop.robot_runtime import RobotExecutor, decode_proposal
from src.astra_loop.run_logs import RunLog, read_reference, write_new_json
from src.astra_loop.simulator_speed_session import MOVEMENT_POLICY, SimulatorSpeedSession
from src.pretraining.model import ActionHead
from src.pretraining.reasoning_format import ACTION_TOKEN, FORMAT_VERSION, reasoning_template
from tests.test_astra_goal_runner import Startup
from tests.test_astra_loop_head_observation import FixtureTrunk
from tests.test_astra_loop_robot import Clock, ConsistentTransport, head, fixture_spec
from tests.test_astra_pose_trial import FreshStateFixture
from tests.test_reasoning_runtime import Processor, Tokenizer, reasoning


ROOT = Path(__file__).resolve().parents[1]
PER = {"motor_dispatches": 160, "decisions": 256, "wall_seconds": 3600}
CAPS = {"runs": 50, "resets": 50, "motor_dispatches": 8000,
        "decisions": 12800, "joint_commands": 48000}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class RecordingProcessor(Processor):
    def __init__(self):
        super().__init__()
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        rendered = _compile_jinja_template(kwargs["chat_template"]).render(
            messages=messages, add_generation_prompt=kwargs["add_generation_prompt"],
            robot_mode=kwargs.get("robot_mode", "reasoning"))
        self.calls.append({"messages": deepcopy(messages), "kwargs": dict(kwargs), "rendered": rendered})
        ids = torch.tensor([self.tokenizer.encode(rendered)], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class ScriptedLinear(nn.Linear):
    """Return explicit fake numerical proposals while invoking real observer hooks."""
    def __init__(self, width, rows):
        super().__init__(width, 9)
        self.rows, self.calls = deepcopy(rows), 0

    def forward(self, hidden):
        if self.calls >= len(self.rows):
            raise AssertionError("The CPU fixture cannot invent another head decision")
        row = self.rows[self.calls]
        self.calls += 1
        return torch.tensor([row], dtype=torch.float32, device=hidden.device)


class ScriptedActionHead(ActionHead):
    def __init__(self, rows):
        super().__init__(4, 3, motor_scale=1.)
        self.layers[2] = ScriptedLinear(3, rows)


class ScriptedBackbone(nn.Module):
    def __init__(self, processor, outputs):
        super().__init__()
        self.core = nn.Module()
        self.core.model = FixtureTrunk(4)
        self.core.model.embed = nn.Embedding(512, 4)
        self.core.config = SimpleNamespace(use_cache=False, text_config=SimpleNamespace(
            use_cache=False, max_position_embeddings=131072))
        self.core.generation_config = SimpleNamespace(eos_token_id=3)
        self.processor, self.outputs, self.generations = processor, list(outputs), []
        self.after_token = None

    def get_base_model(self):
        return self.core

    def generate(self, input_ids, **kwargs):
        if torch.is_grad_enabled() or not torch.is_inference_mode_enabled():
            raise AssertionError("Generation must run without gradients")
        if not self.outputs:
            raise AssertionError("No extra final answer or extra reasoning generation is allowed")
        self.generations.append({"prefix": input_ids.detach().clone(), "options": kwargs})
        selected = []
        ids = self.processor.tokenizer.encode(self.outputs.pop(0))
        for token in ids[:kwargs["max_new_tokens"]]:
            selected.append(token)
            if self.after_token is not None:
                self.after_token(len(selected))
            candidate = torch.cat([input_ids, torch.tensor([selected], dtype=torch.long)], dim=1)
            criterion = kwargs.get("stopping_criteria")
            if criterion is not None and bool(criterion(candidate, None).all()):
                break
            if token in kwargs["eos_token_id"]:
                break
        self.core.model.rope_deltas = torch.tensor([[999]])
        return torch.cat([input_ids, torch.tensor([selected], dtype=torch.long)], dim=1)


class FixtureModel(nn.Module):
    def __init__(self, processor, outputs, rows):
        super().__init__()
        self.backbone = ScriptedBackbone(processor, outputs)
        self.head = ScriptedActionHead(rows)
        self.marker_id = Tokenizer.specials[ACTION_TOKEN]


def numerical(motors=None, stops=(-1., -1.), returned=1.):
    return [*(motors or [0.] * 6), *stops, returned]


class ReasoningWeightRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(torch.cuda.is_available(), "Run these fixtures with CUDA_VISIBLE_DEVICES=-1")
        self.temp = tempfile.TemporaryDirectory(prefix="astra-reasoning-runner-cpu-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.spec = fixture_spec(self.root / "assets")
        self.fixture = FreshStateFixture(self.spec)
        initial = {j["name"]: j["position"] for j in self.fixture.state["joints"]}
        self.case = {"case_id": "CPU_REASONING", "role": "evaluation", "kind": "joint_target",
            "instruction": "CPU fixture: adjust the joints using completed observations, then stop.",
            "start": {"positions": initial, "velocities": dict.fromkeys(initial, 0.),
                      "position_tolerance": .002, "velocity_tolerance": .002},
            "targets": {**initial, "shoulder_pan": initial["shoulder_pan"] + .02},
            "success_criteria": {"max_absolute_error_degrees": 2., "require_model_stop": True}}
        for target in ("socket.socket", "subprocess.Popen", "subprocess.run"):
            guard = patch(target, side_effect=AssertionError("No network or process in CPU fixtures"))
            guard.start()
            self.addCleanup(guard.stop)
        self.models = []

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())
        for model in self.models:
            for name, module in model.named_modules():
                self.assertFalse(module._forward_hooks, name)
                self.assertFalse(module._forward_pre_hooks, name)
            for parameter in model.parameters():
                self.assertFalse(parameter.requires_grad)
                self.assertIsNone(parameter.grad)

    def runtime(self, outputs, rows):
        cls = importlib.import_module("src.astra_loop.reasoning_weight_runtime").ReasoningWeightRuntime
        processor = RecordingProcessor()
        model = FixtureModel(processor, outputs, rows)
        self.models.append(model)
        identity = {"checkpoint": {"path": "CPU_ONLY", "manifest_sha256": "fixture"},
                    "weight_only": True, "training_state_deserialized": False}
        runtime = cls(model, processor, identity)
        return runtime

    def executor(self, runtime, name="executor", goal_executor=True):
        cls = goal.GoalExecutor if goal_executor else RobotExecutor
        return cls(runtime, ConsistentTransport(self.fixture), self.spec, self.spec["manual_refs"],
                   self.root / name, deepcopy(CAPS), deepcopy(PER), clock=Clock())

    def commands(self):
        return [p for m, path, p in self.fixture.calls if (m, path) == ("POST", "/v1/commands")
                and p["operation"] == "move_joints"]

    def decisions(self, executor, run_id):
        return [json.loads(p.read_bytes()) for p in sorted((executor.directory / run_id).glob("decision-*/decision.json"))]

    def test_real_goal_pipeline_switches_reasoning_motor_reasoning_and_stops_without_answer(self):
        runtime = self.runtime([reasoning("First move, then inspect the actual result."),
                                reasoning("The completed movements are sufficient; stop.")],
            [numerical([.02, 0, 0, 0, 0, 0], returned=-1),
             numerical([0, 0, .01, 0, 0, 0], returned=1),
             numerical(stops=(-1, 1))])
        original = {n: p.detach().clone() for n, p in runtime.model.named_parameters()}
        executor = self.executor(runtime)
        result = executor.run_case("full-flow", self.case, "baseline", threading.Event())
        self.assertTrue(result["comparable"])
        self.assertEqual(result["end_status"], "model_stopped")
        self.assertTrue(result["model_completed"])
        self.assertEqual((result["motor_dispatches"], result["decisions"]), (2, 3))
        self.assertEqual(len(self.commands()), 2)
        self.assertEqual(len(runtime.model.backbone.generations), 2)
        decisions = self.decisions(executor, "full-flow")
        self.assertEqual([d["mode"] for d in decisions], ["reasoning", "motor", "reasoning"])
        self.assertEqual(decisions[1]["generated_token_ids"], [])
        self.assertEqual(decisions[1]["generated_tokens"], 0)
        self.assertTrue(all(d["final_answer"] is None for d in decisions))
        for decision in decisions:
            captures = decision["activations"]
            self.assertTrue(any(c["kind"] == "layer_output" for c in captures))
            self.assertTrue(any(c["kind"] == "mlp_input" for c in captures))
            self.assertEqual({c["kind"] for c in captures if c.get("component") == "action_head"}, {
                "head_input", "head_linear_output", "head_activation", "head_raw_output", "head_motors",
                "head_stop_logits", "head_return_logit"})
            for capture in captures:
                self.assertEqual(digest(capture["array_ref"]["path"]), capture["array_ref"]["sha256"])
            saved = read_reference(decision["input_ref"])
            images = [item for m in saved["messages"] for item in m["content"] if item["type"] == "image"]
            self.assertEqual(len(images), len(saved["provenance"]["images"]))
            self.assertTrue(all(str(Path(decision["input_ref"]["path"]).parent / "inputs") in i["image"] for i in images))
            self.assertTrue(all(Path(i["image"]).is_file() for i in images))
        last_input = read_reference(decisions[-1]["input_ref"])
        last_messages = last_input["messages"]
        rendered = _compile_jinja_template(reasoning_template(runtime.processor.chat_template)).render(
            messages=last_messages, add_generation_prompt=True, robot_mode="reasoning")
        self.assertEqual(rendered.count("First move, then inspect the actual result."), 1)
        first_feedback = json.loads((executor.directory / "full-flow/decision-001/feedback.json").read_bytes())["result"]
        actual_pan = first_feedback["actual_result"]["joints"][0]["position"]
        target_pan = first_feedback["actual_result"]["motion"]["targets"]["shoulder_pan"]
        self.assertNotEqual(actual_pan, target_pan, "The fixture deliberately distinguishes measured position from target")
        self.assertIn('"position":' + str(actual_pan), rendered)
        self.assertIn("Actual completed tool result:", rendered)
        self.assertGreaterEqual(len(last_input["provenance"]["images"]), 6)
        self.assertIn("Continue directly in motor mode when return is false.", last_messages[0]["content"][0]["text"])
        self.assertNotIn("Explain before each numerical action.", last_messages[0]["content"][0]["text"])
        manuals = ["Original manual: " + Path(ref["path"]).name + "\n"
                   + Path(ref["path"]).read_text(encoding="utf-8") for ref in self.spec["manual_refs"]]
        expected_system = (
            "Follow the task and actual observations. Produce reasoning inside <think>, then request numerical actions. "
            "The numerical head supplies six relative-radian movements, two separate stop controls and a separate return-to-reasoning choice. "
            "Continue directly in motor mode when return is false. Do not produce a separate final written answer.\n\n"
            + "\n\n".join(manuals))
        self.assertEqual(last_messages[0], {"role": "system", "content": [{"type": "text", "text": expected_system}]})
        processed = [image["image"] for call in runtime.processor.calls for message in call["messages"]
                     for image in message["content"] if image["type"] == "image"]
        self.assertTrue(processed)
        self.assertTrue(all("inputs" in Path(path).parts for path in processed))
        for name, parameter in runtime.model.named_parameters():
            self.assertTrue(torch.equal(parameter, original[name]), name)

    def test_false_return_stop_turn_keeps_reasoning_and_refreshes_before_direct_head(self):
        runtime = self.runtime([reasoning("Read the newly acquired views, then continue numerically.")],
            [numerical(stops=(1, -1), returned=-1), numerical(stops=(-1, 1), returned=-1)])
        executor = self.executor(runtime)
        result = executor.run_case("stop-turn", self.case, "baseline", threading.Event())
        self.assertEqual(result["end_status"], "model_stopped")
        decisions = self.decisions(executor, "stop-turn")
        self.assertEqual([d["mode"] for d in decisions], ["reasoning", "motor"])
        self.assertLess(decisions[0]["turn_id"], decisions[1]["turn_id"])
        last = read_reference(decisions[1]["input_ref"])
        self.assertIn("Read the newly acquired views", str(last["messages"]))
        self.assertIn('"tool":"stop_turn"', str(last["messages"]).replace(" ", ""))
        self.assertEqual(len(last["provenance"]["images"]), 4)
        self.assertEqual(len(runtime.model.backbone.generations), 1)
        self.assertEqual(len(self.commands()), 0)

    def test_invalid_proposal_records_actual_rejection_without_dispatch_then_continues(self):
        runtime = self.runtime([reasoning("Try an invalid fixture movement."), reasoning("The rejected movement was not sent; stop.")],
            [numerical([3., 0, 0, 0, 0, 0], returned=1), numerical(stops=(-1, 1))])
        executor = self.executor(runtime)
        result = executor.run_case("rejected", self.case, "baseline", threading.Event())
        self.assertEqual(result["end_status"], "model_stopped")
        self.assertEqual(len(self.commands()), 0)
        decisions = self.decisions(executor, "rejected")
        last = read_reference(decisions[-1]["input_ref"])
        self.assertIn("local_proposal_rejection", str(last["messages"]))
        self.assertIn("rejected", str(last["messages"]))
        self.assertEqual(decisions[0]["raw_head"]["motors"][0], 3.)

    def test_automatic_stop_turn_preserves_false_return_and_stop_priority_suppresses_motors(self):
        self.spec["movement_policy"] = deepcopy(MOVEMENT_POLICY)
        self.spec["movement_policy_ref"] = write_new_json(self.root / "movement-policy.json", MOVEMENT_POLICY)
        policy = {"automatic_duration": "smoothstep_native_limits_v1", "max_joint_speed": .1,
                  "trajectory": "cubic_smoothstep", "limit_applies_to": "commanded_trajectory"}
        for state in (self.fixture.state, self.fixture.initial):
            state["motion_policy"] = deepcopy(policy)
            for joint in state["joints"]:
                joint["max_command_speed"] = .1
        self.fixture.runtime["simulation"] = {"motion_policy": deepcopy(policy)}
        runtime = self.runtime([reasoning("Refresh the observed views and continue numerically.")],
            [numerical(stops=(1, -1), returned=-1),
             numerical([3., -3., 2., 1., .5, -.5], stops=(1, 1), returned=-1)])
        executor = goal.GoalExecutor(runtime, ConsistentTransport(self.fixture), self.spec,
            self.spec["manual_refs"], self.root / "automatic", deepcopy(CAPS), deepcopy(PER),
            clock=Clock(), session_factory=SimulatorSpeedSession)
        result = executor.run_case("automatic", self.case, "baseline", threading.Event())
        self.assertTrue(result["comparable"], result)
        self.assertEqual(result["end_status"], "model_stopped")
        self.assertEqual(len(self.commands()), 0)
        decisions = self.decisions(executor, "automatic")
        self.assertEqual([d["mode"] for d in decisions], ["reasoning", "motor"])
        self.assertEqual(len(runtime.model.backbone.generations), 1)
        saved = read_reference(decisions[-1]["input_ref"])
        self.assertNotIn("Explain before acting", str(saved["messages"][0]))
        interpreted = json.loads((executor.directory / "automatic/decision-002/interpretation.json").read_bytes())
        self.assertEqual(interpreted["kind"], "stop_movement")
        self.assertFalse(interpreted["return_to_text"])
        self.assertEqual(interpreted["effective_motors"], [0.] * 6)
        self.assertEqual(interpreted["raw"]["motors"], [3., -3., 2., 1., .5, -.5])

    def test_new_decoder_supports_false_return_without_changing_legacy_default(self):
        raw = head([.02, 0, 0, 0, 0, 0], returning=-1.)
        with self.assertRaisesRegex(ValueError, "unsupported_action_mode"):
            decode_proposal(raw, self.fixture.state, self.spec)
        interpreted = decode_proposal(raw, self.fixture.state, self.spec, allow_continuation=True)
        self.assertEqual(interpreted["kind"], "motor")
        self.assertFalse(interpreted["return_to_text"])
        self.assertEqual(interpreted["raw"], raw)

    def test_second_rollout_after_real_candidate_reload_has_fresh_history_and_preserves_model(self):
        runtime = self.runtime([reasoning("First rollout only."), reasoning("Second rollout only.")],
                               [numerical(stops=(-1, 1)), numerical(stops=(-1, 1))])
        executor = self.executor(runtime)
        first = executor.run_case("first", self.case, "baseline", threading.Event())
        self.assertTrue(first["model_completed"])
        manager = goal.GoalCandidateManager(runtime, self.root / "candidates", "FULL", analysis_admitted=lambda: True)
        name = runtime.architecture()["layers"][0]["mlp_outgoing_parameter"]
        before = runtime.read_weight(name)
        same_model = runtime.model
        manager.propose("edited", [{"name": name, "column": 0, "rows": [0], "deltas": [.25]}])
        proof = manager.apply("edited")
        self.assertEqual(runtime.version_id, "edited")
        self.assertIs(runtime.model, same_model)
        self.assertNotEqual(float(runtime.read_weight(name)[0, 0]), float(before[0, 0]))
        second = executor.run_case("second", self.case, "edited", threading.Event())
        self.assertTrue(second["model_completed"])
        last = self.decisions(executor, "second")[0]
        self.assertEqual(last["version_id"], "edited")
        saved = read_reference(last["input_ref"])
        self.assertNotIn("First rollout only.", str(saved["messages"]))
        self.assertEqual(len(saved["provenance"]["images"]), 2)
        self.assertTrue(proof["in_place_reload"])
        self.assertFalse(proof["second_model_allocated"])
        self.assertEqual(proof["tensor_hashes"][name], hashlib.sha256(runtime.read_weight(name).tobytes()).hexdigest())

    def test_mid_generation_cancel_records_partial_tokens_without_head_or_motor(self):
        runtime = self.runtime([reasoning("This reasoning is interrupted before its numerical action.")],
                               [numerical([.02, 0, 0, 0, 0, 0])])
        executor = self.executor(runtime)
        runtime.model.backbone.after_token = lambda count: executor.request_cancel_turn("cancelled") if count == 3 else None
        result = executor.run_case("cancelled", self.case, "baseline", threading.Event())
        self.assertFalse(result["model_completed"])
        self.assertEqual(len(self.commands()), 0)
        self.assertEqual(runtime.model.head.layers[-1].calls, 0)
        decisions = self.decisions(executor, "cancelled")
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0]["stop_reason"], "cancelled")
        self.assertEqual(len(decisions[0]["generated_token_ids"]), 3)
        self.assertIsNone(decisions[0]["raw_head"])
        self.assertFalse(any(c.get("component") == "action_head" for c in decisions[0]["activations"]))

    def test_startup_defaults_new_and_explicit_legacy_and_reasoning_off_remain_legacy(self):
        fixture = Startup(self.root / "startup")
        configured = goal.read_config(fixture.config_path)
        self.assertEqual(configured["inference_format"], FORMAT_VERSION)
        fixture.config["inference_format"] = "legacy"
        fixture.repin()
        self.assertEqual(goal.read_config(fixture.config_path)["inference_format"], "legacy")
        fixture.config.pop("inference_format")
        fixture.config["reasoning_enabled"] = False
        fixture.repin()
        self.assertEqual(goal.read_config(fixture.config_path)["inference_format"], "legacy")

    def test_pre_generation_cancellation_logs_no_words_and_calls_no_head(self):
        runtime = self.runtime([reasoning("Do not generate this reasoning.")], [numerical(stops=(-1, 1))])
        image_refs = []
        for camera in ("front", "wrist"):
            path = self.root / (camera + ".png")
            path.write_bytes(self.fixture.png)
            image_refs.append({"camera": camera, "path": str(path), "sha256": digest(path)})
        observation = {"status": "confirmed", "turn_id": 1, "state": deepcopy(self.fixture.state),
                       "image_refs": image_refs}
        log = RunLog(self.root / "pre-cancel", "pre-cancel", runtime.identity, runtime.version_id)
        runtime.start_session(self.spec["manual_refs"], self.case["instruction"], observation,
                              self.root, log.run_id)
        live = runtime.prepare_session_input(log)
        cancelled = threading.Event()
        cancelled.set()
        decision = runtime.decide(live, log, "decision-001", stop_event=cancelled)
        self.assertEqual(decision["stop_reason"], "cancelled")
        self.assertEqual(decision["generated_token_ids"], [])
        self.assertEqual(len(runtime.model.backbone.generations), 0)
        self.assertEqual(runtime.model.head.layers[-1].calls, 0)
        self.assertIsNone(decision["raw_head"])

    def test_actual_default_goal_loader_selects_reasoning_bridge_and_explicit_legacy_stays_legacy(self):
        from src.astra_loop import checkpoint_runtime
        from src.astra_loop.head_observation import HeadObservationRuntime
        bridge = importlib.import_module("src.astra_loop.reasoning_weight_runtime").ReasoningWeightRuntime
        for selected in (None, "legacy"):
            with self.subTest(format=selected):
                fixture = Startup(self.root / ("startup-default" if selected is None else "startup-legacy"))
                if selected is not None:
                    fixture.config["inference_format"] = selected
                fixture.repin()
                processor = RecordingProcessor()
                model = FixtureModel(processor, [], [])
                self.models.append(model)
                proof = {"learned_tensors": 377, "learned_values": 5677065,
                         "portable_canonical_exact_match": True, "optimizer_updates": 35}
                loaded, serviced = [], []

                def fake_weights(path, metadata, *, device):
                    loaded.append((path, metadata, device))
                    return model, processor, proof

                def service(config, runtime, spec, output):
                    serviced.append(runtime)
                    self.assertIs(runtime.model, model)
                    return SimpleNamespace(architecture_ref=write_new_json(Path(output) / "architecture.json", runtime.architecture()))

                with patch("src.pretraining.evaluate.load_evaluation_model", side_effect=fake_weights), \
                     patch.object(checkpoint_runtime, "_verify_architecture") as architecture_check:
                    stopped = goal.run(fixture.config_path, fixture.ready_path, fixture.ready_sha,
                        selection_fn=fixture.selected, attach_fn=fixture.attach, lock_factory=fixture.lock,
                        service_factory=service, serve_fn=lambda *args: None, cleanup_fn=lambda resources: resources.clear(),
                        identity_fn=lambda: {"pid": -1, "native_creation": "CPU", "instance_id": "CPU"},
                        cuda_check_fn=lambda runtime: self.assertEqual(next(runtime.model.parameters()).device.type, "cpu"))
                self.assertEqual(len(loaded), 1)
                self.assertEqual(len(serviced), 1)
                self.assertEqual(architecture_check.call_count, 1)
                self.assertTrue(read_reference(stopped)["lock_released"])
                ready = json.loads((fixture.output / "ready.json").read_bytes())
                architecture = read_reference(ready["architecture_ref"])
                if selected is None:
                    self.assertIs(type(serviced[0]), bridge)
                    self.assertEqual(ready["inference_format"], FORMAT_VERSION)
                    self.assertEqual(architecture["inference_format"], FORMAT_VERSION)
                    self.assertTrue(architecture["numerical_continuation"])
                    self.assertFalse(architecture["final_answer_generated"])
                else:
                    self.assertIs(type(serviced[0]), HeadObservationRuntime)
                    self.assertEqual(ready["inference_format"], "legacy")
                    self.assertFalse(getattr(serviced[0], "supports_reasoning_sessions", False))

    def test_real_build_service_shares_runtime_and_records_counted_goal_and_weight_snapshot(self):
        runtime = self.runtime([reasoning("Move once using the actual state, then stop numerically.")],
            [numerical([.02, 0, 0, 0, 0, 0], returned=-1), numerical(stops=(-1, 1), returned=-1)])
        config = {"project_root": str(self.root), "experiment_id": "CPU-full-service", "goal": deepcopy(self.case),
            "manual_refs": deepcopy(self.spec["manual_refs"]), "checkpoint": deepcopy(runtime.identity["checkpoint"]),
            "allowances": {"python_executions": 300, "model_tests": 50}, "per_test_caps": deepcopy(PER),
            "reasoning_enabled": True, "inference_format": FORMAT_VERSION}
        service = goal.build_service(config, runtime, self.spec, self.root / "complete-service",
                                     transport_factory=lambda origin: ConsistentTransport(self.fixture))
        self.assertIs(service.runtime, runtime)
        self.assertIs(service.candidates.runtime, runtime)
        self.assertIs(service.robot.runtime, runtime)
        self.assertIs(service.weight_versions.runtime, runtime)
        architecture = read_reference(service.architecture_ref)
        self.assertEqual(architecture["inference_format"], FORMAT_VERSION)
        self.assertTrue(architecture["numerical_continuation"])
        response = service.request("run-once", "run", {"run_id": "service-flow", "version_id": "baseline"})
        self.assertTrue(response["ok"], response)
        self.assertTrue(response["result"]["comparable"], response)
        self.assertTrue(response["result"]["model_completed"])
        self.assertEqual(service.counts, {"python_executions": 0, "model_tests": 1})
        self.assertEqual(len(self.commands()), 1)
        self.assertEqual(len(runtime.model.backbone.generations), 1)
        self.assertEqual(service.robot.counters["decisions"], 2)
        version = read_reference(response["result"]["weight_version_ref"])
        self.assertTrue(version["complete_cumulative_weights"])
        self.assertEqual(version["local_version_id"], "baseline")
        self.assertEqual(service.request("run-once", "run", {"run_id": "service-flow", "version_id": "baseline"}), response)
        self.assertEqual(service.counts["model_tests"], 1)

    def test_nonfinite_numerical_output_is_logged_with_actual_arrays_and_never_moves(self):
        runtime = self.runtime([reasoning("This is a deliberately invalid fixture output.")],
                               [numerical([float("nan"), 0, 0, 0, 0, 0])])
        executor = self.executor(runtime)
        result = executor.run_case("nonfinite", self.case, "baseline", threading.Event())
        self.assertFalse(result["model_completed"])
        self.assertEqual(len(self.commands()), 0)
        decision = self.decisions(executor, "nonfinite")[0]
        self.assertEqual(decision["stop_reason"], "invalid_head_output")
        self.assertEqual(decision["raw_head"]["motors"][0], {"invalid_number": "nan"})
        self.assertIsNone(decision["final_answer"])
        motors = next(c for c in decision["activations"] if c["kind"] == "head_motors")
        values = np.load(motors["array_ref"]["path"], allow_pickle=False)
        self.assertTrue(np.isnan(values[0]))
        self.assertFalse((executor.directory / "nonfinite/decision-001/feedback.json").exists())

    def test_final_prose_and_missing_reasoning_close_are_recorded_without_head_or_motor(self):
        for name, output in (("final-prose", "Some reasoning\n</think>\n\nExtra final answer." + ACTION_TOKEN),
                             ("missing-close", "Unclosed reasoning" + ACTION_TOKEN)):
            with self.subTest(output=name):
                runtime = self.runtime([output], [numerical(stops=(-1, 1))])
                executor = self.executor(runtime, name=name)
                result = executor.run_case(name, self.case, "baseline", threading.Event())
                self.assertFalse(result["model_completed"])
                self.assertEqual(len(self.commands()), 0)
                self.assertEqual(runtime.model.head.layers[-1].calls, 0)
                decision = self.decisions(executor, name)[0]
                self.assertEqual(decision["stop_reason"], "invalid_reasoning_format")
                self.assertTrue(decision["generated_token_ids"])
                self.assertIsNone(decision["raw_head"])

    def test_new_format_requires_reasoning_source_pins_and_legacy_still_checks_known_pins(self):
        fixture = Startup(self.root / "pinned-startup")
        sources = ("src/astra_loop/reasoning_weight_runtime.py", "src/astra_loop/reasoning_runtime.py",
                   "src/pretraining/reasoning_format.py")
        for name in sources:
            path = fixture.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_text("CPU source fixture: " + name, encoding="utf-8")
            fixture.config["source_hashes"][name] = digest(path)
        fixture.repin()
        goal.verify_startup(goal.read_config(fixture.config_path), fixture.ready_path, fixture.ready_sha)
        for name in sources:
            with self.subTest(missing=name):
                expected = fixture.config["source_hashes"].pop(name)
                fixture.repin()
                with self.assertRaises(ValueError):
                    goal.verify_startup(goal.read_config(fixture.config_path), fixture.ready_path, fixture.ready_sha)
                fixture.config["source_hashes"][name] = expected
        fixture.config["inference_format"] = "legacy"
        fixture.repin()
        (fixture.root / "src/astra_loop/model_runtime.py").write_bytes(b"changed known historical source")
        with self.assertRaises(ValueError):
            goal.verify_startup(goal.read_config(fixture.config_path), fixture.ready_path, fixture.ready_sha)


if __name__ == "__main__":
    unittest.main(verbosity=2)
