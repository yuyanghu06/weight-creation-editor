"""Independent CPU-only movement-head readings with the real ActionHead.

The backbone below is a tiny disposable stand-in. No model files, CUDA, simulator,
listener or network are used. The production inference, log, candidate and service
request paths are exercised directly.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.pretraining.model import ActionHead, VECTOR_ORDER
from src.astra_loop.model_runtime import InferenceRuntime
from src.astra_loop.head_observation import HeadObservationRuntime, with_head_observation
from src.astra_loop.run_logs import RunLog
from src.astra_loop.inspection_tools import CandidateManager
from src.astra_loop.runner import PilotService


KINDS = ("head_input", "head_linear_output", "head_activation", "head_raw_output",
         "head_motors", "head_stop_logits", "head_return_logit")
STAGES = ("input", "input_linear", "activation", "output_linear", "motors",
          "stop_logits", "return_to_text")


class FixtureLayer(nn.Module):
    block_type = "linear_attention"

    def __init__(self, width):
        super().__init__()
        self.linear_attn = nn.Identity()
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(width, width, bias=False)
        with torch.no_grad():
            self.mlp.down_proj.weight.copy_(torch.eye(width) * .25)

    def forward(self, hidden):
        return hidden + self.mlp.down_proj(hidden)


class FixtureTrunk(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(96, width)
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList([FixtureLayer(width)])
        self.rope_deltas = None
        self.output_dtype = torch.float32
        self.calls = 0
        with torch.no_grad():
            values = torch.arange(96 * width, dtype=torch.float32).reshape(96, width)
            self.embed.weight.copy_(values / (96 * width) - .4)

    def forward(self, input_ids, **kwargs):
        self.calls += 1
        hidden = self.embed(input_ids)
        for layer in self.language_model.layers:
            hidden = layer(hidden)
        return SimpleNamespace(last_hidden_state=hidden.to(self.output_dtype))


class FixtureBackbone(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.core = nn.Module()
        self.core.model = FixtureTrunk(width)
        self.core.config = SimpleNamespace(use_cache=False, text_config=SimpleNamespace(use_cache=False))
        self.core.generation_config = SimpleNamespace(eos_token_id=2)
        self.script = [3, 64]
        self.calls = 0

    def get_base_model(self):
        return self.core

    def generate(self, **kwargs):
        if torch.is_grad_enabled() or not torch.is_inference_mode_enabled():
            raise AssertionError("Decisions must run without gradients")
        self.calls += 1
        selected = []
        for token in self.script[:kwargs["max_new_tokens"]]:
            selected.append(token)
            if token in kwargs["eos_token_id"]:
                break
        self.core.model.rope_deltas = torch.tensor([[123]])
        return torch.cat((kwargs["input_ids"], torch.tensor([selected], dtype=torch.long)), dim=1)


class FixtureModel(nn.Module):
    def __init__(self, input_width=4, head_width=3, motor_scale=.125):
        super().__init__()
        self.backbone = FixtureBackbone(input_width)
        self.head = ActionHead(input_width, head_width, motor_scale)
        self.marker_id = 64
        with torch.no_grad():
            for index, layer in enumerate((self.head.layers[0], self.head.layers[2])):
                values = torch.arange(layer.weight.numel(), dtype=torch.float32).reshape_as(layer.weight)
                layer.weight.copy_((values + 1) / (layer.weight.numel() + 1) - .35)
                layer.bias.copy_(torch.linspace(-.2, .2, layer.out_features) + index * .03)


class FixtureProcessor:
    def __init__(self):
        self.ids = [7, 8, 9]
        self.chat_template = "DISPOSABLE NON-THINKING CPU FIXTURE"
        self.tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: " ".join(map(str, ids)))

    def apply_chat_template(self, messages, **kwargs):
        return {"input_ids": torch.tensor([self.ids]),
                "attention_mask": torch.ones((1, len(self.ids)), dtype=torch.long)}


class HeadObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(torch.cuda.is_available(), "Run with CUDA_VISIBLE_DEVICES=-1")
        self.temp = tempfile.TemporaryDirectory(prefix="astra-head-observation-cpu-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = FixtureModel()
        self.processor = FixtureProcessor()
        self.identity = {"checkpoint": {"path": "DISPOSABLE_CPU_FIXTURE", "manifest_sha256": "not-a-checkpoint"}}
        self.baseline = InferenceRuntime(self.model, self.processor, self.identity)
        self.observed = with_head_observation(self.baseline)
        self.original = {name: p.detach().clone() for name, p in self.model.named_parameters()}

    def tearDown(self):
        for name, parameter in self.model.named_parameters():
            self.assertTrue(torch.equal(parameter, self.original[name]), name)
            self.assertFalse(parameter.requires_grad)
            self.assertIsNone(parameter.grad)
        self.assert_no_hooks()
        self.assertFalse(torch.cuda.is_initialized())

    def assert_no_hooks(self):
        for name, module in self.model.named_modules():
            self.assertFalse(module._forward_hooks, name)
            self.assertFalse(module._forward_pre_hooks, name)

    def live(self):
        return {"messages": [{"role": "user", "content": [{"type": "text", "text": "fixture observation"}]}],
                "turn_id": 1, "provenance": {"manuals": [], "images": [], "history": [], "history_identity": None}}

    def decide(self, runtime=None, name="run", directory=None, decision_id="d1"):
        runtime = runtime or self.observed
        log = RunLog(directory or self.root / name, name, runtime.identity, runtime.version_id)
        return runtime.decide(self.live(), log, decision_id)

    def head_arrays(self, result):
        rows = [row for row in result["activations"] if row.get("component") == "action_head"]
        return {row["kind"]: (row, np.load(row["array_ref"]["path"], allow_pickle=False)) for row in rows}

    def expected_head(self):
        # Independent direct linear/GELU computation, rather than calling ActionHead.
        trunk = self.model.backbone.core.model
        embedding = trunk.embed.weight[64]
        marker = embedding + embedding * .25
        marker = marker.to(trunk.output_dtype)
        first = F.linear(marker.float().unsqueeze(0), self.model.head.layers[0].weight, self.model.head.layers[0].bias)
        active = F.gelu(first)
        raw = F.linear(active, self.model.head.layers[2].weight, self.model.head.layers[2].bias)
        return [marker, first[0], active[0], raw[0], raw[0, :6] * self.model.head.motor_scale, raw[0, 6:8], raw[0, 8]]

    def test_factory_shares_loaded_model_and_preserves_language_architecture(self):
        self.assertIsInstance(self.observed, HeadObservationRuntime)
        self.assertIs(self.observed.model, self.baseline.model)
        self.assertIs(self.observed.processor, self.baseline.processor)
        self.assertEqual(self.observed.identity, self.baseline.identity)
        self.assertEqual(self.observed.version_id, self.baseline.version_id)
        architecture = self.observed.architecture()
        for key, value in self.baseline.architecture().items():
            self.assertEqual(architecture[key], value, key)
        self.assertEqual(self.model.backbone.calls, 0)
        self.assertEqual(self.model.backbone.core.model.calls, 0)

    def test_exact_input_intermediates_raw_scaled_and_identity_links(self):
        expected = self.expected_head()
        with patch.object(self.model.head, "forward", wraps=self.model.head.forward) as forward:
            result = self.decide()
        self.assertEqual(forward.call_count, 1)
        self.assertEqual(self.model.backbone.calls, 1)
        self.assertEqual(self.model.backbone.core.model.calls, 1)
        self.assertEqual(result["stop_reason"], "action_marker")
        arrays = self.head_arrays(result)
        self.assertEqual(set(arrays), set(KINDS))
        self.assertEqual(len(result["activations"]), 4 + len(KINDS))
        for kind, stage, tensor in zip(KINDS, STAGES, expected):
            row, array = arrays[kind]
            self.assertEqual(row["stage"], stage)
            self.assertIsNone(row["layer"])
            self.assertEqual(row["row"], "marker")
            self.assertEqual(row["token_index"], 4)
            self.assertEqual(row["token_id"], 64)
            self.assertEqual((row["run_id"], row["decision_id"], row["version_id"]), ("run", "d1", "baseline"))
            self.assertEqual(row["input_ref"], result["input_ref"])
            self.assertEqual(json.loads(Path(row["model_ref"]["path"]).read_bytes())["model_identity"], self.identity)
            self.assertEqual(row["array_ref"]["sha256"], hashlib.sha256(Path(row["array_ref"]["path"]).read_bytes()).hexdigest())
            self.assertEqual(row["shape"], list(tensor.shape))
            self.assertEqual(row["source_dtype"], str(tensor.dtype))
            self.assertTrue(np.array_equal(array, tensor.detach().float().numpy()), kind)
        previous = self.model.backbone.core.model.embed.weight[3] * 1.25
        self.assertFalse(np.array_equal(arrays["head_input"][1], previous.numpy()))
        self.assertEqual(result["raw_head"]["motors"], expected[4].tolist())
        self.assertEqual(result["raw_head"]["stop_logits"], expected[5].tolist())
        self.assertEqual(result["raw_head"]["return_logit"], float(expected[6]))
        self.assertEqual(arrays["head_input"][0]["module"], "head")
        self.assertEqual(arrays["head_linear_output"][0]["module"], "head.layers.0")
        self.assertEqual(arrays["head_activation"][0]["module"], "head.layers.1")
        self.assertEqual(arrays["head_raw_output"][0]["module"], "head.layers.2")

    def test_baseline_and_observer_have_equal_outputs_and_one_head_call_each(self):
        with patch.object(self.model.head, "forward", wraps=self.model.head.forward) as forward:
            baseline = self.decide(self.baseline, "baseline")
            observed = self.decide(self.observed, "observed")
        self.assertEqual(forward.call_count, 2)
        for key in ("generated_text", "generated_token_ids", "stop_reason", "raw_head", "prompt_tokens",
                    "generated_tokens", "completed_token_ids_sha256", "prompt_token_ids_sha256"):
            self.assertEqual(baseline[key], observed[key], key)
        self.assertEqual(len(baseline["activations"]), 4)
        self.assertTrue(observed["parameters_unchanged"])
        self.assertFalse(observed["cache_retained_between_decisions"])

    def test_no_new_marker_means_no_head_invocation_or_readings(self):
        cases = (("eos", [3, 2], [7, 8, 9], "eos"),
                 ("cap", [3] * 512, [7, 8, 9], "new_token_cap"),
                 ("stopped", [3], [7, 8, 9], "generation_stopped_without_marker"),
                 ("history-marker", [3, 2], [7, 64, 9], "eos"))
        for name, script, prompt, reason in cases:
            with self.subTest(case=name):
                self.model.backbone.script = script
                self.processor.ids = prompt
                with patch.object(self.model.head, "forward", side_effect=AssertionError("No head call without new marker")):
                    result = self.decide(name=name)
                self.assertEqual(result["stop_reason"], reason)
                self.assertIsNone(result["raw_head"])
                self.assertEqual(self.head_arrays(result), {})
                self.assert_no_hooks()

    def test_head_failure_removes_hooks_and_next_decision_can_succeed(self):
        log = RunLog(self.root / "recover", "recover", self.identity)
        with patch.object(self.model.head.layers[1], "forward", side_effect=RuntimeError("injected head failure")):
            with self.assertRaisesRegex(RuntimeError, "injected head failure"):
                self.observed.decide(self.live(), log, "failed")
        self.assert_no_hooks()
        self.assertFalse((log.directory / "failed" / "decision.json").exists())
        result = self.observed.decide(self.live(), log, "succeeded")
        self.assertEqual(set(self.head_arrays(result)), set(KINDS))
        self.assert_no_hooks()

    def test_hook_registration_failure_removes_partial_observer_hooks(self):
        with patch.object(self.model.head.layers[1], "register_forward_hook", side_effect=RuntimeError("registration failure")):
            with self.assertRaisesRegex(RuntimeError, "registration failure"):
                self.decide(name="registration")
        self.assert_no_hooks()

    def test_bfloat16_input_records_actual_dtype_and_real_float_head_values(self):
        self.model.backbone.core.model.output_dtype = torch.bfloat16
        expected = self.expected_head()
        result = self.decide(name="bf16")
        arrays = self.head_arrays(result)
        self.assertEqual(arrays["head_input"][0]["source_dtype"], "torch.bfloat16")
        self.assertEqual(arrays["head_input"][0]["stored_dtype"], "float32")
        self.assertEqual(arrays["head_linear_output"][0]["source_dtype"], "torch.float32")
        for kind, tensor in zip(KINDS, expected):
            self.assertTrue(np.array_equal(arrays[kind][1], tensor.detach().float().numpy()), kind)

    def test_architecture_describes_actual_head_shapes_names_and_separate_return(self):
        for input_width, head_width, scale in ((4, 3, .125), (7, 5, .2)):
            with self.subTest(input_width=input_width, head_width=head_width):
                model = FixtureModel(input_width, head_width, scale)
                base = InferenceRuntime(model, FixtureProcessor(), self.identity)
                runtime = with_head_observation(base)
                head = runtime.architecture()["action_head"]
                self.assertEqual(head["module"], "head")
                self.assertEqual(head["module_type"], "ActionHead")
                self.assertEqual((head["input_width"], head["hidden_width"], head["output_width"]), (input_width, head_width, 9))
                self.assertEqual(head["motor_scale"], scale)
                self.assertIs(head["editable"], False)
                self.assertEqual(head["robot_command_order"], VECTOR_ORDER)
                self.assertEqual(head["raw_output_order"][:8], VECTOR_ORDER)
                self.assertIn("return", head["raw_output_order"][8])
                stages = head["stages"]
                self.assertEqual([stage["module"] for stage in stages], ["head.layers.0", "head.layers.1", "head.layers.2"])
                self.assertEqual([stage["module_type"] for stage in stages], ["Linear", "GELU", "Linear"])
                self.assertEqual([(stage["input_width"], stage["output_width"]) for stage in stages],
                                 [(input_width, head_width), (head_width, head_width), (head_width, 9)])
                described = {p["name"]: p for stage in stages for p in stage["parameters"]}
                actual = {name: p for name, p in model.named_parameters() if name.startswith("head.")}
                self.assertEqual(set(described), set(actual))
                for name, parameter in actual.items():
                    self.assertEqual(described[name]["shape"], list(parameter.shape))
                    self.assertEqual(described[name]["numel"], parameter.numel())
                    self.assertEqual(described[name]["dtype"], str(parameter.dtype))
                self.assertIn("weight[row, column]", head["connection_mapping"])
                self.assertIn("column j", head["connection_mapping"])
                mapping = head["output_mapping"]
                self.assertEqual([row["raw_index"] for row in mapping], list(range(9)))
                self.assertEqual([row["name"] for row in mapping], [*VECTOR_ORDER, "return_to_text"])
                self.assertEqual([row["returned_field"] for row in mapping],
                                 ["motors"] * 6 + ["stop_logits"] * 2 + ["return_logits"])
                self.assertEqual([row["field_index"] for row in mapping[:8]], [0, 1, 2, 3, 4, 5, 0, 1])
                self.assertEqual([row["transform"] for row in mapping], ["multiply_by_motor_scale"] * 6 + ["identity"] * 3)
                self.assertEqual([row["units"] for row in mapping], ["relative_radians"] * 6 + ["logit"] * 3)
                self.assertEqual([row["robot_command"] for row in mapping], [True] * 8 + [False])
                self.assertNotIn("field_index", mapping[8])

    def test_normal_service_reads_analysis_copy_isolation_and_head_edit_refusal(self):
        robot_dir = self.root / "robot"
        robot_dir.mkdir()
        result = self.decide(name="service-run", directory=robot_dir / "run")
        arrays = self.head_arrays(result)
        selected = arrays["head_activation"][0]
        path = selected["array_ref"]["path"]
        original_file = Path(path).read_bytes()
        robot = SimpleNamespace(directory=robot_dir.resolve(), blocked=False, counters={})
        manager = CandidateManager(self.observed, self.root / "candidates", "FULL")
        service = PilotService({"trial_mode": "FULL", "live_enabled": False, "cases": []},
                               self.observed, robot, manager, self.root / "service")
        response = service.request("architecture", "architecture")
        self.assertTrue(response["ok"], response)
        architecture = json.loads(Path(response["result"]["architecture_ref"]["path"]).read_bytes())
        self.assertIn("action_head", architecture)
        response = service.request("activation", "read_activation", {"name": path})
        self.assertTrue(response["ok"], response)
        copy_path = response["result"]["array_ref"]["path"]
        self.assertTrue(np.array_equal(np.load(copy_path), arrays["head_activation"][1]))
        code = f"a = load({path!r})\noriginal = a.copy()\na[...] = -999\nassert np.array_equal(load({path!r}), original)\nw = load('head.layers.0.weight')\nw[...] = 123\nprint('head reads are independent copies')"
        response = service.request("analysis", "analysis", {"code": code})
        self.assertTrue(response["ok"], response)
        self.assertIn("independent copies", response["result"]["stdout"])
        response = service.request("analysis-again", "analysis", {"code": "assert a[0] == -999\nassert 'original' in globals()"})
        self.assertTrue(response["ok"], response)
        self.assertEqual(Path(path).read_bytes(), original_file)
        response = service.request("forbidden-head-edit", "propose", {"id": "head-edit", "updates": [
            {"name": "head.layers.2.weight", "column": 0, "rows": [0], "deltas": [.5]}]})
        self.assertFalse(response["ok"])
        self.assertIn("internal-language", response["error"])
        self.assertEqual(manager.candidates, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
