"""The actual Run2 Qwen bridge and persistent editing service, with CPU fakes."""
from copy import deepcopy
from contextlib import chdir
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from test_benchmark_contract import HERE, RUN2, EXPECTED_IDS, official_source, runtime
from test_worker import FakeOfficialBackend
from tests.test_astra_reasoning_runner import RecordingProcessor, ScriptedBackbone, ScriptedActionHead, numerical
from tests.test_astra_loop_head_observation import FixtureLayer
from tests.test_reasoning_runtime import reasoning


class NativePathBackbone(ScriptedBackbone):
    """Register the tiny CPU trunk under actual PEFT ordinary-language paths."""
    def __init__(self, processor, outputs):
        super().__init__(processor, outputs)
        core = self.core
        del self.core
        self.base_model = nn.Module()
        self.base_model.model = core
        # The inherited fixture's generate/get_base_model use this plain Python
        # reference; only base_model is registered as a model child/alias path.
        object.__setattr__(self, "core", core)
        core.model.language_model.layers = nn.ModuleList([FixtureLayer(4) for _ in range(24)])
        core.config.text_config.max_position_embeddings = 300000


class NativeFixtureModel(nn.Module):
    def __init__(self, processor, outputs, rows):
        super().__init__()
        self.backbone = NativePathBackbone(processor, outputs)
        self.head = ScriptedActionHead(rows)
        self.marker_id = 7
        # This actual protected Parameter supplies the real denominator; there
        # is no test-only fraction or allowance override.
        self.embedding = nn.Embedding(50000, 1)


class InProcessClient:
    def __init__(self, worker):
        self.worker, self.calls, self.uncertain = worker, [], False

    def request(self, method, arguments=None):
        if self.uncertain:
            raise runtime("simulator_client").UnknownReply("An earlier fake reply is unknown")
        arguments = arguments or {}
        self.calls.append((method, deepcopy(arguments)))
        request_id = "cpu-" + str(len(self.calls))
        reply = self.worker.dispatch({"request_id": request_id, "method": method, "arguments": arguments})
        if not reply["ok"] and reply.get("error", {}).get("execution_may_be_unknown"):
            self.uncertain = True
        return runtime("simulator_client").checked_reply(reply, request_id)


class BridgeFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.tmp = tempfile.TemporaryDirectory(prefix="run2-qwen-edit-fixture-", dir=HERE)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.contract, self.bridge = runtime("benchmark_contract"), runtime("qwen_bridge")
        source = official_source()
        self.trials = self.contract.load_trials(source / "tasks/val_set.jsonl", source / "tasks/layouts/val_set_layouts.jsonl")
        self.backend = FakeOfficialBackend(self.contract)
        self.worker = runtime("isaac_worker").BenchmarkWorker(self.backend, self.root / "worker", self.trials)
        self.client = InProcessClient(self.worker)
        self.manuals = []
        for name in ("body.md", "primitives.md", "manual.json"):
            path = self.root / name
            path.write_text("Original CPU fixture manual: " + name, encoding="utf-8")
            self.manuals.append(self.contract.reference(path))
        process_guards = () if getattr(self, "allow_cpu_analysis_process", False) else ("subprocess.Popen", "subprocess.run")
        for target in ("socket.socket", *process_guards):
            guard = patch(target, side_effect=AssertionError("No network/process in Run2 Qwen/edit fixtures"))
            guard.start()
            self.addCleanup(guard.stop)
        self.models = []

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())
        for model in self.models:
            for name, module in model.named_modules():
                self.assertFalse(module._forward_hooks, name)
                self.assertFalse(module._forward_pre_hooks, name)
            for value in model.parameters():
                self.assertFalse(value.requires_grad)
                self.assertIsNone(value.grad)

    def make_runtime(self, outputs, rows):
        torch.manual_seed(204)
        processor = RecordingProcessor()
        model = NativeFixtureModel(processor, outputs, rows)
        self.models.append(model)
        result = self.bridge.runtime_class()(model, processor, {"checkpoint": {
            "path": "CPU_REASONING_B0", "manifest_sha256": "CPU_ORIGINAL_MANIFEST"}, "weight_only": True})
        result.edit_allowance = runtime("edit_allowance").EditAllowance.attach(
            model, result.identity["checkpoint"], self.root / ("allowance-" + str(len(self.models))))
        return result

    def trial(self, model_runtime, name="trial", trial_id=11):
        return self.bridge.run_trial(model_runtime, self.client, self.trials, trial_id, self.manuals,
                                     self.root / name, run_id=name)


class QwenBridgeTests(BridgeFixture):
    def test_real_reasoning_motor_reasoning_flow_has_fresh_views_no_score_leak_and_no_run1_token_cap(self):
        legacy_manual = "CPU original manual: a historical challenge permits only three joints and 0.05 radians per action."
        manual_path = Path(self.manuals[0]["path"])
        manual_path.write_text(legacy_manual, encoding="utf-8")
        self.manuals[0] = self.contract.reference(manual_path)
        model_runtime = self.make_runtime([reasoning("First inspect and move, then continue numerically."), reasoning("The observed motions are enough; stop.")],
            [numerical([.35, 0, 0, 0, 0, 0], returned=-1), numerical([0, 0, .6, 0, 0, 0], returned=1), numerical(stops=(-1, 1))])
        result = self.trial(model_runtime)
        self.assertEqual((result["end_source"], result["decisions"], result["movement_dispatches"]), ("qwen_stop", 3, 2))
        self.assertFalse(result["final_answer_generated"])
        self.assertFalse(result["limits_inherited_from_run1"])
        self.assertEqual(len(model_runtime.model.backbone.generations), 2)
        self.assertGreater(model_runtime.model.backbone.generations[0]["options"]["max_new_tokens"], 20480)
        self.assertEqual(model_runtime.session.context_limit, 300000)
        self.assertEqual(model_runtime.session.context_limit_source, "model.max_position_embeddings")
        system = "\n".join(item["text"] for item in model_runtime.processor.calls[0]["messages"][0]["content"])
        self.assertIn(legacy_manual, system)
        self.assertTrue(system.endswith(self.bridge.RUN2_MOVEMENT_RULE))
        self.assertGreater(system.index(self.bridge.RUN2_MOVEMENT_RULE), system.index(legacy_manual))
        for phrase in ("any or all six", "current measured joint ranges", "speed", "timing", "historical"):
            self.assertIn(phrase, self.bridge.RUN2_MOVEMENT_RULE)
        self.assertEqual(manual_path.read_text(encoding="utf-8"), legacy_manual)
        steps = [call[1] for call in self.backend.calls if call[0] == "step_absolute"]
        self.assertAlmostEqual(steps[0][0], .85, places=6)
        self.assertAlmostEqual(steps[1][2], .2, places=6)
        decisions = [json.loads(path.read_bytes()) for path in sorted((self.root / "trial").glob("decision-*/decision.json"))]
        self.assertEqual([row["mode"] for row in decisions], ["reasoning", "motor", "reasoning"])
        self.assertEqual(decisions[1]["generated_token_ids"], [])
        final_input = json.loads(Path(decisions[-1]["input_ref"]["path"]).read_bytes())
        self.assertEqual(len(final_input["provenance"]["images"]), 6)
        self.assertNotIn("SECRET", json.dumps(final_input["messages"]))
        self.assertNotIn("objects_in_bin", json.dumps(final_input["messages"]))
        self.assertNotIn("evaluator", json.dumps(final_input["messages"]))
        self.assertTrue(all("inputs" in Path(item["image"]).parts and Path(item["image"]).is_file()
                            for message in final_input["messages"] for item in message["content"] if item["type"] == "image"))

    def test_official_terminal_ends_before_qwen_stop_and_keeps_cached_score_separate(self):
        model_runtime = self.make_runtime([reasoning("Move using the measured pose.")],
                                          [numerical([.01, 0, 0, 0, 0, 0], returned=-1)])
        self.backend.terminal = True
        result = self.trial(model_runtime, "official-terminal", 57)
        self.assertEqual(result["end_source"], "official_evaluator")
        self.assertEqual(result["decisions"], 1)
        self.assertTrue(result["evaluator"]["official_success"])
        self.assertEqual(result["evaluator"]["objects_in_bin"], 4)
        self.assertEqual(result["last_available_observation"]["frame_timing"], "pre_terminal_step")
        self.assertEqual([method for method, _ in self.client.calls], ["reset", "step_absolute"])

    def test_false_return_stop_turn_and_rejected_native_move_continue_without_inventing_words(self):
        model_runtime = self.make_runtime([reasoning("Refresh once, then use the actual views.")],
            [numerical(stops=(1, -1), returned=-1), numerical([3., 0, 0, 0, 0, 0], returned=-1),
             numerical(stops=(-1, 1), returned=-1)])
        result = self.trial(model_runtime, "rejected-continuation", 59)
        self.assertEqual(result["end_source"], "qwen_stop")
        self.assertEqual(result["movement_dispatches"], 0)
        self.assertEqual(len(model_runtime.model.backbone.generations), 1)
        self.assertEqual([method for method, _ in self.client.calls], ["reset", "observe", "observe", "stop_snapshot"])
        decisions = [json.loads(path.read_bytes()) for path in sorted((self.root / "rejected-continuation").glob("decision-*/decision.json"))]
        self.assertEqual([row["mode"] for row in decisions], ["reasoning", "motor", "motor"])
        saved = json.loads(Path(decisions[-1]["input_ref"]["path"]).read_bytes())
        self.assertIn("local_proposal_rejection", json.dumps(saved["messages"]))
        self.assertIn("outside the measured USD joint limits", json.dumps(saved["messages"]))
        self.assertNotIn("SECRET", json.dumps(saved["messages"]))

    def test_rollout_refuses_unbound_approved_allowance_before_reset_or_model_decision(self):
        model_runtime = self.make_runtime([reasoning("Unused.")], [numerical(stops=(-1, 1))])
        del model_runtime.edit_allowance
        with self.assertRaisesRegex(ValueError, "Attach the approved"):
            self.trial(model_runtime, "unbound")
        self.assertEqual(self.client.calls, [])
        self.assertEqual(model_runtime.model.backbone.generations, [])

    def test_five_actual_malformed_model_failures_keep_failure_and_real_score_then_can_seal(self):
        model_runtime = self.make_runtime(["Missing reasoning close<|robot_action|>" for _ in EXPECTED_IDS], [])
        refs = []
        for trial in EXPECTED_IDS:
            result = self.trial(model_runtime, "malformed-" + str(trial), trial)
            refs.append(result["result_ref"])
            self.assertEqual(result["end_source"], "model_no_action")
            self.assertEqual(result["model_stop_reason"], "invalid_reasoning_format")
            self.assertEqual(result["movement_dispatches"], 0)
            self.assertFalse(result["final_answer_generated"])
            self.assertFalse(result["evaluator"]["official_success"])
            self.assertEqual(result["evaluator"]["objects_in_bin"], 4)
            self.assertEqual(result["evaluator"]["score_source"], "current_official_diagnostics")
            self.assertEqual(result["evaluator"]["model_stop_reason"], "invalid_reasoning_format")
            decision = json.loads(Path(result["decision_refs"][0]["path"]).read_bytes())
            self.assertEqual(decision["stop_reason"], "invalid_reasoning_format")
            self.assertIsNone(decision["raw_head"])
            self.assertTrue((self.root / ("malformed-" + str(trial)) / "decision-000001/failure-scoring-reply.json").is_file())
        self.assertEqual([name for name, _ in self.client.calls], [name for _ in EXPECTED_IDS for name in ("reset", "stop_snapshot")])
        self.assertFalse(any(call[0] == "step_absolute" for call in self.backend.calls))
        self.assertEqual(model_runtime.model.head.layers[2].calls, 0)
        analysis = self.root / "known-failures-analysis.md"
        analysis.write_text("CPU fixture: all five recorded model outputs failed their required format. No layer activity "
            "replay occurred for these invalid outputs. The software permits recording this uncertainty; this fixture "
            "makes no claim that these records justify a real model intervention. Select layers 0 and 1 for gate testing.", encoding="utf-8")
        sealed = model_runtime.edit_allowance.seal_layers([0, 1], refs, self.contract.reference(analysis))
        self.assertEqual(sealed["selected_layer_indices"], [0, 1])

    def test_actual_eos_failure_gets_known_score_without_a_head_call_or_extra_step(self):
        model_runtime = self.make_runtime(["Stopped before action<|im_end|>"], [])
        model_runtime.base.generation_config.eos_token_id = 11
        result = self.trial(model_runtime, "eos-failure")
        self.assertEqual((result["end_source"], result["model_stop_reason"]), ("model_no_action", "eos"))
        self.assertEqual(result["evaluator"]["model_stop_reason"], "eos")
        self.assertFalse(result["evaluator"]["official_success"])
        self.assertEqual([method for method, _ in self.client.calls], ["reset", "stop_snapshot"])
        self.assertEqual(model_runtime.model.head.layers[2].calls, 0)

    def test_unknown_movement_delivery_cannot_make_a_clean_scored_baseline_or_followup_snapshot(self):
        model_runtime = self.make_runtime([reasoning("Move once before the outcome is lost.")], [numerical([.01, 0, 0, 0, 0, 0])])
        self.backend.step_failure = True
        with self.assertRaises(runtime("simulator_client").UnknownReply):
            self.trial(model_runtime, "unknown-delivery")
        self.assertTrue(self.client.uncertain)
        self.assertEqual([method for method, _ in self.client.calls], ["reset", "step_absolute"])
        self.assertFalse((self.root / "unknown-delivery/result.json").exists())
        interruption = json.loads((self.root / "unknown-delivery/interrupted.json").read_bytes())
        self.assertFalse(interruption["automatic_command_replay"])
        self.assertEqual(len([call for call in self.backend.calls if call[0] == "step_absolute"]), 1)


class PersistentEditRunnerTests(BridgeFixture):
    def service(self, model_runtime):
        return runtime("edit_runner").EditRunner(model_runtime, self.client, self.trials, self.manuals, self.root / "edit-runner")

    def dispatch(self, service, request_id, method, arguments=None):
        return service.dispatch({"request_id": request_id, "method": method, "arguments": arguments or {}})

    def candidate(self, model_runtime, value, name=None, filename="candidate.pt"):
        name = name or model_runtime.architecture()["layers"][0]["mlp_outgoing_parameter"]
        path = self.root / filename
        torch.save(value, path)
        return {"name": name, "tensor_ref": self.contract.reference(path)}

    def run_and_join(self, service, request_id, run_id, trial_id=11):
        response = self.dispatch(service, request_id, "run_trial", {"run_id": run_id, "trial_id": trial_id})
        self.assertTrue(response["ok"], response)
        service.trial_thread.join()
        status = self.dispatch(service, request_id + "-status", "status")["result"]
        self.assertIsNone(status["active_trial"])
        self.assertTrue(status["last_trial"]["ok"], status)
        return response, status

    def test_same_persistent_model_runs_baseline_edit_and_restored_version_with_saved_snapshots(self):
        model_runtime = self.make_runtime([reasoning("Original diagnostic trial " + str(trial) + " stop.") for trial in EXPECTED_IDS]
            + [reasoning("Edited stop."), reasoning("Restored stop.")]
            + [reasoning("Remaining task or final comparison stop.") for _ in range(9)],
            [numerical(stops=(-1, 1)) for _ in range(16)])
        service = self.service(model_runtime)
        same_model = model_runtime.model
        pointers = {name: value.data_ptr() for name, value in same_model.named_parameters()}
        baseline_refs, baseline_response = [], None
        for trial in EXPECTED_IDS:
            response, status = self.run_and_join(service, "baseline-" + str(trial) + "-run", "baseline-" + str(trial), trial_id=trial)
            baseline_refs.append(status["last_trial"]["result"]["result_ref"])
            self.assertFalse(status["edit_allowance"]["editing_enabled"])
            self.assertEqual(status["edit_allowance"]["current_changed_scalars"], 0)
            captured = self.dispatch(service, "baseline-signals-" + str(trial), "read_activations", {
                "run_id": "baseline-" + str(trial), "decision_id": "decision-000001"})
            self.assertTrue(captured["ok"], captured)
            arrays = captured["result"]["activations"]
            self.assertEqual({item["layer"] for item in arrays if item["kind"] == "layer_output"}, set(range(24)))
            for item in arrays:
                ref = item["array_ref"]
                self.assertEqual(self.contract.digest(ref["path"]), ref["sha256"])
                values = np.load(ref["path"], allow_pickle=False)
                self.assertTrue(np.isfinite(values).all())
            if trial == 11:
                baseline_response = response
        self.assertFalse(self.dispatch(service, "cannot-prepare-before-seal", "prepare_candidate", {"candidate_id": "locked", "tensors": []})["ok"])
        analysis = self.root / "actual-five-analysis.md"
        analysis.write_text("CPU software fixture: compared all five original diagnostic records and their captured layer signals. "
            "All are early-stop failures; no statistical or causal conclusion is claimed. Select actual layers 0 and 1 solely "
            "to verify the shared immutable gate; weak evidence remains explicit.\n", encoding="utf-8")
        seal_arguments = {"layer_indices": [0, 1], "baseline_result_refs": baseline_refs, "analysis_ref": self.contract.reference(analysis)}
        sealed = self.dispatch(service, "seal-pair", "seal_layers", seal_arguments)
        self.assertTrue(sealed["ok"], sealed)
        self.assertEqual(sealed["result"]["edit_allowance"]["selected_layer_indices"], [0, 1])
        self.assertTrue(sealed["result"]["edit_allowance"]["editing_enabled"])
        self.assertEqual(self.dispatch(service, "seal-pair", "seal_layers", seal_arguments), sealed)
        self.assertFalse(self.dispatch(service, "cannot-reseal", "seal_layers", {**seal_arguments, "layer_indices": [2, 3]})["ok"])
        original = self.dispatch(service, "save-B0", "save_snapshot")["result"]["manifest_ref"]
        name = model_runtime.architecture()["layers"][0]["mlp_outgoing_parameter"]
        exported = self.dispatch(service, "export", "export_weights", {"names": [name]})
        self.assertTrue(exported["ok"], exported)
        value = torch.load(exported["result"]["weights"][0]["tensor_ref"]["path"], map_location="cpu", weights_only=True)
        original_value = value.clone()
        value[0, 0] += .125
        prepared = self.dispatch(service, "prepare", "prepare_candidate", {"candidate_id": "one-scalar", "tensors": [self.candidate(model_runtime, value)]})
        self.assertTrue(prepared["ok"], prepared)
        self.assertEqual(prepared["result"]["receipt"]["current_changed_scalars"], 1)
        self.assertTrue(torch.equal(dict(same_model.named_parameters())[name].detach().cpu(), original_value))
        applied = self.dispatch(service, "apply", "apply_candidate", {"candidate_id": "one-scalar", "version_id": "edited"})
        self.assertTrue(applied["ok"], applied)
        self.assertEqual(applied["result"]["edit_allowance"]["current_changed_scalars"], 1)
        self.run_and_join(service, "edited-run", "edited")
        restored = self.dispatch(service, "restore", "restore_version", {"manifest_ref": original, "version_id": "restored"})
        self.assertTrue(restored["ok"], restored)
        self.assertEqual(restored["result"]["edit_allowance"]["current_changed_scalars"], 0)
        self.run_and_join(service, "restored-run", "restored")
        self.assertIs(model_runtime.model, same_model)
        self.assertEqual({name: value.data_ptr() for name, value in same_model.named_parameters()}, pointers)
        self.assertTrue(torch.equal(dict(same_model.named_parameters())[name].detach().cpu(), original_value))
        resets_before = len([call for call in self.backend.calls if call[0] == "reset"])
        self.assertEqual(self.dispatch(service, "baseline-11-run", "run_trial", {"run_id": "baseline-11", "trial_id": 11}), baseline_response)
        self.assertEqual(len([call for call in self.backend.calls if call[0] == "reset"]), resets_before)
        activations = self.dispatch(service, "signals", "read_activations", {"run_id": "restored", "decision_id": "decision-000001"})
        self.assertTrue(activations["ok"], activations)
        self.assertTrue(activations["result"]["activations"])
        self.assertEqual(activations["result"]["version_id"], "restored")
        self.assertFalse(self.dispatch(service, "cannot-finish-early", "finish")["ok"])
        for trial in EXPECTED_IDS:
            if trial != 11:
                self.run_and_join(service, "task-" + str(trial), "task-" + str(trial), trial_id=trial)
            handoff = self.dispatch(service, "handoff-" + str(trial), "finish_task", {
                "trial_id": trial, "explanation": "CPU fixture recorded the selected restored version and uncertainty."})
            self.assertTrue(handoff["ok"], handoff)
            self.assertFalse(service.closed)
            self.assertIs(model_runtime.model, same_model)
        for trial in EXPECTED_IDS:
            self.run_and_join(service, "final-" + str(trial), "final-" + str(trial), trial_id=trial)
        finished = self.dispatch(service, "finish", "finish")
        self.assertTrue(finished["ok"], finished)
        self.assertTrue(finished["result"]["finished"])
        self.assertFalse(self.dispatch(service, "after-finish", "apply_candidate", {"candidate_id": "one-scalar", "version_id": "forbidden"})["ok"])
        self.assertTrue(self.dispatch(service, "close", "close")["ok"])
        self.assertFalse(any(call[0] == "close" for call in self.backend.calls), "Closing Qwen's runner must preserve Root's simulator")

    def test_oversize_typed_candidate_fails_before_model_change_and_arbitrary_exec_is_unavailable(self):
        model_runtime = self.make_runtime([reasoning("Original diagnostic stop.") for _ in EXPECTED_IDS],
            [numerical(stops=(-1, 1)) for _ in EXPECTED_IDS])
        service = self.service(model_runtime)
        refs = []
        for trial in EXPECTED_IDS:
            _, status = self.run_and_join(service, "original-" + str(trial), "original-" + str(trial), trial_id=trial)
            refs.append(status["last_trial"]["result"]["result_ref"])
        analysis = self.root / "oversize-fixture-analysis.md"
        analysis.write_text("Disposable fixture selection with uncertainty; actual layers 0 and 1.", encoding="utf-8")
        self.assertTrue(self.dispatch(service, "seal", "seal_layers", {"layer_indices": [0, 1],
            "baseline_result_refs": refs, "analysis_ref": self.contract.reference(analysis)})["ok"])
        name = model_runtime.architecture()["layers"][0]["mlp_outgoing_parameter"]
        original = dict(model_runtime.model.named_parameters())[name].detach().cpu().clone()
        oversized = original + .25
        self.assertGreater(oversized.numel(), model_runtime.edit_allowance.maximum_changed_scalars)
        response = self.dispatch(service, "oversize", "prepare_candidate", {"candidate_id": "oversize", "tensors": [self.candidate(model_runtime, oversized)]})
        self.assertFalse(response["ok"])
        self.assertTrue(torch.equal(dict(model_runtime.model.named_parameters())[name].detach().cpu(), original))
        self.assertEqual(model_runtime.edit_allowance.audit_current()["current_changed_scalars"], 0)
        self.assertFalse(self.dispatch(service, "exec", "unrestricted_exec", {"code": "raise RuntimeError('must never execute')"})["ok"])

    def test_active_trial_allows_only_status_or_correct_cancellation_and_never_mutates_weights(self):
        model_runtime = self.make_runtime([reasoning("Pause this CPU reasoning before its action.")], [numerical([.01, 0, 0, 0, 0, 0])])
        service = self.service(model_runtime)
        entered, release = threading.Event(), threading.Event()
        def pause(count):
            if count == 1:
                entered.set()
                release.wait()
        model_runtime.model.backbone.after_token = pause
        response = self.dispatch(service, "run", "run_trial", {"run_id": "active", "trial_id": 11})
        self.assertTrue(response["ok"], response)
        entered.wait()
        try:
            self.assertTrue(self.dispatch(service, "status-active", "status")["ok"])
            self.assertFalse(self.dispatch(service, "mutation-active", "prepare_candidate", {"candidate_id": "bad", "tensors": []})["ok"])
            self.assertFalse(self.dispatch(service, "seal-active", "seal_layers", {"layer_indices": [0, 1], "baseline_result_refs": [], "analysis_ref": {}})["ok"])
            self.assertFalse(self.dispatch(service, "cancel-wrong", "cancel_trial", {"run_id": "other"})["ok"])
            self.assertTrue(self.dispatch(service, "cancel", "cancel_trial", {"run_id": "active"})["ok"])
        finally:
            release.set()
            service.trial_thread.join()
        status = self.dispatch(service, "status-ended", "status")["result"]
        self.assertEqual(status["last_trial"]["result"]["end_source"], "cancelled")
        self.assertEqual(status["counts"]["11"]["model_tests"], 1)
        self.assertEqual(status["baseline_result_refs"], [])
        self.assertEqual(model_runtime.edit_allowance.audit_current()["current_changed_scalars"], 0)
        self.assertEqual([call for call in self.backend.calls if call[0] == "step_absolute"], [])
        self.assertFalse(any(method == "stop_snapshot" for method, _ in self.client.calls), "Cancellation cannot create a clean scoring snapshot")

    def test_failed_mutating_reset_blocks_next_trial_without_any_automatic_retry(self):
        model_runtime = self.make_runtime([reasoning("Must never generate after failed reset.")], [numerical(stops=(-1, 1))])
        service = self.service(model_runtime)
        original_reset = self.backend.reset
        def reset_then_error(trial):
            original_reset(trial)
            self.backend.state["joints"][0]["position"] = -1.7
            raise ConnectionError("Fixture reset mutated official state then failed")
        self.backend.reset = reset_then_error
        first = self.dispatch(service, "first", "run_trial", {"run_id": "failed-reset", "trial_id": 11})
        self.assertTrue(first["ok"], first)
        service.trial_thread.join()
        status = self.dispatch(service, "status", "status")["result"]
        self.assertFalse(status["last_trial"]["ok"])
        self.assertEqual(status["counts"]["11"]["model_tests"], 1)
        self.assertTrue(status["simulator_state_unknown"])
        self.assertTrue(self.client.uncertain)
        self.assertFalse(self.dispatch(service, "next", "run_trial", {"run_id": "cannot-retry", "trial_id": 11})["ok"])
        self.assertEqual(len([call for call in self.backend.calls if call[0] == "reset"]), 1)
        self.assertEqual(model_runtime.model.backbone.generations, [])
        self.assertTrue((service.directory / "trial-completions/failed-reset.json").is_file())

    def test_persistent_entrypoint_resolves_delivered_checkpoint_against_project_root_not_cwd(self):
        model_runtime = self.make_runtime([reasoning("Unused.")], [numerical(stops=(-1, 1))])
        fresh_runtime = self.make_runtime([reasoning("Unused after restart.")], [numerical(stops=(-1, 1))])
        module = runtime("edit_runner")
        project = self.root / "project"
        project.mkdir()
        unrelated = self.root / "unrelated-cwd"
        unrelated.mkdir()
        delivery = project / "delivery/new-model"
        delivery.mkdir(parents=True)
        delivered = self.contract.write_record(delivery / "manifest.json", {"fixture": "original CPU model"})
        policy = deepcopy(json.loads((RUN2 / "config/run2.json").read_bytes())["edit_allowance"])
        policy["store"] = str(self.root / "entrypoint-allowance")
        source = official_source()
        config = {"schema_version": 1, "project_root": str(project), "selected_trial_ids": list(EXPECTED_IDS),
            "checkpoint": {"path": "delivery/new-model", "manifest_sha256": delivered["sha256"]},
            "manual_refs": self.manuals, "edit_allowance": policy, "inference": None,
            "experiment_limits": {"python_executions": 300, "model_tests": 50, "wall_seconds": 3600},
            "output_directory": str(self.root / "entrypoint-output"),
            "benchmark": {"commit": self.contract.COMMIT, "repository_root": str(source), "assets_root": str(source / "assets"),
                          "episodes_jsonl": str(source / "tasks/val_set.jsonl"),
                          "layouts_jsonl": str(source / "tasks/layouts/val_set_layouts.jsonl")}}
        config_ref = self.contract.write_record(self.root / "entrypoint-config.json", config)
        session = self.root / "existing-simulator"
        worker_records = session / "worker-records"
        worker_records.mkdir(parents=True)
        ready = self.contract.write_record(session / "ready.json", {"protocol": "run2-mailbox-v1", "session_id": "cpu-fixture",
            "pid": 1, "worker_records": str(worker_records.resolve()),
            "info": {"benchmark_commit": self.contract.COMMIT, "trials": list(EXPECTED_IDS)}})
        self.client.directory = session
        self.client.ready = json.loads(Path(ready["path"]).read_bytes())
        loader_calls, served = [], []

        def fake_loader(path, manifest_sha256, *, device):
            loader_calls.append((Path(path), manifest_sha256, device))
            fixture = (model_runtime, fresh_runtime)[len(loader_calls) - 1]
            identity = {**fixture.identity, "checkpoint": {"path": str(path), "manifest_sha256": manifest_sha256}}
            return fixture.model, fixture.processor, identity

        def fixture_trial(*args, run_id, **kwargs):
            return {"trial_id": 11, "run_id": run_id, "end_source": "operator_stopped"}

        def fake_serve(runner, directory, *, resume=False):
            served.append((runner, resume))
            arguments = {"run_id": "before-clean-close", "trial_id": 11}
            if not resume:
                runner.trial_fn = fixture_trial
                admission = self.dispatch(runner, "original-attempt", "run_trial", arguments)
                self.assertTrue(admission["ok"], admission)
                runner.trial_thread.join(20)
                self.assertFalse(runner.trial_thread.is_alive())
                self.assertTrue(self.dispatch(runner, "clean-close", "close")["ok"])
            else:
                status = self.dispatch(runner, "resumed-status", "status")["result"]
                self.assertFalse(status["closed"])
                self.assertEqual(status["counts"]["11"]["model_tests"], 1)
                self.assertEqual(status["last_trial"]["result"]["run_id"], arguments["run_id"])
                self.assertEqual(self.dispatch(runner, "original-attempt", "run_trial", arguments),
                                 self.dispatch(served[0][0], "original-attempt", "run_trial", arguments))

        class AttachedExistingClient:
            def __enter__(inner):
                return self.client
            def __exit__(inner, *args):
                pass

        common_args = ["serve", "--config", config_ref["path"], "--session-directory", str(session), "--runner-directory"]
        runner_directory = str(self.root / "entrypoint")
        with patch.object(module, "load_checkpoint", side_effect=fake_loader), \
             patch.object(module, "MailboxClient", return_value=AttachedExistingClient()), \
             patch.object(module, "serve_runner", side_effect=fake_serve), \
             chdir(unrelated):
            result = module.main([*common_args, runner_directory])
            with self.assertRaisesRegex(ValueError, "already belongs|cannot refill"):
                module.main([*common_args, str(self.root / "entrypoint-second")])
            restarted = module.main([*common_args, runner_directory, "--resume"])
        self.assertEqual(result, 0)
        self.assertEqual(restarted, 0)
        self.assertEqual(loader_calls, [(delivery.resolve(), delivered["sha256"], "cuda:0")] * 2)
        self.assertEqual([resume for _, resume in served], [False, True])
        self.assertIs(served[0][0].runtime.model, model_runtime.model)
        self.assertIs(served[1][0].runtime.model, fresh_runtime.model)
        self.assertEqual(self.client.calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
