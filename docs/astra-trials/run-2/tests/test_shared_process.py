"""Shared-batch call accounting, handoffs and copied CPU analysis checks."""
from copy import deepcopy
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_benchmark_contract import EXPECTED_IDS, runtime
from test_qwen_edit_runner import BridgeFixture
from layer_selection_fixtures import write_baselines
from tests.test_astra_reasoning_runner import numerical
from tests.test_reasoning_runtime import reasoning


APPROVED = {"python_executions": 300, "model_tests": 50, "wall_seconds": 3600}


class FakeClock:
    def __init__(self):
        self.value = 10.

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class BatchFixture(BridgeFixture):
    # Only the explicitly requested fresh CPU analysis subprocess is allowed.
    # BridgeFixture still blocks sockets. No test starts a service or model.
    allow_cpu_analysis_process = True

    def setUp(self):
        super().setUp()
        self.clock = FakeClock()
        self.request_number = 0

    def request(self, service, method, arguments=None, request_id=None):
        self.request_number += 1
        return service.dispatch({"request_id": request_id or "case-" + str(self.request_number),
            "method": method, "arguments": arguments or {}})

    def status(self, service):
        reply = self.request(service, "status")
        self.assertTrue(reply["ok"], reply)
        return reply["result"]

    def start(self, service, trial_id, name):
        reply = self.request(service, "run_trial", {"trial_id": trial_id, "run_id": name}, request_id=name)
        self.assertTrue(reply["ok"], reply)
        service.trial_thread.join()
        return reply, self.status(service)

    def service(self, *, actual=False, outputs=None, rows=None, trial_fn=None):
        model_runtime = self.make_runtime(outputs or [reasoning("CPU original stop.")], rows or [numerical(stops=(-1, 1))])
        templates, _ = write_baselines(model_runtime.edit_allowance, self.root / "explicit-scored-templates")
        records = {row["trial_id"]: row for row in [json.loads(Path(ref["path"]).read_bytes()) for ref in templates]}
        def scored_fixture(runtime, client, trials, trial_id, manual_refs, directory, *, run_id, **kwargs):
            result = deepcopy(records[trial_id])
            result.update(run_id=run_id, version_id=runtime.version_id,
                starting_edit_allowance_audit=runtime.edit_allowance.audit_current(),
                ending_edit_allowance_audit=runtime.edit_allowance.audit_current())
            result["result_ref"] = self.contract.write_record(Path(directory) / "result.json", result)
            return result
        runner = runtime("edit_runner").EditRunner(model_runtime, self.client, self.trials, self.manuals,
            self.root / "batch", experiment_limits=deepcopy(APPROVED), clock=self.clock,
            trial_fn=trial_fn or (None if actual else scored_fixture))
        return model_runtime, runner

    def originals(self, service):
        for trial in EXPECTED_IDS:
            _, status = self.start(service, trial, "original-" + str(trial))
            self.assertTrue(status["last_trial"]["ok"], status)
        return self.status(service)

    def seal(self, service):
        status = self.originals(service)
        analysis = self.root / "manual-activity-review.md"
        analysis.write_text("Disposable CPU accounting fixture. Five original records were reviewed. "
            "Selecting actual blocks 0 and 1 tests workflow only; no causal or real-model claim.", encoding="utf-8")
        sealed = self.request(service, "seal_layers", {"layer_indices": [0, 1],
            "baseline_result_refs": status["baseline_result_refs"], "analysis_ref": self.contract.reference(analysis)})
        self.assertTrue(sealed["ok"], sealed)
        return self.status(service)

    def candidate(self, name, value):
        path = self.root / "candidate.pt"
        torch.save(value, path)
        return {"name": name, "tensor_ref": self.contract.reference(path)}


class SharedBatchTests(BatchFixture):
    def test_five_original_trials_charge_each_own_model_allowance_before_investigation(self):
        _, service = self.service()
        initial = self.status(service)
        self.assertEqual(initial["phase"], "baselines")
        self.assertEqual(initial["limits"], APPROVED)
        self.assertTrue(all(value == {"python_executions": 0, "model_tests": 0} for value in initial["counts"].values()))
        for index, trial in enumerate(EXPECTED_IDS):
            response, status = self.start(service, trial, "original-" + str(trial))
            again = self.request(service, "run_trial", {"trial_id": trial, "run_id": "original-" + str(trial)}, request_id="original-" + str(trial))
            self.assertEqual(again, response)
            for other in EXPECTED_IDS:
                self.assertEqual(status["counts"][str(other)], {"python_executions": 0,
                    "model_tests": int(other in EXPECTED_IDS[:index + 1])})
            self.assertEqual(len(status["baseline_result_refs"]), index + 1)
        status = self.status(service)
        self.assertEqual(status["phase"], "investigation")
        self.assertEqual(status["assigned_task_id"], 11)
        self.assertFalse(status["edit_allowance"]["editing_enabled"])

    def test_known_failed_or_interrupted_trial_is_charged_before_work_and_duplicate_does_not_repeat(self):
        seen = []
        holder = {}
        def failed(*args, **kwargs):
            seen.append(holder["service"].counts["11"]["model_tests"])
            raise KeyboardInterrupt("Disposable trial interrupted after admission")
        _, service = self.service(trial_fn=failed)
        holder["service"] = service
        response, status = self.start(service, 11, "failed-once")
        self.assertEqual(seen, [1])
        self.assertFalse(status["last_trial"]["ok"])
        self.assertEqual(status["counts"]["11"]["model_tests"], 1)
        self.assertEqual(status["baseline_result_refs"], [])
        self.assertEqual(self.request(service, "run_trial", {"trial_id": 11, "run_id": "failed-once"}, request_id="failed-once"), response)
        self.assertEqual(seen, [1])
        original_thread = service.trial_thread
        reused = self.request(service, "run_trial", {"trial_id": 11, "run_id": "failed-once"}, request_id="different-request-same-run")
        self.assertFalse(reused["ok"], reused)
        self.assertIs(service.trial_thread, original_thread)
        self.assertEqual(seen, [1])
        self.assertEqual(self.status(service)["counts"]["11"]["model_tests"], 1)
        self.assertEqual(len(list((service.directory / "trial-completions").glob("*.json"))), 1)

    def test_retention_calls_charge_current_task_and_exact_fiftieth_call_cannot_refill_at_handoff(self):
        _, service = self.service()
        self.seal(service)
        # Preserve the approved limit; put the real counter one call below it.
        service.counts["11"]["model_tests"] = 49
        response, status = self.start(service, 57, "retention-fiftieth")
        self.assertEqual(status["counts"]["11"]["model_tests"], 50)
        self.assertEqual(status["counts"]["57"]["model_tests"], 1)
        self.assertEqual(self.request(service, "run_trial", {"trial_id": 57, "run_id": "retention-fiftieth"}, request_id="retention-fiftieth"), response)
        self.assertFalse(self.request(service, "run_trial", {"trial_id": 11, "run_id": "fifty-first"})["ok"])
        ended = self.request(service, "finish_task", {"trial_id": 11, "explanation": "Recorded fixture outcome and retained selected version."}, request_id="handoff-once")
        self.assertTrue(ended["ok"], ended)
        status = self.status(service)
        self.assertEqual(status["assigned_task_id"], 12)
        self.assertEqual(status["counts"]["11"]["model_tests"], 50)
        self.assertEqual(status["counts"]["12"]["model_tests"], 1)
        self.assertFalse(service.closed)
        self.assertEqual(self.request(service, "finish_task", {"trial_id": 11, "explanation": "Recorded fixture outcome and retained selected version."}, request_id="handoff-once"), ended)
        self.assertEqual(len(self.status(service)["task_handoffs"]), 1)

    def test_handoffs_preserve_same_model_pair_current_edit_and_final_comparisons_use_remaining_102_calls(self):
        model_runtime, service = self.service()
        self.seal(service)
        original_model = model_runtime.model
        pointers = {name: value.data_ptr() for name, value in original_model.named_parameters()}
        name = model_runtime.architecture()["layers"][0]["mlp_outgoing_parameter"]
        value = dict(original_model.named_parameters())[name].detach().cpu().clone()
        value.reshape(-1)[0] += .125
        prepared = self.request(service, "prepare_candidate", {"candidate_id": "carry-one", "tensors": [self.candidate(name, value)]})
        self.assertTrue(prepared["ok"], prepared)
        self.assertTrue(self.request(service, "apply_candidate", {"candidate_id": "carry-one", "version_id": "carry-one"})["ok"])
        pair_ref = self.status(service)["edit_allowance"]["layer_selection_ref"]
        for trial in EXPECTED_IDS:
            _, status = self.start(service, trial, "correction-" + str(trial))
            self.assertEqual(status["assigned_task_id"], trial)
            handed = self.request(service, "finish_task", {"trial_id": trial, "explanation": "Fixture task complete with recorded uncertainty."})
            self.assertTrue(handed["ok"], handed)
            self.assertIs(model_runtime.model, original_model)
            self.assertEqual(model_runtime.version_id, "carry-one")
            audit = model_runtime.edit_allowance.audit_current()
            self.assertEqual(audit["current_changed_scalars"], 1)
            self.assertEqual(audit["layer_selection_ref"], pair_ref)
        status = self.status(service)
        self.assertEqual(status["phase"], "final_comparison")
        self.assertEqual(status["assigned_task_id"], 102)
        self.assertEqual(len(status["task_handoffs"]), 5)
        self.assertFalse(self.request(service, "prepare_candidate", {"candidate_id": "too-late", "tensors": []})["ok"])
        service.counts["102"]["model_tests"] = 45
        for trial in EXPECTED_IDS:
            self.start(service, trial, "final-" + str(trial))
        self.assertEqual(self.status(service)["counts"]["102"]["model_tests"], 50)
        self.assertFalse(self.request(service, "run_trial", {"trial_id": 11, "run_id": "no-extra-final-budget"})["ok"])
        finished = self.request(service, "finish")
        self.assertTrue(finished["ok"], finished)
        self.assertEqual(self.status(service)["phase"], "finished")
        self.assertFalse(service.closed)
        self.assertEqual({name: value.data_ptr() for name, value in original_model.named_parameters()}, pointers)

    def test_real_cpu_analysis_retains_full_output_and_emits_candidate_through_same_guard(self):
        model_runtime, service = self.service()
        status = self.originals(service)
        name = model_runtime.architecture()["layers"][0]["mlp_outgoing_parameter"]
        original = dict(model_runtime.model.named_parameters())[name].detach().cpu().clone()
        signal = self.root / "original-signal.npy"
        np.save(signal, np.array([2., 4., 8.], dtype=np.float32), allow_pickle=False)
        signal_hash = self.contract.digest(signal)
        arguments_inputs = [{"name": "signal", "tensor_ref": self.contract.reference(signal)}]
        code = ("print('FULL_OUTPUT_START' + 'x' * 100003 + 'FULL_OUTPUT_END')\n"
            "assert 'model' not in globals()\n"
            "signal = load('signal')\nsignal[0] = -900\n"
            "value = load_original(" + repr(name) + ")\nvalue.reshape(-1)[0] += 0.125\n"
            "save_tensor(" + repr(name) + ", value)\nprint('Explicit CPU fixture uncertainty; choose actual layers 0 and 1.')\n")
        arguments = {"code": code, "inputs": arguments_inputs, "weight_names": [name]}
        analysis = self.request(service, "analysis", arguments, request_id="analysis-once")
        self.assertTrue(analysis["ok"], analysis)
        result = analysis["result"]
        self.assertTrue(result["ok"], result)
        self.assertFalse(result["live_model_available"])
        self.assertEqual(result["cuda_visible_devices"], "-1")
        output = Path(result["stdout_ref"]["path"]).read_text(encoding="utf-8")
        self.assertIn("FULL_OUTPUT_START" + "x" * 100003 + "FULL_OUTPUT_END", output)
        self.assertEqual(Path(result["stderr_ref"]["path"]).read_text(encoding="utf-8"), "")
        self.assertEqual(self.status(service)["counts"]["11"]["python_executions"], 1)
        self.assertEqual(self.request(service, "analysis", arguments, request_id="analysis-once"), analysis)
        self.assertEqual(self.contract.digest(signal), signal_hash)
        self.assertTrue(np.array_equal(np.load(signal, allow_pickle=False), [2., 4., 8.]))
        self.assertTrue(torch.equal(dict(model_runtime.model.named_parameters())[name].detach().cpu(), original))
        self.assertTrue(self.request(service, "seal_layers", {"layer_indices": [0, 1],
            "baseline_result_refs": status["baseline_result_refs"], "analysis_ref": result["analysis_ref"]})["ok"])
        candidate = self.request(service, "prepare_candidate", {"candidate_id": "from-cpu", "tensors": result["saved_tensors"]})
        self.assertTrue(candidate["ok"], candidate)
        self.assertEqual(candidate["result"]["receipt"]["current_changed_scalars"], 1)
        self.assertTrue(self.request(service, "apply_candidate", {"candidate_id": "from-cpu", "version_id": "from-cpu"})["ok"])
        self.assertEqual(model_runtime.edit_allowance.audit_current()["current_changed_scalars"], 1)

    def test_three_hundredth_python_failure_is_charged_preserves_error_and_duplicate_no_extra_call(self):
        _, service = self.service()
        self.originals(service)
        service.counts["11"]["python_executions"] = 299
        arguments = {"code": "print('before failure')\nraise RuntimeError('kept complete fixture error')", "inputs": []}
        response = self.request(service, "analysis", arguments, request_id="failing-last-analysis")
        self.assertTrue(response["ok"], response)
        self.assertFalse(response["result"]["ok"])
        self.assertIn("kept complete fixture error", Path(response["result"]["stderr_ref"]["path"]).read_text(encoding="utf-8"))
        self.assertIn("before failure", Path(response["result"]["stdout_ref"]["path"]).read_text(encoding="utf-8"))
        self.assertEqual(self.status(service)["counts"]["11"]["python_executions"], 300)
        self.assertEqual(self.request(service, "analysis", arguments, request_id="failing-last-analysis"), response)
        self.assertFalse(self.request(service, "analysis", {"code": "raise AssertionError('must not execute')", "inputs": []})["ok"])
        self.assertEqual(self.status(service)["counts"]["11"]["python_executions"], 300)

    def test_invalid_input_and_cpu_launcher_failure_stay_charged_before_work(self):
        _, service = self.service()
        self.originals(service)
        path = self.root / "signal.npy"
        np.save(path, np.array([1.], dtype=np.float32), allow_pickle=False)
        invalid = {"code": "raise AssertionError('bad input must stop before execution')", "inputs": [
            {"name": "signal", "tensor_ref": {"path": str(path), "sha256": "WRONG_HASH"}}]}
        first = self.request(service, "analysis", invalid, request_id="bad-input")
        self.assertFalse(first["ok"])
        self.assertEqual(self.status(service)["counts"]["11"]["python_executions"], 1)
        self.assertEqual(self.request(service, "analysis", invalid, request_id="bad-input"), first)
        self.assertEqual(self.status(service)["counts"]["11"]["python_executions"], 1)
        with patch.object(runtime("edit_runner").subprocess, "run", side_effect=OSError("Disposable helper launch failed")):
            failed = self.request(service, "analysis", {"code": "print('unlaunched')", "inputs": []}, request_id="launch-failed")
        self.assertFalse(failed["ok"])
        self.assertIn("Disposable helper launch failed", failed["error"]["message"])
        self.assertEqual(self.status(service)["counts"]["11"]["python_executions"], 2)
        self.assertTrue((service.directory / "analysis/launch-failed/launcher-stdout.txt").is_file())
        self.assertTrue((service.directory / "analysis/launch-failed/launcher-stderr.txt").is_file())


class WholeTrialDeadlineTests(BatchFixture):
    def test_deadline_includes_reset_and_prevents_any_reasoning_or_new_command_after_reset_returns(self):
        model_runtime, service = self.service(actual=True,
            outputs=[reasoning("Must not start after reset took the whole allowance.")], rows=[numerical(stops=(-1, 1))])
        original_reset = self.backend.reset
        def slow_reset(trial):
            result = original_reset(trial)
            self.clock.advance(3600)
            return result
        self.backend.reset = slow_reset
        previous_stop = threading.Event()
        self.client.stop_event = previous_stop
        _, status = self.start(service, 11, "slow-reset")
        self.assertTrue(status["last_trial"]["ok"], status)
        result = status["last_trial"]["result"]
        self.assertEqual(result["end_source"], "wall_timeout")
        self.assertEqual(result["decisions"], 0)
        self.assertEqual(result["wall_timeout_seconds"], 3600)
        self.assertEqual([method for method, _ in self.client.calls], ["reset"])
        self.assertEqual(model_runtime.model.backbone.generations, [])
        self.assertIs(self.client.stop_event, previous_stop)
        self.assertEqual(status["counts"]["11"]["model_tests"], 1)
        self.assertEqual(status["baseline_result_refs"], [])
        timeout = json.loads((service.directory / "trials/slow-reset/timeout.json").read_bytes())
        self.assertFalse(timeout["natural_qwen_stop"])
        self.assertFalse(timeout["simulator_state_unknown"])
        self.assertEqual(timeout["last_confirmed_reply"]["observation"]["status"], "confirmed")

    def test_deadline_seen_between_generated_tokens_keeps_cancellation_record_and_never_dispatches(self):
        model_runtime = self.make_runtime([reasoning("Generation crosses the approved deadline.")], [numerical([.4, 0, 0, 0, 0, 0])])
        def expires(count):
            if count == 1:
                self.clock.advance(3600)
        model_runtime.model.backbone.after_token = expires
        result = self.bridge.run_trial(model_runtime, self.client, self.trials, 11, self.manuals,
            self.root / "slow-generation", run_id="slow-generation", timeout_seconds=3600, clock=self.clock)
        self.assertEqual(result["end_source"], "wall_timeout")
        self.assertEqual([method for method, _ in self.client.calls], ["reset"])
        self.assertEqual(model_runtime.model.head.layers[2].calls, 0)
        decision = json.loads(Path(result["decision_refs"][0]["path"]).read_bytes())
        self.assertEqual(decision["stop_reason"], "cancelled")
        self.assertIsNone(decision["raw_head"])
        self.assertFalse(result["final_answer_generated"])

    def test_missing_mailbox_reply_at_deadline_is_unknown_and_never_replayed_or_scored(self):
        module = runtime("simulator_client")
        directory = self.root / "deadline-mailbox"
        (directory / "requests").mkdir(parents=True)
        (directory / "replies").mkdir()
        self.contract.write_record(directory / "ready.json", {"protocol": "run2-mailbox-v1"})
        client = module.MailboxClient(directory)
        self.addCleanup(client.close)
        model_runtime = self.make_runtime([reasoning("Unused after unknown reset.")], [numerical(stops=(-1, 1))])
        with patch.object(module.time, "sleep", side_effect=lambda _: self.clock.advance(3600)):
            with self.assertRaises(module.UnknownReply):
                self.bridge.run_trial(model_runtime, client, self.trials, 11, self.manuals,
                    self.root / "unknown-wait", run_id="unknown-wait", timeout_seconds=3600, clock=self.clock)
        self.assertTrue(client.uncertain)
        issued = list((directory / "requests").glob("*.json"))
        self.assertEqual(len(issued), 1)
        self.assertEqual(json.loads(issued[0].read_bytes())["method"], "reset")
        interruption = json.loads((self.root / "unknown-wait/interrupted.json").read_bytes())
        self.assertTrue(interruption["wall_timeout_elapsed"])
        self.assertTrue(interruption["simulator_state_unknown"])
        self.assertFalse(interruption["automatic_command_replay"])
        self.assertFalse((self.root / "unknown-wait/result.json").exists())
        with self.assertRaises(module.UnknownReply):
            client.request("reset", {"trial_id": 11})
        self.assertEqual(len(list((directory / "requests").glob("*.json"))), 1)

    def test_large_native_move_over_160_dispatches_and_over_256_decisions_have_no_old_caps(self):
        model_runtime = self.make_runtime([reasoning("Unused scripted runtime seam.")], [numerical(stops=(-1, 1))])
        decisions = []
        def decide(live, log, decision_id, *, stop_event):
            index = len(decisions)
            decisions.append(index)
            # One broad .5rad move, then alternate valid targets beyond the old
            # 160-movement setting. Only native bounds and the fake clock apply.
            motors = [.5 if index == 0 else -.5 if index % 2 else .5, 0, 0, 0, 0, 0]
            result = {"stop_reason": "action_marker", "fixture": True, "raw_head": {
                "motors": motors, "stop_logits": [-1., 1. if index == 257 else -1.], "return_logit": -1.}}
            context = log.start_decision(decision_id, {"turn_id": index + 1, "messages": [],
                "provenance": {"manuals": [], "images": []}})
            return log.finish_decision(context, result, [])
        with patch.object(model_runtime, "prepare_session_input", return_value={}), \
             patch.object(model_runtime, "decide", side_effect=decide), \
             patch.object(model_runtime, "record_session_feedback", return_value=None):
            result = self.bridge.run_trial(model_runtime, self.client, self.trials, 11, self.manuals,
                self.root / "over-old-count", run_id="over-old-count", timeout_seconds=3600, clock=self.clock)
        self.assertEqual(result["movement_dispatches"], 257)
        self.assertEqual(result["decisions"], 258)
        self.assertEqual(result["end_source"], "qwen_stop")
        self.assertEqual(len(result["decision_refs"]), 258)
        steps = [call for call in self.backend.calls if call[0] == "step_absolute"]
        self.assertEqual(len(steps), 257)
        self.assertAlmostEqual(steps[0][1][0], 1., places=6)
        for key in ("movement_count_limit", "movement_size_limit", "decision_count_limit"):
            self.assertIsNone(result[key])

    def test_standalone_trial_cli_uses_actual_batch_counter_instead_of_loading_another_model(self):
        _, service = self.service()
        class AttachedRunner:
            def __enter__(inner):
                return inner
            def __exit__(inner, *args):
                pass
            def request(inner, method, arguments, *, request_id):
                response = self.request(service, method, arguments, request_id=request_id)
                self.assertTrue(response["ok"], response)
                return response["result"]
        with patch.object(self.bridge, "MailboxClient", return_value=AttachedRunner()), \
             patch.object(self.bridge, "load_checkpoint", side_effect=AssertionError("Standalone CLI cannot load model")):
            self.assertEqual(self.bridge.main(["--runner-directory", "CPU_EXISTING_BATCH", "--trial-id", "11",
                "--run-id", "via-cli", "--request-id", "cli-once"]), 0)
        service.trial_thread.join()
        self.assertEqual(self.status(service)["counts"]["11"]["model_tests"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
