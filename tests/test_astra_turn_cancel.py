"""Staged cancellation checks using CPU stand-ins, never the live runner.

The package alias imports staged runtime/executor/service code together. The
active src files, saved models and live simulator are never modified or used.
"""
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "milestones/astra-large-goals-20261116/staged-turn-cancel"
ALIAS = "src.astra_loop._staged_turn_cancel_cpu"
if ALIAS not in sys.modules:
    package = ModuleType(ALIAS)
    package.__package__ = ALIAS
    package.__path__ = [str(STAGE), str(ROOT / "src/astra_loop")]
    sys.modules[ALIAS] = package
runtime_module = importlib.import_module(ALIAS + ".model_runtime")
robot_module = importlib.import_module(ALIAS + ".robot_runtime")
goal_module = importlib.import_module(ALIAS + ".goal_runner")
head_module = importlib.import_module(ALIAS + ".head_observation")
upgrade_module = importlib.import_module(ALIAS + ".turn_cancel_upgrade")

from src.astra_loop.run_logs import RunLog, read_reference, reference
from tests.test_astra_context_cap import LongProcessor
from tests.test_astra_loop_head_observation import FixtureModel
from tests.test_astra_loop_robot import ConsistentTransport, Clock, head, fixture_spec
from tests.test_astra_pose_trial import FreshStateFixture, ModelRuntime
from tests.test_astra_loop_candidates import FakeRuntime, update
from tests.test_astra_goal_runner import FastRobot


class CancelRuntime(ModelRuntime):
    supports_turn_cancellation = True

    def __init__(self):
        super().__init__([head(stops=(-1., 1.))])
        self.entered, self.resume = threading.Event(), threading.Event()
        self.signals = []

    def decide(self, live, log, decision_id, *, stop_event=None):
        self.signals.append(stop_event)
        self.entered.set()
        if not self.resume.wait(3.):
            raise AssertionError("CPU fake generation was not released")
        if not stop_event.is_set():
            return ModelRuntime.decide(self, live, log, decision_id)
        context = log.start_decision(decision_id, live)
        return log.finish_decision(context, {"stop_reason": "cancelled", "generated_text": "CPU partial text",
            "generated_token_ids": [3, 4], "raw_head": None, "cancellation_reason": stop_event.reason()}, [])


class TurnCancelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Match the existing processor oracle's setup order: optional package
        # discovery occurs before per-test no-network/no-process guards.
        from tests.test_astra_training_prefix import TrainingPrefixTests
        TrainingPrefixTests.setUpClass()
        cls.prefix_oracle = TrainingPrefixTests

    @classmethod
    def tearDownClass(cls):
        cls.prefix_oracle.tearDownClass()

    def setUp(self):
        torch.set_num_threads(1)
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(torch.cuda.is_available(), "Run with CUDA_VISIBLE_DEVICES=-1")
        self.temp = tempfile.TemporaryDirectory(prefix="astra-staged-cancel-cpu-")
        self.addCleanup(self.temp.cleanup)
        self.root, self.index = Path(self.temp.name), 0
        for target in ("socket.socket", "subprocess.run", "subprocess.Popen"):
            guard = patch(target, side_effect=AssertionError("No network/process starts in staged cancellation fixtures"))
            guard.start(); self.addCleanup(guard.stop)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def live(self):
        return {"messages": [{"role": "user", "content": [{"type": "text", "text": "CPU cancellation fixture."}]}],
                "turn_id": 1, "provenance": {"manuals": [], "images": [], "history": [], "history_identity": None}}

    def decision(self, *, cancel_before=False, cancel_after=None, tokens=(3, 4, 5, 64), source="cancel_turn"):
        self.index += 1
        model, processor = FixtureModel(), LongProcessor(12)
        signal = threading.Event()
        signal.reason = lambda: source
        if cancel_before:
            signal.set()
        selected = []
        def generate(**kwargs):
            for token in tokens[:kwargs["max_new_tokens"]]:
                selected.append(token)
                ids = torch.cat([kwargs["input_ids"], torch.tensor([selected], dtype=torch.long)], dim=1)
                if cancel_after is not None and len(selected) >= cancel_after:
                    signal.set()
                criteria = kwargs.get("stopping_criteria")
                cancelled = bool(criteria(ids, None).all()) if criteria is not None else False
                if cancelled or token in kwargs["eos_token_id"]:
                    break
            return torch.cat([kwargs["input_ids"], torch.tensor([selected], dtype=torch.long)], dim=1)
        model.backbone.generate = generate
        runtime = head_module.with_head_observation(runtime_module.InferenceRuntime(model, processor, {"CPU": True}))
        self.assertTrue(type(runtime).__module__.startswith(ALIAS))
        log = RunLog(self.root / f"decision-{self.index}", f"cancel-{self.index}", runtime.identity)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        with patch.object(model.backbone, "generate", wraps=generate) as generated, \
                patch.object(model.backbone.core.model, "forward", wraps=model.backbone.core.model.forward) as replay, \
                patch.object(model.head, "forward", wraps=model.head.forward) as movement:
            result = runtime.decide(self.live(), log, "d1", stop_event=signal)
        for n, p in model.named_parameters():
            self.assertTrue(torch.equal(before[n], p)); self.assertFalse(p.requires_grad); self.assertIsNone(p.grad)
        self.assertIsNone(model.backbone.core.model.rope_deltas)
        return result, generated, replay, movement, log

    def test_pre_generation_cancel_preserves_empty_output_and_skips_generator_replay_head(self):
        result, generated, replay, movement, _ = self.decision(cancel_before=True)
        self.assertEqual(result["stop_reason"], "cancelled")
        self.assertEqual(result["generated_token_ids"], [])
        self.assertEqual(result["generated_text"], "")
        self.assertEqual(result["cancellation_reason"], "cancel_turn")
        self.assertFalse(result["completed_prefix_replay_performed"])
        self.assertFalse(result["natural_stop"])
        self.assertIsNone(result["raw_head"])
        generated.assert_not_called(); replay.assert_not_called(); movement.assert_not_called()

    def test_mid_generation_cancel_logs_exact_partial_ids_text_reason_without_head_or_replay(self):
        result, _, replay, movement, _ = self.decision(cancel_after=2)
        self.assertEqual(result["generated_token_ids"], [3, 4])
        self.assertEqual(result["generated_text"], "3 4")
        self.assertEqual(result["generated_tokens"], 2)
        self.assertEqual(result["stop_reason"], "cancelled")
        self.assertEqual(result["cancellation_granularity"], "between_generated_tokens")
        self.assertFalse(result["current_cuda_kernel_interruptible"])
        self.assertIsNone(result["raw_head"])
        self.assertFalse(result["completed_prefix_replay_performed"])
        replay.assert_not_called(); movement.assert_not_called()
        self.assertFalse(result["cache_retained_between_decisions"])
        self.assertEqual(result["generation_budget"]["new_token_cap"], 20480)
        self.assertEqual(result["generation_budget"]["total_token_cap"], 131072)

    def test_cancellation_on_marker_wins_and_never_dispatches_a_head_action(self):
        result, _, replay, movement, _ = self.decision(cancel_after=2, tokens=(3, 64))
        self.assertEqual(result["generated_token_ids"], [3, 64])
        self.assertEqual(result["stop_reason"], "cancelled")
        self.assertFalse(result["natural_stop"])
        self.assertIsNone(result["raw_head"])
        replay.assert_not_called(); movement.assert_not_called()

    def test_unchanged_non_cancelled_marker_and_eos_paths_still_complete(self):
        for tokens, reason, heads in (((3, 64), "action_marker", 1), ((3, 2), "eos", 0)):
            result, _, replay, movement, _ = self.decision(tokens=tokens)
            self.assertEqual(result["stop_reason"], reason)
            self.assertIsNone(result["cancellation_reason"])
            self.assertFalse(result["cancellation_requested"])
            self.assertTrue(result["completed_prefix_replay_performed"])
            self.assertEqual(replay.call_count, 1)
            self.assertEqual(movement.call_count, heads)

    def test_whole_experiment_and_end_run_signals_keep_their_real_cancel_reason(self):
        for source in ("end_run", "experiment_stop"):
            with self.subTest(source=source):
                result, _, replay, movement, _ = self.decision(cancel_after=1, source=source)
                self.assertEqual(result["cancellation_reason"], source)
                replay.assert_not_called(); movement.assert_not_called()

    def test_reasoning_defaults_on_explicit_false_survives_head_wrapper_and_is_logged(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                processor = LongProcessor(12)
                base = runtime_module.InferenceRuntime(FixtureModel(), processor, {"CPU": True}, reasoning_enabled=enabled)
                observed = head_module.with_head_observation(base)
                self.assertEqual(observed.reasoning_enabled, enabled)
                self.assertEqual(observed.architecture()["reasoning_enabled"], enabled)
                self.index += 1
                log = RunLog(self.root / f"reasoning-{self.index}", "reasoning", observed.identity)
                result = observed.decide(self.live(), log, "d1")
                self.assertEqual(result["reasoning_enabled"], enabled)
                self.assertEqual(processor.calls[-1][1]["enable_thinking"], enabled)
                decision = read_reference(result["decision_ref"])
                self.assertEqual(decision["reasoning_enabled"], enabled)
                self.assertEqual(read_reference(result["input_ref"])["provenance"]["reasoning_enabled"], enabled)
        self.assertTrue(runtime_module.InferenceRuntime(FixtureModel(), LongProcessor(12), {"CPU": True}).reasoning_enabled)

    def test_actual_processor_thinking_opens_real_think_block_and_false_matches_training_prefix(self):
        from tests.test_astra_training_prefix import body
        cls = self.prefix_oracle
        index = cls.target_indices[0]
        messages = deepcopy(cls.window["messages"][:index])
        effective = runtime_module.training_aligned_template(cls.original)
        true_render = cls.processor.apply_chat_template(messages, tokenize=False, chat_template=effective,
            add_generation_prompt=True, enable_thinking=True)
        false_render = cls.processor.apply_chat_template(messages, tokenize=False, chat_template=effective,
            add_generation_prompt=True, enable_thinking=False)
        self.assertTrue(true_render.endswith("<|im_start|>assistant\n<think>\n"))
        self.assertEqual(true_render, false_render + "<think>\n")
        teacher = body(cls.window["messages"][index])
        self.assertEqual(false_render, cls.full_render[:cls.full_render.index(teacher)])
        with patch.object(cls.processor, "apply_chat_template", wraps=cls.processor.apply_chat_template) as encoded:
            runtime_module.encode_live_input(cls.processor, {"messages": messages}, reasoning_enabled=True)
        self.assertTrue(encoded.call_args.kwargs["enable_thinking"])
        self.assertNotIn("truncation", encoded.call_args.kwargs)

    def test_config_defaults_thinking_true_but_keeps_explicit_current_false_and_rejects_nonbool(self):
        from tests.test_astra_goal_runner import Startup
        fixture = Startup(self.root / "reasoning-config")
        self.assertTrue(goal_module.read_config(fixture.config_path)["reasoning_enabled"])
        fixture.config["reasoning_enabled"] = False
        fixture.repin()
        self.assertFalse(goal_module.read_config(fixture.config_path)["reasoning_enabled"])
        for bad in ("false", 0, 1, None):
            fixture.config["reasoning_enabled"] = bad
            fixture.repin()
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                goal_module.read_config(fixture.config_path)

    def service(self, runtime):
        self.index += 1
        root = self.root / f"service-{self.index}"
        spec = fixture_spec(root / "assets")
        fixture = FreshStateFixture(spec)
        start = {j["name"]: j["position"] for j in fixture.initial["joints"]}
        spec["phase2_setup"] = {"arm_start_radians": deepcopy(start)}
        case = {"case_id": "G01", "role": "evaluation", "kind": "joint_target", "instruction": "CPU target fixture.",
                "start": {"positions": start, "velocities": dict.fromkeys(start, 0.), "position_tolerance": .002, "velocity_tolerance": .002},
                "targets": {**start, "shoulder_pan": .2}, "success_criteria": {"max_absolute_error_degrees": 2., "require_model_stop": True}}
        per = {"motor_dispatches": 160, "decisions": 256, "wall_seconds": 3600}
        robot = goal_module.GoalExecutor(runtime, ConsistentTransport(fixture), spec, spec["manual_refs"], root / "runs",
            {"runs": 50, "resets": 50, "motor_dispatches": 8000, "decisions": 12800, "joint_commands": 48000}, per, clock=Clock())
        config = {"experiment_id": "CPU-cancel-one-goal", "goal": case, "manual_refs": spec["manual_refs"],
                  "allowances": {"python_executions": 300, "model_tests": 50}, "per_test_caps": per}
        manager = goal_module.GoalCandidateManager(runtime, root / "candidates", "FULL")
        service = goal_module.GoalService(config, runtime, robot, manager, root / "service")
        return service, robot, fixture

    def test_concurrent_cancel_turn_names_active_generation_and_consumes_no_extra_allowance(self):
        runtime = CancelRuntime()
        service, robot, fixture = self.service(runtime)
        values, errors = [], []
        def work():
            try: values.append(service.request("run", "run", {"run_id": "active", "version_id": "baseline"}))
            except BaseException as e: errors.append(e)
        thread = threading.Thread(target=work)
        thread.start()
        try:
            self.assertTrue(runtime.entered.wait(3.))
            state = service._dispatch("CPU-state", "state", {})
            self.assertTrue(state["capabilities"]["cancel_turn"])
            self.assertEqual(state["capabilities"]["cancellation_granularity"], "between_generated_tokens")
            self.assertTrue(state["qwen_turn_active"])
            self.assertEqual(state["active_decision_id"], "decision-001")
            self.assertTrue(service.serial.locked())
            self.assertFalse(service.request("wrong", "cancel_turn", {"run_id": "stale"})["ok"])
            self.assertFalse(robot.cancel_turn_event.is_set())
            cancelled = service.request("cancel", "cancel_turn", {"run_id": "active"})
            self.assertTrue(cancelled["ok"], cancelled)
            self.assertEqual(cancelled["result"]["decision_id"], "decision-001")
            self.assertEqual(service.counts, {"python_executions": 0, "model_tests": 1})
            self.assertFalse(service.stop.is_set())
        finally:
            runtime.resume.set(); thread.join(3.)
        self.assertFalse(thread.is_alive()); self.assertEqual(errors, [])
        result = values[0]["result"]
        self.assertTrue(values[0]["ok"], values)
        self.assertTrue(result["comparable"], result)
        self.assertEqual(result["end_status"], "cancelled_qwen_turn")
        self.assertFalse(result["goal_met"]); self.assertFalse(result["model_completed"])
        self.assertEqual(result["motor_dispatches"], 0)
        self.assertIsNone(fixture.lease)
        self.assertFalse(robot.qwen_turn_active)
        self.assertIsNone(robot.active_decision_id)
        self.assertFalse(robot.blocked or service.blocked)
        self.assertEqual(service.request("cancel", "cancel_turn", {"run_id": "active"}), cancelled)
        self.assertFalse(service.request("late", "cancel_turn", {"run_id": "active"})["ok"])
        self.assertEqual(service.counts, {"python_executions": 0, "model_tests": 1})

    def test_legacy_runtime_keeps_three_argument_decide_and_refuses_capability_claim(self):
        runtime = ModelRuntime([head(stops=(-1., 1.))])
        service, _, _ = self.service(runtime)
        state = service._dispatch("CPU-state", "state", {})
        self.assertFalse(state["capabilities"]["cancel_turn"])
        self.assertIsNone(state["capabilities"]["cancellation_granularity"])
        reply = service.request("run", "run", {"run_id": "legacy", "version_id": "baseline"})
        self.assertTrue(reply["ok"], reply)
        self.assertTrue(reply["result"]["model_completed"])
        self.assertFalse(service.request("cancel", "cancel_turn", {"run_id": "legacy"})["ok"])

    def test_old_cancel_receipt_or_stale_run_id_cannot_cancel_next_generation(self):
        runtime = CancelRuntime()
        service, robot, _ = self.service(runtime)
        def run_in_thread(request_id, run_id):
            results = []
            thread = threading.Thread(target=lambda: results.append(service.request(request_id, "run", {"run_id": run_id, "version_id": "baseline"})))
            thread.start()
            return thread, results
        first, results = run_in_thread("first", "old-run")
        try:
            self.assertTrue(runtime.entered.wait(3.))
            prior = service.request("cancel-old", "cancel_turn", {"run_id": "old-run"})
            self.assertTrue(prior["ok"])
        finally:
            runtime.resume.set(); first.join(3.)
        self.assertTrue(results[0]["ok"])
        runtime.entered.clear(); runtime.resume.clear()
        second, next_results = run_in_thread("second", "new-run")
        try:
            self.assertTrue(runtime.entered.wait(3.))
            self.assertEqual(service.request("cancel-old", "cancel_turn", {"run_id": "old-run"}), prior)
            self.assertFalse(robot.cancel_turn_event.is_set())
            self.assertFalse(service.request("stale-new-request", "cancel_turn", {"run_id": "old-run"})["ok"])
            self.assertFalse(robot.cancel_turn_event.is_set())
        finally:
            runtime.resume.set(); second.join(3.)
        self.assertFalse(second.is_alive())
        self.assertTrue(next_results[0]["ok"], next_results)
        self.assertTrue(next_results[0]["result"]["model_completed"])
        self.assertEqual(service.counts, {"python_executions": 0, "model_tests": 2})

    def test_active_source_files_remain_exact_staged_base(self):
        originals = json.loads((STAGE / "base-source-hashes.json").read_bytes())
        for name, value in originals.items():
            self.assertEqual(hashlib.sha256(Path(value["path"]).read_bytes()).hexdigest(), value["sha256"], name)
            self.assertEqual((STAGE / "originals" / name).read_bytes(), Path(value["path"]).read_bytes())

    def upgrade_restore_fixture(self):
        self.index += 1
        root = self.root / f"upgrade-{self.index}"
        original = FakeRuntime(rows=12)
        original.reasoning_enabled = False
        old_manager = goal_module.GoalCandidateManager(original, root / "old-candidates", "FULL")
        records = []
        for index, candidate in enumerate(("pan206-v1", "pan-two-v2", "pan-return-v3")):
            saved = old_manager._save(candidate, [update(column=index+1, rows=[0, 1], deltas=[.25, .5])], "native_edit")
            records.append({"record": {k: deepcopy(v) for k, v in saved.items() if k != "manifest_ref"}, "manifest_ref": saved["manifest_ref"]})
        selected = old_manager.apply("pan-two-v2")
        runtime = FakeRuntime(rows=12)
        runtime.reasoning_enabled = False
        spec = fixture_spec(root / "assets")
        start = dict.fromkeys(spec["joint_order"], 0.)
        case = {"case_id": "G01", "role": "evaluation", "instruction": "CPU restore fixture.",
                "start": {"positions": start, "velocities": dict(start), "position_tolerance": .002, "velocity_tolerance": .002},
                "targets": {**start, "shoulder_pan": .2}}
        results = [{"run_id": rid, "case_id": "G01", "case_role": "evaluation", "version_id": "baseline" if i < 2 else records[min(i-2,2)]["record"]["candidate_id"],
                    "comparable": i != 0, "mean_absolute_error_degrees": float(i+1), "target_radians": deepcopy(case["targets"])}
                   for i, rid in enumerate(upgrade_module.RUN_IDS)]
        old_payload = {"operation": "run", "arguments": {"run_id": "r1-v2", "version_id": "pan-two-v2"}}
        state = {"counts": deepcopy(upgrade_module.COUNTS), "counters": deepcopy(upgrade_module.COUNTERS), "counter_sequence": 68,
                 "results": results, "used_run_ids": deepcopy(upgrade_module.RUN_IDS),
                 "requests": {"old-completed": {"sha256": hashlib.sha256(json.dumps(old_payload,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                                                  "receipt": {"ok": True, "result": {"historical": True}}}},
                 "candidates": records, "selected_version": "pan-two-v2", "selected_tensor_hashes": selected["tensor_hashes"],
                 "reload_sequence": 4, "parent_activation_hashes": {},
                 "parent_inventory_ref": {"path": "CPU_ONLY_INVENTORY", "sha256": "fixture"},
                 "parent_claim_ref": {"path": "CPU_ONLY_CLAIM", "sha256": "fixture"}}
        config = {"project_root":str(root.resolve()), "experiment_id": upgrade_module.EXPERIMENT, "goal": case, "manual_refs": spec["manual_refs"],
                  "allowances": {"python_executions": 300, "model_tests": 50}, "_turn_cancel_upgrade_state": state,
                  "per_test_caps": {"motor_dispatches":160,"decisions":256,"wall_seconds":3600}, "reasoning_enabled": False}
        robot = FastRobot(root / "runs", spec)
        manager = goal_module.GoalCandidateManager(runtime, root / "candidates", "FULL")
        service = goal_module.GoalService(config, runtime, robot, manager, root / "service")
        return root, config, state, service, robot, manager, original, old_payload

    def test_upgrade_restores_every_candidate_selected_v2_and_accounting_without_second_model(self):
        root, config, state, service, robot, manager, prior, old_payload = self.upgrade_restore_fixture()
        model_id = id(service.runtime.model)
        protected_head = service.runtime.read_weight("head.weight")
        restored = upgrade_module.restore_turn_cancel_upgrade(config, service, robot, manager, root)
        self.assertEqual(id(service.runtime.model), model_id)
        self.assertEqual(manager.current, "pan-two-v2")
        self.assertEqual(service.runtime.version_id, "pan-two-v2")
        self.assertTrue(manager.weights_verified)
        self.assertTrue((service.runtime.read_weight("language.0.weight") == prior.read_weight("language.0.weight")).all())
        self.assertTrue((service.runtime.read_weight("head.weight") == protected_head).all())
        self.assertEqual(set(manager.candidates), upgrade_module.CANDIDATE_IDS)
        for saved in state["candidates"]:
            new = manager.candidates[saved["record"]["candidate_id"]]
            self.assertEqual({k:v for k,v in new.items() if k != "manifest_ref"}, saved["record"])
        self.assertEqual(service.counts, {"python_executions":13,"model_tests":5})
        self.assertEqual(robot.counters, upgrade_module.COUNTERS)
        self.assertEqual(robot.counter_sequence, 68)
        self.assertEqual(service.results, state["results"])
        self.assertFalse(service.results[0]["comparable"])
        self.assertEqual(service.used_run_ids, set(upgrade_module.RUN_IDS))
        before = deepcopy(service.counts)
        self.assertEqual(service.request("old-completed", "run", old_payload["arguments"]), {"ok":True,"result":{"historical":True}})
        self.assertEqual(service.counts, before)
        self.assertEqual(robot.calls, [])
        with self.assertRaises(ValueError):
            service.request("old-completed", "run", {**old_payload["arguments"], "run_id":"different"})
        self.assertFalse(service.request("reused-run-id", "run", old_payload["arguments"])["ok"])
        self.assertEqual(service.counts, before)
        report = read_reference(restored)
        self.assertFalse(report["counts_refilled"])
        self.assertFalse(report["old_python_namespace_executed"])
        self.assertFalse(report["reasoning_enabled"])
        self.assertEqual(report["selected_overlay_application"]["version_id"], "pan-two-v2")
        self.assertTrue(report["selected_overlay_application"]["in_place_reload"])
        self.assertFalse(report["selected_overlay_application"]["second_model_allocated"])
        self.assertTrue((manager.directory / "reload-0005.json").exists())
        reply = service.request("new-after-upgrade", "run", {"run_id":"fresh-upgraded-run","version_id":"pan-two-v2"})
        self.assertTrue(reply["ok"], reply)
        self.assertEqual(service.counts["model_tests"], 6)
        self.assertEqual(service.counts["python_executions"], 13)

    def test_upgrade_candidate_regeneration_rejects_changed_values_bounds_or_selected_matrix(self):
        for changed in ("realization", "bounds", "selected-hash", "not-baseline"):
            with self.subTest(changed=changed):
                root, config, state, service, robot, manager, _, _ = self.upgrade_restore_fixture()
                if changed == "realization":
                    state["candidates"][0]["record"]["entries"][0]["realized"] += .1
                elif changed == "bounds":
                    state["candidates"][0]["record"]["requested"][0]["column"] = 99
                elif changed == "selected-hash":
                    state["selected_tensor_hashes"] = {"language.0.weight":"wrong"}
                else:
                    manager.current = "pan206-v1"
                with self.assertRaises((ValueError, KeyError)):
                    upgrade_module.restore_turn_cancel_upgrade(config, service, robot, manager, root)
                self.assertFalse((root / "turn-cancel-upgrade-restored.json").exists())

    def test_upgrade_attachment_uses_current_partial_pose_not_archived_initial(self):
        from tests.test_astra_combined_runner import write_json
        root, config, state, _, _, _, _, _ = self.upgrade_restore_fixture()
        current = {"backend":"isaac","running":False,"simulation_time":123.,"robot_prim":"/World/Robot",
                   "joints":[{"name":"shoulder_pan","position":.7}],"cameras":["front","wrist"],"units":{},"frame":"joint-local"}
        state["reconciled_state"] = deepcopy(current)
        pre = root / "attach"
        write_json(pre / "before.json", current); write_json(pre / "after.json", current)
        report = write_json(pre / "report.json", {"starting_state_raw_ref":"before.json","ending_state_raw_ref":"after.json"})
        upgrade_module.verify_upgrade_attachment(config, {"preflight_report":report})
        wrong = deepcopy(current); wrong["joints"][0]["position"] = 0.
        write_json(pre / "after.json", wrong)
        with self.assertRaises(ValueError):
            upgrade_module.verify_upgrade_attachment(config, {"preflight_report":report})

    def test_upgrade_requires_exact_nonthinking_same_goal_counts_and_fixed_identity_before_reads(self):
        root, config, _, _, _, _, _, _ = self.upgrade_restore_fixture()
        config.update(project_root=str(root), output_directory=str(root / "docs/astra-trails/2026-11-16_G01/runner-cancel-upgrade-01"),
                      starting_version="baseline", reasoning_enabled=False,
                      recovery={"kind":upgrade_module.KIND,"attempt_id":upgrade_module.ATTEMPT,
                                "parent_experiment_id":upgrade_module.EXPERIMENT,
                                "parent_output_directory":str(root / "docs/astra-trails/2026-11-16_G01/runner-repair-01"),
                                "selected_version":upgrade_module.SELECTED,"restore_counts":deepcopy(upgrade_module.COUNTS),
                                "restore_counters":deepcopy(upgrade_module.COUNTERS),"counter_sequence":68})
        for wrong in ("thinking", "counts", "goal", "attempt", "version", "counter-sequence"):
            value = deepcopy(config)
            if wrong == "thinking": value["reasoning_enabled"] = True
            elif wrong == "counts": value["recovery"]["restore_counts"]["model_tests"] = 0
            elif wrong == "goal": value["goal"]["case_id"] = "G02"
            elif wrong == "attempt": value["recovery"]["attempt_id"] = "another-upgrade"
            elif wrong == "version": value["recovery"]["selected_version"] = "baseline"
            else: value["recovery"]["counter_sequence"] = 0
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                upgrade_module.verify_turn_cancel_upgrade(value, process_fn=lambda pid:None,listeners_fn=lambda port:[])
        claim = upgrade_module.upgrade_claim_path(config)
        self.assertEqual(claim.name, upgrade_module.EXPERIMENT + ".turn-cancel-upgrade-once.json")

    def actual_closed_upgrade_config(self):
        """Read Root's sealed metadata; never load its weights/arrays or change it."""
        meta = ROOT / "docs/astra-trails/2026-11-16_G01/controller/turn-cancel-upgrade-01"
        parent = ROOT / "docs/astra-trails/2026-11-16_G01/runner-repair-01"
        config_path = ROOT / "milestones/astra-large-goals-20261116/configs/G01-simulator-speed-repair.json"
        config = json.loads(config_path.read_bytes())
        ledger = json.loads((meta / "complete-request-ledger.json").read_bytes())
        selected = [entry["receipt_ref"] for entry in ledger["requests"].values()
                    if entry["started"]["request"] == {"operation":"select","arguments":{"id":"pan-two-v2"}}
                    and entry["receipt"].get("result",{}).get("reload_ref",{}).get("path","").endswith("reload-0004.json")]
        self.assertEqual(len(selected), 1)
        config.update(project_root=str(ROOT),output_directory=str(ROOT / "docs/astra-trails/2026-11-16_G01/runner-cancel-upgrade-01"),reasoning_enabled=False)
        config["recovery"] = {"kind":upgrade_module.KIND,"attempt_id":upgrade_module.ATTEMPT,
            "parent_experiment_id":upgrade_module.EXPERIMENT,"parent_output_directory":str(parent),
            "selected_version":"pan-two-v2","restore_counts":deepcopy(upgrade_module.COUNTS),
            "restore_counters":deepcopy(upgrade_module.COUNTERS),"counter_sequence":68,
            "parent_inventory_ref":reference(meta / "parent-closed-inventory.json"),
            "parent_config_ref":reference(config_path),
            "parent_ready_ref":reference(ROOT / "milestones/astra-large-goals-20261116/ready/G01-simulator-speed-repair.json"),
            "parent_claim_ref":reference(ROOT / "logs/astra-goal-experiments/claims/large-G01-20261116-01.lease-repair-once.json"),
            "parent_loaded_checkpoint_ref":reference(parent / "loaded-checkpoint.json"),
            "parent_ended_ref":reference(parent / "service/ended.json"),
            "parent_runner_stopped_ref":reference(parent / "runner-stopped.json"),
            "parent_exit_lock_ref":reference(meta / "parent-exit-lock-proof.json"),
            "parent_source_archive_ref":reference(meta / "parent-source-archive.json"),
            "complete_request_ledger_ref":reference(meta / "complete-request-ledger.json"),
            "parent_last_counters_ref":reference(parent / "runs/counters-0068.json"),
            "complete_results_ref":reference(meta / "complete-results.json"),
            "selected_select_receipt_ref":selected[0],"selected_reload_ref":reference(parent / "candidates/reload-0004.json"),
            "candidate_manifest_refs":[reference(parent / "candidates" / (candidate+".json")) for candidate in sorted(upgrade_module.CANDIDATE_IDS)],
            "current_control_reconciliation_ref":reference(meta / "control-reconciliation.json")}
        return config

    def test_actual_closed_metadata_gate_preserves_all_roots_receipts_results_and_selected_hash(self):
        config = self.actual_closed_upgrade_config()
        state = upgrade_module.verify_turn_cancel_upgrade(config,process_fn=lambda pid:None,listeners_fn=lambda port:[])
        self.assertEqual(state["counts"], {"python_executions":13,"model_tests":5})
        self.assertEqual(state["counters"], {"runs":5,"motor_dispatches":13,"decisions":32,"resets":5,"joint_commands":78})
        self.assertEqual(state["counter_sequence"],68)
        self.assertEqual(len(state["requests"]),29)
        self.assertEqual(len(state["results"]),5)
        self.assertEqual(state["used_run_ids"],upgrade_module.RUN_IDS)
        self.assertFalse(state["results"][0]["comparable"])
        self.assertEqual({c["record"]["candidate_id"] for c in state["candidates"]},upgrade_module.CANDIDATE_IDS)
        self.assertEqual(state["selected_tensor_hashes"],{upgrade_module.MATRIX:upgrade_module.SELECTED_HASH})
        self.assertEqual(state["selected_version"],"pan-two-v2")
        self.assertGreater(len(state["parent_activation_hashes"]),0)

    def test_actual_metadata_gate_refuses_live_parent_or_listener(self):
        config = self.actual_closed_upgrade_config()
        for bad in ("alive","port"):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                upgrade_module.verify_turn_cancel_upgrade(config,
                    process_fn=(lambda pid:{"creation_time":"134393385397444359"}) if bad=="alive" else lambda pid:None,
                    listeners_fn=(lambda port:[{"pid":37820}]) if bad=="port" else lambda port:[])

    def test_actual_metadata_gate_refuses_changed_inventory_or_unpinned_candidate_without_touching_parent(self):
        from tests.test_astra_combined_runner import write_json
        config = self.actual_closed_upgrade_config()
        inventory = json.loads(Path(config["recovery"]["parent_inventory_ref"]["path"]).read_bytes())
        first = next(iter(inventory["files"]))
        inventory["files"][first] = "0"*64
        changed = deepcopy(config)
        changed["recovery"]["parent_inventory_ref"] = write_json(self.root / "fake-modified-parent-inventory.json",inventory)
        with self.assertRaisesRegex(ValueError,"parent tree changed"):
            upgrade_module.verify_turn_cancel_upgrade(changed,process_fn=lambda pid:None,listeners_fn=lambda port:[])
        changed = deepcopy(config)
        changed["recovery"]["candidate_manifest_refs"][0]["sha256"] = "0"*64
        with self.assertRaises(ValueError):
            upgrade_module.verify_turn_cancel_upgrade(changed,process_fn=lambda pid:None,listeners_fn=lambda port:[])


class TurnCancelCliTests(unittest.TestCase):
    def run_cli(self, *, origin="http://127.0.0.1:8767", run="actual-run", request="stable-cancel", capable=True, accepted=True):
        def quote(value):
            return "'" + value.replace("'", "''") + "'"
        script = ROOT / "scripts/stop-astra-qwen-turn.ps1"
        source = r"""
$ErrorActionPreference = 'Stop'
$global:taskFixtureCalls = @()
function Invoke-RestMethod {
 param($Method,$Uri,$TimeoutSec,$MaximumRedirection,$ContentType,$Body)
 $global:taskFixtureCalls += @{method=$Method;uri=$Uri;timeout=$TimeoutSec;redirects=$MaximumRedirection;body=$Body}
 if ($Method -eq 'Get') { return @{capabilities=@{cancel_turn=CAPABLE;cancellation_granularity='between_generated_tokens'}} }
 return @{ok=ACCEPTED;error='CPU fixture refusal';result=@{cancellation_requested=$true}}
}
$taskFixtureError = $null
try { $taskFixtureResult = & SCRIPT -RunId RUN -RequestId REQUEST -RunnerOrigin ORIGIN }
catch { $taskFixtureError = $_.Exception.Message }
@{calls=$global:taskFixtureCalls;error=$taskFixtureError;result=$taskFixtureResult} | ConvertTo-Json -Depth 12 -Compress
"""
        for key, value in (("CAPABLE", "$true" if capable else "$false"), ("ACCEPTED", "$true" if accepted else "$false"),
                           ("SCRIPT", quote(str(script))), ("RUN", quote(run)), ("REQUEST", quote(request)), ("ORIGIN", quote(origin))):
            source = source.replace(key, value)
        done = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", source],
            capture_output=True, text=True, check=True, timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return json.loads(done.stdout)

    def test_cli_posts_exact_stable_cancel_request_after_capability_read(self):
        reply = self.run_cli()
        self.assertIsNone(reply["error"])
        self.assertEqual([c["method"] for c in reply["calls"]], ["Get", "Post"])
        self.assertEqual(json.loads(reply["calls"][1]["body"]), {"request_id": "stable-cancel", "operation": "cancel_turn", "arguments": {"run_id": "actual-run"}})
        self.assertTrue(all(c["timeout"] == 10 and c["redirects"] == 0 for c in reply["calls"]))

    def test_cli_refuses_old_runtime_without_post_or_false_success(self):
        reply = self.run_cli(capable=False)
        self.assertIn("cannot cancel", reply["error"])
        self.assertEqual([c["method"] for c in reply["calls"]], ["Get"])

    def test_cli_refuses_external_origin_credentials_paths_and_bad_request_ids_before_reads(self):
        for origin in ("https://127.0.0.1:8767", "http://example.com", "http://u:p@127.0.0.1:8767", "http://127.0.0.1:8767/path", "http://127.0.0.1:8767/?x=y"):
            with self.subTest(origin=origin):
                reply = self.run_cli(origin=origin)
                self.assertIsNotNone(reply["error"])
                self.assertEqual(reply["calls"], [])
        for field in ("run", "request"):
            with self.subTest(field=field):
                reply = self.run_cli(**{field: "bad/id"})
                self.assertIsNotNone(reply["error"])
                self.assertEqual(reply["calls"], [])

    def test_cli_reports_real_service_refusal_instead_of_claiming_cancelled(self):
        reply = self.run_cli(accepted=False)
        self.assertIn("was refused", reply["error"])
        self.assertEqual(len(reply["calls"]), 2)


def staged_oracle_suite():
    """Rebind the existing oracle implementations to this staged runtime."""
    from tests import test_astra_training_prefix as prefix
    from tests import test_astra_context_cap as caps
    # These original oracles compare the user's CURRENT nonthinking run with
    # actual nonthinking training prefixes. Future reasoning-on gets its own
    # explicit true-branch check above; neither branch mutates the processor.
    proxy = SimpleNamespace(**vars(runtime_module))
    def false_runtime(*args, **kwargs):
        return runtime_module.InferenceRuntime(*args, **{**kwargs, "reasoning_enabled": False})
    def false_encode(*args, **kwargs):
        return runtime_module.encode_live_input(*args, **{**kwargs, "reasoning_enabled": False})
    proxy.InferenceRuntime, proxy.encode_live_input = false_runtime, false_encode
    prefix.model_runtime = caps.model_runtime = proxy
    prefix.with_head_observation = caps.with_head_observation = head_module.with_head_observation
    suite = unittest.TestSuite()
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(prefix.TrainingPrefixTests))
    for name in unittest.defaultTestLoader.getTestCaseNames(caps.ContextCapTests):
        if name != "test_only_authorized_cap_constants_changed_and_both_stages_are_archived":
            suite.addTest(caps.ContextCapTests(name))
    return suite


if __name__ == "__main__":
    unittest.main()
