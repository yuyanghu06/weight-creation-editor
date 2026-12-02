"""CPU-only stop-priority and exact known-state continuation checks."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tests.test_astra_text_scope_versions import ROOT, STAGE, ALIAS, PREFIX, TextScopeRuntime, staged
from tests.test_astra_loop_robot import Clock, ConsistentTransport, head, fixture_spec
from tests.test_astra_pose_trial import FreshStateFixture, ModelRuntime
from tests.test_astra_goal_runner import FastRobot
from tests.test_astra_goal_lease_repair import AutoSpeedFixture, WallClock
from src.astra_loop.run_logs import read_reference, reference, write_new_json


class StopPriorityTests(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_available(), "Run with CUDA_VISIBLE_DEVICES=-1")
        self.assertFalse(torch.cuda.is_initialized())
        self.temp = tempfile.TemporaryDirectory(prefix="astra-stop-priority-cpu-")
        self.addCleanup(self.temp.cleanup)
        self.root, self.index = Path(self.temp.name), 0
        self.spec = fixture_spec(self.root / "assets")
        self.fixture = FreshStateFixture(self.spec)
        self.names = self.spec["joint_order"]
        self.start = {joint["name"]: joint["position"] for joint in self.fixture.initial["joints"]}
        self.spec["phase2_setup"] = {"arm_start_radians": deepcopy(self.start)}
        self.case = {"case_id": "G01", "role": "evaluation", "kind": "joint_target", "instruction": "CPU stop fixture.",
                     "start": {"positions": deepcopy(self.start), "velocities": dict.fromkeys(self.names, 0.),
                               "position_tolerance": .002, "velocity_tolerance": .002},
                     "targets": {**self.start, "shoulder_pan": .2},
                     "success_criteria": {"max_absolute_error_degrees": 2., "require_model_stop": True}}
        for target in ("socket.socket", "subprocess.Popen", "subprocess.run"):
            guard = patch(target, side_effect=AssertionError("No network/process starts in stop fixtures"))
            guard.start()
            self.addCleanup(guard.stop)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def automatic(self):
        self.index += 1
        directory = self.root / f"automatic-{self.index}"
        spec = fixture_spec(directory / "assets")
        speed = staged("simulator_speed_session")
        spec["movement_policy"] = deepcopy(speed.MOVEMENT_POLICY)
        spec["movement_policy_ref"] = write_new_json(directory / "policy.json", speed.MOVEMENT_POLICY)
        wall = WallClock()
        fixture = AutoSpeedFixture(spec, wall)
        start = {joint["name"]: joint["position"] for joint in fixture.initial["joints"]}
        spec["phase2_setup"] = {"arm_start_radians": deepcopy(start)}
        case = deepcopy(self.case)
        case["start"]["positions"] = start
        case["targets"] = {**start, "shoulder_pan": .2}
        return directory, spec, wall, fixture, case

    def execute(self, heads, *, runtime=None):
        directory, spec, wall, fixture, case = self.automatic()
        runtime = runtime or ModelRuntime(heads)
        lease = staged("lease_keeper")
        def keeper(session, output):
            value = lease.LeaseKeeper(session, output, clock=wall)
            self.addCleanup(value.stop)
            return value
        executor = staged("goal_runner").GoalExecutor(runtime, ConsistentTransport(fixture), spec, spec["manual_refs"],
            directory / "runs", {"runs":50,"resets":50,"motor_dispatches":8000,"decisions":12800,"joint_commands":48000},
            {"motor_dispatches":160,"decisions":256,"wall_seconds":3600}, clock=Clock(),
            session_factory=staged("simulator_speed_session").SimulatorSpeedSession, lease_keeper_factory=keeper)
        with patch("src.tools._session.time.time", wall):
            result = executor.run_case("stop-fixture", case, "baseline", threading.Event())
        return result, executor, fixture, runtime

    def test_stop_movement_wins_both_flags_motors_and_negative_return_without_motor_transport(self):
        raw = head([3., -3., 2., -2., 4., 1.], stops=(1., 1.), returning=-1.)
        result, executor, fixture, runtime = self.execute([raw])
        self.assertTrue(result["comparable"], result)
        self.assertTrue(result["model_completed"])
        self.assertEqual(result["end_status"], "model_stopped")
        self.assertEqual(executor.counters["motor_dispatches"], 0)
        self.assertEqual(executor.counters["joint_commands"], 0)
        commands = [payload for method, path, payload in fixture.calls
                    if (method,path)==("POST","/v1/commands") and payload["operation"]=="move_joints"]
        self.assertEqual(commands, [])
        interpretation = json.loads((executor.directory / "stop-fixture/decision-001/interpretation.json").read_bytes())
        self.assertEqual(interpretation["kind"], "stop_movement")
        self.assertEqual(interpretation["raw"], raw)
        self.assertEqual(interpretation["effective_motors"],[0.]*6)
        self.assertEqual(interpretation["suppressed_motors"],raw["motors"])
        self.assertTrue(interpretation["suppressed_stop_turn"])
        self.assertTrue(interpretation["return_logit_ignored_for_stop"])
        self.assertEqual(len(runtime.inputs), 1)
        self.assertFalse(result["goal_met"])

    def test_stop_turn_suppresses_motors_and_negative_return_then_next_decision_may_stop_movement(self):
        result, executor, fixture, runtime = self.execute([
            head([1., -1., 1., -1., 2., .1], stops=(1., -1.), returning=-2.),
            head([.1]*6, stops=(-1., 1.), returning=-3.)])
        self.assertTrue(result["comparable"], result)
        self.assertTrue(result["model_completed"])
        self.assertEqual(executor.counters["motor_dispatches"], 0)
        self.assertEqual(executor.counters["joint_commands"], 0)
        self.assertEqual(len(runtime.inputs), 2)
        first=json.loads((executor.directory / "stop-fixture/decision-001/interpretation.json").read_bytes())
        self.assertEqual(first["kind"], "stop_turn")

    def test_all_nine_outputs_must_be_finite_even_when_stop_would_win(self):
        _, spec, _, fixture, _ = self.automatic()
        for index in range(9):
            for invalid in (float("nan"),float("inf"),-float("inf")):
                values=[.1]*6+[1.,1.,-1.]
                values[index]=invalid
                raw={"motors":values[:6],"stop_logits":values[6:8],"return_logit":values[8]}
                with self.subTest(index=index,invalid=str(invalid)), self.assertRaises(ValueError):
                    staged("robot_runtime").decode_proposal(raw,fixture.initial,spec)
        self.assertEqual(fixture.calls, [])

    def test_legacy_conflicting_controls_and_nonstop_negative_return_remain_rejected(self):
        robot=staged("robot_runtime")
        for raw in (head([.02,0,0,0,0,0],stops=(1.,1.)), head(stops=(1.,1.)),
                    head([.01,0,0,0,0,0],returning=-1.)):
            with self.assertRaises(ValueError):
                robot.decode_proposal(raw,self.fixture.initial,self.spec)
        _,spec,_,fixture,_=self.automatic()
        with self.assertRaisesRegex(ValueError,"unsupported_action_mode"):
            robot.decode_proposal(head([.1]*6,returning=-1.),fixture.initial,spec)

    def test_current_stop_priority_rules_are_injected_into_actual_model_input(self):
        result, _, _, runtime=self.execute([head([.1]*6,stops=(1.,1.),returning=-1.)])
        self.assertTrue(result["model_completed"])
        rules=staged("simulator_speed_session").CURRENT_RULES
        self.assertIn(rules,str(runtime.inputs[0]["messages"]))
        self.assertIn("stop_movement",rules)
        self.assertIn("stop_turn",rules)
        self.assertEqual(runtime.inputs[0]["provenance"]["movement_policy"],staged("simulator_speed_session").MOVEMENT_POLICY)

    def test_eos_without_action_marker_stays_nonnatural_and_never_dispatches_motors(self):
        class EosRuntime(ModelRuntime):
            def __init__(self):super().__init__([])
            def decide(self,live,log,decision_id):
                self.inputs.append(deepcopy(live))
                context=log.start_decision(decision_id,live)
                return log.finish_decision(context,{"stop_reason":"eos","generated_text":"CPU eos","generated_token_ids":[2],"raw_head":None},[])
        result,executor,_,runtime=self.execute([],runtime=EosRuntime())
        self.assertEqual(result["end_status"],"no_action_marker_eos")
        self.assertFalse(result["model_completed"])
        self.assertFalse(result["goal_met"])
        self.assertEqual(executor.counters["motor_dispatches"],0)
        self.assertEqual(len(runtime.inputs),1)


class KnownContinuationTests(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_available(), "Run with CUDA_VISIBLE_DEVICES=-1")
        self.assertFalse(torch.cuda.is_initialized())
        self.temp = tempfile.TemporaryDirectory(prefix="astra-known-continuation-cpu-")
        self.addCleanup(self.temp.cleanup)
        self.root, self.index = Path(self.temp.name), 0
        for target in ("socket.socket", "subprocess.Popen", "subprocess.run"):
            guard = patch(target, side_effect=AssertionError("No network/process starts in continuation fixtures"))
            guard.start()
            self.addCleanup(guard.stop)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def actual_config(self):
        return json.loads((ROOT / "milestones/astra-large-goals-20261116/configs/G01-stop-priority-upgrade.draft.json").read_bytes())

    def fixture(self):
        self.index += 1
        root=self.root/f"restoration-{self.index}"
        root.mkdir()
        def runtime():
            value=TextScopeRuntime()
            language=value.model.backbone.base_model.model.model.language_model
            language.layers[23].mlp.down_proj.base_layer=torch.nn.Linear(12,1024,bias=False,dtype=torch.bfloat16)
            with torch.no_grad():language.layers[23].mlp.down_proj.base_layer.weight.fill_(1.)
            language.layers[23].mlp.down_proj.base_layer.weight.requires_grad_(False)
            value.reasoning_enabled=False
            return value
        prior=runtime()
        from src.astra_loop.goal_runner import GoalCandidateManager as PriorManager
        from src.astra_loop.weight_versions import WeightVersionStore as PriorStore
        original=PriorManager(prior,root/"old-candidates","FULL",analysis_admitted=lambda:True)
        matrix=PREFIX+"23.mlp.down_proj.base_layer.weight"
        identifiers=["pan206-v1","pan-two-v2","pan-return-v3","pan-feedback-v4"]
        records=[]
        for number,identifier in enumerate(identifiers):
            columns=10 if number==3 else 2
            requested=[{"name":matrix,"column":column,"rows":list(range(1024)),"deltas":[.25*(number+1)]*1024}
                       for column in range(columns)]
            saved=original.propose(identifier,requested)
            records.append({"record":{k:v for k,v in saved.items() if k!="manifest_ref"},"manifest_ref":saved["manifest_ref"]})
        original.apply(identifiers[-1])
        old_store=PriorStore(prior,original,root/"old-versions",original_checkpoint=prior.identity["checkpoint"])
        saved_ref=old_store.snapshot("old-final-run",identifiers[-1],run_id="u1-v4")
        snapshot=read_reference(saved_ref)
        config=self.actual_config()
        catalog=json.loads(Path(config["recovery"]["complete_request_ledger_ref"]["path"]).read_bytes())["requests"]
        results=json.loads(Path(config["recovery"]["complete_results_ref"]["path"]).read_bytes())
        control=json.loads(Path(config["recovery"]["current_control_reconciliation_ref"]["path"]).read_bytes())
        state={"counts":{"python_executions":17,"model_tests":6},
               "counters":deepcopy(config["recovery"]["restore_counters"]),"counter_sequence":77,
               "results":results["results"],"used_run_ids":results["used_run_ids"],
               "requests":{key:{"sha256":entry["started"]["sha256"],"receipt":entry["receipt"]} for key,entry in catalog.items()},
               "candidates":records,"selected_version":identifiers[-1],
               "selected_tensor_hashes":{matrix:hashlib.sha256(prior.read_weight(matrix).tobytes()).hexdigest()},
               "selected_weight_version_ref":saved_ref,"selected_weight_snapshot":snapshot,"reload_sequence":6,
               "reconciled_state":control["after_state"],"parent_activation_hashes":{},"incoming_weight_version_ref":None,
               "parent_inventory_ref":config["recovery"]["parent_inventory_ref"],"parent_claim_ref":config["recovery"]["parent_claim_ref"]}
        current=runtime()
        spec=fixture_spec(root/"assets")
        config.update(project_root=str(root),_known_goal_continuation_state=state)
        manager=staged("goal_runner").GoalCandidateManager(current,root/"new-candidates","FULL")
        store=staged("weight_versions").WeightVersionStore(current,manager,root/"new-versions",original_checkpoint=current.identity["checkpoint"])
        manager.weight_versions=store
        robot=FastRobot(root/"runs",spec)
        service=staged("goal_runner").GoalService(config,current,robot,manager,root/"service")
        return root,config,state,service,robot,manager,prior,catalog

    def test_real_sealed_parent_metadata_preserves37_receipts_four_candidates_and17_6_counts(self):
        config=self.actual_config()
        helper=staged("known_goal_continuation")
        state=helper.verify_known_goal_continuation(config,process_fn=lambda _:None,listeners_fn=lambda _:[])
        self.assertEqual(state["counts"],{"python_executions":17,"model_tests":6})
        self.assertEqual(state["counter_sequence"],77)
        self.assertEqual(len(state["requests"]),37)
        self.assertEqual(len(state["results"]),6)
        self.assertEqual(len(state["candidates"]),4)
        self.assertFalse(state["results"][0]["comparable"])
        self.assertEqual(state["selected_version"],"pan-feedback-v4")
        selected=next(c["record"] for c in state["candidates"] if c["record"]["candidate_id"]==state["selected_version"])
        self.assertEqual(selected["effective_changes"],10240)
        self.assertEqual(state["selected_weight_version_ref"]["sha256"],"e2ff3e082fa8919a4c8cd426ba99f1ceab09fe0e04113e7b12d8771107392cbf")
        self.assertEqual(config["_known_goal_continuation_state"],state)

    def test_fixed_continuation_rejects_wrong_goal_reasoning_attempt_or_incoming_fork(self):
        helper=staged("known_goal_continuation")
        for changed in ("goal","reasoning","attempt","incoming","output"):
            config=self.actual_config()
            if changed=="goal":config["goal"]["case_id"]="OTHER"
            elif changed=="reasoning":config["reasoning_enabled"]=True
            elif changed=="attempt":config["recovery"]["attempt_id"]="fork"
            elif changed=="incoming":config["incoming_weight_version_ref"]={"path":"fork","sha256":"0"*64}
            else:config["output_directory"]=str(self.root/"fork-output")
            with self.subTest(changed=changed),self.assertRaises(ValueError):
                helper.verify_known_goal_continuation(config,process_fn=lambda _:None,listeners_fn=lambda _:[])

    def test_tiny_restoration_regenerates_four_legacy_versions_and10240_values_exactly_in_place(self):
        root,config,state,service,robot,manager,prior,catalog=self.fixture()
        model=service.runtime.model
        pointers={name:p.data_ptr() for name,p in model.named_parameters()}
        restored=staged("known_goal_continuation").restore_known_goal_continuation(config,service,robot,manager,root)
        self.assertIs(service.runtime.model,model)
        self.assertEqual({name:p.data_ptr() for name,p in model.named_parameters()},pointers)
        for name,_ in model.named_parameters():
            np.testing.assert_array_equal(service.runtime.read_weight(name),prior.read_weight(name))
        for item in state["candidates"]:
            actual=manager.candidates[item["record"]["candidate_id"]]
            self.assertEqual({key:value for key,value in actual.items() if key!="manifest_ref"},item["record"])
        self.assertEqual(manager.candidates["pan-feedback-v4"]["effective_changes"],10240)
        self.assertEqual(service.counts,{"python_executions":17,"model_tests":6})
        self.assertEqual(robot.counters,state["counters"])
        self.assertEqual(robot.counter_sequence,77)
        self.assertEqual(service.results,state["results"])
        self.assertEqual(service.used_run_ids,set(state["used_run_ids"]))
        self.assertEqual(set(service.inherited_requests),set(catalog))
        summary=read_reference(restored)
        self.assertFalse(summary["ordinary_snapshot_used_as_goal_baseline"])
        self.assertFalse(summary["counts_refilled"])
        self.assertFalse(summary["old_python_namespace_executed"])
        self.assertEqual(summary["next_analysis_number"],18)
        self.assertEqual(summary["next_rollout_number"],7)

    def test_old_stop_receipt_is_cached_without_stopping_new_service_and_no_run_replay_or_refund(self):
        root,config,state,service,robot,manager,_,catalog=self.fixture()
        staged("known_goal_continuation").restore_known_goal_continuation(config,service,robot,manager,root)
        stop_id=next(key for key,entry in catalog.items() if entry["started"]["request"]["operation"]=="stop")
        request=catalog[stop_id]["started"]["request"]
        self.assertEqual(service.request(stop_id,"stop",request["arguments"]),catalog[stop_id]["receipt"])
        self.assertFalse(service.stop.is_set())
        before=deepcopy(service.counts)
        used_run=state["used_run_ids"][-1]
        self.assertFalse(service.request("cannot-replay","run",{"run_id":used_run,"version_id":state["selected_version"]})["ok"])
        self.assertEqual(service.counts,before)
        self.assertEqual(robot.calls,[])
        reply=service.request("new-rollout","run",{"run_id":"new-seventh-rollout","version_id":state["selected_version"]})
        self.assertTrue(reply["ok"],reply)
        self.assertEqual(service.counts,{"python_executions":17,"model_tests":7})
        self.assertEqual(len(robot.calls),1)

    def test_wrong_runtime_reasoning_or_incoming_baseline_is_refused_before_candidate_saves(self):
        for changed in ("runtime-thinking","incoming"):
            root,config,state,service,robot,manager,_,_=self.fixture()
            if changed=="runtime-thinking":service.runtime.reasoning_enabled=True
            else:state["incoming_weight_version_ref"]={"path":"bad","sha256":"0"*64}
            with self.subTest(changed=changed),self.assertRaises(ValueError):
                staged("known_goal_continuation").restore_known_goal_continuation(config,service,robot,manager,root)
            self.assertEqual(manager.candidates,{})
            self.assertEqual(robot.calls,[])

    def test_legacy_v4_and_whole_versions_switch_exactly_with_explicit_retain_or_goal_baseline(self):
        root,config,state,service,robot,manager,prior,_=self.fixture()
        staged("known_goal_continuation").restore_known_goal_continuation(config,service,robot,manager,root)
        matrix=PREFIX+"23.mlp.down_proj.base_layer.weight"
        attention=PREFIX+"0.self_attn.q_proj.base_layer.weight"
        pointers={name:p.data_ptr() for name,p in service.runtime.model.named_parameters()}
        for identifier,retain in (("retain-v4",True),("attention-only",False)):
            mapping=f"{{{matrix!r}:load({matrix!r}), {attention!r}:a}}" if retain else f"{{{attention!r}:a}}"
            code=f"a=load({attention!r});a[0,0]=np.float32(1.25);save_tensor_edit({identifier!r},{mapping})"
            result=service.request(identifier,"analysis",{"code":code})
            self.assertTrue(result["ok"],result)
        self.assertEqual(service.counts,{"python_executions":19,"model_tests":6})
        self.assertTrue(service.request("select-retain","select",{"id":"retain-v4"})["ok"])
        np.testing.assert_array_equal(service.runtime.read_weight(matrix),prior.read_weight(matrix))
        self.assertEqual(service.runtime.read_weight(attention)[0,0],1.25)
        self.assertTrue(service.request("select-omit","select",{"id":"attention-only"})["ok"])
        np.testing.assert_array_equal(service.runtime.read_weight(matrix),np.ones((1024,12),dtype=np.float32))
        self.assertTrue(service.request("select-legacy","select",{"id":"pan-feedback-v4"})["ok"])
        for name,_ in service.runtime.model.named_parameters():
            np.testing.assert_array_equal(service.runtime.read_weight(name),prior.read_weight(name))
        self.assertEqual({name:p.data_ptr() for name,p in service.runtime.model.named_parameters()},pointers)
        self.assertEqual(robot.calls,[])

    def test_attachment_accepts_current_partial_pose_and_refuses_archived_start(self):
        helper=staged("known_goal_continuation")
        config=self.actual_config()
        current=json.loads(Path(config["recovery"]["current_control_reconciliation_ref"]["path"]).read_bytes())["after_state"]
        config["_known_goal_continuation_state"]={"reconciled_state":current}
        folder=self.root/"attachment";folder.mkdir()
        write_new_json(folder/"before.json",current);write_new_json(folder/"after.json",current)
        report=write_new_json(folder/"report.json",{"starting_state_raw_ref":"before.json","ending_state_raw_ref":"after.json"})
        helper.verify_known_goal_attachment(config,{"preflight_report":report})
        wrong=deepcopy(current);wrong["joints"][0]["position"]=config["goal"]["start"]["positions"]["shoulder_pan"]
        (folder/"after.json").write_text(json.dumps(wrong),encoding="utf-8")
        with self.assertRaises(ValueError):helper.verify_known_goal_attachment(config,{"preflight_report":report})

    def test_completed_request_receipts_refuse_unknown_or_changed_evidence(self):
        helper=staged("known_goal_continuation")
        folder=self.root/"requests-fixture";request_folder=folder/"service/requests/one";request_folder.mkdir(parents=True)
        request={"operation":"stop","arguments":{}}
        from src.astra_loop.run_logs import canonical
        started={"request_id":"one","sha256":hashlib.sha256(canonical(request).encode()).hexdigest(),"request":request}
        start_ref=write_new_json(request_folder/"started.json",started)
        receipt={"ok":True,"result":{"cooperative_stop_requested":True}}
        receipt_ref=write_new_json(request_folder/"result.json",receipt)
        entry={"started_ref":start_ref,"receipt_ref":receipt_ref,"started":started,"receipt":receipt}
        _,cached=helper._requests(self.root,(folder,),{"requests":{"one":entry}})
        self.assertEqual(cached["one"]["receipt"],receipt)
        unknown={"ok":False,"status":"in_progress_no_replay"}
        (request_folder/"result.json").write_text(json.dumps(unknown),encoding="utf-8")
        altered={**entry,"receipt_ref":reference(request_folder/"result.json"),"receipt":unknown}
        with self.assertRaises(ValueError):helper._requests(self.root,(folder,),{"requests":{"one":altered}})
        with self.assertRaises(ValueError):helper._requests(self.root,(folder,),{"requests":{"one":entry}})

    def test_allowance_history_refuses_refunds_or_omitted_consumed_requests(self):
        helper=staged("known_goal_continuation")
        folder=self.root/"accounting";events=folder/"service/allowance-events";events.mkdir(parents=True)
        request={"started":{"request":{"operation":"analysis"}}}
        event={"kind":"python_executions","request_id":"analysis-one","counts":{"python_executions":1,"model_tests":0},
               "refund_allowed":False,"experiment_id":helper.EXPERIMENT,"goal_id":"G01"}
        write_new_json(events/"0001.json",event)
        allowed={"python_executions":300,"model_tests":50}
        self.assertEqual(helper._accounting((folder,),{"analysis-one":request},allowed),event["counts"])
        refunded={**event,"refund_allowed":True}
        (events/"0001.json").write_text(json.dumps(refunded),encoding="utf-8")
        with self.assertRaises(ValueError):helper._accounting((folder,),{"analysis-one":request},allowed)
        (events/"0001.json").write_text(json.dumps(event),encoding="utf-8")
        with self.assertRaises(ValueError):helper._accounting((folder,),{"analysis-one":request,"missing-consumed":request},allowed)


def relevant_regression_suite():
    """Bind retained cancellation/speed/lease behavior to the new staged code.

    The old MLP-only protection expectations and previous continuation/source
    identities are deliberately superseded, not silently reported as passing.
    """
    from tests import test_astra_turn_cancel as cancel
    from tests import test_astra_goal_lease_repair as lease
    cancel.goal_module=staged("goal_runner")
    cancel.ALIAS=ALIAS
    cancel.robot_module=staged("robot_runtime")
    cancel.runtime_module=staged("model_runtime")
    cancel.head_module=staged("head_observation")
    keep=("test_actual_processor_thinking_opens_real_think_block_and_false_matches_training_prefix",
          "test_cancellation_on_marker_wins_and_never_dispatches_a_head_action",
          "test_concurrent_cancel_turn_names_active_generation_and_consumes_no_extra_allowance",
          "test_config_defaults_thinking_true_but_keeps_explicit_current_false_and_rejects_nonbool",
          "test_legacy_runtime_keeps_three_argument_decide_and_refuses_capability_claim",
          "test_mid_generation_cancel_logs_exact_partial_ids_text_reason_without_head_or_replay",
          "test_old_cancel_receipt_or_stale_run_id_cannot_cancel_next_generation",
          "test_pre_generation_cancel_preserves_empty_output_and_skips_generator_replay_head",
          "test_reasoning_defaults_on_explicit_false_survives_head_wrapper_and_is_logged",
          "test_unchanged_non_cancelled_marker_and_eos_paths_still_complete",
          "test_whole_experiment_and_end_run_signals_keep_their_real_cancel_reason")
    suite=unittest.TestSuite(cancel.TurnCancelTests(name) for name in keep)
    lease.goal=staged("goal_runner")
    lease.decode_proposal=staged("robot_runtime").decode_proposal
    lease.SimulatorSpeedSession=staged("simulator_speed_session").SimulatorSpeedSession
    lease.SimulatorSpeedTransport=staged("simulator_speed_session").SimulatorSpeedTransport
    lease.CURRENT_RULES=staged("simulator_speed_session").CURRENT_RULES
    for name in ("test_auto_session_sends_six_exact_targets_and_counts_six_joint_commands",
                 "test_auto_session_refuses_changed_target_missing_caps_or_wrong_advertised_policy",
                 "test_failed_renewal_during_inference_blocks_the_next_motor_without_retry",
                 "test_background_renewal_finishes_and_joins_before_model_stop_releases_control"):
        suite.addTest(lease.LeaseRepairTests(name))
    return suite


if __name__ == "__main__":
    unittest.main(verbosity=2)
