"""CPU-only tests for restoring an Astra run from its records directory."""
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import threading
import traceback
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.astra_loop.recovery import ResumeStore, restore_model


RUN2_FIXTURES = Path(__file__).resolve().parents[1] / "docs" / "astra-trials" / "run-2" / "tests"
RUN2_TRIALS = (11, 12, 57, 59, 102)
RUN2_LIMITS = {"python_executions": 300, "model_tests": 50, "wall_seconds": 3600}
EDITABLE_TENSOR = "backbone.base_model.model.model.language_model.layers.0.mlp.down_proj.base_layer.weight"


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return reference(path)


def fixture_tools():
    with patch.object(sys, "path", [str(RUN2_FIXTURES), *sys.path]):
        from layer_selection_fixtures import seal_fixture
        from test_benchmark_contract import runtime
        from test_edit_allowance import make_model

    return make_model, seal_fixture, runtime


def cpu_runtime(directory):
    make_model, _, runtime = fixture_tools()
    model = make_model()
    checkpoint_file = directory / "B0.json"
    checkpoint = {"path": str(checkpoint_file), "manifest_sha256": reference(checkpoint_file)["sha256"]}
    allowance = runtime("edit_allowance").EditAllowance.attach(model, checkpoint, directory / "B0-store")
    return SimpleNamespace(model=model, edit_allowance=allowance, identity={"checkpoint": checkpoint},
                           version_id="baseline", architecture=lambda: {"device": "cpu"})


class NoSimulation:
    uncertain = False

    def __init__(self):
        self.request = Mock(side_effect=AssertionError("The fixture cannot issue simulator requests"))


def make_runner(root, runtime, client, trial_fn, *, resume=False, session="fixture-one", fresh=False):
    _, _, import_runtime = fixture_tools()
    binding = {"config_ref": reference(root / "config.json")}
    return import_runtime("edit_runner").EditRunner(
        runtime, client, {trial_id: {} for trial_id in RUN2_TRIALS}, [], root / "runner-records",
        trial_fn=trial_fn, experiment_limits=RUN2_LIMITS, resume_store=ResumeStore(root / "resume.json", binding),
        resume=resume, simulator_identity={"session_id": session}, fresh_simulator=fresh,
    )


def request(runner, request_id, method, **arguments):
    return runner.dispatch({"request_id": request_id, "method": method, "arguments": arguments})


def completed_fixture_trial(runtime, client, trials, trial_id, manuals, directory, *, run_id, **unused):
    directory.mkdir(parents=True)
    audit = runtime.edit_allowance.audit_current()
    result = {"trial_id": trial_id, "run_id": run_id, "end_source": "qwen_stop",
              "checkpoint": runtime.identity, "version_id": runtime.version_id,
              "starting_edit_allowance_audit": audit, "ending_edit_allowance_audit": audit,
              "last_available_observation": {"status": "confirmed", "frame_timing": "current_explicit_step"},
              "evaluator": {"trial_id": trial_id, "official_success": False, "objects_in_bin": 1, "object_count": 4,
                            "score_source": "current_official_diagnostics", "end_source": "qwen_stop"}}
    result["result_ref"] = write_json(directory / "result.json", result)
    return result


def busy_trial_process(root, admitted_reply):
    """Spawn only a disposable process and stop it at a durable trial boundary."""
    try:
        entered = threading.Event()
        hold = threading.Event()

        def trial_waiting(*args, **kwargs):
            entered.set()
            hold.wait()

        root = Path(root)
        runner = make_runner(root, cpu_runtime(root), NoSimulation(), trial_waiting)
        reply = request(runner, "admission", "run_trial", trial_id=11, run_id="before-crash")
        if not reply["ok"] or not entered.wait(20):
            raise AssertionError(reply)
        admitted_reply.send(reply)
        hold.wait()
    except Exception:
        admitted_reply.send({"fixture_error": traceback.format_exc()})
    finally:
        admitted_reply.close()


class ResumeStoreTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()

    def make_run(self, name, *, version="edited-1", attempt="corrected-1"):
        directory = self.root / name
        directory.mkdir()
        checkpoint = write_json(directory / "original.json", {"format": "CPU fixture"})
        binding = {"config_ref": write_json(directory / "config.json", {"scene": name})}
        payload = directory / "native.bf16"
        payload.write_bytes(b"\x81\x3f\x01\x80\x00\x00")
        snapshot = write_json(directory / "weights.json", {"tensor_ref": reference(payload)})
        model = {
            "original_checkpoint": {
                "path": checkpoint["path"],
                "manifest_sha256": checkpoint["sha256"],
            },
            "version_id": version,
            "manifest_ref": snapshot if version != "baseline" else None,
            "state_sha256": reference(payload)["sha256"],
        }
        progress = {
            "counts": {name: {"model_tests": 1, "python_executions": 3}},
            "used_run_ids": [attempt],
            "requests": {attempt: {"ok": True}},
            "completed_trials": [{"run_id": attempt, "version_id": version}],
        }
        simulator = {"scene_id": name, "state": "known", "last_observation": "confirmed"}
        path = directory / "resume.json"
        return path, binding, {"model": model, "progress": progress, "simulator": simulator}

    def test_same_loader_reads_two_distinct_runs_with_independent_progress(self):
        first = self.make_run("pick-red")
        second = self.make_run("place-green", version="edited-2", attempt="retake-2")
        for path, binding, expected in (first, second):
            saved = ResumeStore(path, binding).save(**expected)
            self.assertEqual(saved, reference(path))
            resumed = ResumeStore(path, binding).load()
            self.assertEqual(resumed, {"schema_version": 1, "binding": binding, **expected})
        with self.assertRaises(ValueError):
            ResumeStore(first[0], second[1]).load()

    def test_restore_uses_verified_snapshot_and_exact_audited_state(self):
        path, binding, saved = self.make_run("restore")
        expected = saved["model"]
        # Relative snapshot references are resolved from the record directory.
        relative_saved = deepcopy(saved)
        relative_saved["model"]["manifest_ref"]["path"] = "weights.json"
        ResumeStore(path, binding).save(**relative_saved)
        manifest = ResumeStore(path, binding).load()
        self.assertEqual(manifest["model"]["manifest_ref"], expected["manifest_ref"])
        actual_values = bytearray()

        def apply_overlay(snapshot, version):
            self.assertEqual(version, expected["version_id"])
            self.assertEqual(snapshot, expected["manifest_ref"])
            ref = json.loads(Path(snapshot["path"]).read_bytes())["tensor_ref"]
            tensor_path = Path(ref["path"])
            self.assertEqual(reference(tensor_path), ref)
            actual_values.extend(tensor_path.read_bytes())

        def audit_model():
            return {"current_state_sha256": hashlib.sha256(actual_values).hexdigest()}

        loaded = restore_model(manifest, original_checkpoint=expected["original_checkpoint"],
                               restore_version=apply_overlay, audit_current=audit_model)
        self.assertEqual(bytes(actual_values), b"\x81\x3f\x01\x80\x00\x00")
        self.assertEqual(loaded["current_state_sha256"], expected["state_sha256"])

    def test_baseline_audits_original_without_loading_an_overlay(self):
        path, binding, saved = self.make_run("baseline", version="baseline")
        ResumeStore(path, binding).save(**saved)
        baseline = saved["model"]
        restore = Mock()
        audit = {"version_id": "baseline", "current_state_sha256": baseline["state_sha256"]}
        self.assertEqual(restore_model(ResumeStore(path, binding).load(),
                                        original_checkpoint=baseline["original_checkpoint"],
                                        restore_version=restore, audit_current=lambda: audit), audit)
        restore.assert_not_called()

    def test_changed_binding_or_snapshot_fails_before_mutating_weights(self):
        path, binding, saved = self.make_run("unsafe")
        store = ResumeStore(path, binding)
        store.save(**saved)
        manifest = store.load()
        model = saved["model"]
        restore, audit = Mock(), Mock()
        wrong_checkpoint = {**model["original_checkpoint"], "manifest_sha256": "0" * 64}
        with self.assertRaises(ValueError):
            restore_model(manifest, original_checkpoint=wrong_checkpoint,
                          restore_version=restore, audit_current=audit)
        restore.assert_not_called()
        audit.assert_not_called()

        snapshot = Path(model["manifest_ref"]["path"])
        original = snapshot.read_bytes()
        snapshot.write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            store.load()
        with self.assertRaises(ValueError):
            restore_model(manifest, original_checkpoint=model["original_checkpoint"],
                          restore_version=restore, audit_current=audit)
        restore.assert_not_called()
        snapshot.write_bytes(original)

        Path(binding["config_ref"]["path"]).write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            store.load()

    def test_mismatched_weight_state_rejects_restore(self):
        path, binding, saved = self.make_run("wrong-result")
        store = ResumeStore(path, binding)
        store.save(**saved)
        model = saved["model"]
        restore = Mock()
        with self.assertRaises(ValueError):
            restore_model(store.load(), original_checkpoint=model["original_checkpoint"],
                          restore_version=restore,
                          audit_current=lambda: {"current_state_sha256": "0" * 64})
        restore.assert_called_once_with(model["manifest_ref"], model["version_id"])

    def test_failed_manifest_replacement_keeps_last_published_state(self):
        path, binding, saved = self.make_run("atomic")
        store = ResumeStore(path, binding)
        store.save(**saved)
        before = path.read_bytes()
        replacement = deepcopy(saved)
        replacement["progress"]["counts"]["atomic"]["model_tests"] = 2
        with patch.object(os, "replace", side_effect=OSError("fixture interruption")):
            with self.assertRaisesRegex(OSError, "fixture interruption"):
                store.save(**replacement)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(ResumeStore(path, binding).load()["progress"], saved["progress"])


class RestartIntegrationTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        self.config_ref = write_json(self.root / "config.json", {"suite": "restart fixture"})
        write_json(self.root / "B0.json", {"fixture": "existing deterministic CPU model"})

    def test_fresh_simulator_requires_the_actual_native_process_creation(self):
        _, _, import_runtime = fixture_tools()
        from src.pretraining.control import native_creation

        runner_module = import_runtime("edit_runner")
        worker_module = import_runtime("isaac_worker")
        self.assertIs(worker_module.native_creation, native_creation)
        birth = native_creation(os.getpid())
        self.assertTrue(birth)
        records = self.root / "worker-records"
        records.mkdir()
        commit = import_runtime("benchmark_contract").COMMIT
        config = {"benchmark": {"commit": commit}}
        client = NoSimulation()
        client.directory = self.root
        client.ready = {"session_id": "fixture", "pid": os.getpid(), "worker_records": str(records),
                        "info": {"benchmark_commit": commit, "trials": list(RUN2_TRIALS)}}
        ready_path = self.root / "ready.json"
        write_json(ready_path, client.ready)
        _, fresh = runner_module.attached_simulator(client, config)
        self.assertFalse(fresh, "A legacy ready file without process creation cannot lift the uncertainty block")

        client.ready["native_creation"] = birth + "-stale"
        write_json(ready_path, client.ready)
        with self.assertRaisesRegex(ValueError, "no longer running.*process identity"):
            runner_module.attached_simulator(client, config)

        client.ready["native_creation"] = birth
        ready_ref = write_json(ready_path, client.ready)
        identity, fresh = runner_module.attached_simulator(client, config)
        self.assertTrue(fresh)
        self.assertEqual(identity["native_creation"], birth)
        self.assertEqual(identity["ready_ref"], ready_ref)
        client.request.assert_not_called()

    def test_main_resumes_after_startup_saved_state_before_the_owner_binding(self):
        make_model, _, import_runtime = fixture_tools()
        module = import_runtime("edit_runner")
        run2 = RUN2_FIXTURES.parent
        config = json.loads((run2 / "config/run2.json").read_bytes())
        source = run2 / "vendor/so101_bench"
        config["project_root"] = str(self.root)
        config["manual_refs"] = [self.config_ref]
        config["checkpoint"] = {"path": "B0.json", "manifest_sha256": reference(self.root / "B0.json")["sha256"]}
        config["output_directory"] = str(run2 / "records")
        config["benchmark"].update(repository_root=str(source), assets_root=str(source / "assets"),
                                   episodes_jsonl=str(source / "tasks/val_set.jsonl"),
                                   layouts_jsonl=str(source / "tasks/layouts/val_set_layouts.jsonl"))
        allowance_store = self.root / "new-allowance"
        config["edit_allowance"]["store"] = str(allowance_store)
        config_ref = write_json(self.root / "entrypoint.json", config)
        owner = allowance_store / "batch-runner-binding.json"
        directory = self.root / "data" / "astra_runs" / "incomplete-start"
        session = self.root / "session"
        records = session / "worker-records"
        records.mkdir(parents=True)
        client = NoSimulation()
        client.directory = session
        client.ready = {"session_id": "fixture", "pid": os.getpid(), "native_creation": module.native_creation(os.getpid()),
                        "worker_records": str(records), "info": {"benchmark_commit": config["benchmark"]["commit"],
                                                                    "trials": list(RUN2_TRIALS)}}
        write_json(session / "ready.json", client.ready)

        def checkpoint_loader(path, manifest_sha256, *, device):
            return make_model(), None, {"checkpoint": {"path": str(path), "manifest_sha256": manifest_sha256}}

        def runtime_factory(model, processor, proof, **settings):
            return SimpleNamespace(model=model, identity=proof, version_id="baseline", architecture=lambda: {"device": "cpu"})

        publish_record = module.durable_record

        def stop_before_binding(path, value):
            if path == owner:
                self.assertTrue((directory / "resume.json").is_file())
                raise OSError("fixture stopped before publishing owner binding")
            return publish_record(path, value)

        args = ["serve", "--config", config_ref["path"], "--session-directory", str(session),
                "--runner-directory", str(directory)]
        with patch.object(sys, "path", sys.path.copy()), \
             patch.object(module, "MailboxClient", side_effect=lambda *args: nullcontext(client)), \
             patch.object(module, "load_checkpoint", side_effect=checkpoint_loader) as load, \
             patch.object(module, "runtime_class", return_value=runtime_factory), \
             patch.object(module, "serve_runner") as serve:
            with patch.object(module, "durable_record", side_effect=stop_before_binding):
                with self.assertRaisesRegex(OSError, "stopped before publishing owner binding"):
                    module.main(args)
            self.assertTrue((directory / "resume.json").is_file())
            self.assertFalse(owner.exists())
            serve.assert_not_called()
            self.assertEqual(module.main([*args, "--resume"]), 0)

        self.assertEqual(load.call_count, 2)
        resume_runner = serve.call_args.args[0]
        self.assertEqual(serve.call_count, 1)
        self.assertTrue(serve.call_args.kwargs["resume"])
        self.assertEqual(json.loads(owner.read_bytes())["runner_directory"], str(directory))
        self.assertEqual(resume_runner.counts, {str(trial): {"model_tests": 0, "python_executions": 0} for trial in RUN2_TRIALS})
        self.assertIsNone(resume_runner.last_trial)
        client.request.assert_not_called()

    def test_fresh_native_model_restores_exact_bfloat16_bits_through_allowance(self):
        import torch

        _, seal_fixture, _ = fixture_tools()
        original_runtime = cpu_runtime(self.root)
        allowance = original_runtime.edit_allowance
        seal_fixture(allowance, self.root / "disposable-original-trials")
        name = EDITABLE_TENSOR
        value = dict(original_runtime.model.named_parameters())[name].detach().clone()
        value.reshape(-1)[0] = 1.0078125  # The next representable bfloat16 value after 1.
        allowance.apply(allowance.prepare({name: value}), "picked-version")
        saved = allowance.snapshot(self.root / "snapshot", "picked-version")
        store = ResumeStore(self.root / "resume.json", {"config_ref": self.config_ref})
        store.save(model={"original_checkpoint": original_runtime.identity["checkpoint"],
                          "version_id": "picked-version", "manifest_ref": saved,
                          "state_sha256": allowance.audit_current()["current_state_sha256"]},
                   progress={"completed_trials": []}, simulator={"state": "known"})

        new_runtime = cpu_runtime(self.root)
        actual = dict(new_runtime.model.named_parameters())[name].detach()
        self.assertFalse(torch.equal(actual.view(torch.int16), value.view(torch.int16)))
        proof = restore_model(store.load(), original_checkpoint=new_runtime.identity["checkpoint"],
                              restore_version=new_runtime.edit_allowance.restore,
                              audit_current=new_runtime.edit_allowance.audit_current)
        self.assertTrue(torch.equal(actual.view(torch.int16), value.view(torch.int16)))
        self.assertEqual(proof["current_changed_scalars"], 1)
        self.assertEqual(proof["version_id"], "picked-version")
        self.assertFalse(torch.cuda.is_initialized())

    def test_resume_restores_completed_result_counts_and_cached_request(self):
        before = make_runner(self.root, cpu_runtime(self.root), NoSimulation(), completed_fixture_trial)
        admitted = request(before, "first-request", "run_trial", trial_id=11, run_id="completed-run")
        self.assertTrue(admitted["ok"], admitted)
        before.trial_thread.join(20)
        self.assertFalse(before.trial_thread.is_alive())
        initial = request(before, "before-restart", "status")["result"]
        self.assertTrue(initial["last_trial"]["ok"], initial)

        client = NoSimulation()
        trial = Mock(side_effect=AssertionError("Restore must not execute a trial"))
        resumed = make_runner(self.root, cpu_runtime(self.root), client, trial, resume=True)
        after = request(resumed, "after-restart", "status")["result"]
        self.assertEqual(after["last_trial"], initial["last_trial"])
        self.assertEqual(after["completed_trials"], initial["completed_trials"])
        self.assertEqual(after["counts"], initial["counts"])
        self.assertEqual(after["counts"]["11"]["model_tests"], 1)
        duplicate = request(resumed, "first-request", "run_trial", trial_id=11, run_id="completed-run")
        self.assertEqual(duplicate, admitted)
        repeated = request(resumed, "new-id", "run_trial", trial_id=11, run_id="completed-run")
        self.assertFalse(repeated["ok"], repeated)
        self.assertEqual(request(resumed, "after-duplicate", "status")["result"]["counts"], after["counts"])
        client.request.assert_not_called()
        trial.assert_not_called()

    def test_applied_edit_is_saved_and_restored_with_trial_progress(self):
        import torch

        original_runtime = cpu_runtime(self.root)
        runner = make_runner(self.root, original_runtime, NoSimulation(), completed_fixture_trial)
        for trial_id in RUN2_TRIALS:
            run_id = f"original-{trial_id}"
            reply = request(runner, run_id, "run_trial", trial_id=trial_id, run_id=run_id)
            self.assertTrue(reply["ok"], reply)
            runner.trial_thread.join(20)
            self.assertFalse(runner.trial_thread.is_alive())
        diagnostic = request(runner, "original-records", "status")["result"]
        self.assertEqual(len(diagnostic["baseline_result_refs"]), len(RUN2_TRIALS))
        analysis_ref = write_json(self.root / "analysis.json", {"fixture": "layers chosen for software test only"})
        sealed = request(runner, "seal", "seal_layers", layer_indices=[0, 1],
                         baseline_result_refs=diagnostic["baseline_result_refs"], analysis_ref=analysis_ref)
        self.assertTrue(sealed["ok"], sealed)

        value = dict(original_runtime.model.named_parameters())[EDITABLE_TENSOR].detach().clone()
        value.reshape(-1)[0] = 1.0078125
        path = self.root / "candidate.pt"
        torch.save(value, path)
        prepared = request(runner, "prepare", "prepare_candidate", candidate_id="one-native-weight",
                           tensors=[{"name": EDITABLE_TENSOR, "tensor_ref": reference(path)}])
        self.assertTrue(prepared["ok"], prepared)
        applied = request(runner, "apply", "apply_candidate", candidate_id="one-native-weight", version_id="trial-edit")
        self.assertTrue(applied["ok"], applied)
        initial = request(runner, "before-resume", "status")["result"]

        client = NoSimulation()
        restarted_runtime = cpu_runtime(self.root)
        resumed = make_runner(self.root, restarted_runtime, client, completed_fixture_trial, resume=True)
        actual = dict(restarted_runtime.model.named_parameters())[EDITABLE_TENSOR].detach()
        self.assertTrue(torch.equal(actual.view(torch.int16), value.view(torch.int16)))
        after = request(resumed, "after-resume", "status")["result"]
        self.assertEqual(after["version_id"], "trial-edit")
        self.assertEqual(after["edit_allowance"]["current_changed_scalars"], 1)
        self.assertEqual(after["counts"], initial["counts"])
        self.assertEqual(after["baseline_result_refs"], initial["baseline_result_refs"])
        duplicate = request(resumed, "apply", "apply_candidate", candidate_id="one-native-weight", version_id="trial-edit")
        self.assertEqual(duplicate, applied)
        client.request.assert_not_called()
        self.assertFalse(torch.cuda.is_initialized())

    def test_resumed_mailbox_retains_old_submissions_without_dispatching_them(self):
        _, _, import_runtime = fixture_tools()
        before = make_runner(self.root, cpu_runtime(self.root), NoSimulation(), completed_fixture_trial)
        accepted = request(before, "accepted", "run_trial", trial_id=11, run_id="first")
        self.assertTrue(accepted["ok"], accepted)
        before.trial_thread.join(20)
        self.assertFalse(before.trial_thread.is_alive())

        requests, replies = self.root / "requests", self.root / "replies"
        requests.mkdir()
        replies.mkdir()
        write_json(self.root / "ready.json", {"pid": 1, "fixture": "old readiness"})
        for identity, run_id in (("accepted", "first"), ("undelivered", "second")):
            write_json(requests / f"{identity}.json", {"request_id": identity, "method": "run_trial",
                       "arguments": {"trial_id": 11, "run_id": run_id}})

        client = NoSimulation()
        trial = Mock(side_effect=AssertionError("The old mailbox cannot run a trial"))
        resumed = make_runner(self.root, cpu_runtime(self.root), client, trial, resume=True)
        # Exercise the initial reconciliation only. No serving thread or device starts.
        resumed.closed = True
        import_runtime("edit_runner").serve_runner(resumed, self.root, resume=True)
        self.assertEqual(json.loads((replies / "accepted.json").read_bytes()), accepted)
        interrupted = json.loads((replies / "undelivered.json").read_bytes())
        self.assertFalse(interrupted["ok"])
        self.assertEqual(interrupted["error"]["type"], "InterruptedRequest")
        self.assertEqual(request(resumed, "undelivered", "run_trial", trial_id=11, run_id="second"), interrupted)
        self.assertTrue(json.loads((self.root / "ready.json").read_bytes())["resumed"])
        self.assertEqual(resumed.counts["11"]["model_tests"], 1)
        trial.assert_not_called()
        client.request.assert_not_called()

    def test_crashed_admitted_trial_stays_charged_unknown_and_never_reissued(self):
        ctx = multiprocessing.get_context("spawn")
        receive, send = ctx.Pipe(duplex=False)
        child = ctx.Process(target=busy_trial_process, args=(self.root, send))
        child.start()
        send.close()
        try:
            self.assertTrue(receive.poll(45), "The disposable child did not report admission")
            admitted = receive.recv()
            self.assertTrue(admitted.get("ok"), admitted)
        finally:
            receive.close()
            child.terminate()
            child.join(20)
        self.assertFalse(child.is_alive())

        client = NoSimulation()
        trial = Mock(side_effect=AssertionError("Restore must not execute the interrupted trial"))
        resumed = make_runner(self.root, cpu_runtime(self.root), client, trial, resume=True)
        after = request(resumed, "current-state", "status")["result"]
        self.assertIsNone(after["active_trial"])
        self.assertTrue(after["simulator_state_unknown"], after)
        self.assertFalse(after["last_trial"]["ok"], after)
        self.assertEqual(after["last_trial"]["error"]["type"], "InterruptedTrial")
        self.assertEqual(after["counts"]["11"]["model_tests"], 1)
        duplicate = request(resumed, "admission", "run_trial", trial_id=11, run_id="before-crash")
        self.assertEqual(duplicate, admitted)
        blocked = request(resumed, "new-trial", "run_trial", trial_id=11, run_id="after-crash")
        self.assertFalse(blocked["ok"], blocked)
        self.assertEqual(request(resumed, "no-extra-charge", "status")["result"]["counts"], after["counts"])
        client.request.assert_not_called()
        trial.assert_not_called()

        same_session = make_runner(self.root, cpu_runtime(self.root), client, trial, resume=True, fresh=True)
        same = request(same_session, "same-simulator", "status")["result"]
        self.assertTrue(same["simulator_state_unknown"])
        fresh = make_runner(self.root, cpu_runtime(self.root), client, completed_fixture_trial,
                            resume=True, session="fixture-two", fresh=True)
        verified = request(fresh, "fresh-simulator", "status")["result"]
        self.assertFalse(verified["simulator_state_unknown"])
        self.assertEqual(verified["last_trial"], after["last_trial"])
        self.assertEqual(verified["counts"], after["counts"])
        self.assertEqual(request(fresh, "admission", "run_trial", trial_id=11, run_id="before-crash"), admitted)
        restart = request(fresh, "retry-from-start", "run_trial", trial_id=11, run_id="fresh-attempt")
        self.assertTrue(restart["ok"], restart)
        fresh.trial_thread.join(20)
        self.assertFalse(fresh.trial_thread.is_alive())
        self.assertEqual(request(fresh, "after-new-attempt", "status")["result"]["counts"]["11"]["model_tests"], 2)
        client.request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
