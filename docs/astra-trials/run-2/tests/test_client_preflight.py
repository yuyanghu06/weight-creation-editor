"""No-listener client protocol and read-only launch-preflight checks."""
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from test_benchmark_contract import HERE, RUN2, EXPECTED_IDS, official_source, runtime


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="run2-client-fixture-", dir=HERE)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.client, self.contract = runtime("simulator_client"), runtime("benchmark_contract")
        for target in ("socket.socket", "subprocess.Popen", "subprocess.run"):
            guard = patch(target, side_effect=AssertionError("No network/process in Run2 client fixtures"))
            guard.start()
            self.addCleanup(guard.stop)

    def tagged(self, value):
        return self.contract.PROTOCOL_TAG + json.dumps(value) + "\n"

    def session(self):
        directory = self.root / "mailbox"
        directory.mkdir()
        (directory / "requests").mkdir()
        (directory / "replies").mkdir()
        (directory / "ready.json").write_text(json.dumps({"protocol": "run2-mailbox-v1", "session_id": "CPU_FAKE_SESSION"}), encoding="utf-8")
        return directory

    def test_stdio_ignores_diagnostics_and_checks_exact_reply_identity(self):
        reader = io.StringIO("SIMULATOR_LOG\n" + self.tagged({"request_id": "one", "ok": True, "result": {"measured": 1}}))
        writer = io.StringIO()
        client = self.client.JsonLineClient(reader, writer)
        self.assertEqual(client.request("observe", request_id="one"), {"measured": 1})
        issued = json.loads(writer.getvalue()[len(self.contract.PROTOCOL_TAG):])
        self.assertEqual(issued, {"request_id": "one", "method": "observe", "arguments": {}})
        wrong = self.client.JsonLineClient(io.StringIO(self.tagged({"request_id": "FOREIGN", "ok": True, "result": {}})), io.StringIO())
        with self.assertRaises(self.client.UnknownReply):
            wrong.request("step_absolute", {"targets": [0.] * 6}, request_id="expected")
        self.assertTrue(wrong.uncertain)

    def test_stdio_eof_or_unknown_execution_prevents_another_command(self):
        for label, content in (("eof", ""), ("unknown", self.tagged({"request_id": "once", "ok": False,
                "error": {"message": "Issued but outcome unknown", "execution_may_be_unknown": True}}))):
            with self.subTest(case=label):
                writer = io.StringIO()
                client = self.client.JsonLineClient(io.StringIO(content), writer)
                with self.assertRaises(self.client.UnknownReply):
                    client.request("step_absolute", {"targets": [0.] * 6}, request_id="once")
                bytes_after_first = writer.getvalue()
                with self.assertRaises(self.client.UnknownReply):
                    client.request("step_absolute", {"targets": [0.] * 6}, request_id="different-id")
                self.assertEqual(writer.getvalue(), bytes_after_first)

    def test_stdio_flush_failure_after_command_bytes_marks_delivery_unknown(self):
        class BrokenAfterWrite(io.StringIO):
            def flush(self):
                raise OSError("Fixture pipe flush failed after command bytes were written")
        writer = BrokenAfterWrite()
        client = self.client.JsonLineClient(io.StringIO(), writer)
        with self.assertRaises(OSError):
            client.request("step_absolute", {"targets": [0.] * 6}, request_id="once")
        self.assertTrue(writer.getvalue())
        self.assertTrue(client.uncertain, "A partially issued command cannot be assumed absent after a flush failure")
        before = writer.getvalue()
        with self.assertRaises(self.client.UnknownReply):
            client.request("observe", request_id="next")
        self.assertEqual(writer.getvalue(), before)

    def test_mailbox_has_one_controller_and_reuses_an_exact_saved_request_receipt(self):
        directory = self.session()
        (directory / "replies/once.json").write_text(json.dumps({"request_id": "once", "ok": True, "result": {"state": "CPU"}}), encoding="utf-8")
        client = self.client.MailboxClient(directory)
        try:
            with self.assertRaises(FileExistsError):
                self.client.MailboxClient(directory)
            first = client.request("observe", request_id="once")
            self.assertEqual(first, {"state": "CPU"})
            path = directory / "requests/once.json"
            original = path.read_bytes()
            self.assertEqual(client.request("observe", request_id="once"), first)
            self.assertEqual(path.read_bytes(), original)
            with self.assertRaises(ValueError):
                client.request("reset", {"trial_id": 11}, request_id="once")
            self.assertEqual(list((directory / "requests").glob("*.tmp-*")), [])
        finally:
            client.close()
        self.assertFalse((directory / "controller.lock").exists())

    def test_mailbox_missing_receipt_blocks_replacement_controller_and_wait_cancel_never_replays(self):
        directory = self.session()
        stopped = threading.Event()
        stopped.set()
        client = self.client.MailboxClient(directory, stop_event=stopped)
        with self.assertRaises(self.client.UnknownReply):
            client.request("step_absolute", {"targets": [0.] * 6}, request_id="issued-once")
        self.assertTrue(client.uncertain)
        self.assertTrue((directory / "requests/issued-once.json").is_file())
        client.close()
        with self.assertRaises(self.client.UnknownReply):
            self.client.MailboxClient(directory)
        self.assertEqual([path.name for path in (directory / "requests").iterdir()], ["issued-once.json"])


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="run2-preflight-fixture-", dir=HERE)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.contract, self.preflight = runtime("benchmark_contract"), runtime("preflight")
        self.source = self.root / "source"
        self.assets = self.root / "assets"
        self.source.mkdir()
        (self.source / "tasks/layouts").mkdir(parents=True)
        for name in ("tasks/val_set.jsonl", "tasks/layouts/val_set_layouts.jsonl", "LICENSE"):
            (self.source / name).write_bytes((official_source() / name).read_bytes())
        (self.assets / "usd").mkdir(parents=True)
        (self.assets / "usd/fake.usda").write_bytes(b"#usda 1.0\n# disposable nonrendered fixture")
        self.source_ref = self.manifest(self.source, "source-manifest.json", commit=self.contract.COMMIT)
        self.asset_ref = self.manifest(self.assets, "asset-manifest.json", license_note="Code license is not asserted for assets")
        self.lab = self.root / "isaaclab-source"
        self.lab.mkdir()
        (self.lab / "LICENSE").write_text("Disposable source identity fixture", encoding="utf-8")
        self.lab_ref = self.manifest(self.lab, "lab-manifest.json", release="v2.3.2", package_versions={
            "isaaclab": "0.54.2", "isaaclab_assets": "0.2.4", "isaaclab_tasks": "0.11.12"})
        self.trials = self.contract.load_trials(self.source / "tasks/val_set.jsonl", self.source / "tasks/layouts/val_set_layouts.jsonl")
        selected = self.root / "selected.json"
        selected.write_text(json.dumps({"commit": self.contract.COMMIT, "selected_trial_ids": list(EXPECTED_IDS),
            "tasks": [self.trials[trial]["episode"] for trial in EXPECTED_IDS],
            "layouts": [self.trials[trial]["layout"] for trial in EXPECTED_IDS]}), encoding="utf-8")
        self.config = {"schema_version": 1, "project_root": str(RUN2.parents[2]), "selected_trial_ids": list(EXPECTED_IDS),
            "benchmark": {"commit": self.contract.COMMIT, "repository_root": str(self.source),
                "assets_root": str(self.assets / "usd"), "source_manifest_ref": self.source_ref, "asset_manifest_ref": self.asset_ref,
                "episodes_jsonl": str(self.source / "tasks/val_set.jsonl"),
                "layouts_jsonl": str(self.source / "tasks/layouts/val_set_layouts.jsonl"),
                "selected_trials_ref": self.contract.reference(selected)},
            "simulator": {"expected_isaac_sim_version": "5.1", "expected_isaaclab_version": "0.54.2",
                "isaaclab_release": "v2.3.2", "isaaclab_root": str(self.lab), "isaaclab_source_manifest_ref": self.lab_ref,
                "python_executable": str(self.root / "not-launched-python.exe")},
            "checkpoint": None, "inference": None, "experiment_limits": None, "edit_allowance": None,
            "output_directory": str(self.root / "records")}

    def manifest(self, root, name, **extra):
        path = self.root / name
        path.write_text(json.dumps({"root": str(root), "files": {item.relative_to(root).as_posix(): self.contract.digest(item)
            for item in root.rglob("*") if item.is_file()}, **extra}), encoding="utf-8")
        return self.contract.reference(path)

    def inspect(self, **kwargs):
        with patch("subprocess.run", side_effect=AssertionError("All preflight process/GPU probes must be injected in CPU fixtures")):
            return self.preflight.inspect_config(self.config,
                runtime_probe=kwargs.get("runtime_probe", lambda simulator: {"verified": True, "metadata_only": True}),
                gpu_probe=lambda: {"available": True, "combined_fit_tested": False, "existing_processes_changed": False},
                checkpoint_verifier=kwargs.get("checkpoint_verifier"))

    def test_preparation_readiness_discloses_unbound_checkpoint_choices_and_unmeasured_gpu_fit(self):
        result = self.inspect()
        self.assertTrue(result["scene_preparation_ready"])
        self.assertFalse(result["live_run_ready"])
        self.assertFalse(result["checkpoint"]["verified"])
        self.assertEqual(set(result["unbound_run_choices"]), {"experiment_limits", "edit_allowance"})
        self.assertFalse(result["gpu"]["combined_fit_tested"])
        self.assertFalse(result["live_scene_started"])
        self.assertFalse(result["model_loaded"])
        self.assertFalse(result["training_changed"])
        self.assertTrue(any("render" in item for item in result["remaining_actual_checks"]))

    def test_changed_asset_source_or_selected_layout_refuses_preparation_without_starting(self):
        for case in ("source", "assets", "selected"):
            with self.subTest(case=case):
                if case == "source":
                    path = self.source / "LICENSE"
                elif case == "assets":
                    path = self.assets / "usd/fake.usda"
                else:
                    path = Path(self.config["benchmark"]["selected_trials_ref"]["path"])
                original = path.read_bytes()
                path.write_bytes(b"CHANGED")
                try:
                    result = self.inspect()
                    self.assertFalse(result["scene_preparation_ready"])
                    self.assertFalse(result["live_run_ready"])
                finally:
                    path.write_bytes(original)

    def test_correctly_rehashed_but_different_selected_rows_are_not_the_official_selection(self):
        path = Path(self.config["benchmark"]["selected_trials_ref"]["path"])
        value = json.loads(path.read_bytes())
        value["layouts"][0]["bin"]["position"][0] += .1
        path.write_text(json.dumps(value), encoding="utf-8")
        self.config["benchmark"]["selected_trials_ref"] = self.contract.reference(path)
        result = self.inspect()
        self.assertFalse(result["trials"]["verified"])
        self.assertFalse(result["scene_preparation_ready"])

    def test_foreign_source_commit_and_missing_simulator_metadata_do_not_become_ready(self):
        path = Path(self.source_ref["path"])
        value = json.loads(path.read_bytes())
        value["commit"] = "FOREIGN"
        path.write_text(json.dumps(value), encoding="utf-8")
        self.config["benchmark"]["source_manifest_ref"] = self.contract.reference(path)
        result = self.inspect(runtime_probe=lambda simulator: {"verified": False, "reason": "Missing matching runtime"})
        self.assertFalse(result["source"]["verified"])
        self.assertFalse(result["runtime"]["verified"])
        self.assertFalse(result["scene_preparation_ready"])

    def test_checkpoint_probe_uses_delivered_manifest_without_loading_training_or_model(self):
        self.config["checkpoint"] = {"path": str(self.root / "delivered-checkpoint"), "manifest_sha256": "EXPLICIT_HASH"}
        seen = []
        def verify(path, digest):
            seen.append((Path(path), digest))
            return {"checkpoint": {"path": str(path), "manifest_sha256": digest}}
        result = self.inspect(checkpoint_verifier=verify)
        self.assertEqual(seen, [(self.root / "delivered-checkpoint", "EXPLICIT_HASH")])
        self.assertTrue(result["checkpoint"]["verified"])
        self.assertFalse(result["checkpoint"]["model_load_tested"])
        self.assertFalse(result["live_run_ready"])

    def test_runtime_metadata_probe_refuses_missing_required_dependencies(self):
        executable = self.root / "fake-python.exe"
        executable.write_bytes(b"Not an executable; subprocess is mocked")
        settings = {**self.config["simulator"], "python_executable": str(executable)}
        values = {"versions": {"isaacsim": "5.1.0", "isaaclab": "0.54.2", "torch": None,
                               "gymnasium": None, "numpy": None, "Pillow": None},
                  "python": "3.11.11 (CPU fixture)", "executable": str(executable)}
        with patch.object(self.preflight.subprocess, "run", return_value=NS(returncode=0, stdout=json.dumps(values), stderr="")) as probe:
            result = self.preflight.probe_runtime(settings)
        self.assertEqual(probe.call_count, 1)
        self.assertFalse(result["verified"], "Isaac version metadata alone does not provide the required backend imports")

    def test_runtime_metadata_accepts_actual_isaaclab_distribution_version_separately_from_release(self):
        executable = self.root / "fake-python.exe"
        executable.write_bytes(b"Not an executable; subprocess is mocked")
        settings = {**self.config["simulator"], "python_executable": str(executable)}
        versions = {"isaacsim": "5.1.0", "isaaclab": "0.54.2", "isaaclab_assets": "0.2.4", "isaaclab_tasks": "0.11.12",
                    "torch": "2.7.0", "gymnasium": "1.2.0", "numpy": "2.1.0", "Pillow": "11.0.0"}
        with patch.object(self.preflight.subprocess, "run", return_value=NS(returncode=0,
                stdout=json.dumps({"versions": versions, "python": "3.11.11 (fixture)", "executable": str(executable)}), stderr="")):
            result = self.preflight.probe_runtime(settings)
        self.assertTrue(result["verified"])
        self.assertEqual(result["missing_dependencies"], [])
        self.assertEqual(settings["isaaclab_release"], "v2.3.2")

    def test_worker_launch_gate_rejects_unverified_preparation_before_importing_isaac(self):
        worker = runtime("isaac_worker")
        original_import = __import__
        def no_isaac(name, *args, **kwargs):
            if name.startswith(("isaaclab", "isaacsim")):
                raise AssertionError("Isaac import must follow the preparation gate")
            return original_import(name, *args, **kwargs)
        config = deepcopy(self.config)
        config["simulator"]["python_executable"] = sys.executable
        with patch.object(worker, "load_config", return_value=config), \
             patch.object(self.preflight, "inspect_config", return_value={"scene_preparation_ready": False}), \
             patch("builtins.__import__", side_effect=no_isaac):
            with self.assertRaisesRegex(ValueError, "Verify source/assets/trials"):
                worker.main(["--config", "CPU_FIXTURE_CONFIG"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
