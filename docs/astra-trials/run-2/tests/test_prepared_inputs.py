"""Read-only verification of Root's actual pinned source and asset package."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from test_benchmark_contract import EXPECTED_IDS, EXPECTED_OBJECTS, runtime


class PreparedInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        selected = os.environ.get("RUN2_CONFIG")
        if not selected:
            raise AssertionError("Bind the actual prepared Run2 config with --config")
        cls.contract = runtime("benchmark_contract")
        cls.config = cls.contract.load_config(selected)

    def test_actual_source_asset_and_isaaclab_manifest_bytes_all_match_without_gpu_or_runtime_probe(self):
        preflight = runtime("preflight")
        with patch("subprocess.run", side_effect=AssertionError("No live environment or GPU probe in package verification")):
            result = preflight.inspect_config(self.config,
                runtime_probe=lambda simulator: {"verified": False, "reason": "Runtime not imported by this CPU test"},
                gpu_probe=lambda: {"combined_fit_tested": False, "existing_processes_changed": False},
                checkpoint_verifier=lambda path, digest: {"checkpoint": {"path": str(path), "manifest_sha256": digest}})
        for label, owner, key in (("source", "benchmark", "source_manifest_ref"),
                                   ("assets", "benchmark", "asset_manifest_ref"),
                                   ("isaaclab_source", "simulator", "isaaclab_source_manifest_ref")):
            self.assertTrue(result[label]["verified"], result[label])
            manifest = self.contract.read_json(self.config[owner][key]["path"])
            self.assertEqual(result[label]["files"], len(manifest["files"]))
        self.assertEqual(result["source"]["commit"], "470e09e2b66658049e1248378f20ce39bd134ad6")
        self.assertEqual(result["isaaclab_source"]["release"], "v2.3.2")
        self.assertEqual(result["isaaclab_source"]["package_versions"]["isaaclab"], "0.54.2")
        self.assertTrue(result["trials"]["verified"])
        self.assertEqual(result["trials"]["trial_ids"], list(EXPECTED_IDS))
        self.assertFalse(result["scene_preparation_ready"])
        self.assertFalse(result["live_run_ready"])
        self.assertFalse(result["model_loaded"])
        self.assertFalse(result["training_changed"])

    def test_source_license_headers_are_retained_and_assets_do_not_inherit_code_license(self):
        source = Path(self.config["benchmark"]["repository_root"])
        self.assertIn("Apache License", (source / "LICENSE").read_text(encoding="utf-8"))
        header = (source / "source/so101_bench/so101_bench/tasks/__init__.py").read_text(encoding="utf-8")
        self.assertIn("BSD-3-Clause", header)
        assets = self.contract.read_json(self.config["benchmark"]["asset_manifest_ref"]["path"])
        self.assertEqual(assets["archive_sha256"], "672a19e7de218579af50c99c8e53c9fe4757bb927008e2b5cf8c806e198773b3")
        self.assertEqual(assets["repository_revision"], "eddc24fdf05531da17bbefda3916f0469bb8b156")
        self.assertIn("no explicit license", assets["license_note"])
        self.assertIn("not asserted", assets["license_note"])

    def test_actual_selected_usd_files_and_official_full_task_loader_metadata_are_present(self):
        source = Path(self.config["benchmark"]["repository_root"])
        path = source / "source/so101_bench/so101_bench/benchmark.py"
        spec = importlib.util.spec_from_file_location("run2_independent_packaged_benchmark", path)
        benchmark = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: benchmark}):
            spec.loader.exec_module(benchmark)
            episodes = benchmark.load_episode_jsonl(self.config["benchmark"]["episodes_jsonl"])
        selected = {episode.metadata["trial_id"]: episode for episode in episodes if episode.metadata["trial_id"] in EXPECTED_IDS}
        self.assertEqual(tuple(selected), EXPECTED_IDS)
        assets = Path(self.config["benchmark"]["assets_root"])
        for trial in EXPECTED_IDS:
            self.assertEqual(list(selected[trial].objects), EXPECTED_OBJECTS[trial])
            for name in EXPECTED_OBJECTS[trial]:
                usd = assets / "objects" / (benchmark.object_usd_stem(name) + ".usdc")
                self.assertTrue(usd.is_file(), str(usd))
        for name in ("SO-ARM101-USD.usd", "plastic_bin.usdc", "backgrounds/background_1.usdc",
                     "backgrounds/background_4.usdc", "backgrounds/background_14.usdc", "backgrounds/background_15.usdc"):
            self.assertTrue((assets / name).is_file(), name)
