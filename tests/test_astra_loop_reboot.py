"""Independent reboot-recovery checks using disposable files and CPU arrays.

No test may open a real model, listener, robot transport or GPU context.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def put_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"path": str(path.resolve()), "sha256": digest(path)}


def tree_hashes(directory):
    return {str(path.relative_to(directory)): digest(path)
            for path in Path(directory).rglob("*") if path.is_file()}


def bf16_round(values):
    """Use the hardware BF16 conversion as an independent rounding oracle."""
    import torch
    if torch.cuda.is_initialized():
        raise AssertionError("These tests are CPU-only")
    return torch.as_tensor(values, dtype=torch.float32).to(torch.bfloat16).float().numpy()


class ArrayRuntime:
    """No model or inference: one outgoing matrix and protected head/marker arrays."""
    NAME = "backbone.base_model.model.model.language_model.layers.23.mlp.down_proj.base_layer.weight"

    def __init__(self):
        self.model = self  # An array holder, never a Torch module or a real model.
        self.arrays = {self.NAME: np.full((1024, 3584), .03125, dtype=np.float32),
                       "head.weight": np.full((9, 4), .5, dtype=np.float32),
                       "marker.weight": np.full((1, 4), .125, dtype=np.float32)}
        self.version_id = "baseline"
        self.identity = {"fixture": "DISPOSABLE_ARRAYS_ONLY"}
        self.clear_calls = 0
        self.writes = []

    def architecture(self):
        return {"layers": [{"index": 23, "mlp_outgoing_parameter": self.NAME,
                            "shape": [1024, 3584], "dtype": "torch.bfloat16"}],
                "parameters": [{"name": name, "shape": list(value.shape),
                                "dtype": "torch.bfloat16" if name == self.NAME else "torch.float32"}
                               for name, value in self.arrays.items()]}

    def read_weight(self, name):
        return self.arrays[name].copy()

    def writer(self, name, rows, columns, values):
        self.writes.append((name, list(rows), list(columns)))
        self.arrays[name][rows, columns] = bf16_round(values)

    def _clear_positions(self):
        self.clear_calls += 1


def original_candidate(runtime):
    """Hand-build a historical manifest; deliberately do not call propose()."""
    requested, entries = [], []
    baseline = runtime.read_weight(runtime.NAME)
    for column, delta in ((800, .7031330968965307), (2875, -.213)):
        requested.append({"name": runtime.NAME, "column": column,
                          "rows": list(range(1024)), "deltas": [delta] * 1024})
        values = bf16_round(baseline[:, column] + delta)
        for row, value in enumerate(values):
            original = float(baseline[row, column])
            entries.append({"name": runtime.NAME, "row": row, "column": column,
                            "baseline": original, "requested_delta": delta,
                            "realized": float(value), "realized_delta": float(value) - original})
    return {"candidate_id": "original", "kind": "original", "source": deepcopy(runtime.identity),
            "requested": requested, "entries": entries, "updates": deepcopy(entries),
            "effective_changes": 2048, "columns": 2,
            "original_tensor_hashes": {runtime.NAME: hashlib.sha256(baseline.tobytes()).hexdigest()}}


def fingerprints(runtime):
    return {name: {"shape": list(value.shape), "dtype": "torch.bfloat16" if name == runtime.NAME else "torch.float32",
                   "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
            for name, value in runtime.arrays.items()}


class NoTransport:
    def __init__(self):
        self.calls = []

    def request(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        raise AssertionError("No real or simulated transport is needed for recovery CPU checks")


class CountingRobot:
    """An actual counter writer with no robot session, physics or inference."""
    def __init__(self, runtime, transport, spec, manual_refs, output_directory, caps, per_run_caps):
        self.directory = Path(output_directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.runtime, self.transport = runtime, transport
        self.caps, self.per_run_caps = dict(caps), dict(per_run_caps)
        self.counters = dict.fromkeys(("runs", "motor_dispatches", "decisions", "resets", "joint_commands"), 0)
        self.counter_sequence, self.blocked, self.calls = 0, False, []

    def run_case(self, run_id, case, version_id, stop_event):
        from src.astra_loop.robot_runtime import RobotExecutor
        self.calls.append((run_id, case["case_id"], version_id))
        for key in ("runs", "resets", "decisions"):
            RobotExecutor._consume(self, key)
        result = {"run_id": run_id, "case_id": case["case_id"], "case_role": case["role"],
                  "version_id": version_id, "status": "fixture_completed", "score": .1,
                  "counters": deepcopy(self.counters)}
        return {**result, "result_ref": put_json(self.directory / f"{run_id}.json", result)}


class DisposableCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="astra-reboot-recovery-fixture-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.runtime = ArrayRuntime()

    def tearDown(self):
        import torch
        self.assertFalse(torch.cuda.is_initialized())


class RecoveryFixture(DisposableCase):
    """Complete small evidence graph; only fixed accepted identities are substituted."""
    def setUp(self):
        super().setUp()
        from src.astra_loop import recover_reboot as recovery
        self.recovery = recovery
        self.old = self.root / "logs/old"
        self.output = self.root / "logs/new"
        self.transport = NoTransport()
        self.runtime.identity = {"checkpoint": {"path": "fixture-selected", "manifest_sha256": "fixture-selected-hash"}}
        self.selected = {"checkpoint": deepcopy(self.runtime.identity["checkpoint"]),
                         "metadata": {"config": {"runs_directory": str(self.root / "training-runs")}}}
        self.candidate = original_candidate(self.runtime)
        self.candidate_ref = put_json(self.old / "candidates/original.json", self.candidate)
        self.baseline = fingerprints(self.runtime)
        matrix = self.runtime.read_weight(self.runtime.NAME)
        for entry in self.candidate["updates"]:
            matrix[entry["row"], entry["column"]] = entry["realized"]
        self.restored_hash = hashlib.sha256(matrix.tobytes()).hexdigest()
        self.cases = [{"case_id": name, "role": role} for name, role in (
            ("practice-wrist-plus30", "practice"), ("eval-wrist-minus30", "evaluation"),
            ("eval-elbow-plus15", "evaluation"), ("confirm-wrist-plus15", "confirmation"),
            ("confirm-pan-plus15", "confirmation"))]
        self.real_results = []
        for number, (case, version, completed, reserved) in enumerate(zip(
                recovery.OLD_CASES, recovery.OLD_VERSIONS, recovery.COMPLETED, recovery.RESERVED), 1):
            rid = f"run-{number:02d}"
            request = {"operation": "run", "arguments": {"case_id": case, "version_id": version, "run_id": rid}}
            request_dir = self.old / "service/requests" / rid
            put_json(request_dir / "started.json", {"request_id": rid, "request": request,
                     "sha256": hashlib.sha256(recovery.canonical(request).encode()).hexdigest()})
            for decision in range(1, completed + 1):
                put_json(self.old / "runs" / rid / f"decision-{decision:03d}/decision.json", {"fixture": "complete"})
            if number < 5:
                result = {"run_id": rid, "case_id": case, "case_role": self.cases[0 if number == 1 else 1]["role"],
                          "version_id": version, "decisions": reserved, "motor_dispatches": 0, "score": 0.,
                          "status": "wall_cap", "cleanup": {"lease_release_confirmed": True}}
                result_ref = put_json(self.old / "runs" / rid / "result.json", result)
                put_json(request_dir / "result.json", {"ok": True, "result": {**result, "result_ref": result_ref}})
                self.real_results.append(result)
        put_json(self.old / "runs/run-05/decision-003/input.json", {"fixture": "reserved input only"})
        for name in ("images-01.png", "images-02.png", "manuals-01.json", "manuals-02.md", "manuals-03.md"):
            path = self.old / "runs/run-05/decision-003/inputs" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"DISPOSABLE COPIED SOURCE ONLY")
        put_json(self.old / "runs/run-05/robot/events/000001.json", {"event": {"method": "GET"}})
        old_analysis = {"operation": "analysis", "arguments": {"code": "raise RuntimeError('OLD CODE MUST NEVER RUN')"}}
        put_json(self.old / "service/requests/old-analysis/started.json", {"request_id": "old-analysis", "request": old_analysis,
                 "sha256": hashlib.sha256(recovery.canonical(old_analysis).encode()).hexdigest()})
        put_json(self.old / "service/requests/old-analysis/result.json", {"ok": True, "result": {"fixture": "historical reply"}})
        self.activation = self.old / "runs/run-01/activation.npy"
        with self.activation.open("wb") as stream:
            np.save(stream, np.arange(6, dtype=np.float32), allow_pickle=False)
        counter = dict.fromkeys(recovery.SEED, 0)
        index = 0
        for reserved in recovery.RESERVED:
            for field in ("runs", "resets", *(["decisions"] * reserved)):
                counter[field] += 1
                index += 1
                put_json(self.old / "runs" / f"counters-{index:04d}.json", counter)
        stage = put_json(self.root / "assets/stage.usda", {"fixture": "stage"})
        asset = put_json(self.root / "assets/robot.usd", {"fixture": "asset"})
        environment = put_json(self.root / "config/environment.json", {"stage": stage, "assets": [asset], "base_url": "UNREACHABLE_TEST_ONLY"})
        manual = put_json(self.root / "docs/manual.json", {"fixture": "manual"})
        frozen_source = put_json(self.root / "src/frozen.py", {"fixture": "unchanged source"})
        source_path = self.root / recovery.MODULE_PATH
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_bytes(Path(recovery.__file__).read_bytes())
        self.module_ref = {"path": recovery.MODULE_PATH, "sha256": digest(source_path)}
        old_config = {"experiment_id": "fixture-original", "output_directory": "logs/old", "trial_mode": "FULL",
                      "live_enabled": True, "host": "127.0.0.1", "port": 1, "caps": deepcopy(recovery.CAPS),
                      "per_run_caps": deepcopy(recovery.PER_RUN), "environment_spec": environment, "manual_refs": [manual],
                      "source_hashes": {"src/frozen.py": frozen_source["sha256"]}, "cases": deepcopy(self.cases)}
        old_config_ref = put_json(self.root / "config/original.json", old_config)
        config = deepcopy(old_config)
        config.update(experiment_id="fixture-original-recovery-01", output_directory="logs/new")
        config["source_hashes"][recovery.MODULE_PATH] = self.module_ref["sha256"]
        self.config_path = self.root / "config/recovery.json"
        config_ref = put_json(self.config_path, config)
        baseline_ref = put_json(self.root / "proof/baseline.json", {"failures": []})
        interruption_ref = put_json(self.root / "proof/interruption.json", {"failures": [], "consumed_counts": recovery.SEED,
            "completed_decisions": 32, "closed_results": 4, "run05_release_confirmed": False,
            "measured_final_score_for_run05": None})
        observation_ref = put_json(self.root / "proof/os.json", {"old_lease_release_confirmed": False, "allowances_refunded": False})
        self.derived = {"run_id": "run-05", "case_id": "eval-elbow-plus15", "case_role": "evaluation", "version_id": "original",
            "status": "reboot_interrupted", "score": 0., "score_origin": "derived failure, not a measured final score",
            "measured_final_score": None, "final_angle_error": None, "final_observation": None, "elapsed_seconds": None,
            "old_lease_release_confirmed": False, "raw_original_result_remains_missing": True,
            "reserved_decisions_in_attempt": 3, "completed_decisions_in_attempt": 2,
            "source_refs": [{"path": str(self.old / "runs/run-05/decision-003/input.json"),
                             "sha256": digest(self.old / "runs/run-05/decision-003/input.json")}],
            "independent_interruption_audit": interruption_ref}
        derived_ref = put_json(self.root / "proof/derived.json", self.derived)
        baseline_parameters_ref = put_json(self.root / "proof/parameters.json", self.baseline)
        cpu_ref = put_json(self.root / "proof/cpu.json", {"fixture": "accepted disposable checks"})
        acceptance_ref = put_json(self.root / "proof/acceptance.json", {"decision": "ACCEPT", "scope": "RECOVERY_CODE_CPU_ONLY",
             "source_hashes": {recovery.MODULE_PATH: self.module_ref["sha256"]}, "cpu_report": cpu_ref})
        inventory = [{"path": str(path), "sha256": digest(path), "size": path.stat().st_size}
                     for path in sorted(self.old.rglob("*")) if path.is_file()]
        inventory_ref = put_json(self.root / "proof/inventory.json", {"root": str(self.old), "count": len(inventory), "files": inventory})
        self.certificate = {"schema_version": 1, "status": "ROOT_CERTIFIED_ASTRA_REBOOT_RECOVERY", "config": config_ref,
            "module": self.module_ref, "old_config": old_config_ref, "old_inventory": inventory_ref,
            "baseline_audit": baseline_ref, "interruption_audit": interruption_ref, "os_observation": observation_ref,
            "derived_interruption": derived_ref, "baseline_parameters": baseline_parameters_ref,
            "source_acceptance": acceptance_ref, "seed": deepcopy(recovery.SEED), "scaled_id": "scaled",
            "removal_prefix": "removal", "schedule": recovery.remaining_schedule("scaled", "removal")}
        self.cert_path = self.root / "proof/certificate.json"
        self.cert_ref = put_json(self.cert_path, self.certificate)
        constants = {"__file__": str(source_path), "EXPECTED_FILES": len(inventory), "EXPECTED_PARAMETERS": len(self.baseline),
            "BASELINE_AUDIT_SHA": baseline_ref["sha256"], "INTERRUPTION_AUDIT_SHA": interruption_ref["sha256"],
            "CANDIDATE_SHA": self.candidate_ref["sha256"], "BASE_MATRIX_SHA": self.candidate["original_tensor_hashes"][self.runtime.NAME],
            "RESTORED_MATRIX_SHA": self.restored_hash}
        self.patches = patch.multiple(recovery, **constants)
        self.patches.start()
        self.addCleanup(self.patches.stop)
        self.selected_patch = patch.object(recovery, "_selected", return_value=self.selected)
        self.selected_mock = self.selected_patch.start()
        self.addCleanup(self.selected_patch.stop)
        self.old_before = tree_hashes(self.old)

    def validate(self):
        return self.recovery.validate_recovery(self.config_path, self.cert_path, self.cert_ref["sha256"])

    def repin_cert(self):
        self.cert_ref = put_json(self.cert_path, self.certificate)

    def service(self):
        state = self.validate()
        self.output.mkdir()
        def manager(runtime, directory, mode):
            from src.astra_loop.inspection_tools import CandidateManager
            return CandidateManager(runtime, directory, mode, writer=runtime.writer)
        with patch("src.astra_loop.inspection_tools.CandidateManager.propose", side_effect=AssertionError("MUST IMPORT, NEVER PROPOSE")):
            service = self.recovery.build_service(state, self.runtime, self.transport, self.output,
                manager_factory=manager, robot_factory=CountingRobot, fingerprint_fn=fingerprints)
        return state, service


class RecoveryTests(RecoveryFixture):
    def test_valid_certificate_preserves_all_consumption_and_distinguishes_derived_score(self):
        state = self.validate()
        self.assertEqual(state["certificate"]["seed"], {"runs": 5, "resets": 5, "decisions": 33, "motor_dispatches": 0, "joint_commands": 0})
        self.assertEqual(len(state["results"]), 5)
        self.assertEqual(state["results"][:4], [{**row, "result_ref": {"path": str(self.old / "runs" / row["run_id"] / "result.json"),
            "sha256": digest(self.old / "runs" / row["run_id"] / "result.json")}} for row in self.real_results])
        derived = state["results"][4]
        self.assertEqual(derived["score"], 0.)
        self.assertIsNone(derived["measured_final_score"])
        self.assertNotIn("result_ref", derived)
        self.assertIn("derived_result_ref", derived)
        self.assertFalse((self.old / "runs/run-05/result.json").exists())
        self.assertEqual(tree_hashes(self.old), self.old_before)
        self.assertFalse(self.output.exists())
        self.selected_mock.assert_called_once_with(self.root)

    def test_missing_changed_dependencies_and_bad_certificate_fail_before_selected_loader(self):
        targets = [self.cert_path, self.root / "src/frozen.py", self.root / "docs/manual.json",
                   self.root / "assets/robot.usd", self.old / "runs/run-01/result.json"]
        for target in targets:
            with self.subTest(target=target.relative_to(self.root)):
                saved = target.read_bytes()
                target.write_bytes(saved + b" ")
                self.selected_mock.reset_mock()
                try:
                    with self.assertRaises((ValueError, FileNotFoundError)):
                        self.validate()
                    self.selected_mock.assert_not_called()
                    self.assertFalse(self.output.exists())
                finally:
                    target.write_bytes(saved)
        target = self.old / "runs/run-05/decision-003/input.json"
        saved = target.read_bytes()
        target.unlink()
        try:
            with self.assertRaises((ValueError, FileNotFoundError)):
                self.validate()
        finally:
            target.write_bytes(saved)

    def test_extra_old_file_refunded_seed_and_invented_interrupted_measurement_refused(self):
        extra = self.old / "manufactured-result.json"
        extra.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "added, removed"):
            self.validate()
        extra.unlink()
        self.certificate["seed"]["decisions"] = 32
        self.repin_cert()
        with self.assertRaisesRegex(ValueError, "consumed allowances"):
            self.validate()
        self.certificate["seed"]["decisions"] = 33
        bad = deepcopy(self.derived)
        bad["measured_final_score"] = 0.
        self.certificate["derived_interruption"] = put_json(self.root / "proof/bad-derived.json", bad)
        self.repin_cert()
        with self.assertRaisesRegex(ValueError, "without invented measurements"):
            self.validate()
        self.selected_mock.assert_not_called()

    def test_import_exact_bf16_original_without_propose_and_protected_arrays_unchanged(self):
        state, service = self.service()
        self.assertEqual(service.robot.counters, self.recovery.SEED)
        self.assertEqual(service.robot.caps, self.recovery.CAPS)
        self.assertEqual(service.robot.per_run_caps, self.recovery.PER_RUN)
        self.assertEqual(service.candidates.original_proposal, "original")
        self.assertTrue(service.candidates.comparison_started)
        self.assertEqual(self.runtime.version_id, "original")
        self.assertEqual(self.runtime.clear_calls, 1)
        self.assertEqual(hashlib.sha256(self.runtime.read_weight(self.runtime.NAME).tobytes()).hexdigest(), self.restored_hash)
        for name in ("head.weight", "marker.weight"):
            self.assertEqual(fingerprints(self.runtime)[name], self.baseline[name])
        self.assertEqual(len(service.used_pairs), 5)
        self.assertEqual(service.candidates.candidates["original"]["manifest_ref"], self.candidate_ref)
        self.assertEqual(tree_hashes(self.old), self.old_before)
        self.assertEqual(self.transport.calls, [])

    def test_candidate_tamper_and_fresh_baseline_mismatch_refused_before_writes(self):
        from src.astra_loop.inspection_tools import CandidateManager
        state = self.validate()
        for mutate in (lambda c: c["entries"][0].update(realized=.75),
                       lambda c: c["requested"][0].update(column=799),
                       lambda c: c["updates"].pop()):
            with self.subTest(mutation=mutate):
                bad = deepcopy(state)
                mutate(bad["candidate"])
                manager = CandidateManager(self.runtime, self.root / f"bad-{len(list(self.root.glob('bad-*')))}", "FULL", writer=self.runtime.writer)
                with self.assertRaises(ValueError):
                    self.recovery.restore_original(manager, bad, fingerprint_fn=fingerprints)
                self.assertEqual(self.runtime.writes, [])
        self.runtime.arrays["head.weight"][0, 0] = 99
        manager = CandidateManager(self.runtime, self.root / "bad-fresh", "FULL", writer=self.runtime.writer)
        with self.assertRaisesRegex(ValueError, "baseline parameter fingerprints"):
            self.recovery.restore_original(manager, state, fingerprint_fn=fingerprints)
        self.assertEqual(self.runtime.writes, [])

    def test_failed_partial_restore_is_sticky_and_never_automatically_repaired(self):
        from src.astra_loop.inspection_tools import CandidateManager
        state = self.validate()
        def wrong_writer(name, rows, columns, values):
            self.runtime.writer(name, rows, columns, values)
            self.runtime.arrays["head.weight"][0, 0] = 99
        manager = CandidateManager(self.runtime, self.root / "failed-write", "FULL", writer=wrong_writer)
        with self.assertRaisesRegex(ValueError, "unselected-parameter preservation"):
            self.recovery.restore_original(manager, state, fingerprint_fn=fingerprints)
        self.assertFalse(manager.weights_verified)
        writes = len(self.runtime.writes)
        with self.assertRaisesRegex(ValueError, "unverified"):
            manager.apply("baseline")
        self.assertEqual(len(self.runtime.writes), writes)

    def test_historical_request_run_and_pair_replays_all_refused_without_reexecution(self):
        state, service = self.service()
        for rid, refs in state["old_requests"].items():
            request = json.loads(Path(refs["started_ref"]["path"]).read_bytes())["request"]
            for operation, args in ((request["operation"], request["arguments"]), ("state", {})):
                with self.subTest(request_id=rid), self.assertRaisesRegex(ValueError, "permanently non-replayable"):
                    service.request(rid, operation, args)
        for number, (case, version) in enumerate(zip(self.recovery.OLD_CASES, self.recovery.OLD_VERSIONS), 1):
            for run_id in (f"run-{number:02d}", f"new-id-{number}"):
                reply = service.request(f"new-request-{number}-{run_id}", "run", {"run_id": run_id, "case_id": case, "version_id": version})
                self.assertFalse(reply["ok"])
        self.assertEqual(service.robot.calls, [])
        self.assertEqual(service.robot.counters, self.recovery.SEED)
        self.assertEqual(tree_hashes(self.old), self.old_before)

    def test_old_activation_is_verified_copy_and_tamper_is_not_hidden(self):
        _, service = self.service()
        value = service._load(str(self.activation))
        value[:] = 999
        self.assertTrue(np.array_equal(np.load(self.activation), np.arange(6, dtype=np.float32)))
        self.activation.write_bytes(self.activation.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "exact certified file hash"):
            service._load(str(self.activation))
        with self.assertRaises(ValueError):
            service._load(str(self.old / "candidates/original.json"))

    def test_exact_first_remaining_pair_runs_once_and_reserved_caps_are_not_refunded(self):
        _, service = self.service()
        scaled = service.request("scale", "scale", {"id": "scaled", "original_id": "original"})
        self.assertTrue(scaled["ok"], scaled)
        self.assertEqual(service.candidates.candidates["scaled"]["multiplier"], 0.)
        first = self.recovery.remaining_schedule("scaled", "removal")[0]
        result = service.request("new-run-06", "run", first)
        self.assertTrue(result["ok"], result)
        self.assertEqual(service.robot.calls, [("run-06", "eval-wrist-minus30", "scaled")])
        self.assertEqual(service.robot.counters, {"runs": 6, "resets": 6, "decisions": 34, "motor_dispatches": 0, "joint_commands": 0})
        self.assertEqual(service.request("new-run-06", "run", first), result)
        self.assertFalse(service.request("different-request-same-pair", "run", first)["ok"])
        from src.astra_loop.robot_runtime import RobotExecutor, RunEnded
        service.robot.counters["decisions"] = 232
        with self.assertRaisesRegex(RunEnded, "aggregate_decisions_cap"):
            RobotExecutor._consume(service.robot, "decisions")
        self.assertEqual(service.robot.counters["decisions"], 232)
        self.assertEqual(service.robot.per_run_caps, {"motor_dispatches": 3, "decisions": 8, "wall_seconds": 120})

    def test_schedule_new_tuning_and_confirmation_cannot_skip_original_comparison(self):
        _, service = self.service()
        schedule = self.recovery.remaining_schedule("scaled", "removal")
        self.assertEqual(len(schedule), 24)
        self.assertEqual([x["run_id"] for x in schedule], [f"run-{i:02d}" for i in range(6, 30)])
        for op, args in (("propose", {"id": "another", "updates": []}), ("discard", {"id": "original"}),
                         ("scale", {"id": "extra-scale", "original_id": "original"}),
                         ("removals", {"prefix": "extra", "source_id": "original", "seeds": list(range(10))}),
                         ("accept", {"id": "baseline"}),
                         ("run", {"run_id": "run-28", "case_id": "confirm-wrist-plus15", "version_id": "baseline"})):
            self.assertFalse(service.request(f"deny-{op}-{len(list((service.directory/'requests').iterdir()))}", op, args)["ok"])
        self.assertEqual(service.robot.calls, [])
        service.robot.counters["runs"] = 27
        self.assertFalse(service.request("confirm-before-frozen", "run", {"run_id": "run-28", "case_id": "confirm-wrist-plus15", "version_id": "baseline"})["ok"])
        # Real accept() applies the selected version before freezing it.
        service.candidates.apply("baseline")
        service.candidates.accepted, service.candidates.frozen = "baseline", True
        self.assertTrue(service.request("confirmation-only", "run", {"run_id": "run-28", "case_id": "confirm-wrist-plus15", "version_id": "baseline"})["ok"])
        self.assertFalse(service.request("back-to-tuning", "run", schedule[0])["ok"])
        self.assertEqual(service.robot.calls, [("run-28", "confirm-wrist-plus15", "baseline")])

    def test_one_use_fsynced_marker_binds_authority_and_failed_start_stays_consumed(self):
        state = self.validate()
        self.output.mkdir()
        ready = put_json(self.root / "proof/startup-ready.json", {
            "recovery_certificate": state["certificate_ref"], "config_sha256": state["config"]["config_sha256"]})
        real_fsync = os.fsync
        with patch("os.fsync", wraps=real_fsync) as fsync:
            marker = self.recovery.startup_once(state, ready, self.output)
        self.assertGreaterEqual(fsync.call_count, 1)
        data = json.loads(Path(marker["path"]).read_bytes())
        self.assertEqual(data["certificate"], state["certificate_ref"])
        self.assertEqual(data["ready"], ready)
        self.assertTrue(data["failed_start_blocks_second_launch"])
        before = Path(marker["path"]).read_bytes()
        with self.assertRaises(FileExistsError):
            self.recovery.startup_once(state, ready, self.output)
        self.assertEqual(Path(marker["path"]).read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "certified fresh output"):
            self.recovery.startup_once(state, ready, self.root)
        # The marker remains after a failed start. The real entrypoint must
        # refuse that existing output before it reaches any model or listener.
        with patch.object(self.recovery, "validate_recovery", return_value=state), \
                patch.object(self.recovery, "verify_ready"), \
                patch("src.astra_loop.model_runtime.load_runtime") as model_load, \
                patch.object(self.recovery, "serve") as serve:
            with self.assertRaises(FileExistsError):
                self.recovery.main(["--config", str(self.config_path), "--certificate", str(self.cert_path),
                    "--certificate-sha256", self.cert_ref["sha256"], "--ready", ready["path"],
                    "--ready-sha256", ready["sha256"]])
            model_load.assert_not_called()
            serve.assert_not_called()
        # Even an already checked authority is rehashed inside the caller's
        # lock immediately before marker/model work; stale checks cannot pass.
        for path in (self.cert_path, self.config_path, Path(ready["path"])):
            saved = path.read_bytes()
            path.write_bytes(saved + b" ")
            try:
                with self.assertRaisesRegex(ValueError, "changed"):
                    self.recovery.startup_once(state, ready, self.output)
            finally:
                path.write_bytes(saved)
        self.assertEqual(Path(marker["path"]).read_bytes(), before)

    def test_ready_certificate_mismatch_stops_before_current_process_or_live_checks(self):
        state = self.validate()
        wrong = put_json(self.root / "proof/wrong-certificate.json", {"fixture": "foreign"})
        ready = put_json(self.root / "proof/ready.json", {"recovery_certificate": wrong})
        with patch.object(self.recovery, "_system_boundary") as system, patch.object(self.recovery, "verify_live") as live:
            with self.assertRaisesRegex(ValueError, "exact recovery certificate"):
                self.recovery.verify_ready(state, ready["path"], ready["sha256"])
            system.assert_not_called()
            live.assert_not_called()


if __name__ == "__main__":
    unittest.main()

