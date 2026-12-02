"""Independent fake CPU-array checks for the inactive numerical-edit support."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import random

import numpy as np
import torch
from torch import nn
from src.astra_loop.inspection_tools import CandidateManager, reward_scale, better_original_or_scaled, eligible


class FakeRuntime:
    """No inference: two BF16 outgoing matrices plus explicitly protected weights."""
    def __init__(self, rows=12):
        self.model = nn.Module()
        self.model.language = nn.ModuleList([nn.Linear(8, rows, bias=False, dtype=torch.bfloat16) for _ in range(2)])
        self.model.head = nn.Linear(4, 9, bias=False, dtype=torch.float32)
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.fill_(1.)
                parameter.requires_grad_(False)
        self.identity = {"checkpoint": {"path": "DISPOSABLE_STAGE2_SELECTION", "manifest_sha256": "fixture-only"}}
        self.version_id = "baseline"
        self.clear_calls = 0

    def architecture(self):
        return {"layers": [{"index": i, "mlp_outgoing_parameter": f"language.{i}.weight", "shape": list(layer.weight.shape),
                            "dtype": str(layer.weight.dtype), "output_width": layer.weight.shape[0], "intermediate_units": 8}
                           for i, layer in enumerate(self.model.language)],
                "parameters": [{"name": name, "shape": list(p.shape), "dtype": str(p.dtype)} for name, p in self.model.named_parameters()]}

    def read_weight(self, name):
        return dict(self.model.named_parameters(remove_duplicate=False))[name].detach().cpu().float().numpy().copy()

    def _clear_positions(self):
        self.clear_calls += 1


def update(name="language.0.weight", column=2, rows=None, deltas=None):
    return {"name": name, "column": column, "rows": list(rows if rows is not None else range(12)),
            "deltas": list(deltas if deltas is not None else [.25] * 12)}


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.temp = tempfile.TemporaryDirectory(prefix="astra-candidate-array-only-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runtime = FakeRuntime()
        self.original = {name: self.runtime.read_weight(name) for name, _ in self.runtime.model.named_parameters()}
        self.manager = CandidateManager(self.runtime, self.root / "candidates", "FULL")

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_cpu_copies_bf16_rounding_selected_entries_and_exact_baseline_restoration(self):
        copied = self.manager.load("language.0.weight")
        copied[:] = 999
        original = self.manager.load_original("language.0.weight")
        original[:] = -999
        self.assertTrue(np.array_equal(self.runtime.read_weight("language.0.weight"), self.original["language.0.weight"]))
        deltas = [.00390625, .01171875, .03]
        proposal = self.manager.propose("original", [update(column=3, rows=[0, 1, 2], deltas=deltas)])
        expected_values = torch.tensor([1. + x for x in deltas], dtype=torch.bfloat16).float().numpy()
        self.assertEqual(len(proposal["entries"]), 3)
        self.assertEqual(proposal["effective_changes"], 2)
        self.assertEqual([e["realized"] for e in proposal["entries"]], expected_values.tolist())
        self.manager.apply("original")
        expected = self.original["language.0.weight"].copy()
        expected[[0, 1, 2], 3] = expected_values
        self.assertTrue(np.array_equal(self.runtime.read_weight("language.0.weight"), expected))
        self.assertEqual(self.runtime.version_id, "original")
        self.assertEqual(self.runtime.clear_calls, 1)
        self.assertTrue(np.array_equal(self.runtime.read_weight("head.weight"), self.original["head.weight"]))
        self.assertTrue(np.array_equal(self.runtime.read_weight("language.1.weight"), self.original["language.1.weight"]))
        self.manager.apply("baseline")
        for name, value in self.original.items():
            self.assertTrue(np.array_equal(self.runtime.read_weight(name), value), name)
        self.assertEqual(self.runtime.clear_calls, 2)
        self.assertEqual(proposal["source"], self.runtime.identity)
        self.assertTrue(Path(proposal["manifest_ref"]["path"]).is_file())

    def test_only_selected_outgoing_columns_finite_unique_indices_and2048_realized_bound(self):
        invalids = [[update(name="head.weight", rows=[0], deltas=[.1])],
                    [update(column=8, rows=[0], deltas=[.1])],
                    [update(rows=[0, 0], deltas=[.1, .2])],
                    [update(rows=[0], deltas=[float("nan")])],
                    [update(column=0, rows=[0], deltas=[.1]), update(column=1, rows=[0], deltas=[.1]), update(column=2, rows=[0], deltas=[.1])]]
        for index, updates in enumerate(invalids):
            with self.subTest(case=index), self.assertRaises(ValueError):
                self.manager.propose(f"invalid-{index}", updates)
            self.assertFalse((self.manager.directory / f"invalid-{index}.json").exists())
        large = FakeRuntime(rows=1025)
        manager = CandidateManager(large, self.root / "large", "FULL")
        with self.assertRaisesRegex(ValueError, "2048"):
            manager.propose("oversize", [update(column=0, rows=range(1025), deltas=[.25] * 1025),
                                           update(column=1, rows=range(1025), deltas=[.25] * 1025)])
        self.assertFalse((manager.directory / "oversize.json").exists())

    def test_unselected_baseline_and_active_fixed_version_refuse_candidate_mutations(self):
        for mode in ("UNSELECTED", "BASELINE"):
            with self.subTest(mode=mode):
                manager = CandidateManager(self.runtime, self.root / mode, mode)
                for operation in (lambda: manager.propose("x", [update()]), lambda: manager.scale("s", "x", [0, 0], [1, 1]),
                                  lambda: manager.removals("r", "x", list(range(10))), lambda: manager.discard("x")):
                    with self.assertRaisesRegex(ValueError, "FULL"):
                        operation()
                # An unknown version may now be refused by the eligibility
                # guard before the mode guard; either refusal must do no write.
                with self.assertRaises((ValueError, KeyError)):
                    manager.apply("x")
                self.assertEqual(manager.list(), [{"candidate_id": "baseline", "kind": "unchanged", "effective_changes": 0}])
        self.manager.propose("original", [update()])
        self.manager.active = lambda: True
        for operation in (lambda: self.manager.apply("original"), lambda: self.manager.discard("original"),
                          lambda: self.manager.scale("s", "original", [0, 0], [1, 1]), lambda: self.manager.removals("r", "original", list(range(10)))):
            with self.assertRaisesRegex(ValueError, "active"):
                operation()
        self.assertTrue(np.array_equal(self.runtime.read_weight("language.0.weight"), self.original["language.0.weight"]))

    def test_scaling_uses_original_requested_delta_not_whole_weights_or_cumulative_values(self):
        self.manager.propose("original", [update(rows=[0, 1], deltas=[.01, .25])])
        scaled = self.manager.scale("scaled", "original", [.2, .4], [.4, .6])
        self.assertAlmostEqual(scaled["multiplier"], 2.8)
        self.manager.apply("original")
        self.manager.apply("scaled")
        expected = self.original["language.0.weight"].copy()
        expected[[0, 1], 2] = torch.tensor([1 + 2.8 * .01, 1 + 2.8 * .25], dtype=torch.bfloat16).float().numpy()
        self.assertTrue(np.array_equal(self.runtime.read_weight("language.0.weight"), expected))
        with self.assertRaises(ValueError):
            self.manager.scale("second-round", "scaled", [.2, .4], [.4, .6])
        with self.assertRaises(ValueError):
            self.manager.propose("second-proposal", [update()])

    def test_nonimproving_scale_is_distinct_zero_delta_baseline_version(self):
        self.manager.propose("original", [update()])
        scaled = self.manager.scale("nonimproving", "original", [.5, .5], [.4, .4])
        self.assertEqual(scaled["multiplier"], 0.)
        self.assertEqual(scaled["effective_changes"], 0)
        self.assertNotEqual(scaled["candidate_id"], "baseline")
        self.manager.apply("original")
        self.manager.apply("nonimproving")
        self.assertTrue(np.array_equal(self.runtime.read_weight("language.0.weight"), self.original["language.0.weight"]))
        self.assertEqual(self.runtime.version_id, "nonimproving")

    def test_ten_independent_literal_replacement_draws_restore_baseline_without_rescaling(self):
        self.manager.propose("original", [update()])
        versions = self.manager.removals("drop", "original", list(range(10)))
        self.assertEqual(len(versions), 10)
        self.assertEqual(len({version["candidate_id"] for version in versions}), 10)
        self.assertEqual(versions[0]["draws"], [6, 6])
        self.assertEqual(versions[0]["actual_distinct_removals"], 1)
        for seed, version in enumerate(versions):
            rng = random.Random(seed)
            expected_draws = [rng.randrange(12), rng.randrange(12)]
            self.assertEqual(version["draws"], expected_draws)
            self.assertEqual(version["requested_draw_count"], 2)
            self.assertEqual(version["actual_distinct_removals"], len(set(expected_draws)))
            self.assertFalse(version["rescaled_remaining"])
            self.manager.apply(version["candidate_id"])
            expected = self.original["language.0.weight"].copy()
            expected[:, 2] = 1.25
            expected[list(set(expected_draws)), 2] = 1.
            self.assertTrue(np.array_equal(self.runtime.read_weight("language.0.weight"), expected))
        self.assertIn("baseline", {x["candidate_id"] for x in self.manager.list()})
        self.assertIn("original", {x["candidate_id"] for x in self.manager.list()})

    def test_strict_two_case_improvement_original_tie_and_confirmation_freeze(self):
        self.assertFalse(eligible([.6, .2], [.3, .3]))
        self.assertFalse(eligible([.3, .3], [.3, .3]))
        self.assertTrue(eligible([.4, .3], [.3, .3]))
        self.assertEqual(better_original_or_scaled([.4, .6], [.5, .5]), "original")
        self.assertEqual(better_original_or_scaled([.4, .4], [.5, .5]), "scaled")
        self.assertEqual(reward_scale([.8, .8], [.7, .7]), 0.)
        self.assertEqual(reward_scale([0., 0.], [1., 1.]), 10.)
        self.manager.propose("original", [update()])
        self.manager.apply("original")
        self.manager.frozen = True
        with self.assertRaisesRegex(ValueError, "confirmation"):
            self.manager.apply("baseline")
        with self.assertRaisesRegex(ValueError, "confirmation"):
            self.manager.removals("new-search", "original", list(range(10)))

    def test_discarded_candidate_is_historical_only_and_cannot_be_applied(self):
        self.manager.propose("discarded", [update()])
        self.manager.discard("discarded")
        with self.assertRaisesRegex(ValueError, "discarded"):
            self.manager.apply("discarded")
        self.assertEqual(self.runtime.version_id, "baseline")
        self.assertTrue(self.manager.weights_verified)
        self.assertTrue(np.array_equal(self.runtime.read_weight("language.0.weight"), self.original["language.0.weight"]))
        self.assertEqual([item["candidate_id"] for item in self.manager.list()], ["baseline"])

    def test_partial_two_matrix_exception_or_mismatch_sticky_blocks_without_retry_or_restore(self):
        for kind in ("exception", "mismatch"):
            with self.subTest(failure=kind):
                runtime = FakeRuntime()
                manager = CandidateManager(runtime, self.root / kind, "FULL")
                manager.propose("two-matrices", [update(column=0, rows=[0], deltas=[.25]),
                    update(name="language.1.weight", column=0, rows=[0], deltas=[.25])])
                writes = []
                def faulty_writer(name, rows, columns, values):
                    writes.append(name)
                    if len(writes) == 2 and kind == "exception":
                        raise RuntimeError("TEST ONLY second matrix write failed")
                    manager._write(name, rows, columns, values)
                    if len(writes) == 2:
                        manager._write(name, [1], [1], [9.])
                manager.writer = faulty_writer
                with self.assertRaises((RuntimeError, ValueError)):
                    manager.apply("two-matrices")
                self.assertEqual(len(writes), 2)
                self.assertEqual(runtime.read_weight("language.0.weight")[0, 0], 1.25)
                self.assertEqual(runtime.version_id, "baseline", "A stale version label must never authorize this partial state")
                self.assertFalse(manager.weights_verified)
                for operation in (lambda: manager.apply("baseline"), lambda: manager.apply("two-matrices"),
                                  lambda: manager.propose("new", [update()]),
                                  lambda: manager.scale("scaled", "two-matrices", [0, 0], [1, 1]),
                                  lambda: manager.removals("drops", "two-matrices", list(range(10))),
                                  lambda: manager.discard("two-matrices"), lambda: manager.require_usable("baseline")):
                    with self.assertRaisesRegex(ValueError, "unverified"):
                        operation()
                self.assertEqual(len(writes), 2, "No automatic retry or baseline restoration is permitted")
                self.assertEqual(runtime.read_weight("language.0.weight")[0, 0], 1.25)


if __name__ == "__main__":
    unittest.main()
