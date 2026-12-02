"""Reasoning checkpoint identity and native edit checks using only CPU fixtures."""
from collections import OrderedDict
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from torch import nn

from test_benchmark_contract import HERE, runtime
from layer_selection_fixtures import seal_fixture


FORMAT = "robot-reasoning-v1"


class FixtureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.language = nn.Linear(2, 2, bias=False)
        self.head = nn.Linear(2, 9)
        self.vision = nn.Linear(2, 2, bias=False)
        self.vision.weight.requires_grad_(False)
        self.marker_id = 1777


class CheckpointFixture:
    def __init__(self, root, loader):
        self.root, self.loader = Path(root), loader
        self.directory = self.root / "new-reasoning-checkpoint"
        self.directory.mkdir()
        self.base = self.root / "base-model"
        self.base.mkdir()
        (self.base / "config.json").write_text('{"model_type":"CPU_FIXTURE"}', encoding="utf-8")
        (self.base / "model.safetensors").write_bytes(b"DISPOSABLE_BASE_BYTES_ONLY")
        self.model = FixtureModel()
        self.canonical = OrderedDict((name, value.detach().clone()) for name, value in self.model.named_parameters() if value.requires_grad)
        self.head = {name: value.detach().clone() for name, value in self.model.head.state_dict().items()}
        self.metadata = {"schema_version": FORMAT, "kind": "reasoning-complete-state",
            "config": {"schema_version": FORMAT}, "model_config": {"gradient_checkpointing": True, "activation_offload_cpu": True},
            "learned_names": list(self.canonical), "action_token_id": self.model.marker_id,
            "optimizer_updates": 918, "cursor": {"epoch_index_zero_based": 23},
            "base_model": {"snapshot_path": str(self.base), "revision": "CPU_PINNED_BASE",
                "files": [{"path": path.name, "sha256": loader.digest(path)} for path in sorted(self.base.iterdir())]}}
        self.files = {"adapter/adapter_config.json": b'{"fixture":true}',
            "adapter/adapter_model.safetensors": b"PORTABLE_ADAPTER_FIXTURE",
            "processor/processor_config.json": b'{"fixture":true}',
            "processor/chat_template.jinja": b"FIXTURE_TEMPLATE_ONLY",
            "action-head.pt": b"INJECTED_FAKE_HEAD_PAYLOAD", "live-trainable-weights.pt": b"INJECTED_CANONICAL_PAYLOAD",
            "training-state.pt": b"NOT_A_VALID_PICKLE_OPTIMIZER_RNG_MUST_REMAIN_OPAQUE",
            "pending-gradients.pt": b"NOT_A_VALID_PICKLE_GRADIENTS_MUST_REMAIN_OPAQUE"}
        for name, content in self.files.items():
            path = self.directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        self.repin()
        self.tensor_calls, self.builder_calls, self.processor_calls = [], [], []

    def repin(self):
        (self.directory / "reasoning-checkpoint.json").write_text(json.dumps(self.metadata), encoding="utf-8")
        files = {path.relative_to(self.directory).as_posix(): self.loader.digest(path)
                 for path in self.directory.rglob("*") if path.is_file() and path.name != "reasoning-manifest.json"}
        (self.directory / "reasoning-manifest.json").write_text(json.dumps({"kind": "reasoning-complete-state",
            "schema_version": FORMAT, "files": files}), encoding="utf-8")
        self.manifest_hash = self.loader.digest(self.directory / "reasoning-manifest.json")

    def tensors(self, path, **kwargs):
        path = Path(path)
        self.tensor_calls.append((path.name, kwargs))
        if path.name in ("training-state.pt", "pending-gradients.pt"):
            raise AssertionError("Inference must never deserialize optimizer/RNG/gradient payloads")
        if kwargs != {"map_location": "cpu", "weights_only": True}:
            raise AssertionError("Only explicit safe CPU tensor reads are allowed")
        if path.name == "live-trainable-weights.pt":
            return deepcopy(self.canonical)
        if path.name == "action-head.pt":
            return deepcopy(self.head)
        raise AssertionError("Unexpected checkpoint tensor deserialization: " + path.name)

    def builder(self, snapshot, processor, options, **kwargs):
        self.builder_calls.append((snapshot, processor, deepcopy(options), kwargs))
        return self.model

    def processor(self, snapshot, options, directory):
        self.processor_calls.append((snapshot, deepcopy(options), Path(directory)))
        return NS(fixture=True)

    def load(self, **kwargs):
        return self.loader.load_checkpoint(self.directory, self.manifest_hash, device="cpu",
            model_builder=kwargs.get("model_builder", self.builder), processor_loader=self.processor,
            tensor_loader=kwargs.get("tensor_loader", self.tensors))


class CheckpointLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.tmp = tempfile.TemporaryDirectory(prefix="run2-checkpoint-fixture-", dir=HERE)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.loader = runtime("checkpoint_loader")
        self.fixture = CheckpointFixture(self.root, self.loader)
        for target in ("socket.socket", "subprocess.Popen", "subprocess.run"):
            guard = patch(target, side_effect=AssertionError("No network/process in Run2 checkpoint fixtures"))
            guard.start()
            self.addCleanup(guard.stop)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_generic_reasoning_checkpoint_loads_exact_weights_without_old_epoch_or_tensor_count_gate(self):
        checked = self.loader.verify_checkpoint(self.fixture.directory, self.fixture.manifest_hash)
        self.assertTrue(checked["weight_only"])
        self.assertFalse(checked["training_state_deserialized"])
        self.assertEqual(checked["metadata"]["optimizer_updates"], 918)
        model, processor, proof = self.fixture.load()
        self.assertIs(model, self.fixture.model)
        self.assertTrue(processor.fixture)
        self.assertEqual(proof["learned_tensors"], 3)
        self.assertTrue(proof["portable_canonical_exact_match"])
        self.assertTrue(proof["head_exact_match"])
        self.assertFalse(proof["training_state_deserialized"])
        self.assertEqual(proof["action_token_id"], 1777)
        self.assertEqual(proof["format_version"], FORMAT)
        self.assertEqual([name for name, _ in self.fixture.tensor_calls], ["live-trainable-weights.pt", "action-head.pt"])
        self.assertEqual(proof["opaque_training_payloads_hashed"], ["pending-gradients.pt", "training-state.pt"])
        self.assertFalse(self.fixture.builder_calls[0][2]["gradient_checkpointing"])
        self.assertFalse(self.fixture.builder_calls[0][2]["activation_offload_cpu"])
        self.assertTrue(self.fixture.metadata["model_config"]["gradient_checkpointing"])
        self.assertTrue(all(not value.requires_grad and value.grad is None for value in model.parameters()))

    def test_manifest_payload_membership_and_base_bytes_are_checked_before_model_construction(self):
        for case in ("payload", "extra-member", "base"):
            with self.subTest(case=case):
                directory = self.root / case
                directory.mkdir()
                fixture = CheckpointFixture(directory, self.loader)
                if case == "payload":
                    (fixture.directory / "adapter/adapter_model.safetensors").write_bytes(b"CHANGED")
                elif case == "extra-member":
                    (fixture.directory / "UNPINNED_FILE").write_bytes(b"CHANGED")
                else:
                    (fixture.base / "config.json").write_bytes(b"CHANGED")
                with self.assertRaises(ValueError):
                    fixture.load()
                self.assertEqual(fixture.builder_calls, [])

    def test_portable_or_head_values_cannot_differ_from_canonical_checkpoint(self):
        with torch.no_grad():
            self.fixture.model.language.weight[0, 0].add_(1.)
        with self.assertRaisesRegex(ValueError, "canonical"):
            self.fixture.load()
        # A mismatched saved head is independently refused even when the
        # portable model still matches the canonical learned parameters.
        with torch.no_grad():
            self.fixture.model.language.weight.copy_(self.fixture.canonical["language.weight"])
        self.fixture.head["bias"][0].add_(1.)
        with self.assertRaisesRegex(ValueError, "movement head"):
            self.fixture.load()

    def test_action_marker_and_learned_parameter_membership_are_verified(self):
        self.fixture.model.marker_id = 99
        with self.assertRaisesRegex(ValueError, "marker"):
            self.fixture.load()
        self.fixture.model.marker_id = self.fixture.metadata["action_token_id"]
        self.fixture.model.vision.weight.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "learned parameters"):
            self.fixture.load()

    def test_selected_bytes_are_rechecked_after_builder_before_a_loaded_model_is_returned(self):
        def changes_selected_bytes(*args, **kwargs):
            result = self.fixture.builder(*args, **kwargs)
            (self.fixture.directory / "processor/chat_template.jinja").write_bytes(b"TAMPER_DURING_BUILD")
            return result
        with self.assertRaisesRegex(ValueError, "payload hash"):
            self.fixture.load(model_builder=changes_selected_bytes)


class NativeEditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="run2-native-edit-fixture-", dir=HERE)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.loader = runtime("checkpoint_loader")
        self.model = nn.Module()
        cursor = self.model
        for name in ("backbone", "base_model", "model", "model", "language_model"):
            child = nn.Module()
            setattr(cursor, name, child)
            cursor = child
        cursor.layers = nn.ModuleList([nn.Linear(4, 3, bias=False, dtype=torch.bfloat16),
                                       nn.Linear(4, 3, bias=False, dtype=torch.float32),
                                       nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)])
        self.model.vision, self.model.head = nn.Linear(2, 2), nn.Linear(2, 9)
        # This is an actual frozen Parameter, so the real N//5000 rule permits
        # the24 changed scalar entries exercised below. No fraction override.
        self.model.embedding = nn.Embedding(200000, 1)
        self.names = [name for name, _ in self.model.named_parameters() if ".language_model.layers." in name]
        self.names = self.names[:2]  # the sealed actual pair; layer2 stays fixed
        for value in self.model.parameters():
            value.requires_grad_(False)
        self.runtime = NS(model=self.model, identity={"checkpoint": {"path": "CPU_REASONING_PARENT", "manifest_sha256": "fixture"}},
                          version_id="edited-current")
        self.runtime.edit_allowance = runtime("edit_allowance").EditAllowance.attach(
            self.model, self.runtime.identity["checkpoint"], self.root / "allowance")
        seal_fixture(self.runtime.edit_allowance, self.root / "five-B0-records", pair=(0, 1))

    def test_complete_native_internal_tensors_reload_in_place_with_every_unselected_value_fixed(self):
        replacements = {name: torch.full_like(dict(self.model.named_parameters())[name], .25 + index)
                        for index, name in enumerate(self.names)}
        self.runtime.edit_allowance.apply(self.runtime.edit_allowance.prepare(replacements), "edited-current")
        expected = {name: self.loader.tensor_fingerprint(value) for name, value in self.model.named_parameters()}
        pointers = {name: value.data_ptr() for name, value in self.model.named_parameters()}
        selected = self.loader.save_edit(self.runtime, self.root / "selected", self.names)
        with torch.no_grad():
            for name in self.names:
                dict(self.model.named_parameters())[name].zero_()
        result = self.loader.reload_edit(self.runtime, selected, "reloaded")
        self.assertTrue(result["verified"])
        self.assertTrue(result["unselected_unchanged"])
        self.assertEqual(self.runtime.version_id, "reloaded")
        for name, value in self.model.named_parameters():
            self.assertEqual(value.data_ptr(), pointers[name])
            self.assertEqual(self.loader.tensor_fingerprint(value), expected[name])

    def test_vision_and_movement_head_cannot_be_saved_as_language_edits(self):
        for name in ("vision.weight", "head.weight"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "language-block"):
                self.runtime.edit_allowance.prepare({name: dict(self.model.named_parameters())[name].detach().clone()})

    def test_saved_edit_requires_same_starting_checkpoint_and_unchanged_tensor_bytes(self):
        selected = self.loader.save_edit(self.runtime, self.root / "selected", self.names)
        foreign = NS(model=self.model, identity={"checkpoint": {"path": "FOREIGN", "manifest_sha256": "other"}}, version_id="baseline")
        foreign.edit_allowance = runtime("edit_allowance").EditAllowance.attach(
            self.model, foreign.identity["checkpoint"], self.root / "foreign-allowance")
        with self.assertRaisesRegex(ValueError, "another original"):
            self.loader.reload_edit(foreign, selected, "foreign")
        metadata = self.loader.read_json(selected["path"])
        Path(metadata["weights"]["path"]).write_bytes(b"CHANGED")
        with self.assertRaisesRegex(ValueError, "payload changed"):
            self.loader.reload_edit(self.runtime, selected, "tampered")


if __name__ == "__main__":
    unittest.main(verbosity=2)
