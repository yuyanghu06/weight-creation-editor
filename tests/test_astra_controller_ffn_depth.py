"""Offline checks for controller versions with deeper feed-forward layers."""

from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from src.astra_loop.controller_runner import ControllerRunner
from src.astra_loop.model.controller_network import TOKEN_WIDTH
from src.astra_loop.model.controller_store import ControllerStore
from src.astra_loop.records import canonical, checked_reference, read_json, reference
from src.astra_loop.simulator.isaac.client import checked_reply


ARCHITECTURE = {
    "hidden_width": 4, "layer_count": 2, "head_count": 3, "head_width": 2,
    "feedforward_width": 3,
}


def authored_weights(shapes, depth):
    """Drive one output through the first block's entire feed-forward path."""
    weights = {name: torch.zeros(shape, dtype=torch.float32) for name, shape in shapes.items()}
    first = "layers.0.feedforward_input"
    bias_name = f"{first}.bias" if depth == 1 else f"{first}.0.bias"
    weights[bias_name][0] = 1.0
    for layer in range(1, depth):
        weights[f"{first}.{2 * layer}.weight"][0, 0] = 1.0
    weights["layers.0.feedforward_output.weight"][0, 0] = 1.0
    weights["output.weight"][0, 0] = 1.0
    return weights


class ControllerFFNDepthTests(unittest.TestCase):
    def test_depth_changes_shapes_parameter_count_and_inference(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ControllerStore(root / "versions")
            tokens = torch.zeros(1, TOKEN_WIDTH)
            legacy_count = sum(prod(shape) for shape in store.layout(ARCHITECTURE).values())
            outputs = []
            for depth in (None, 1, 2, 5):
                with self.subTest(depth=depth):
                    schema = ARCHITECTURE if depth is None else {
                        **ARCHITECTURE, "feedforward_layer_count": depth,
                    }
                    hidden_layers = 1 if depth is None else depth
                    shapes = store.layout(schema)
                    if hidden_layers == 1:
                        self.assertEqual(shapes, store.layout(ARCHITECTURE))
                    else:
                        self.assertEqual(shapes["layers.0.feedforward_input.0.weight"], (3, 4))
                        self.assertEqual(shapes["layers.0.feedforward_input.2.weight"], (3, 3))
                        self.assertEqual(shapes["layers.1.feedforward_output.weight"], (4, 3))
                    count = legacy_count + (hidden_layers - 1) * 2 * (3 * 3 + 3)
                    path = root / f"weights-{depth}.safetensors"
                    save_file(authored_weights(shapes, hidden_layers), path)
                    manifest = store.create({"version_id": f"depth-{depth}", "architecture": schema,
                                             "weights_ref": reference(path)})
                    self.assertEqual(manifest["controller_parameter_count"], count)
                    model = store.materialize(manifest, device="cpu")
                    self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                    prediction = model(tokens, (tokens, tokens), [0.0] * 6)
                    expected = torch.ones(())
                    for _ in range(hidden_layers):
                        expected = F.gelu(expected)
                    torch.testing.assert_close(prediction[0], expected)
                    torch.testing.assert_close(prediction[1:], torch.zeros(7), atol=0, rtol=0)
                    outputs.append(prediction)
            torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
            self.assertGreater(outputs[1][0].item(), outputs[2][0].item())
            self.assertGreater(outputs[2][0].item(), outputs[3][0].item())

    def test_invalid_depth_and_declared_weights_are_rejected(self):
        for invalid in (None, 0, -1, True, 2.0, "2"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ControllerStore.layout({**ARCHITECTURE, "feedforward_layer_count": invalid})
        architecture = {**ARCHITECTURE, "feedforward_layer_count": 2}
        schema = ControllerStore.layout(architecture)
        added_layer = "layers.0.feedforward_input.2.weight"
        for invalid_tensor in (None, torch.zeros(3, 4), torch.zeros(3, 3, dtype=torch.float64),
                               torch.full((3, 3), float("inf"))):
            with TemporaryDirectory() as temporary, self.subTest(invalid_tensor=invalid_tensor):
                root = Path(temporary)
                store = ControllerStore(root / "versions")
                weights = authored_weights(schema, 2)
                if invalid_tensor is None:
                    del weights[added_layer]
                else:
                    weights[added_layer] = invalid_tensor
                path = root / "invalid.safetensors"
                save_file(weights, path)
                with self.assertRaises(ValueError):
                    store.create({"version_id": "invalid", "architecture": architecture,
                                  "weights_ref": reference(path)})
                self.assertEqual(store.list(), [])

    def test_runner_reopens_selected_edit_and_checks_both_source_files(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            tokens = torch.zeros(1, TOKEN_WIDTH)
            embeddings = SimpleNamespace(identity={"encoder": "disposable"}, parameter_count=0,
                                         encode_text=lambda _: tokens, encode_images=lambda _: (tokens, tokens))
            client = SimpleNamespace(uncertain=False)

            def open_runner(resume=False):
                return ControllerRunner(embeddings, client, {}, root / "runner", device="cpu",
                                        simulator_identity={"session_id": "offline"},
                                        configuration_ref={"config": "disposable"}, resume=resume)

            runner = open_runner()

            def call(method, args=None, *, request_id=None):
                request_id = request_id or method
                return checked_reply(runner.dispatch({"request_id": request_id, "method": method,
                                                       "arguments": args or {}}), request_id)

            architecture = {**ARCHITECTURE, "feedforward_layer_count": 2}
            shapes = call("architecture", {"architecture": architecture})["shapes"]
            path = root / "authored.safetensors"
            save_file(authored_weights(shapes, 2), path)
            original = call("create_controller", {"version_id": "authored", "architecture": architecture,
                                                   "weights_ref": reference(path)})
            for key, name in (("implementation_ref", "controller_network_deep.py"),
                              ("base_implementation_ref", "controller_network.py")):
                self.assertEqual(checked_reference(original[key]).name, name)
            change = {"tensor": "layers.0.feedforward_input.2.weight", "index": [0, 0], "value": 0.0}
            edited = call("edit_controller", {"version_id": "revision", "base_version_id": "authored",
                                               "entries": [change]})
            call("select_controller", {"version_id": "revision"})
            runner = open_runner(resume=True)
            self.assertEqual(call("inspect_controller")["manifest_ref"], edited["manifest_ref"])
            arguments = {"instruction": "disposable", "image_refs": [], "joint_angles": [0.0] * 6}
            self.assertEqual(call("preview_controller", arguments)["outputs"], [0.0] * 8)
            self.assertGreater(call("preview_controller", {**arguments, "version_id": "authored"},
                                    request_id="preview-original")["outputs"][0], 0.0)
            self.assertEqual(reference(checked_reference(original["manifest_ref"])), original["manifest_ref"])
            self.assertEqual(reference(checked_reference(original["weights_ref"])), original["weights_ref"])

            manifest_path = checked_reference(edited["manifest_ref"])
            manifest = read_json(manifest_path)
            for key in ("implementation_ref", "base_implementation_ref"):
                with self.subTest(key=key):
                    changed = {**manifest, key: {**manifest[key], "sha256": "0" * 64}}
                    manifest_path.write_text(canonical(changed), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        runner.store.describe("revision")


if __name__ == "__main__":
    unittest.main()
