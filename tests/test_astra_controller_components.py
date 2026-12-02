"""Offline regressions for the retained image/text path and Astra-written network."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import Qwen2VLImageProcessor
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
from transformers.models.qwen3_5.tokenization_qwen3_5 import Qwen3_5Tokenizer

from src.astra_loop.model.controller_inputs import RetainedEmbeddings, TEXT_WEIGHT, VISION_PREFIX
from src.astra_loop.model.controller_network import TOKEN_WIDTH, controller_schema, load_controller
from src.astra_loop.records import reference


def _fixture_snapshot(folder):
    """Create disposable tiny Qwen-shaped inputs without actual learned weights."""
    vocabulary = {name: index for index, name in enumerate(("<|endoftext|>", "a", "b", "Ġ", ".", "x", "y", "z"))}
    Qwen3_5Tokenizer(vocab=vocabulary, merges=[]).save_pretrained(folder)
    config = Qwen3_5Config(
        text_config={"hidden_size": TOKEN_WIDTH, "vocab_size": len(vocabulary)},
        vision_config={"hidden_size": 32, "depth": 1, "out_hidden_size": TOKEN_WIDTH, "intermediate_size": 64,
                       "num_heads": 2, "patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2,
                       "num_position_embeddings": 4},
    )
    config.to_json_file(folder / "config.json")
    Qwen2VLImageProcessor(size={"shortest_edge": 1024, "longest_edge": 1024},
                         patch_size=16, temporal_patch_size=2, merge_size=2).save_pretrained(folder)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        vision = Qwen3_5VisionModel(config.vision_config)
    image_weights = {VISION_PREFIX + name: tensor.to(torch.bfloat16).contiguous()
                     for name, tensor in vision.state_dict().items()}
    text_weights = {TEXT_WEIGHT: torch.arange(len(vocabulary) * TOKEN_WIDTH, dtype=torch.float32)
                    .reshape(len(vocabulary), TOKEN_WIDTH).to(torch.bfloat16)}
    return text_weights, image_weights


class ControllerComponentTests(unittest.TestCase):
    def test_selective_indexed_and_single_file_loads_return_separate_tokens(self):
        with TemporaryDirectory(prefix="astra-synthetic-components-") as temporary:
            folder = Path(temporary)
            text_weights, image_weights = _fixture_snapshot(folder)
            indexed, single = folder / "indexed", folder / "single"
            for snapshot in (indexed, single):
                snapshot.mkdir()
                for asset in folder.iterdir():
                    if asset.is_file():
                        (snapshot / asset.name).write_bytes(asset.read_bytes())
            save_file(image_weights, indexed / "vision.safetensors")
            save_file(text_weights, indexed / "text.safetensors")
            unrelated = "model.language_model.layers.0.unused"
            weight_map = {**dict.fromkeys(image_weights, "vision.safetensors"), TEXT_WEIGHT: "text.safetensors",
                          unrelated: "not-present.safetensors"}
            (indexed / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}),
                                                                 encoding="utf-8")
            save_file({**text_weights, **image_weights, unrelated: torch.zeros(2)}, single / "model.safetensors")

            refs = []
            for camera, source, color in (("wrist", "wrist", "#8f172d"), ("front", "overhead", "#03ff81")):
                path = folder / f"{camera}.png"
                Image.new("RGB", (32, 32), color=color).save(path)
                refs.append({**reference(path), "camera": camera, "source_camera": source})

            split = RetainedEmbeddings(indexed, device="cpu")
            combined = RetainedEmbeddings(single, device="cpu")
            expected_text = text_weights[TEXT_WEIGHT][[1, 2, 4]]
            self.assertTrue(torch.equal(split.encode_text("ab."), expected_text))
            self.assertTrue(torch.equal(combined.encode_text("ab."), expected_text))
            self.assertEqual(split.identity["retained_weights_sha256"], combined.identity["retained_weights_sha256"])
            self.assertEqual(split.parameter_count,
                             sum(weight.numel() for weight in (*text_weights.values(), *image_weights.values())))
            front, wrist = split.encode_images(refs)
            for tokens in (front, wrist):
                self.assertEqual(tokens.shape, (1, TOKEN_WIDTH))
                self.assertEqual(tokens.dtype, torch.bfloat16)
                self.assertTrue(torch.isfinite(tokens).all())
            self.assertFalse(torch.equal(front, wrist))
            for expected, actual in zip((front, wrist), combined.encode_images(list(reversed(refs)))):
                torch.testing.assert_close(expected, actual)

    def test_attention_controller_executes_only_exact_finite_authored_weights(self):
        spec = {"hidden_width": 7, "layer_count": 1, "head_count": 3, "head_width": 4, "feedforward_width": 9}
        schema = controller_schema(spec)
        weights = {name: torch.zeros(shape, dtype=torch.float32) for name, shape in schema.items()}
        expected = torch.arange(8, dtype=torch.float32)
        weights["output.bias"] = expected.clone()
        weights["text_input.weight"][0, 0] = 1
        weights["output.weight"][0, 0] = 1
        controller = load_controller(spec, weights, device="cpu")
        weights["output.bias"][0] = 900
        text = torch.zeros(1, TOKEN_WIDTH)
        visual = (torch.zeros(1, TOKEN_WIDTH), torch.zeros(1, TOKEN_WIDTH))
        torch.testing.assert_close(controller(text, visual, [0.1] * 6), expected)
        text[0, 0] = 4
        expected[0] = 1
        torch.testing.assert_close(controller(text, visual, [0.1] * 6), expected)
        weights["output.bias"][2] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite float32"):
            load_controller(spec, weights, device="cpu")


if __name__ == "__main__":
    unittest.main()
