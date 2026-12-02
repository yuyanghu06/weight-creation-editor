"""Load the retained Qwen tokenizer, text table, and image tower from local files."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open

from ..records import canonical, checked_reference, read_json, reference
from ..simulator.observations import CAMERA_MAPPING
from .controller_network import TOKEN_WIDTH


TEXT_WEIGHT = "model.language_model.embed_tokens.weight"
VISION_PREFIX = "model.visual."
PROCESSOR_FILES = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "vocab.json", "merges.txt", "preprocessor_config.json", "image_processor_config.json",
    "processor_config.json",
)


def _retained(name):
    return name == TEXT_WEIGHT or name.startswith(VISION_PREFIX)


def _retained_weights(snapshot):
    index = snapshot / "model.safetensors.index.json"
    by_shard = defaultdict(set)
    if index.is_file():
        for name, shard in read_json(index)["weight_map"].items():
            if _retained(name):
                if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
                    raise ValueError(f"Invalid SafeTensors shard name for {name}")
                by_shard[snapshot / shard].add(name)
    else:
        candidates = list(snapshot.glob("*.safetensors"))
        if len(candidates) != 1:
            raise ValueError("Supply one local SafeTensors file or a checkpoint with a SafeTensors shard index")
        with safe_open(candidates[0], framework="pt", device="cpu") as reader:
            by_shard[candidates[0]].update(name for name in reader.keys() if _retained(name))

    weights, digests = {}, {}
    for shard, names in by_shard.items():
        with safe_open(shard, framework="pt", device="cpu") as reader:
            if not names.issubset(reader.keys()):
                raise ValueError(f"Checkpoint shard {shard.name} is missing an indexed retained tensor")
            for name in sorted(names):
                tensor = reader.get_tensor(name)
                if not tensor.is_floating_point():
                    raise ValueError(f"Retained tensor {name} must store floating point weights")
                raw = tensor.detach().contiguous().view(torch.uint8).numpy()
                digests[name] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                                 "sha256": sha256(memoryview(raw)).hexdigest()}
                weights[name] = tensor
    if TEXT_WEIGHT not in weights:
        raise ValueError(f"The local snapshot does not supply {TEXT_WEIGHT}")
    return weights, sha256(canonical(digests).encode()).hexdigest(), (reference(index) if index.is_file() else None)


class RetainedEmbeddings:
    """Produce the original text and visual tokens independently of Qwen language layers."""

    def __init__(self, snapshot, *, device):
        import transformers
        from transformers import AutoConfig, AutoImageProcessor, AutoTokenizer
        from transformers.initialization import no_init_weights
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

        snapshot = Path(snapshot).resolve(strict=True)
        if not snapshot.is_dir():
            raise ValueError("Use a local snapshot directory for the retained Qwen components")
        local = {"local_files_only": True, "trust_remote_code": False}
        config = AutoConfig.from_pretrained(snapshot, **local)
        if (config.model_type != "qwen3_5" or config.text_config.hidden_size != TOKEN_WIDTH
                or config.vision_config.out_hidden_size != TOKEN_WIDTH):
            raise ValueError("The retained encoders require the 1,024-wide Qwen3.5-0.8B model format")

        self.device = torch.device(device)
        weights, weights_hash, index_ref = _retained_weights(snapshot)
        table = weights.pop(TEXT_WEIGHT)
        if table.shape != (config.text_config.vocab_size, TOKEN_WIDTH):
            raise ValueError(f"The retained text embedding table has unexpected shape {tuple(table.shape)}")
        with no_init_weights():
            vision = Qwen3_5VisionModel(config.vision_config)
        expected = vision.state_dict()
        supplied = {name.removeprefix(VISION_PREFIX): tensor for name, tensor in weights.items()}
        if set(supplied) != set(expected):
            raise ValueError("The snapshot must provide the complete vision tower and its merger weights")
        if any(supplied[name].shape != value.shape for name, value in expected.items()):
            raise ValueError("The saved vision tensor shapes do not match the pinned vision configuration")

        vision.load_state_dict(supplied, strict=True, assign=True)
        self.vision = vision.to(self.device).eval().requires_grad_(False)
        self.text_table = table.to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, **local)
        self.image_processor = AutoImageProcessor.from_pretrained(snapshot, **local)
        self.parameter_count = table.numel() + sum(tensor.numel() for tensor in vision.parameters())
        self.identity = {
            "model_id": "Qwen/Qwen3.5-0.8B",
            "snapshot": str(snapshot),
            "configuration": reference(snapshot / "config.json"),
            "index": index_ref,
            "processor_files": {name: reference(snapshot / name) for name in PROCESSOR_FILES
                                if (snapshot / name).is_file()},
            "retained_weights_sha256": weights_hash,
            "text_weight": TEXT_WEIGHT,
            "vision_weight_prefix": VISION_PREFIX,
            "tokenizer": type(self.tokenizer).__name__,
            "image_processor": type(self.image_processor).__name__,
            "torch_version": str(torch.__version__),
            "transformers_version": transformers.__version__,
            "device": str(self.device),
            "token_width": TOKEN_WIDTH,
            "retained_parameter_count": self.parameter_count,
        }

    @torch.inference_mode()
    def encode_text(self, instruction):
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Supply a nonempty task instruction")
        encoded = self.tokenizer(instruction, add_special_tokens=False, truncation=False, return_tensors="pt")
        ids = encoded["input_ids"][0].to(self.device)
        if not ids.numel() or ids.min().item() < 0 or ids.max().item() >= self.text_table.shape[0]:
            raise ValueError("The instruction tokenizer returned no tokens or IDs outside its retained table")
        return self.text_table.index_select(0, ids)

    @torch.inference_mode()
    def encode_images(self, image_refs):
        by_camera = {item["camera"]: item for item in image_refs}
        if (len(image_refs) != len(CAMERA_MAPPING) or set(by_camera) != set(CAMERA_MAPPING)
                or any(by_camera[camera]["source_camera"] != source for camera, source in CAMERA_MAPPING.items())):
            raise ValueError("Use the confirmed front/overhead and wrist camera observations")
        images = []
        for camera in CAMERA_MAPPING:
            with Image.open(checked_reference(by_camera[camera])) as image:
                images.append(image.convert("RGB"))
        encoded = self.image_processor(images=images, return_tensors="pt")
        grid = encoded["image_grid_thw"]
        sizes = (grid.prod(dim=1) // self.vision.spatial_merge_size ** 2).tolist()
        pixels = encoded["pixel_values"].to(device=self.device, dtype=self.vision.dtype)
        tokens = self.vision(pixels, grid_thw=grid.to(self.device), return_dict=True).pooler_output
        if len(sizes) != len(CAMERA_MAPPING) or min(sizes) <= 0 or tokens.shape != (sum(sizes), TOKEN_WIDTH):
            raise ValueError("The retained vision encoder returned an unexpected camera token layout")
        return tuple(tokens.split(sizes, dim=0))
