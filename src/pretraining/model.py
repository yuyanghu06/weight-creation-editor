"""Qwen language adapters and the separate numerical robot output.

The numerical interface has eight entries.  Its return-to-text prediction is a
separate output and never becomes a ninth robot command.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


ACTION_TOKEN = "<|robot_action|>"
VECTOR_ORDER = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
                "wrist_roll", "gripper", "stop_turn", "stop_movement"]


def activation_storage_context(enabled: bool, device):
    """Optionally keep autograd's saved CUDA tensors in pinned host memory."""
    if enabled and torch.device(device).type == "cuda":
        return torch.autograd.graph.save_on_cpu(pin_memory=True)
    return nullcontext()


class ActionHead(nn.Module):
    """Six relative-radian values, two stop logits, and a separate return logit."""

    def __init__(self, hidden_size: int, width: int = 256, motor_scale: float = 0.05):
        super().__init__()
        self.motor_scale = float(motor_scale)
        self.layers = nn.Sequential(nn.Linear(hidden_size, width), nn.GELU(), nn.Linear(width, 9))
        nn.init.normal_(self.layers[-1].weight, std=0.001)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, hidden):
        raw = self.layers(hidden.float())
        return {"motors": raw[..., :6] * self.motor_scale,
                "stop_logits": raw[..., 6:8], "return_logits": raw[..., 8]}


@dataclass
class RobotOutputs:
    loss: torch.Tensor
    losses: dict
    motors: torch.Tensor
    stop_logits: torch.Tensor
    return_logits: torch.Tensor
    marker_correct: torch.Tensor


class RobotModel(nn.Module):
    """Run the shared multimodal model, then only the required output positions."""

    def __init__(self, backbone, head: ActionHead, marker_id: int, loss_weights: dict,
                 activation_offload_cpu: bool = False):
        super().__init__()
        self.backbone, self.head = backbone, head
        self.marker_id = int(marker_id)
        self.loss_weights = loss_weights
        self.activation_offload_cpu = bool(activation_offload_cpu)

    def forward(self, model_inputs: dict, marker_positions, vectors, returns):
        # Calling the trunk avoids vocabulary scores for every manual/image token.
        base = self.backbone.get_base_model()
        trunk = base.model
        with activation_storage_context(self.activation_offload_cpu,
                                        model_inputs["input_ids"].device):
            outputs = trunk(**model_inputs, use_cache=False, return_dict=True)
        hidden = outputs.last_hidden_state[0]
        positions = marker_positions.to(hidden.device)
        action_hidden = hidden.index_select(0, positions)
        # A causal LM predicts the marker from the immediately PRECEDING feature.
        text_hidden = hidden.index_select(0, positions - 1)
        marker_scores = base.get_output_embeddings()(text_hidden)
        marker_targets = torch.full((positions.numel(),), self.marker_id,
                                    dtype=torch.long, device=hidden.device)
        marker_loss = F.cross_entropy(marker_scores.float(), marker_targets)
        action = self.head(action_hidden)
        vectors, returns = vectors.to(hidden.device), returns.to(hidden.device)
        motor_loss = F.smooth_l1_loss(action["motors"] / self.head.motor_scale,
                                      vectors[:, :6] / self.head.motor_scale)
        stop_loss = F.binary_cross_entropy_with_logits(action["stop_logits"], vectors[:, 6:])
        return_loss = F.binary_cross_entropy_with_logits(action["return_logits"], returns)
        parts = {"marker": marker_loss, "motor": motor_loss, "stop": stop_loss, "return": return_loss}
        loss = sum(self.loss_weights[k] * v for k, v in parts.items())
        return RobotOutputs(loss, {k: v.detach() for k, v in parts.items()},
                            action["motors"], action["stop_logits"], action["return_logits"],
                            marker_scores.argmax(-1).eq(self.marker_id))

    def trainable_summary(self):
        values = [(name, p.numel()) for name, p in self.named_parameters() if p.requires_grad]
        return {"total": sum(n for _, n in values), "parameters": dict(values)}


def build_model(snapshot: str | Path, processor, config: dict, device: str = "cuda",
                adapter_path: str | Path | None = None, head_path: str | Path | None = None):
    """Load a pinned local snapshot; downloading is the runner's separate step."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import Qwen3_5ForConditionalGeneration
    from .attention import register_attention
    from .runtime import inspect_gdn_backend

    if config.get("require_fast_gdn", False) and not inspect_gdn_backend()["is_fast_gdn"]:
        raise ValueError("The selected GDN callable is the slow reference implementation")

    tokenizer = processor.tokenizer
    tokenizer.add_special_tokens({"extra_special_tokens": [ACTION_TOKEN]},
                                 replace_extra_special_tokens=False)
    marker_id = tokenizer.convert_tokens_to_ids(ACTION_TOKEN)
    attention_name = register_attention()
    if config.get("attention_backend", attention_name) != attention_name:
        raise ValueError("The selected attention backend differs from this tested Windows runner")
    backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(snapshot), dtype=torch.bfloat16, attn_implementation=attention_name, local_files_only=True)
    if len(tokenizer) > backbone.get_input_embeddings().num_embeddings:
        backbone.resize_token_embeddings(len(tokenizer))
    backbone.config.use_cache = False
    if adapter_path is None:
        # Use actual qualified names.  This also covers Qwen3.5's hybrid layers,
        # while excluding every vision module and the existing vocabulary head.
        targets = [name for name, module in backbone.named_modules()
                   if name.startswith("model.language_model.") and isinstance(module, nn.Linear)]
        if not targets:
            raise ValueError("No Qwen language linear modules matched the selected adapter scope")
        options = config["lora"]
        adapter = LoraConfig(r=options["rank"], lora_alpha=options["alpha"],
                             lora_dropout=options["dropout"], target_modules=targets,
                             trainable_token_indices=[marker_id], ensure_weight_tying=True,
                             bias="none")
        backbone = get_peft_model(backbone, adapter)
    else:
        backbone = PeftModel.from_pretrained(backbone, str(adapter_path), is_trainable=True)
    for parameter in backbone.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    if config["gradient_checkpointing"]:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        backbone.enable_input_require_grads()
    hidden_size = backbone.get_base_model().config.text_config.hidden_size
    options = config["action_head"]
    head = ActionHead(hidden_size, options["width"], options["motor_scale_radians"])
    if head_path is not None:
        head.load_state_dict(torch.load(str(head_path), map_location="cpu", weights_only=True))
    robot = RobotModel(backbone, head, marker_id, config["loss_weights"],
                       activation_offload_cpu=config.get("activation_offload_cpu", False)).to(device)
    return robot
