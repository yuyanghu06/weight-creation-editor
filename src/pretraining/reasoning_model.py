"""One shared model learns reasoning tokens and all numerical movement decisions."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch.nn import functional as F

from .model import RobotModel, RobotOutputs, activation_storage_context


@dataclass
class ReasoningOutputs(RobotOutputs):
    text_correct: torch.Tensor
    text_tokens: int
    text_logits: torch.Tensor
    marker_logits: torch.Tensor


class ReasoningModel(RobotModel):
    def forward(self, model_inputs, action_positions, generated_marker_positions, vectors, returns,
                text_positions, text_targets):
        base = self.backbone.get_base_model()
        with activation_storage_context(self.activation_offload_cpu, model_inputs["input_ids"].device):
            hidden = base.model(**model_inputs, use_cache=False, return_dict=True).last_hidden_state[0]
        positions, generated, text_positions = [v.to(hidden.device) for v in
                                               (action_positions, generated_marker_positions, text_positions)]
        if not positions.numel() or positions.min() < 1 or (generated.numel() and generated.min() < 1) or (text_positions.numel() and text_positions.min() < 1):
            raise ValueError("Causal reasoning/head targets require valid preceding positions")
        if not set(generated.tolist()).issubset(set(positions.tolist())):
            raise ValueError("Generated marker positions must be actual action positions")
        targets = text_targets.to(hidden.device)
        if len(targets) != len(text_positions):
            raise ValueError("Reasoning words and causal target positions differ")
        zero = hidden.sum() * 0.
        text_logits = base.get_output_embeddings()(hidden.index_select(0, text_positions - 1)) if text_positions.numel() else hidden.new_empty((0, 0))
        marker_logits = base.get_output_embeddings()(hidden.index_select(0, generated - 1)) if generated.numel() else hidden.new_empty((0, 0))
        action = self.head(hidden.index_select(0, positions))
        vectors, returns = vectors.to(hidden.device), returns.to(hidden.device)
        parts = {"text": F.cross_entropy(text_logits.float(), targets) if targets.numel() else zero,
                 "marker": F.cross_entropy(marker_logits.float(), torch.full_like(generated, self.marker_id)) if generated.numel() else zero,
                 "motor": F.smooth_l1_loss(action["motors"] / self.head.motor_scale, vectors[:, :6] / self.head.motor_scale),
                 "stop": F.binary_cross_entropy_with_logits(action["stop_logits"], vectors[:, 6:]),
                 "return": F.binary_cross_entropy_with_logits(action["return_logits"], returns)}
        loss = sum(self.loss_weights[k] * v for k, v in parts.items())
        correct = marker_logits.argmax(-1).eq(self.marker_id) if generated.numel() else torch.empty(0, dtype=torch.bool, device=hidden.device)
        text_correct = text_logits.argmax(-1).eq(targets).sum() if targets.numel() else torch.zeros((), dtype=torch.long, device=hidden.device)
        return ReasoningOutputs(loss, {k: v.detach() for k, v in parts.items()}, action["motors"], action["stop_logits"],
                                action["return_logits"], correct, text_correct, targets.numel(), text_logits, marker_logits)
