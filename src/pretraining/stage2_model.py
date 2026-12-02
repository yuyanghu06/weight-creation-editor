"""The existing robot model with real, masked explanation-token supervision."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .model import RobotModel, RobotOutputs, activation_storage_context


@dataclass
class Stage2Outputs(RobotOutputs):
    text_correct: torch.Tensor
    text_tokens: int
    text_logits: torch.Tensor
    marker_logits: torch.Tensor


class Stage2Model(RobotModel):
    """Keep backbone/head names and all 377 saved trainable parameters unchanged."""

    def forward(self, model_inputs, marker_positions, vectors, returns, text_positions=None, text_targets=None):
        if text_positions is None:
            return super().forward(model_inputs, marker_positions, vectors, returns)
        if text_targets is None or not text_positions.numel() or text_positions.numel() != text_targets.numel():
            raise ValueError("Stage2 requires actual masked explanation-token targets")
        base = self.backbone.get_base_model()
        with activation_storage_context(self.activation_offload_cpu, model_inputs["input_ids"].device):
            hidden = base.model(**model_inputs, use_cache=False, return_dict=True).last_hidden_state[0]
        markers = marker_positions.to(hidden.device)
        positions, targets = text_positions.to(hidden.device), text_targets.to(hidden.device)
        if markers.min() < 1 or positions.min() < 1:
            raise ValueError("Text and marker supervision must use preceding causal features")
        text_logits = base.get_output_embeddings()(hidden.index_select(0, positions - 1))
        marker_logits = base.get_output_embeddings()(hidden.index_select(0, markers - 1))
        marker_targets = torch.full((markers.numel(),), self.marker_id, dtype=torch.long, device=hidden.device)
        action = self.head(hidden.index_select(0, markers))
        vectors, returns = vectors.to(hidden.device), returns.to(hidden.device)
        parts = {"text": F.cross_entropy(text_logits.float(), targets),
                 "marker": F.cross_entropy(marker_logits.float(), marker_targets),
                 "motor": F.smooth_l1_loss(action["motors"] / self.head.motor_scale, vectors[:, :6] / self.head.motor_scale),
                 "stop": F.binary_cross_entropy_with_logits(action["stop_logits"], vectors[:, 6:]),
                 "return": F.binary_cross_entropy_with_logits(action["return_logits"], returns)}
        loss = sum(self.loss_weights[key] * value for key, value in parts.items())
        return Stage2Outputs(loss, {key: value.detach() for key, value in parts.items()},
                             action["motors"], action["stop_logits"], action["return_logits"],
                             marker_logits.argmax(-1).eq(self.marker_id), text_logits.argmax(-1).eq(targets).sum(),
                             targets.numel(), text_logits, marker_logits)


def build_from_parent(config, device="cuda"):
    """Load only the exact 85-update weights; no old optimizer, gradients or RNG."""
    from .evaluate import load_evaluation_model, _parameter_fingerprints
    from .stage2_train import verify_parent

    metadata = verify_parent(config)
    original, processor, proof = load_evaluation_model(config["parent_checkpoint"]["path"], metadata, device=device)
    names = original._evaluation_learned_names
    model = Stage2Model(original.backbone, original.head, original.marker_id, config["loss_weights"],
                        activation_offload_cpu=config["activation_offload_cpu"])
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in names)
        parameter.grad = None
    actual = _parameter_fingerprints(model, names)
    if actual != proof["learned_fingerprints"] or len(names) != 377:
        raise ValueError("Stage2 initialization differs from the exact 377 parent parameters")
    proof.update(initialization="exact_85_update_parent_weights_only", parent_checkpoint=config["parent_checkpoint"],
                 old_optimizer_rng_pending_loaded=False, parent_optimizer_updates=85)
    return model, processor, proof
