"""Build the small attention controller from an explicit Astra-authored state."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from ..simulator.joint_targets import QWEN_JOINTS


TOKEN_WIDTH = 1_024
OUTPUT_NAMES = (*QWEN_JOINTS, "stop_turn", "stop_movement")
SHAPE_FIELDS = ("hidden_width", "layer_count", "head_count", "head_width", "feedforward_width")


def _shape(spec):
    if not isinstance(spec, Mapping) or set(spec) != set(SHAPE_FIELDS):
        raise ValueError(f"Controller architecture must specify {', '.join(SHAPE_FIELDS)}")
    values = tuple(spec[name] for name in SHAPE_FIELDS)
    if any(type(value) is not int or value < (0 if name == "layer_count" else 1)
           for name, value in zip(SHAPE_FIELDS, values)):
        raise ValueError("Controller dimensions must be positive integers; the layer count may be zero")
    return values


class AttentionBlock(nn.Module):
    """A pre-normalized full-attention block with independent query/key width."""

    def __init__(self, width, head_count, head_width, feedforward_width):
        super().__init__()
        self.head_count, self.head_width = head_count, head_width
        attention_width = head_count * head_width
        self.attention_norm = nn.LayerNorm(width)
        self.query_key_value = nn.Linear(width, 3 * attention_width)
        self.attention_output = nn.Linear(attention_width, width)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward_input = nn.Linear(width, feedforward_width)
        self.feedforward_output = nn.Linear(feedforward_width, width)

    def forward(self, tokens):
        query, key, value = self.query_key_value(self.attention_norm(tokens)).view(
            len(tokens), 3, self.head_count, self.head_width).permute(1, 2, 0, 3).unbind(0)
        contribution = F.scaled_dot_product_attention(query, key, value)
        tokens = tokens + self.attention_output(contribution.transpose(0, 1).flatten(1))
        return tokens + self.feedforward_output(F.gelu(self.feedforward_input(self.feedforward_norm(tokens))))


class ControllerNetwork(nn.Module):
    """Combine separate embedded text and camera streams and six measured radians."""

    def __init__(self, spec):
        super().__init__()
        width, layers, head_count, head_width, feedforward_width = _shape(spec)
        self.text_input = nn.Linear(TOKEN_WIDTH, width)
        self.front_input = nn.Linear(TOKEN_WIDTH, width)
        self.wrist_input = nn.Linear(TOKEN_WIDTH, width)
        self.position_input = nn.Linear(1, width, bias=False)
        self.joint_input = nn.Linear(len(QWEN_JOINTS), width)
        self.layers = nn.ModuleList(AttentionBlock(width, head_count, head_width, feedforward_width)
                                    for _ in range(layers))
        self.output = nn.Linear(width, len(OUTPUT_NAMES))

    def _stream(self, tokens, projection):
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or tokens.shape[1] != TOKEN_WIDTH or not len(tokens):
            raise ValueError("Each text or camera stream needs nonempty rows of 1,024 values")
        tokens = tokens.to(device=projection.weight.device, dtype=projection.weight.dtype)
        positions = torch.linspace(0, 1, len(tokens), device=tokens.device, dtype=tokens.dtype).unsqueeze(1)
        return projection(tokens) + self.position_input(positions)

    def forward(self, text_tokens, visual_tokens, joint_angles):
        if not isinstance(visual_tokens, (tuple, list)) or len(visual_tokens) != 2:
            raise ValueError("Controller expects front/overhead and wrist token streams, in that order")
        joints = torch.as_tensor(joint_angles, device=self.joint_input.weight.device,
                                 dtype=self.joint_input.weight.dtype)
        if joints.shape != (len(QWEN_JOINTS),):
            raise ValueError("Controller expects exactly six measured joint angles in radians")
        tokens = torch.cat((self._stream(text_tokens, self.text_input),
                            self._stream(visual_tokens[0], self.front_input),
                            self._stream(visual_tokens[1], self.wrist_input),
                            self.joint_input(joints).unsqueeze(0)))
        for layer in self.layers:
            tokens = layer(tokens)
        return self.output(tokens.mean(dim=0))


def _empty_controller(spec):
    # Meta tensors describe the weights without allocating or initializing a candidate.
    with torch.device("meta"):
        return ControllerNetwork(spec).float()


def controller_schema(spec):
    """Return the parameter names and shapes for a user-specified architecture."""
    return {name: tuple(weight.shape) for name, weight in _empty_controller(spec).state_dict().items()}


def load_controller(spec, tensors, *, device):
    """Load a complete finite float32 candidate exactly as supplied."""
    controller = _empty_controller(spec)
    expected = controller.state_dict()
    if not isinstance(tensors, Mapping) or set(tensors) != set(expected):
        raise ValueError("The candidate must supply every controller tensor and no additional tensors")
    placed = {}
    for name, parameter in expected.items():
        tensor = tensors[name]
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.dtype != torch.float32
                or tensor.shape != parameter.shape or tensor.is_meta or not torch.isfinite(tensor).all().item()):
            raise ValueError(f"{name} must be a finite float32 tensor of shape {tuple(parameter.shape)}")
        placed[name] = tensor.detach().to(device=device, copy=True)
    controller.load_state_dict(placed, strict=True, assign=True)
    return controller.eval().requires_grad_(False)
