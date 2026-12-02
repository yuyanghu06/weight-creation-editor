"""Extend the original controller with an explicit feed-forward hidden depth."""

from collections.abc import Mapping

import torch
from torch import nn

from .controller_network import ControllerNetwork


def _empty_controller(spec):
    depth = spec.get("feedforward_layer_count") if isinstance(spec, Mapping) else None
    if type(depth) is not int or depth < 1:
        raise ValueError("Controller feedforward_layer_count must be a positive integer")

    original_spec = dict(spec)
    del original_spec["feedforward_layer_count"]
    with torch.device("meta"):
        controller = ControllerNetwork(original_spec)
        if depth > 1:
            width = original_spec["feedforward_width"]
            for block in controller.layers:
                projections = [block.feedforward_input]
                for _ in range(depth - 1):
                    projections.extend((nn.GELU(), nn.Linear(width, width)))
                # The original block applies the last GELU before its output projection.
                block.feedforward_input = nn.Sequential(*projections)
        return controller.float()


def controller_schema(spec):
    """Return the exact parameter names and shapes for the deeper controller."""
    return {name: tuple(weight.shape) for name, weight in _empty_controller(spec).state_dict().items()}


def load_controller(spec, tensors, *, device):
    """Load the complete set of authored float32 values into the deeper controller."""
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
