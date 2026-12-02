"""Read edit candidates and enforce an explicit policy on native weights."""

from ...records import checked_reference


def read_candidate_tensors(items):
    """Load checked copies of the replacement tensors without touching Qwen."""
    import torch

    replacements = {}
    for item in items:
        name = item["name"]
        if name in replacements:
            raise ValueError("A candidate must supply each parameter once")
        path = checked_reference(item["tensor_ref"])
        tensor = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError("A candidate file must contain one tensor")
        replacements[name] = tensor
    return replacements
