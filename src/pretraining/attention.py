"""Memory-efficient SDPA for this Windows Qwen training run.

PyTorch's efficient CUDA kernel requires matching query/key/value head counts.
Qwen has grouped key/value heads.  Repeating those heads explicitly computes the
same attention while avoiding the quadratic-memory math-kernel GQA fallback.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


ATTENTION_NAME = "robot_efficient_sdpa"


def efficient_sdpa_attention(module, query, key, value, attention_mask,
                             dropout=0.0, scaling=None, is_causal=None, **kwargs):
    """Use the official SDPA operation with explicit grouped-head expansion."""
    if query.shape[1] != key.shape[1]:
        groups = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    causal = getattr(module, "is_causal", True) if is_causal is None else is_causal
    causal = query.shape[2] > 1 and attention_mask is None and causal
    # Force the proven Windows CUDA kernel instead of silently allocating an
    # entire sequence-by-sequence score matrix.  CPU uses standard SDPA for tests.
    backend = sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION) if query.is_cuda else nullcontext()
    with backend:
        output = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask,
                                                dropout_p=dropout, scale=scaling,
                                                is_causal=causal, enable_gqa=False)
    return output.transpose(1, 2).contiguous(), None


def register_attention():
    from transformers import AttentionInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface

    AttentionInterface.register(ATTENTION_NAME, efficient_sdpa_attention)
    # Preserve Hugging Face's existing SDPA mask construction and causal skip.
    # Registering only the computation would omit masking for the custom name.
    AttentionMaskInterface.register(ATTENTION_NAME, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    return ATTENTION_NAME
