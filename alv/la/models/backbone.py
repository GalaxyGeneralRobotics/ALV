"""The frozen Qwen3-VL backbone: loading and per-token encoding (last hidden state only)."""

from __future__ import annotations

import torch
from torch import nn


def load_backbone(backbone_path: str, attn_implementation: str = "sdpa") -> nn.Module:
    """Return the frozen ``Qwen3VLModel`` (bf16, eval) of an extracted Hugging Face directory.

    The extracted configuration records the backbone's 16 retained layers; a partial load is an error.
    """
    from transformers import Qwen3VLForConditionalGeneration

    full, loading = Qwen3VLForConditionalGeneration.from_pretrained(
        backbone_path, dtype=torch.bfloat16, attn_implementation=attn_implementation,
        local_files_only=True, output_loading_info=True)
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("incomplete frozen backbone load: " + str(loading))
    return full.model.requires_grad_(False).eval()


@torch.no_grad()
def encode_vl(backbone: nn.Module, input_ids, attention_mask, **vision_kwargs) -> torch.Tensor:
    """Per-token hidden states of the frozen backbone."""
    return backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
                    **vision_kwargs).last_hidden_state
