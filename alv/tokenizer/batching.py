"""Device transfer of training batches and alignment of overlapping view predictions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from alv.tokenizer.constants import STREAMS


def _flatten_clip_tensor(value: torch.Tensor, *, name: str) -> torch.Tensor:
    """Flatten an optional [B, views] prefix into the batch axis."""
    if name == "valid_mask":
        if value.ndim == 2:
            return value
        if value.ndim == 3:
            return value.flatten(0, 1)
        raise ValueError(f"{name} must have shape [B, T] or [B, K, T]")
    if value.ndim == 3:
        return value
    if value.ndim == 4:
        return value.flatten(0, 1)
    raise ValueError(f"{name} must have shape [B, T, D] or [B, K, T, D]")


def _to_device(
    batch: Mapping[str, Any],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    streams = {
        stream: _flatten_clip_tensor(
            batch["streams"][stream],
            name=f"streams.{stream}",
        ).to(device, non_blocking=True)
        for stream in STREAMS
    }
    mask = _flatten_clip_tensor(
        batch["valid_mask"],
        name="valid_mask",
    ).to(device, non_blocking=True)
    batch_shape = mask.shape
    for stream, value in streams.items():
        if value.shape[:2] != batch_shape:
            raise ValueError(f"streams.{stream} has leading shape {value.shape[:2]}, expected {batch_shape}")
    return streams, mask


def _context_to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    if "context_streams" not in batch:
        return {}
    return {
        "context_streams": {k: v.to(device, non_blocking=True) for k, v in batch["context_streams"].items()},
        "context_valid_mask": batch["context_valid_mask"].to(device, non_blocking=True),
        "view_offsets": batch["view_offsets"].to(device, non_blocking=True),
    }


def _aligned_overlap_predictions(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
    left_mask: torch.Tensor,
    right_mask: torch.Tensor,
    left_start: torch.Tensor | int,
    right_start: torch.Tensor | int,
) -> tuple[
    Mapping[str, torch.Tensor],
    dict[str, torch.Tensor],
    torch.Tensor,
]:
    """Align two window predictions in the left window's global frame coordinates."""

    if left_mask.ndim != 2 or right_mask.shape != left_mask.shape:
        raise ValueError("overlap masks must have the same [B, T] shape")
    if left_mask.dtype != torch.bool or right_mask.dtype != torch.bool:
        raise TypeError("overlap masks must be boolean")
    batch_size, frames = left_mask.shape
    device = left_mask.device

    def starts_tensor(value: torch.Tensor | int, name: str) -> torch.Tensor:
        result = torch.as_tensor(value, device=device, dtype=torch.long)
        if result.ndim == 0:
            result = result.expand(batch_size)
        if result.shape != (batch_size,):
            raise ValueError(f"{name} must have shape [{batch_size}]")
        if bool((result < 0).any()) or bool((result % 4 != 0).any()):
            raise ValueError(f"{name} must be non-negative and stride-four aligned")
        return result

    left_starts = starts_tensor(left_start, "left_start")
    right_starts = starts_tensor(right_start, "right_start")
    local_frames = torch.arange(frames, device=device).unsqueeze(0)
    right_indices = local_frames + left_starts[:, None] - right_starts[:, None]
    in_right_window = (right_indices >= 0) & (right_indices < frames)
    safe_indices = right_indices.clamp(0, max(frames - 1, 0))
    aligned_right_mask = right_mask.gather(1, safe_indices)
    overlap_mask = left_mask & in_right_window & aligned_right_mask
    if not bool(overlap_mask.any(dim=1).all()):
        raise ValueError("each window pair must contain at least one valid overlapping frame")

    aligned_right: dict[str, torch.Tensor] = {}
    for stream in STREAMS:
        left_value = left[stream]
        right_value = right[stream]
        if left_value.shape[:2] != (batch_size, frames):
            raise ValueError(f"left {stream} prediction does not match [B, T]")
        if right_value.shape != left_value.shape:
            raise ValueError(f"right {stream} prediction shape differs from left")
        gather_index = safe_indices.unsqueeze(-1).expand_as(right_value)
        aligned_right[stream] = right_value.gather(1, gather_index)
    return left, aligned_right, overlap_mask

