"""Shared SO(3) logarithms, including the otherwise singular half turn."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def safe_atan2(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    valid = x.square() + y.square() > 1e-16
    return torch.atan2(torch.where(valid, y, torch.zeros_like(y)), torch.where(valid, x, torch.ones_like(x)))


def project_rotation_6d(value: torch.Tensor) -> torch.Tensor:
    first, second = value[..., :3], value[..., 3:]
    norm = first.norm(dim=-1, keepdim=True)
    default = torch.zeros_like(first)
    default[..., 0] = 1
    first = torch.where(norm >= 1e-8, first / norm.clamp_min(1e-8), default)
    orthogonal = second - (first * second).sum(-1, keepdim=True) * first
    norm = orthogonal.norm(dim=-1, keepdim=True)
    axis = torch.eye(3, device=value.device, dtype=value.dtype)[first.abs().argmin(-1)]
    default = axis - (axis * first).sum(-1, keepdim=True) * first
    default = F.normalize(default, dim=-1, eps=1e-8)
    second = torch.where(norm >= 1e-8, orthogonal / norm.clamp_min(1e-8), default)
    return torch.stack((first, second, torch.cross(first, second, dim=-1)), dim=-1)


def project_rotation_6d_numpy(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    if value.shape[-1] != 6 or not np.isfinite(value).all():
        raise ValueError("rotation 6D values must be finite [...,6] arrays")
    first, second = value[..., :3], value[..., 3:]
    norm = np.linalg.norm(first, axis=-1, keepdims=True)
    default = np.zeros_like(first)
    default[..., 0] = 1
    first = np.where(norm >= 1e-8, first / np.maximum(norm, 1e-8), default)
    orthogonal = second - np.sum(first * second, axis=-1, keepdims=True) * first
    norm = np.linalg.norm(orthogonal, axis=-1, keepdims=True)
    axis = np.eye(3)[np.abs(first).argmin(-1)]
    default = axis - np.sum(axis * first, axis=-1, keepdims=True) * first
    default /= np.maximum(np.linalg.norm(default, axis=-1, keepdims=True), 1e-8)
    second = np.where(norm >= 1e-8, orthogonal / np.maximum(norm, 1e-8), default)
    return np.stack((first, second, np.cross(first, second)), axis=-1).astype(np.float32)


def rotation_log(rotation: torch.Tensor) -> torch.Tensor:
    skew = 0.5 * torch.stack(
        (
            rotation[..., 2, 1] - rotation[..., 1, 2],
            rotation[..., 0, 2] - rotation[..., 2, 0],
            rotation[..., 1, 0] - rotation[..., 0, 1],
        ),
        dim=-1,
    )
    sine = torch.linalg.vector_norm(skew, dim=-1)
    cosine = ((rotation.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5).clamp(-1, 1)
    angle = torch.atan2(sine, cosine)
    regular = skew * torch.where(sine > 1e-7, angle / sine.clamp_min(1e-7), torch.ones_like(sine))[..., None]
    # At pi, R + I = 2 aa^T. Its longest row gives the rotation axis.
    symmetric = rotation + rotation.transpose(-1, -2) + 2 * torch.eye(3, device=rotation.device, dtype=rotation.dtype)
    index = symmetric.square().sum(-1).argmax(-1)
    axis = symmetric.gather(-2, index[..., None, None].expand(*index.shape, 1, 3)).squeeze(-2)
    axis = F.normalize(axis, dim=-1, eps=1e-7)
    sign = torch.where((axis * skew).sum(-1) < 0, -torch.ones_like(angle), torch.ones_like(angle))
    half_turn = axis * (sign * angle)[..., None]
    return torch.where(((cosine < -0.9999) & (sine < 1e-3))[..., None], half_turn, regular)


def rotation_log_numpy(rotation: np.ndarray) -> np.ndarray:
    rotation = np.asarray(rotation, dtype=np.float64)
    skew = 0.5 * np.stack(
        (
            rotation[..., 2, 1] - rotation[..., 1, 2],
            rotation[..., 0, 2] - rotation[..., 2, 0],
            rotation[..., 1, 0] - rotation[..., 0, 1],
        ),
        axis=-1,
    )
    sine = np.linalg.norm(skew, axis=-1)
    cosine = np.clip((np.trace(rotation, axis1=-2, axis2=-1) - 1) * 0.5, -1, 1)
    angle = np.arctan2(sine, cosine)
    regular = skew * np.where(sine > 1e-7, angle / np.maximum(sine, 1e-7), 1)[..., None]
    symmetric = rotation + np.swapaxes(rotation, -1, -2) + 2 * np.eye(3)
    index = np.square(symmetric).sum(-1).argmax(-1)
    axis = np.take_along_axis(symmetric, np.broadcast_to(index[..., None, None], (*index.shape, 1, 3)), axis=-2)[
        ..., 0, :
    ]
    axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-7)
    sign = np.where((axis * skew).sum(-1) < 0, -1, 1)
    return np.where(((cosine < -0.9999) & (sine < 1e-3))[..., None], axis * (sign * angle)[..., None], regular)
