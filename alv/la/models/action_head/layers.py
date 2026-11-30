"""Slot-selected linear layers and the action encoder of the action head.

A slot linear layer holds ``S`` weight sets ``W[S, in, out]`` and ``b[S, out]`` and applies the one selected per
example: ``bmm(x, W[slot]) + b[slot]``. The policy uses a single slot (``config.slot``); the full ``S``-slot layout
is kept because random initialization and the optimizer state of the released runs are defined on it.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class SlotLinear(nn.Module):
    """Slot-selected linear layer: ``bmm(x, W[slots]) + b[slots]``."""

    def __init__(self, num_slots: int, input_dim: int, hidden_dim: int):
        super().__init__()
        self.num_slots = num_slots
        self.W = nn.Parameter(0.02 * torch.randn(num_slots, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_slots, hidden_dim))

    def forward(self, x: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """Map ``x (B,T,in)`` and ``slots (B,)`` to ``(B,T,out)``."""
        return torch.bmm(x, self.W[slots]) + self.b[slots].unsqueeze(1)


class SlotMLP(nn.Module):
    """Two slot-selected linear layers separated by ReLU."""

    def __init__(self, num_slots: int, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layer1 = SlotLinear(num_slots, input_dim, hidden_dim)
        self.layer2 = SlotLinear(num_slots, hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        return self.layer2(F.relu(self.layer1(x, slots)), slots)


class SinusoidalPositionalEncoding(nn.Module):
    """Encode ``(B,T)`` flow times as parameter-free sinusoidal features.

    Per-position time distinguishes a committed prefix from its denoised
    suffix. DiT AdaLN independently consumes an unmasked scalar flow time.
    """

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        timesteps = timesteps.float()
        half = self.embedding_dim // 2
        exponent = -torch.arange(half, dtype=torch.float, device=timesteps.device) * (
            math.log(10000.0) / half
        )
        freqs = timesteps.unsqueeze(-1) * exponent.exp()
        return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1)


class ActionEncoder(nn.Module):
    """Encode actions and per-position flow time for DiT input.

    `a = W1(action)`; `tau = sinusoidal(t_pos)`; `x = swish(W2([a, tau]))`; `x = W3(x)`
    ``W2`` receives twice the hidden width.
    """

    def __init__(self, action_dim: int, hidden_size: int, num_slots: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W1 = SlotLinear(num_slots, action_dim, hidden_size)
        self.W2 = SlotLinear(num_slots, 2 * hidden_size, hidden_size)
        self.W3 = SlotLinear(num_slots, hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(
        self, actions: torch.Tensor, timesteps: torch.Tensor, slots: torch.Tensor
    ) -> torch.Tensor:
        """Encode actions with scalar or per-position timesteps, through the weight sets of ``slots``."""
        B, T, _ = actions.shape
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        elif timesteps.shape != (B, T):
            raise ValueError(
                f"timesteps must have shape ({B},) or ({B}, {T}); got {tuple(timesteps.shape)}"
            )

        a_emb = self.W1(actions, slots)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)
        x = swish(self.W2(torch.cat([a_emb, tau_emb], dim=-1), slots))
        return self.W3(x, slots)
