"""Exponential moving average of the trainable head weights.

ZeRO-1 shards optimizer state only, so every rank holds the full, identical
parameters after each step; the EMA therefore lives on rank 0 alone. It is
exported as a complete policy directory (``<step>/ema_model``) and restored
from it on resume.
"""
from __future__ import annotations

import torch


class EMA:
    def __init__(self, policy, decay: float, *, warmup: bool = True):
        if not 0 < decay < 1:
            raise ValueError("EMA decay must be in (0, 1)")
        self.decay, self.warmup = decay, warmup
        self.shadow = {name: p.detach().float().clone() for name, p in policy.named_parameters()
                       if p.requires_grad and not name.startswith("backbone.")}

    def rate(self, step: int) -> float:
        # The usual (1+n)/(10+n) ramp keeps early averages from carrying the
        # initialization for thousands of steps.
        return min(self.decay, (1 + step) / (10 + step)) if self.warmup else self.decay

    @torch.no_grad()
    def update(self, policy, step: int) -> None:
        keep = self.rate(step)
        if getattr(self, "_pairs", None) is None or self._pairs[0] is not policy:
            # The same named_parameters() order as the per-tensor loop; built once per policy object.
            shadows, parameters = [], []
            for name, parameter in policy.named_parameters():
                shadow = self.shadow.get(name)
                if shadow is not None:
                    shadows.append(shadow)
                    parameters.append(parameter)
            self._pairs = (policy, shadows, parameters)
        _, shadows, parameters = self._pairs
        # One fused kernel launch per tensor group instead of a Python loop; elementwise identical to lerp_.
        torch._foreach_lerp_(shadows, [p.detach().float() for p in parameters], 1 - keep)

    def full_state(self, state: dict) -> dict:
        """Policy state dict with the averaged tensors substituted (on CPU)."""
        out = dict(state)
        for name, value in self.shadow.items():
            out[name] = value.detach().to(dtype=state[name].dtype).cpu().contiguous()
        return out

    def load(self, state: dict) -> None:
        missing = set(self.shadow) - set(state)
        if missing:
            raise ValueError(f"EMA checkpoint lacks trainable tensors: {sorted(missing)[:5]}")
        for name, shadow in self.shadow.items():
            shadow.copy_(state[name].to(shadow.device, torch.float32))
