"""Memoization of target-side computations within one loss evaluation."""

from __future__ import annotations

from typing import Any

import torch


class TargetMemo:
    """Lives for one loss call. Keys include tensor identity and version; referenced tensors are kept
    alive so their ids cannot be reused. Inputs that require grad (predictions) are never memoized.
    """

    def __init__(self) -> None:
        self.entries: dict[Any, Any] = {}
        self.references: dict[int, torch.Tensor] = {}

    def key(self, value):
        if isinstance(value, torch.Tensor):
            if value.requires_grad:
                raise ValueError("autograd-bearing target cannot be memoized")
            self.references[id(value)] = value
            return ("tensor", id(value), value._version, value.dtype, value.device, tuple(value.shape))
        if isinstance(value, dict):
            return ("dict", tuple((k, self.key(v)) for k, v in sorted(value.items())))
        if isinstance(value, (tuple, list)):
            return ("sequence", tuple(self.key(v) for v in value))
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError("target memo keys must contain tensors or explicit scalar identities")

    def compute(self, name, inputs, calculation):
        try:
            key = (name, self.key(inputs))
        except ValueError:
            return calculation()
        if key not in self.entries:
            self.entries[key] = calculation()
        return self.entries[key]


def memoized(memo, name, inputs, calculation):
    return calculation() if memo is None else memo.compute(name, inputs, calculation)


def target_physical(state, frequency, kinematics, memo):
    from alv.tokenizer.losses import _physical_components

    def calculate():
        extra: dict[str, torch.Tensor] = {}
        physical = _physical_components(state, frequency, kinematics, cache=extra)
        return physical, extra

    # Do not memoize through trainable kinematics.
    if kinematics is not None and (
        not isinstance(kinematics, torch.nn.Module) or any(p.requires_grad for p in kinematics.parameters())
    ):
        memo = None
    return memoized(memo, "physical", (state, frequency, id(kinematics)), calculate)


def target_derivatives(state, *, order, horizon, frequency=50.0, components, memo):
    from alv.tokenizer.losses import physical_derivative_features

    def calculate():
        if (
            memo is None
            or order not in (2, 3)
            or horizon <= 0
            or components[0].shape[1] <= order * horizon
            or any(v.requires_grad for v in (*state.values(), *components))
        ):
            return physical_derivative_features(
                state, order=order, horizon=horizon, frequency=frequency, components=components
            )
        previous = target_derivatives(
            state, order=order - 1, horizon=horizon, frequency=frequency, components=components, memo=memo
        )
        return (previous[:, horizon:] - previous[:, :-horizon]) * (float(frequency) / float(horizon))

    return memoized(
        memo,
        "derivatives",
        (state, order, horizon, frequency, components),
        calculate,
    )
