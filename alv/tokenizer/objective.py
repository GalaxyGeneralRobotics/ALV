"""The codec training objective: three supervised decoding paths, stitched views and boundary terms."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from alv.tokenizer.geometry import project_rotation_6d, rotation_log
from alv.tokenizer.losses import RECONSTRUCTION_LOSS_TERMS, _physical_components, physical_derivative_features
from alv.tokenizer.physical import _remove_yaw
from alv.tokenizer.reconstruction_terms import reconstruction_terms
from alv.tokenizer.target_memo import TargetMemo, target_physical
from alv.tokenizer.training_terms import TrainingTerms, stitch_pair


def boundary_events(starts, view_mask, provenance):
    """Per draw: (true recording/crop boundaries, interior blend and ownership-transition frames).

    True boundaries come from the draw provenance, not from the length of the valid prefix.
    """
    positions = starts.reshape(-1, 2)
    positions = positions - positions[:, :1]
    lengths = view_mask.reshape(-1, 2, view_mask.shape[-1]).sum(-1)
    if len(provenance) != len(positions):
        raise ValueError("one boundary provenance record per source draw required")
    result = []
    for (a, b), (na, nb), source in zip(positions.tolist(), lengths.tolist(), provenance, strict=True):
        last = max(a + na, b + nb) - 1
        terminal = []
        if source["left_boundary"] in ("recording_start", "explicit_crop"):
            terminal.append((0, source["left_boundary"]))
        if source["right_boundary"] in ("recording_end", "explicit_crop") and source["core_stop"] == source["stop"]:
            terminal.append((last, source["right_boundary"]))
        interior = [(x, "blend_or_owner") for x in sorted({b, (b + a + na) // 2, a + na - 1}) if 0 < x < last]
        result.append((terminal, interior))
    return result


def boundary_residual(prediction, target, *, location, order, rms):
    # At a left edge, use the first available forward derivative (no frames before the recording).
    center = max(0, location - order)
    lo, hi = max(0, center - 2), min(len(prediction), center + 3)
    if hi <= lo:
        return prediction[:0]
    activity = (target[lo:hi] / rms).detach().square().mean().sqrt().clamp_min(0.05)
    return ((prediction[lo:hi] - target[lo:hi]) / rms) / activity


def robust_category(values):
    """Average of the mean and the top-quartile mean of per-frame squared residuals."""
    errors = [x.square().mean(-1) for x in values if x.numel()]
    if not errors:
        return None
    combined = torch.cat(errors)
    return 0.5 * (combined.mean() + combined.topk(max(1, math.ceil(combined.numel() / 4))).values.mean())


class TrainingObjective(nn.Module):
    """Quantized (0.7), continuous (0.2) and continuous-contact (0.1) paths; regularizers count once."""

    def __init__(self, **kwargs: Any):
        super().__init__()
        self.terms = TrainingTerms(**kwargs)

    def _cache(self, state, kinematics):
        extra: dict[str, torch.Tensor] = {}
        return _physical_components(state, self.terms.frequency, kinematics, cache=extra), extra

    def forward(
        self,
        primary,
        target,
        *,
        valid_mask,
        starts,
        provenance,
        kinematics,
        continuous=None,
        continuous_contact=None,
        commitment=None,
        overlap_pair=None,
        latent_pair=None,
        smoothness_multiplier=1.0,
    ):
        if kinematics is None:
            raise ValueError("the training objective requires forward kinematics")
        if (continuous is None) != (continuous_contact is None):
            raise ValueError("quantized training requires all three supervised paths")
        if not 0 <= smoothness_multiplier <= 1:
            raise ValueError("smoothness_multiplier must be in [0, 1]")
        self.terms.smoothness_multiplier = float(smoothness_multiplier)
        memo = TargetMemo()
        self.terms.target_memo = memo
        paths = (
            [
                ("quantized", primary, 0.7),
                ("continuous", continuous, 0.2),
                ("continuous_contact", continuous_contact, 0.1),
            ]
            if continuous is not None
            else [("continuous", primary, 1.0)]
        )
        with torch.autocast(device_type=primary["root"].device.type, enabled=False):
            target = {k: v.float() for k, v in target.items()}
            reference, union_mask = stitch_pair(target, valid_mask, starts)
            target_cache = target_physical(target, 50.0, kinematics, memo)
            union_target_cache = target_physical(reference, 50.0, kinematics, memo)
            logs = {}
            physical = []
            primary_terms = None
            primary_union = None
            primary_union_cache = None
            for i, (label, prediction, weight) in enumerate(paths):
                prediction = {k: v.float() for k, v in prediction.items()}
                caches = [self._cache(prediction, kinematics), target_cache]
                if i == 0:
                    _, core = self.terms(
                        prediction,
                        target,
                        valid_mask=valid_mask,
                        commitment=commitment,
                        overlap_pair=overlap_pair,
                        latent_pair=latent_pair,
                        kinematics=kinematics,
                        physical_cache=caches,
                    )
                    primary_terms = core
                else:
                    core = reconstruction_terms(
                        self.terms, prediction, target, valid_mask=valid_mask, physical_cache=caches, memo=memo
                    )
                union, mask = stitch_pair(prediction, valid_mask, starts)
                if not torch.equal(mask, union_mask):
                    raise ValueError("prediction/target union coverage differs")
                union_cache = [self._cache(union, kinematics), union_target_cache]
                combined = reconstruction_terms(
                    self.terms, union, reference, valid_mask=mask, physical_cache=union_cache, memo=memo
                )
                for name in RECONSTRUCTION_LOSS_TERMS:
                    value = 0.5 * (core["weighted_" + name] + combined["weighted_" + name])
                    logs[label + "/core/" + name] = core[name]
                    logs[label + "/stitched/" + name] = combined[name]
                    logs[label + "/weighted/" + name] = weight * value
                    physical.append(weight * value)
                if i == 0:
                    primary_union, primary_union_cache = union, union_cache
            assert primary_terms is not None and primary_union is not None and primary_union_cache is not None
            total = torch.stack(physical).sum()
            for name in (
                "auxiliary",
                "commitment",
                "overlap",
                "overlap_velocity",
                "overlap_acceleration",
                "latent_derivative",
            ):
                logs["primary/weighted/" + name] = primary_terms["weighted_" + name]
                total = total + primary_terms["weighted_" + name]
            events = boundary_events(starts, valid_mask, provenance)
            boundary = []
            for order, name in ((2, "acceleration"), (3, "jerk")):
                a = physical_derivative_features(
                    primary_union, order=order, horizon=1, components=primary_union_cache[0][0]
                )
                b = physical_derivative_features(
                    reference, order=order, horizon=1, components=primary_union_cache[1][0]
                )
                rms = getattr(self.terms, name + "_rms")
                samples = []
                for row, categories in enumerate(events):
                    real = max(0, int(union_mask[row].sum()) - order)
                    losses = []
                    for category in categories:
                        residuals = [
                            boundary_residual(a[row, :real], b[row, :real], location=p, order=order, rms=rms)
                            for p, _ in category
                        ]
                        value = robust_category(residuals)
                        if value is not None:
                            losses.append(value)
                    samples.append(torch.stack(losses).mean() if losses else a[row].sum() * 0)
                boundary.append(torch.stack(samples).mean())
            logs["primary/weighted/boundary"] = 0.1 * smoothness_multiplier * torch.stack(boundary).mean()
            total = total + logs["primary/weighted/boundary"]
            if continuous is not None:
                a, b = primary["root"].float(), continuous["root"].float().detach()
                native = self.terms._smooth_l1(
                    a[..., :5] / self.terms.root_scale[:5], b[..., :5] / self.terms.root_scale[:5], valid_mask
                )
                ra, rb = (_remove_yaw(project_rotation_6d(x[..., 5:])) for x in (a, b))
                tilt = self.terms._mean(rotation_log(ra @ rb.transpose(-1, -2)).norm(dim=-1), valid_mask)
                logs["primary/weighted/root_consistency"] = 0.1 * (native + tilt)
                total = total + logs["primary/weighted/root_consistency"]
            logs["total"] = total
            return total, logs
