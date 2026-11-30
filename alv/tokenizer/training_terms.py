"""Training-only loss terms: horizon-weighted derivatives, band spectra and C2 stitching of view pairs."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch.nn import functional as F

from alv.tokenizer.context import quintic_fade
from alv.tokenizer.losses import (
    CodecLoss,
    _horizon_mask,
    physical_derivative_features,
)
from alv.tokenizer.target_memo import TargetMemo, memoized, target_derivatives

HORIZONS = ((1, 0.6), (2, 0.3), (4, 0.1))
SPECTRAL_LENGTHS = (40, 80, 160)
SPECTRAL_BANDS = ((6.0, 12.0), (12.0, 25.0))
def spectral_state(components: Any) -> torch.Tensor:
    xyz, orientation, joints, keypoints = components
    return torch.cat((xyz, orientation.flatten(-2), joints.sin(), joints.cos(), keypoints.flatten(-2)), -1)


def hann_spectra(value: torch.Tensor, length: int) -> torch.Tensor:
    """Parseval-scaled complex amplitudes of real-length, mean-centered clips."""
    window = torch.hann_window(length, periodic=False, device=value.device, dtype=torch.float32)
    centered = value.float() - value.float().mean(-2, keepdim=True)
    spectrum = torch.fft.rfft(centered * window[:, None], dim=-2)
    return spectrum / (window.square().sum() * length).clamp_min(1).sqrt()


def spectral_segments(length: int, requested: int) -> list[tuple[int, int]]:
    width = min(length, requested)
    if width < 4:
        return []
    starts = list(range(0, length - width + 1, max(1, width // 2)))
    if starts[-1] != length - width:
        starts.append(length - width)
    return [(start, width) for start in starts]


def band_spectral_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    band_rms: torch.Tensor,
    frequency: float = 50.0,
    target_memo: TargetMemo | None = None,
    target_identity: Any = None,
) -> torch.Tensor:
    if mask.dtype != torch.bool or mask.shape != prediction.shape[:2]:
        raise ValueError("spectral mask must be bool [B,T]")
    if bool((mask[:, 1:] & ~mask[:, :-1]).any()):
        raise ValueError("spectral mask must be a real contiguous prefix")
    if band_rms.shape != (3, 2, prediction.shape[-1]) or not bool(torch.isfinite(band_rms).all()):
        raise ValueError("band RMS must be [3,2,D] and finite")
    # Equal-length clips are batched; every clip, resolution and band keeps equal weight, and clips too
    # short for a spectrum count as zero in the denominator.
    lengths = mask.sum(-1).tolist()
    totals = prediction.sum(dim=(1, 2)) * 0
    for length in sorted(set(lengths)):
        if length < 4:
            continue
        rows = [row for row, n in enumerate(lengths) if n == length]
        index = torch.tensor(rows, device=prediction.device)
        pred, truth = prediction[index], target[index]
        resolutions = []
        for resolution, requested in enumerate(SPECTRAL_LENGTHS):
            segments = spectral_segments(length, requested)
            width = segments[0][1]
            a = hann_spectra(torch.stack([pred[:, s : s + n] for s, n in segments], dim=1), width)
            b = memoized(
                target_memo,
                "band_spectra",
                (target if target_identity is None else target_identity, tuple(rows), segments, width),
                lambda truth=truth, segments=segments, width=width: hann_spectra(
                    torch.stack([truth[:, s : s + n] for s, n in segments], dim=1), width
                ),
            )
            bands = []
            for band, (lo, hi) in enumerate(SPECTRAL_BANDS):
                bins = [i for i in range(width // 2 + 1) if lo < i * frequency / width <= hi]
                if not bins:
                    continue
                scale = band_rms[resolution, band].clamp_min(1e-4)
                pa, pb = a[:, :, bins] / scale, b[:, :, bins] / scale
                amplitude = F.smooth_l1_loss(pa.abs(), pb.abs(), reduction="none").flatten(1).mean(-1)
                residual = (
                    F.smooth_l1_loss(torch.view_as_real(pa), torch.view_as_real(pb), reduction="none")
                    .flatten(1)
                    .mean(-1)
                )
                bands.append(0.5 * (amplitude + residual))
            if bands:
                resolutions.append(torch.stack(bands).mean(0))
        if resolutions:
            totals = totals.index_copy(0, index, torch.stack(resolutions).mean(0))
    return totals.mean() if len(totals) else prediction.sum() * 0


def stitch_pair(
    features: Mapping[str, torch.Tensor],
    mask: torch.Tensor,
    starts: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """C2-blend the two chronological views of each recording draw into one union window."""
    if len(mask) % 2:
        raise ValueError("stitching requires two views per recording draw")
    offsets = starts.reshape(-1, 2)
    offsets = offsets - offsets[:, :1]
    if bool((offsets < 0).any()) or bool((offsets[:, 1] > 80).any()):
        raise ValueError("paired views must be chronological with a hop of at most 80")
    return blend_pairs_batched(
        {k: v.reshape(-1, 2, *v.shape[1:]) for k, v in features.items()},
        offsets,
        mask.reshape(-1, 2, mask.shape[-1]),
        length=240,
    )


def blend_pairs_batched(windows, starts, masks, *, length):
    """``context.blend_feature_windows`` for pairs of windows, batched over identical layouts."""
    if masks.ndim != 3 or masks.shape[1] != 2 or masks.dtype != torch.bool or starts.shape != masks.shape[:2]:
        raise ValueError("two chronological prefix-masked windows required")
    if bool((masks[..., 1:] & ~masks[..., :-1]).any()):
        raise ValueError("only contiguous real prefix masks may be blended")
    if any(v.shape[:3] != masks.shape for v in windows.values()):
        raise ValueError("feature/mask shape mismatch")
    groups: dict[tuple[int, ...], list[int]] = {}
    for row, (positions, counts) in enumerate(zip(starts.tolist(), masks.sum(-1).tolist(), strict=True)):
        if positions[0] < 0 or positions[1] < positions[0]:
            raise ValueError("unordered blend offsets")
        groups.setdefault(tuple(positions + counts), []).append(row)
    outputs: dict[str, list[torch.Tensor]] = {k: [] for k in windows}
    output_masks, order = [], []
    for (a, b, na, nb), rows in groups.items():
        offsets, lengths = [a, b], [na, nb]
        index = torch.tensor(rows, device=masks.device)
        values = {k: v.new_zeros((len(rows), length, v.shape[-1]), dtype=torch.float32) for k, v in windows.items()}
        mass = torch.zeros(length, device=masks.device)
        for slot, (start, real) in enumerate(zip(offsets, lengths, strict=True)):
            real = min(real, max(0, length - start))
            if not real:
                continue
            weight = torch.ones(real, device=masks.device)
            if slot:
                overlap = min(real, max(0, a + na - start))
                if overlap:
                    weight = torch.cat(
                        (quintic_fade(overlap, device=weight.device, dtype=weight.dtype), weight[overlap:])
                    )
            else:
                overlap = min(real, max(0, start + real - b))
                if overlap:
                    fade = 1 - quintic_fade(overlap, device=weight.device, dtype=weight.dtype)
                    weight = weight * F.pad(fade, (real - overlap, 0), value=1)
            next_mass = mass[start : start + real] + weight
            alpha = (weight / next_mass.clamp_min(1e-12))[None, :, None]
            for name, tensor in windows.items():
                previous = values[name][:, start : start + real].clone()
                values[name][:, start : start + real] = torch.lerp(previous, tensor[index, slot, :real].float(), alpha)
            mass[start : start + real] = next_mass
        covered = mass > 0
        expected = torch.arange(length, device=mass.device) < max(a + na, b + nb)
        if not bool(covered.any()) or bool((expected & ~covered).any()):
            raise ValueError("C2 blend has uncovered real frames")
        for name in outputs:
            outputs[name].append(values[name])
        output_masks.append(covered[None].expand(len(rows), -1))
        order.extend(rows)
    inverse = torch.argsort(torch.tensor(order, device=masks.device))
    return {k: torch.cat(v)[inverse] for k, v in outputs.items()}, torch.cat(output_masks)[inverse]


def full_length_residual_power(prediction, target, mask, reference_rms):
    """High-frequency (> 6 Hz) power of the whole-clip residual, relative to the reference RMS."""
    if mask.dtype != torch.bool or mask.shape != prediction.shape[:2] or bool((mask[:, 1:] & ~mask[:, :-1]).any()):
        raise ValueError("spectra require contiguous real prefixes")
    lengths = mask.sum(-1).tolist()
    values = prediction.sum((1, 2)) * 0
    for length in sorted(set(lengths)):
        if length < 4:
            continue
        rows = torch.tensor([i for i, n in enumerate(lengths) if n == length], device=prediction.device)
        spectrum = hann_spectra(prediction[rows, :length] - target[rows, :length], length)
        frequencies = torch.fft.rfftfreq(length, 1 / 50, device=prediction.device)
        weights = torch.full_like(frequencies, 2.0)
        if length % 2 == 0:
            weights[-1] = 1
        selected = frequencies > 6
        per_clip = (spectrum[:, selected].abs().square() * weights[selected, None]).sum(1).mean(-1)
        values = values.index_copy(0, rows, per_clip / reference_rms.square())
    return values.mean()


class TrainingTerms(CodecLoss):
    """``CodecLoss`` with the training reductions, derivative horizons and spectral terms."""

    band_rms: torch.Tensor

    def __init__(self, *, band_rms: Any, **kwargs: Any) -> None:
        normalization = kwargs.get("normalization") or {}
        reference = float(normalization["physical_high_frequency_reference_rms"])
        if not math.isfinite(reference) or reference <= 0:
            raise ValueError("positive high-frequency reference RMS required")
        super().__init__(**kwargs)
        self.register_buffer("hf_reference_rms", torch.tensor(reference), persistent=False)
        self.target_memo: TargetMemo | None = None
        values = torch.as_tensor(band_rms, dtype=torch.float32)
        if values.shape != (3, 2, 112) or not bool(torch.isfinite(values).all()) or bool((values <= 0).any()):
            raise ValueError("band RMS must be finite positive [3,2,112]")
        self.register_buffer("band_rms", values, persistent=False)

    def _mean(self, value: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Give each clip equal weight regardless of its real length.

        Clips without valid entries contribute zero; the denominator is the clip count, so equal-sized
        DDP shards agree with the serial global batch.
        """
        if mask is None:
            return value.mean()
        expanded = mask.to(device=value.device, dtype=value.dtype)
        while expanded.ndim < value.ndim:
            expanded = expanded.unsqueeze(-1)
        expanded = expanded.expand_as(value)
        count = expanded.flatten(1).sum(-1)
        per_clip = (value * expanded).flatten(1).sum(-1) / count.clamp_min(1)
        return per_clip.sum() / max(1, len(per_clip))

    def _latent_scale(self, difference: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Per-clip scale, so a clip's loss does not depend on the rest of the batch.
        return (
            (
                (difference.detach().square() * mask[..., None]).sum(1, keepdim=True)
                / mask.sum(1, keepdim=True).clamp_min(1)[..., None]
            )
            .sqrt()
            .clamp_min(1e-4)
        )

    def _overlap_reduce(self, values: list[torch.Tensor], counts: list[int], total: int) -> torch.Tensor:
        return torch.stack([value * count for value, count in zip(values, counts, strict=True)]).sum() / total

    def _derivative_terms(
        self, recon: Any, target: Any, valid_mask: Any, pred: Any, truth: Any
    ) -> dict[str, torch.Tensor]:
        # Only target derivatives are memoized; prediction derivatives are recomputed per order so the
        # FP32 backward accumulation order stays fixed.
        terms = {}
        for order, name in enumerate(("velocity", "acceleration", "jerk"), 1):
            values, weights = [], []
            for horizon, weight in HORIZONS:
                a = physical_derivative_features(
                    recon, order=order, horizon=horizon, frequency=self.frequency, components=pred
                )
                b = target_derivatives(
                    target,
                    order=order,
                    horizon=horizon,
                    frequency=self.frequency,
                    components=truth,
                    memo=self.target_memo,
                )
                if a.shape[1]:
                    scale = getattr(self, f"{name}_h{horizon}_rms")
                    values.append(
                        weight * self._smooth_l1(a / scale, b / scale, _horizon_mask(valid_mask, order, horizon))
                    )
                    weights.append(weight)
            terms[name] = torch.stack(values).sum() / sum(weights) if values else recon["root"].sum() * 0
        return terms

    def _temporal_terms(
        self, recon: Any, target: Any, valid_mask: Any, pred: Any, truth: Any
    ) -> dict[str, torch.Tensor]:
        terms = self._derivative_terms(recon, target, valid_mask, pred, truth)
        mask = (
            torch.ones(recon["root"].shape[:2], dtype=torch.bool, device=recon["root"].device)
            if valid_mask is None
            else valid_mask
        )
        band = band_spectral_loss(
            spectral_state(pred) / self.spectral_scale,
            spectral_state(truth) / self.spectral_scale,
            mask,
            band_rms=self.band_rms,
            frequency=self.frequency,
            target_memo=self.target_memo,
            target_identity=target,
        )
        residual = full_length_residual_power(
            spectral_state(pred) / self.spectral_scale,
            spectral_state(truth) / self.spectral_scale,
            mask,
            self.hf_reference_rms,
        )
        terms["spectral"] = 0.5 * (band + residual)
        return terms
