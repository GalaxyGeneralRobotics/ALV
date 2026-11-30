"""One accumulated AdamW update of the codec."""
from __future__ import annotations

import time
from contextlib import nullcontext

import torch

from alv.tokenizer.batching import _aligned_overlap_predictions, _context_to_device, _to_device


def supervised_loss(model, wrapped, objective, batch, schedule, completed, device, *, bf16=True):
    """Training objective of one micro batch. Once quantized, the loss also compares against the continuous path
    and a continuous-contact decode (``comparison_mode="all"``); paired views supply the overlap terms."""
    stage = schedule.stage_at(completed)
    quantize = stage.name != "continuous"
    streams, mask = _to_device(batch, device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and bf16):
        out = wrapped(
            streams,
            mask,
            quantize=quantize,
            comparison_mode="all" if quantize else None,
            update_codebook=stage.name == "joint",
            **_context_to_device(batch, device),
        )
    primary = model.denormalize_features(out["recon"])
    target = model.denormalize_features(streams)
    comparison = model.denormalize_features(out["comparison_recon"]) if quantize else None
    contact = model.denormalize_features(out["contact_comparison_recon"]) if quantize else None
    starts = batch["start"].to(device).flatten()
    reversed_views = torch.arange(len(mask), device=device).reshape(-1, 2).flip(1).flatten()
    overlap = _aligned_overlap_predictions(
        primary,
        {k: v[reversed_views] for k, v in primary.items()},
        mask,
        mask[reversed_views],
        starts,
        starts[reversed_views],
    )
    loss, terms = objective(
        primary,
        target,
        valid_mask=mask,
        starts=starts,
        provenance=batch["boundary_provenance"],
        kinematics=model.kinematics,
        continuous=comparison,
        continuous_contact=contact,
        commitment=out["commitment_loss"],
        overlap_pair=overlap,
        latent_pair=(out["latents"], out["quantized_latents"], out["valid_mask"]) if quantize else None,
        smoothness_multiplier=schedule.smoothness_ramp(completed),
    )
    return loss, terms, out


def update(*, model, wrapped, optimizer, objective, batches, schedule, completed, device, ema=None, bf16=True):
    stage = schedule.stage_at(completed)
    if (stage.name == "decoder_adaptation") != (ema is not None):
        raise ValueError("the decoder EMA exists exactly during decoder adaptation")
    if not batches:
        raise ValueError("an update needs at least one micro batch")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.monotonic()
    model.train()
    levels = schedule.active_levels(completed)
    if levels:
        for q in model.quantizers.values():
            enabled = min(levels, q.levels)
            if q.active_levels != enabled:
                q.set_active_levels(enabled)
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group["lr"] = stage.lr(completed)
    books = [book for q in model.quantizers.values() for book in q.codebooks]
    counts = [book.diagnostic_updates for book in books]
    if stage.name == "joint":
        for q in model.quantizers.values():
            q.begin_ema_accumulation()
    parameters = [p for p in model.parameters() if p.requires_grad]
    accumulated: dict[str, torch.Tensor] = {}
    try:
        for index, batch in enumerate(batches):
            sync = nullcontext() if index == len(batches) - 1 or not hasattr(wrapped, "no_sync") else wrapped.no_sync()
            with sync:
                loss, terms, _ = supervised_loss(model, wrapped, objective, batch, schedule, completed, device,
                                                 bf16=bf16)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("nonfinite training loss")
                (loss / len(batches)).backward()
                for name, value in terms.items():
                    item = value.detach() / len(batches)
                    accumulated[name] = accumulated[name] + item if name in accumulated else item
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        # Codebook EMA statistics accumulate over all micro batches and are applied once per update.
        if stage.name == "joint":
            for q in model.quantizers.values():
                q.flush_ema_accumulation()
        increments = [book.diagnostic_updates - count for book, count in zip(books, counts, strict=True)]
        if any(n > 1 or n < 0 for n in increments) or stage.name != "joint" and any(increments):
            raise RuntimeError("codebooks were updated more than once, or outside joint training")
        if ema is not None:
            ema.update(model)
        if not bool(torch.stack([torch.isfinite(p).all() for p in parameters]).all()):
            raise FloatingPointError("nonfinite model parameters after AdamW")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        names = list(accumulated)
        logs = dict(zip(names, torch.stack([accumulated[n] for n in names]).cpu().tolist(), strict=True))
        return dict(completed_update=completed + 1, stage=stage.name, lr=stage.lr(completed), losses=logs,
                    gradient_norm=float(norm), codebook_updates=sum(increments), active_levels=levels,
                    seconds=time.monotonic() - start, peak_allocated_bytes=peak, ema_age=None if ema is None else ema.age)
    except BaseException:
        if stage.name == "joint":
            for q in model.quantizers.values():
                q.cancel_ema_accumulation()
        optimizer.zero_grad(set_to_none=True)
        raise
