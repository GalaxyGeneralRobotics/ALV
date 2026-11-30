from __future__ import annotations

from dataclasses import dataclass
from typing import Final, cast

import torch
import torch.distributed as dist
from torch import nn


def _distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def _world_size() -> int:
    return dist.get_world_size() if _distributed() else 1


@dataclass
class RVQOutput:
    """Output of a residual product quantizer.

    Shapes:
        quantized: ``[batch, time, dim]``
        indices: ``[batch, time, levels, heads]``
        residual_energy: ``[levels + 1]``
    """

    quantized: torch.Tensor
    indices: torch.Tensor
    commitment_loss: torch.Tensor
    residual_energy: torch.Tensor


class EMAMultiHeadCodebook(nn.Module):
    """Multi-head EMA codebook without dense one-hot assignment tensors.

    Codebook state is always FP32. Codebooks are initialized with k-means++ on a reservoir of the first
    latents. During distributed training, counts and embedding sums are reduced in one collective.
    Evaluation and calls with ``update_codebook=False`` are side-effect free.
    """

    embed: torch.Tensor
    ema_cluster_size: torch.Tensor
    ema_embed_sum: torch.Tensor
    initialized: torch.Tensor
    initial_reservoir: torch.Tensor
    initial_count: torch.Tensor

    def __init__(
        self,
        dim: int,
        codebook_size: int,
        heads: int,
        *,
        decay: float = 0.99,
        eps: float = 1e-5,
        dead_code_threshold: float = 1.0,
        reservoir_size: int = 256,
        revival_candidates: int = 32,
        revival_jitter: float = 1e-3,
    ) -> None:
        super().__init__()
        if dim <= 0 or heads <= 0 or codebook_size <= 1:
            raise ValueError("dim and heads must be positive and codebook_size must exceed one")
        if dim % heads:
            raise ValueError(f"dim {dim} must be divisible by heads {heads}")
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay must be in [0, 1), got {decay}")
        if reservoir_size <= 0 or revival_candidates <= 0:
            raise ValueError("reservoir_size and revival_candidates must be positive")

        self.dim: Final[int] = int(dim)
        self.codebook_size: Final[int] = int(codebook_size)
        self.heads: Final[int] = int(heads)
        self.head_dim: Final[int] = self.dim // self.heads
        self.decay = float(decay)
        self.eps = float(eps)
        self.dead_code_threshold = float(dead_code_threshold)
        self.reservoir_size = int(reservoir_size)
        self.revival_candidates = int(revival_candidates)
        self.revival_jitter = float(revival_jitter)

        scale = self.head_dim**-0.5
        embed = torch.randn(self.heads, self.codebook_size, self.head_dim, dtype=torch.float32) * scale
        self.register_buffer("embed", embed)
        self.register_buffer("ema_cluster_size", torch.zeros(self.heads, self.codebook_size, dtype=torch.float32))
        self.register_buffer("ema_embed_sum", torch.zeros_like(embed))
        self.register_buffer("initialized", torch.tensor(False))
        self.register_buffer("initial_reservoir", torch.zeros(self.codebook_size, self.heads, self.head_dim))
        self.register_buffer("initial_count", torch.tensor(0, dtype=torch.long))
        self._accumulate_updates = False
        self._pending_updates: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        # Update counters; not part of the state dict (training checkpoints store them separately).
        self.diagnostic_updates = 0
        self.diagnostic_revivals = 0
        self.diagnostic_displacement = 0.0

    @torch.no_grad()
    def initialize_ema_from_embed(self) -> None:
        """Mark the current embeddings as initialized and seed their EMA state."""

        initial_count = max(1.0, 2.0 * self.dead_code_threshold)
        self.ema_cluster_size.fill_(initial_count)
        self.ema_embed_sum.copy_(self.embed * initial_count)
        self.initialized.fill_(True)

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, heads={self.heads}, codebook_size={self.codebook_size}, "
            f"decay={self.decay}, dead_code_threshold={self.dead_code_threshold}"
        )

    def _validate(self, x: torch.Tensor, valid_mask: torch.Tensor) -> None:
        if x.ndim != 3 or x.shape[-1] != self.dim:
            raise ValueError(f"expected x [B, T, {self.dim}], got {tuple(x.shape)}")
        if valid_mask.shape != x.shape[:2] or valid_mask.dtype != torch.bool:
            raise ValueError(
                f"valid_mask must be bool [B, T]={tuple(x.shape[:2])}, got {valid_mask.dtype} {tuple(valid_mask.shape)}"
            )

    def _lookup(self, indices: torch.Tensor) -> torch.Tensor:
        if indices.shape[-1] != self.heads:
            raise ValueError(f"expected {self.heads} code heads, got {indices.shape[-1]}")
        if indices.dtype != torch.long:
            indices = indices.long()
        if torch.any(indices < 0) or torch.any(indices >= self.codebook_size):
            raise ValueError("code indices are outside this codebook's range")
        head = torch.arange(self.heads, device=indices.device)
        return self.embed[head, indices]

    @staticmethod
    def _squared_distances(x: torch.Tensor, embed: torch.Tensor) -> torch.Tensor:
        # x: [N, H, D], embed: [H, K, D], result: [N, H, K].
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_float = x.float()
            embed_float = embed.float()
            x_norm = x_float.square().sum(dim=-1, keepdim=True)
            e_norm = embed_float.square().sum(dim=-1).unsqueeze(0)
            dot = torch.einsum("nhd,hkd->nhk", x_float, embed_float)
            result = (x_norm + e_norm - 2.0 * dot).clamp_min_(0.0)
        if result.dtype != torch.float32:
            raise RuntimeError("RVQ distances must be computed in FP32")
        return result

    def begin_ema_accumulation(self) -> None:
        """Queue assignments until one optimizer-step EMA update is flushed."""

        if self._accumulate_updates or self._pending_updates:
            raise RuntimeError("EMA accumulation is already active")
        self._accumulate_updates = True

    def cancel_ema_accumulation(self) -> None:
        """Discard queued assignments without mutating EMA state."""

        self._pending_updates.clear()
        self._accumulate_updates = False

    @torch.no_grad()
    def flush_ema_accumulation(self) -> None:
        """Combine queued microbatches and update this codebook exactly once."""

        if not self._accumulate_updates:
            raise RuntimeError("EMA accumulation is not active")
        self._accumulate_updates = False
        pending = self._pending_updates
        self._pending_updates = []
        if not pending:
            return

        x_heads = torch.cat(
            [value[0].reshape(-1, self.heads, self.head_dim) for value in pending],
            dim=0,
        ).unsqueeze(0)
        indices = torch.cat(
            [value[1].reshape(-1, self.heads) for value in pending],
            dim=0,
        ).unsqueeze(0)
        errors = torch.cat(
            [value[2].reshape(-1, self.heads) for value in pending],
            dim=0,
        ).unsqueeze(0)
        valid_mask = torch.cat(
            [value[3].reshape(-1) for value in pending],
            dim=0,
        ).unsqueeze(0)
        self._ema_update(x_heads, indices, errors, valid_mask)

    @torch.no_grad()
    def _gather_reservoir(self, x_heads: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Gather a fixed-size distributed reservoir as ``[N, H, D]``."""

        flat = x_heads[valid_mask].float()
        capacity = max(self.reservoir_size, (self.codebook_size + _world_size() - 1) // _world_size())
        count = min(flat.shape[0], capacity)
        packed = torch.zeros(
            capacity,
            self.heads,
            self.head_dim + 1,
            device=x_heads.device,
            dtype=torch.float32,
        )
        if count:
            if flat.shape[0] > count:
                selection = torch.randperm(flat.shape[0], device=flat.device)[:count]
                flat = flat[selection]
            packed[:count, :, : self.head_dim] = flat[:count]
            packed[:count, :, self.head_dim] = 1.0

        if _distributed():
            gathered = [torch.empty_like(packed) for _ in range(_world_size())]
            dist.all_gather(gathered, packed)
            packed = torch.cat(gathered, dim=0)
        present = packed[:, 0, self.head_dim].bool()
        return packed[present, :, : self.head_dim]

    @torch.no_grad()
    def _kmeans_plus_plus(self, samples: torch.Tensor) -> torch.Tensor:
        """Choose initial centers from a distributed reservoir using k-means++."""

        if samples.ndim != 3 or samples.shape[1:] != (self.heads, self.head_dim):
            raise ValueError("invalid reservoir shape")
        num_samples = samples.shape[0]
        if num_samples == 0:
            return self.embed.clone()

        samples_hnd = samples.permute(1, 0, 2).contiguous()
        centers = torch.empty_like(self.embed)
        first = torch.randint(num_samples, (self.heads,), device=samples.device)
        head = torch.arange(self.heads, device=samples.device)
        centers[:, 0] = samples_hnd[head, first]
        min_distance = (samples_hnd - centers[:, :1]).square().sum(dim=-1)

        # The loop is only used once per progressively activated codebook.
        for center_idx in range(1, self.codebook_size):
            weights = min_distance + torch.finfo(min_distance.dtype).eps
            chosen = torch.multinomial(weights, num_samples=1).squeeze(-1)
            centers[:, center_idx] = samples_hnd[head, chosen]
            distance = (samples_hnd - centers[:, center_idx : center_idx + 1]).square().sum(dim=-1)
            min_distance.copy_(torch.minimum(min_distance, distance))
        return centers

    @torch.no_grad()
    def _maybe_initialize(self, x_heads: torch.Tensor, valid_mask: torch.Tensor) -> None:
        if bool(self.initialized):
            return
        # Every rank must enter the reservoir collectives, even with no valid local tokens.
        if not _distributed() and not bool(valid_mask.any()):
            return

        reservoir = self._gather_reservoir(x_heads, valid_mask)
        if reservoir.shape[0] == 0:
            return
        count = int(self.initial_count)
        available = min(len(reservoir), self.codebook_size - count)
        self.initial_reservoir[count : count + available].copy_(reservoir[:available])
        self.initial_count.add_(available)
        if int(self.initial_count) < self.codebook_size:
            return
        reservoir = torch.cat((self.initial_reservoir[:count], reservoir), dim=0)
        centers = torch.empty_like(self.embed)
        if not _distributed() or dist.get_rank() == 0:
            centers.copy_(self._kmeans_plus_plus(reservoir))
        if _distributed():
            dist.broadcast(centers, src=0)
        self.embed.copy_(centers)
        self.initialize_ema_from_embed()
        self.initial_reservoir.zero_()
        self.initial_count.zero_()

    @torch.no_grad()
    def _assignment_statistics(
        self,
        x_heads: torch.Tensor,
        indices: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        synchronize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return counts and sums using scatter-add, never a dense one-hot."""

        flat_x = x_heads.reshape(-1, self.heads, self.head_dim).float()
        flat_indices = indices.reshape(-1, self.heads)
        flat_valid = valid_mask.reshape(-1)
        flat_x = flat_x[flat_valid]
        flat_indices = flat_indices[flat_valid]

        packed = torch.zeros(
            self.heads * self.codebook_size,
            self.head_dim + 1,
            device=x_heads.device,
            dtype=torch.float32,
        )
        if flat_indices.numel():
            offsets = torch.arange(self.heads, device=x_heads.device) * self.codebook_size
            destinations = (flat_indices + offsets).reshape(-1)
            values = flat_x.reshape(-1, self.head_dim)
            packed[:, : self.head_dim].scatter_add_(
                0,
                destinations[:, None].expand(-1, self.head_dim),
                values,
            )
            packed[:, self.head_dim].scatter_add_(
                0,
                destinations,
                torch.ones(destinations.shape[0], device=x_heads.device, dtype=torch.float32),
            )
        if synchronize and _distributed():
            # Exactly one synchronized reduction for all heads at this RVQ level.
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        packed = packed.view(self.heads, self.codebook_size, self.head_dim + 1)
        return packed[..., self.head_dim], packed[..., : self.head_dim]

    @torch.no_grad()
    def _gather_high_error_candidates(
        self,
        x_heads: torch.Tensor,
        errors: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Gather high-error residuals as revival candidates for every head."""

        flat_x = x_heads.reshape(-1, self.heads, self.head_dim).float()
        flat_error = errors.reshape(-1, self.heads).float()
        flat_valid = valid_mask.reshape(-1)
        flat_x = flat_x[flat_valid]
        flat_error = flat_error[flat_valid]
        packed = torch.zeros(
            self.heads,
            self.revival_candidates,
            self.head_dim + 1,
            device=x_heads.device,
            dtype=torch.float32,
        )
        count = min(flat_x.shape[0], self.revival_candidates)
        if count:
            for head_idx in range(self.heads):
                choice = flat_error[:, head_idx].topk(count, sorted=True).indices
                packed[head_idx, :count, : self.head_dim] = flat_x[choice, head_idx]
                packed[head_idx, :count, self.head_dim] = 1.0
        if _distributed():
            gathered = [torch.empty_like(packed) for _ in range(_world_size())]
            dist.all_gather(gathered, packed)
            packed = torch.cat(gathered, dim=1)
        return packed

    @torch.no_grad()
    def _revive_dead_codes(
        self,
        new_embed: torch.Tensor,
        x_heads: torch.Tensor,
        errors: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        if self.dead_code_threshold <= 0:
            return
        dead = self.ema_cluster_size < self.dead_code_threshold
        if not bool(dead.any()):
            return
        candidates = self._gather_high_error_candidates(x_heads, errors, valid_mask)
        reset_count = max(1.0, 2.0 * self.dead_code_threshold)
        coordinate = torch.arange(self.head_dim, device=new_embed.device, dtype=torch.float32)
        for head_idx in range(self.heads):
            dead_indices = dead[head_idx].nonzero(as_tuple=False).flatten()
            if not dead_indices.numel():
                continue
            present = candidates[head_idx, :, self.head_dim].bool()
            values = candidates[head_idx, present, : self.head_dim]
            if not values.numel():
                continue
            take = torch.arange(dead_indices.numel(), device=new_embed.device) % values.shape[0]
            reset = values[take].clone()
            self.diagnostic_revivals += int(dead_indices.numel())
            # Deterministic jitter prevents exact duplicate centroids and tie-locking.
            phase = dead_indices.float().unsqueeze(-1) + coordinate.unsqueeze(0)
            reset.add_(torch.sin(phase) * (self.revival_jitter / self.head_dim**0.5))
            new_embed[head_idx, dead_indices] = reset
            self.ema_cluster_size[head_idx, dead_indices] = reset_count
            self.ema_embed_sum[head_idx, dead_indices] = reset * reset_count

    @torch.no_grad()
    def _ema_update(
        self,
        x_heads: torch.Tensor,
        indices: torch.Tensor,
        errors: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        counts, sums = self._assignment_statistics(
            x_heads,
            indices,
            valid_mask,
            synchronize=True,
        )
        self.ema_cluster_size.mul_(self.decay).add_(counts, alpha=1.0 - self.decay)
        self.ema_embed_sum.mul_(self.decay).add_(sums, alpha=1.0 - self.decay)

        denominator = self.ema_cluster_size.clamp_min(self.eps).unsqueeze(-1)
        new_embed = self.ema_embed_sum / denominator
        finite = torch.isfinite(new_embed).all(dim=-1)
        new_embed = torch.where(finite.unsqueeze(-1), new_embed, self.embed)
        self._revive_dead_codes(new_embed, x_heads, errors, valid_mask)
        self.diagnostic_updates += 1
        self.diagnostic_displacement = float((new_embed - self.embed).square().mean().sqrt())
        self.embed.copy_(new_embed)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        update_codebook: bool | None = None,
        statistics_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(quantized [B, T, dim], indices [B, T, heads]) of ``x``; updates the codebook when requested."""
        self._validate(x, valid_mask)
        statistics_mask = valid_mask if statistics_mask is None else statistics_mask
        if statistics_mask.dtype != torch.bool or statistics_mask.shape != valid_mask.shape:
            raise ValueError("statistics_mask must match valid_mask")
        if bool((statistics_mask & ~valid_mask).any()):
            raise ValueError("codebook statistics cannot include invalid tokens")
        should_update = self.training if update_codebook is None else bool(update_codebook)
        should_update = should_update and self.training

        x_float = x.float()
        x_heads = x_float.view(*x.shape[:2], self.heads, self.head_dim)
        if should_update:
            self._maybe_initialize(x_heads.detach(), statistics_mask)
            should_update = bool(self.initialized)

        flat = x_heads.reshape(-1, self.heads, self.head_dim)
        distance = self._squared_distances(flat, self.embed)
        indices = distance.argmin(dim=-1).view(*x.shape[:2], self.heads)
        quantized = self._lookup(indices)
        quantized = quantized * valid_mask[..., None, None]
        errors = (x_heads - quantized).square().mean(dim=-1)

        if should_update and self._accumulate_updates:
            self._pending_updates.append((x_heads.detach(), indices.detach(), errors.detach(), statistics_mask.detach()))
        elif should_update:
            self._ema_update(x_heads.detach(), indices.detach(), errors.detach(), statistics_mask)

        indices = indices.masked_fill(~valid_mask[..., None], 0)
        return quantized.reshape(*x.shape[:2], self.dim), indices

    def decode(self, indices: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        if indices.ndim != 3 or indices.shape[-1] != self.heads:
            raise ValueError(f"indices must have shape [B, T, {self.heads}]")
        quantized = self._lookup(indices).reshape(*indices.shape[:2], self.dim)
        if valid_mask is not None:
            if valid_mask.shape != indices.shape[:2] or valid_mask.dtype != torch.bool:
                raise ValueError("valid_mask must be bool [B, T]")
            quantized = quantized * valid_mask[..., None]
        return quantized


class ResidualVectorQuantizer(nn.Module):
    """Residual multi-head VQ with one straight-through estimator.

    Deeper levels can be progressively enabled with :meth:`set_active_levels`.
    """

    _active_levels: torch.Tensor

    def __init__(
        self,
        dim: int,
        levels: int,
        codebook_size: int,
        heads: int,
        *,
        decay: float = 0.99,
        eps: float = 1e-5,
        dead_code_threshold: float = 1.0,
        reservoir_size: int = 256,
        revival_candidates: int = 32,
        revival_jitter: float = 1e-3,
    ) -> None:
        super().__init__()
        if levels <= 0:
            raise ValueError("levels must be positive")
        self.dim = int(dim)
        self.levels = int(levels)
        self.heads = int(heads)
        self.codebook_size = int(codebook_size)
        self.codebooks = nn.ModuleList(
            [
                EMAMultiHeadCodebook(
                    dim,
                    codebook_size,
                    heads,
                    decay=decay,
                    eps=eps,
                    dead_code_threshold=dead_code_threshold,
                    reservoir_size=reservoir_size,
                    revival_candidates=revival_candidates,
                    revival_jitter=revival_jitter,
                )
                for _ in range(levels)
            ]
        )
        self.register_buffer("_active_levels", torch.tensor(levels, dtype=torch.long))

    def _codebook(self, level: int) -> EMAMultiHeadCodebook:
        return cast(EMAMultiHeadCodebook, self.codebooks[level])

    @property
    def active_levels(self) -> int:
        return int(self._active_levels.item())

    @torch.no_grad()
    def set_active_levels(self, levels: int) -> None:
        if not 1 <= levels <= self.levels:
            raise ValueError(f"active levels must be in [1, {self.levels}], got {levels}")
        self._active_levels.fill_(levels)

    def begin_ema_accumulation(self) -> None:
        for level in range(self.levels):
            self._codebook(level).begin_ema_accumulation()

    @torch.no_grad()
    def flush_ema_accumulation(self) -> None:
        for level in range(self.levels):
            self._codebook(level).flush_ema_accumulation()

    def cancel_ema_accumulation(self) -> None:
        for level in range(self.levels):
            self._codebook(level).cancel_ema_accumulation()

    @staticmethod
    def _masked_energy(x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        numerator = (x.float().square() * valid_mask[..., None]).sum()
        denominator = valid_mask.sum().clamp_min(1).to(torch.float32) * x.shape[-1]
        return numerator / denominator

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        active_levels: int | None = None,
        update_codebook: bool | None = None,
        statistics_mask: torch.Tensor | None = None,
        commitment_per_sequence: bool = False,
    ) -> RVQOutput:
        if x.ndim != 3 or x.shape[-1] != self.dim:
            raise ValueError(f"expected x [B, T, {self.dim}], got {tuple(x.shape)}")
        if valid_mask is None:
            valid_mask = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
        if valid_mask.shape != x.shape[:2] or valid_mask.dtype != torch.bool:
            raise ValueError("valid_mask must be bool [B, T]")
        statistics_mask = valid_mask if statistics_mask is None else statistics_mask
        if statistics_mask.shape != valid_mask.shape or statistics_mask.dtype != torch.bool:
            raise ValueError("statistics_mask must match valid_mask")
        if bool((statistics_mask & ~valid_mask).any()):
            raise ValueError("statistics_mask must be a subset of real tokens")

        enabled = self.active_levels if active_levels is None else int(active_levels)
        if not 1 <= enabled <= self.levels:
            raise ValueError(f"active_levels must be in [1, {self.levels}], got {enabled}")
        should_update = self.training if update_codebook is None else bool(update_codebook)
        should_update = should_update and self.training

        residual = x.float()
        quantized_sum = torch.zeros_like(residual)
        all_indices: list[torch.Tensor] = []
        residual_energy = [self._masked_energy(residual, valid_mask)]

        for level_idx in range(self.levels):
            if level_idx < enabled:
                # Enabled levels run on every rank, so each joins its level's all-reduce.
                contribution, indices = self._codebook(level_idx)(
                    residual,
                    valid_mask,
                    update_codebook=should_update,
                    statistics_mask=statistics_mask,
                )
                contribution = contribution.float()
                quantized_sum = quantized_sum + contribution
                residual = residual - contribution.detach()
            else:
                indices = torch.zeros(*x.shape[:2], self.heads, device=x.device, dtype=torch.long)
            all_indices.append(indices)
            residual_energy.append(self._masked_energy(residual, valid_mask))

        # Applying ST once keeps d(quantized)/d(x) equal to one, independent of
        # residual depth. Per-level ST would multiply the encoder gradient.
        quantized_st = quantized_sum.detach() + (x.float() - x.float().detach())
        quantized_st = quantized_st * valid_mask[..., None]
        difference = x.float() - quantized_sum.detach()
        commitment_loss = self._masked_energy(difference, statistics_mask)
        if commitment_per_sequence:
            # Each sequence (recording) weighs equally, regardless of its number of valid tokens.
            per_sequence = (difference.square() * statistics_mask[..., None]).sum((1, 2))
            per_sequence = per_sequence / (statistics_mask.sum(1).clamp_min(1) * difference.shape[-1])
            commitment_loss = per_sequence.mean()
        return RVQOutput(
            quantized=quantized_st,
            indices=torch.stack(all_indices, dim=2),
            commitment_loss=commitment_loss,
            residual_energy=torch.stack(residual_energy),
        )

    def decode(self, indices: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        if indices.ndim != 4:
            raise ValueError("indices must have shape [B, T, levels, heads]")
        if indices.shape[2:] != (self.levels, self.heads):
            raise ValueError(f"expected code shape [..., {self.levels}, {self.heads}], got {tuple(indices.shape)}")
        if valid_mask is None:
            valid_mask = torch.ones(indices.shape[:2], device=indices.device, dtype=torch.bool)
        if valid_mask.shape != indices.shape[:2] or valid_mask.dtype != torch.bool:
            raise ValueError("valid_mask must be bool [B, T]")
        output = torch.zeros(
            *indices.shape[:2],
            self.dim,
            device=indices.device,
            dtype=self._codebook(0).embed.dtype,
        )
        for level_idx in range(self.levels):
            output.add_(self._codebook(level_idx).decode(indices[:, :, level_idx], valid_mask))
        return output * valid_mask[..., None]
