"""Frozen RVQ codebooks of the codec: code lookup and nearest-residual projection of latents to codes."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from alv.la.contract import LAYOUT, STREAMS, codebook_digest


class FrozenCodebooks(nn.Module):
    def __init__(self, tables):
        super().__init__()
        for name in STREAMS:
            levels, heads, size, dim = LAYOUT[name]
            value = torch.as_tensor(tables[name], dtype=torch.float32)
            if value.shape != (levels, heads, size, dim // heads):
                raise ValueError(f"invalid {name} codebook shape: {value.shape}")
            self.register_buffer(name, value.clone())
        self.digest = codebook_digest({s: tables[s] for s in STREAMS})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls({s: f[s] for s in STREAMS})

    @staticmethod
    def unpack(codes):
        if codes.shape[-1] != 65:
            raise ValueError("codes must end in 65 IDs")
        out, offset = {}, 0
        for s in STREAMS:
            levels, heads, _, _ = LAYOUT[s]
            out[s] = codes[..., offset:offset + levels * heads].reshape(*codes.shape[:-1], levels, heads)
            offset += levels * heads
        return out

    @torch.no_grad()
    def forward(self, codes, valid=None):
        native = self.unpack(codes.long()) if isinstance(codes, torch.Tensor) else codes
        result = []
        for s in STREAMS:
            table, ids = getattr(self, s), native[s].long()
            levels, heads, size, dim = LAYOUT[s]
            if ids.shape[-2:] != (levels, heads) or (ids < 0).any() or (ids >= size).any():
                raise ValueError(f"invalid {s} code IDs")
            z = torch.zeros(*ids.shape[:-2], dim, device=ids.device, dtype=torch.float32)
            h = torch.arange(heads, device=ids.device)
            for level in range(levels):
                z.add_(table[level, h, ids[..., level, :]].flatten(-2))
            result.append(z)
        z = torch.cat(result, -1)
        return z if valid is None else z * valid[..., None]

    @torch.no_grad()
    def quantize(self, latents, valid=None):
        if latents.shape[-1] != 304 or not torch.isfinite(latents).all():
            raise ValueError("finite 304-D latents required")
        codes, offset = [], 0
        with torch.autocast(device_type=latents.device.type, enabled=False):
            for s in STREAMS:
                levels, heads, _, dim = LAYOUT[s]
                table = getattr(self, s).float()
                residual = latents[..., offset:offset + dim].float().reshape(-1, heads, dim // heads)
                ids = []
                for level in range(levels):
                    emb = table[level]
                    distances = (residual.square().sum(-1, keepdim=True)
                                 + emb.square().sum(-1)[None]
                                 - 2 * torch.einsum("nhd,hkd->nhk", residual, emb)).clamp_min_(0)
                    ix = distances.argmin(-1)
                    residual = residual - emb[torch.arange(heads, device=ix.device), ix]
                    ids.append(ix.reshape(*latents.shape[:-1], heads))
                codes.append(torch.stack(ids, -2).flatten(-2))
                offset += dim
        out = torch.cat(codes, -1)
        return out if valid is None else out.masked_fill(~valid[..., None], 0)
