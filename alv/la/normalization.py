"""Normalization of codec latents and robot state with train-split statistics.

``stats.json`` holds ``{"split": "train", "codebooks": codebook digest, "latent": {"mean", "std"},
"state": {"mean", "std"}}``; latent statistics are only valid for the codebooks they were computed with.
"""
from __future__ import annotations

import torch

from alv.la.contract import read_json


class Normalizer:
    def __init__(self, stats, device="cpu"):
        if stats["split"] != "train":
            raise ValueError("normalization statistics must come from the train split")
        self.stats = stats
        for name in ("latent", "state"):
            setattr(self, name + "_mean", torch.tensor(stats[name]["mean"], device=device, dtype=torch.float32))
            setattr(self, name + "_std", torch.tensor(stats[name]["std"], device=device, dtype=torch.float32))

    @classmethod
    def load(cls, path, device="cpu"):
        return cls(read_json(path), device)

    def check(self, codebooks):
        """Refuse latent statistics computed with other codebooks than ``codebooks`` (``FrozenCodebooks``)."""
        if self.stats["codebooks"] != codebooks.digest:
            raise ValueError("normalization statistics were computed with different codebooks")
        return self

    def normalize(self, name, value, valid=None):
        out = (value.float() - getattr(self, name + "_mean")) / getattr(self, name + "_std")
        return out if valid is None else out.masked_fill(~valid[..., None], 0)

    def unnormalize(self, name, value):
        return value.float() * getattr(self, name + "_std") + getattr(self, name + "_mean")


def latent_space(config, device="cpu"):
    """A policy config's frozen codebooks and normalization, checked against each other."""
    from alv.la.models.policy.codebooks import FrozenCodebooks
    books = FrozenCodebooks.load(config.codebooks_path).to(device)
    return books, Normalizer.load(config.stats_path, device).check(books)
