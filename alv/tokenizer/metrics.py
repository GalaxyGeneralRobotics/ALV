from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ContactCounts:
    true_positive: torch.Tensor
    false_positive: torch.Tensor
    false_negative: torch.Tensor
    true_negative: torch.Tensor

    @classmethod
    def zeros(cls, channels: int = 2, device: torch.device | str = "cpu") -> ContactCounts:
        return cls(*(torch.zeros(channels, dtype=torch.float64, device=device) for _ in range(4)))

    def update(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> None:
        pred = logits >= 0.0
        truth = target >= 0.5
        valid = torch.ones_like(truth, dtype=torch.bool)
        if mask is not None:
            valid &= mask.bool().unsqueeze(-1)
        axes = tuple(range(pred.ndim - 1))
        self.true_positive += ((pred & truth) & valid).sum(dim=axes).double()
        self.false_positive += ((pred & ~truth) & valid).sum(dim=axes).double()
        self.false_negative += ((~pred & truth) & valid).sum(dim=axes).double()
        self.true_negative += ((~pred & ~truth) & valid).sum(dim=axes).double()

    def compute(self) -> dict[str, float]:
        precision = self.true_positive / (self.true_positive + self.false_positive).clamp_min(1.0)
        recall = self.true_positive / (self.true_positive + self.false_negative).clamp_min(1.0)
        f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-12)
        return {
            "contact_precision": float(precision.mean()),
            "contact_recall": float(recall.mean()),
            "contact_f1": float(f1.mean()),
        }

