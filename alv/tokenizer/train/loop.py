"""Data and optimizer helpers of the codec training loop (counter-based draws, AdamW groups)."""
from __future__ import annotations

import torch
from torch.utils.data import Dataset, default_collate

from alv.tokenizer.pretraining_data import materialize_draw


class DrawDataset(Dataset):
    """Training items addressed by global draw ordinal."""

    def __init__(self, dataset, sampler):
        self.dataset, self.sampler = dataset, sampler

    def __getitem__(self, ordinal):
        return materialize_draw(self.dataset, self.sampler.draw(ordinal))

    def __len__(self):
        return 128 * 60000


class DrawBatches:
    """This rank's micro batches of draw ordinals for updates ``start..stop``."""

    def __init__(self, sampler, start, stop, rank, world, micro_records):
        self.sampler, self.start, self.stop = sampler, start, stop
        self.rank, self.world, self.micro = rank, world, micro_records

    def __iter__(self):
        for completed in range(self.start, self.stop):
            ordinals = [d.ordinal for d in self.sampler.batch(completed, rank=self.rank, world=self.world)]
            for start in range(0, len(ordinals), self.micro):
                yield ordinals[start : start + self.micro]

    def __len__(self):
        return (self.stop - self.start) * 128 // self.world // self.micro


def collate_draws(items):
    provenance = [item["boundary_provenance"] for item in items]
    batch = default_collate([{k: v for k, v in item.items() if k != "boundary_provenance"} for item in items])
    batch["boundary_provenance"] = provenance
    return batch


def make_optimizer(model):
    """AdamW with encoder and mixer/decoder groups; the schedule sets the learning rate every update."""
    groups = [
        dict(params=[p for n, p in model.named_parameters() if n.startswith("encoders.")], name="encoders"),
        dict(params=[p for n, p in model.named_parameters() if not n.startswith("encoders.")], name="mixer_decoder"),
    ]
    return torch.optim.AdamW(groups, lr=2e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
