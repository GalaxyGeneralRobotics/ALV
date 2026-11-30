"""Segment index: one array table per split over an immutable token dataset.

An index directory holds ``{train,val,test}.npz`` (one NumPy column per field in ``FIELDS``: the record, the
segment's offset and length in the record's code bank, its frame range, the continuation span, the caption, the
family/subset and the sampling strata), ``records.json`` (per-record code banks and motion), ``captions.json``,
``vocab.json``, ``gaps.npy`` and ``COMPLETE.json`` (the SHA-256 of every file, checked on load).
``alv.la.data.index_clips`` builds indexes from tokenized clip datasets and merges several into one.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alv.la.contract import read_json, sha256

SPLITS = ("train", "val", "test")
SEMANTIC = ("ordered", "arms", "other")
FIELDS = ("record", "offset", "steps", "first_frame", "frames", "cont_start", "cont_steps", "caption", "family",
          "subset", "semantic")


@dataclass
class Split:
    """Array view of one split; every field is a NumPy column."""
    name: str
    columns: dict

    def __len__(self):
        return len(self.columns["record"])

    def __getattr__(self, key):
        try:
            return self.columns[key]
        except KeyError as error:
            raise AttributeError(key) from error


class SegmentIndex:
    def __init__(self, root):
        self.root = Path(root)
        self.receipt = receipt = read_json(self.root / "COMPLETE.json")
        for name, digest in receipt["files"].items():
            if sha256(self.root / name) != digest:
                raise ValueError(f"segment index changed: {name}")
        self.identity = sha256(self.root / "COMPLETE.json")
        self.captions = read_json(self.root / "captions.json")
        self.vocab = read_json(self.root / "vocab.json")
        self.records = read_json(self.root / "records.json")
        self.gaps = np.load(self.root / "gaps.npy")
        self.splits = {}
        for split in SPLITS:
            with np.load(self.root / f"{split}.npz", allow_pickle=False) as f:
                self.splits[split] = Split(split, {k: f[k] for k in f.files})

    def caption(self, index: int) -> str:
        return self.captions["captions"][int(index)]
