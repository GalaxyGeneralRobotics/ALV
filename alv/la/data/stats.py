"""Train-split normalization statistics of codec latents and robot state (``policy.stats_path``, ``stats.json``).

  python -m alv.la.data.stats --index data/index --codebooks assets/codebooks.npz --out assets/stats.json \\
      [--dataset NAME ...] [--state-stride 1]

``latent`` is the per-dimension mean and standard deviation of the 304-D codebook latents of every continuous
step of the index's training records; ``state`` the same over the 71-D state rows the policy observes
(``alv.la.state.history`` at the step boundaries of the training records, observed rows only). ``--dataset``
restricts both to some datasets of the index (default: all). Latent statistics hold only for the codebooks they
were computed with, so the file records their digest, which ``alv.la.normalization.latent_space`` checks; the
index must be encoded with the codec the codebooks were exported from.

Released checkpoints carry the statistics they were trained with (``<step>/pretrained_model/stats.json``); this
computes them for a new codec or new data. Mirrored training draws are not included.

The file holds only what ``alv.la.normalization`` reads, because policy checkpoints copy it verbatim: no paths,
dataset names or corpus counts. Those are printed instead.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from alv.la.contract import LAYOUT, STREAMS, codebook_digest, read_json, write_json
from alv.la.data.index import SegmentIndex
from alv.la.data.index_clips import codec_of
from alv.la.state import history_batch

MIN_STD = 1e-6


def latents(codes, tables):
    """Code IDs ``[T, 65]`` -> latents ``[T, 304]``, as ``FrozenCodebooks`` computes them (float32)."""
    codes, parts, offset = np.asarray(codes, np.int64), [], 0
    for s in STREAMS:
        levels, heads, size, dim = LAYOUT[s]
        ids = codes[:, offset:offset + levels * heads].reshape(len(codes), levels, heads)
        if ids.size and (ids.min() < 0 or ids.max() >= size):
            raise ValueError(f"invalid {s} code IDs")
        z = np.zeros((len(codes), heads, dim // heads), np.float32)
        for level in range(levels):
            z += tables[s][level, np.arange(heads)[None], ids[:, level]]
        parts.append(z.reshape(len(codes), dim))
        offset += levels * heads
    return np.concatenate(parts, -1)


class Moments:
    """Per-dimension mean and variance, merged chunk by chunk (Chan et al.), in float64."""

    def __init__(self, width):
        self.count, self.mean, self.m2 = 0, np.zeros(width), np.zeros(width)

    def add(self, values):
        values = np.asarray(values, np.float64)
        n = len(values)
        if not n:
            return
        mean, m2 = values.mean(0), ((values - values.mean(0)) ** 2).sum(0)
        total = self.count + n
        delta = mean - self.mean
        self.mean = self.mean + delta * (n / total)
        self.m2 = self.m2 + m2 + delta ** 2 * (self.count * n / total)
        self.count = total

    def result(self, name):
        if not self.count:
            raise ValueError(f"no {name} values")
        std = np.sqrt(self.m2 / self.count)
        small = np.flatnonzero(std < 1e-3)
        if len(small):
            print(f"warning: {name} dimensions {small.tolist()} have standard deviation below 1e-3", flush=True)
        return {"mean": self.mean.tolist(), "std": np.maximum(std, MIN_STD).tolist()}


def record_arrays(info, banks):
    """(continuous codes, qpos, qvel) of an index record (a packed bank slice or the record's own folder)."""
    if "packed" in info:
        p = info["packed"]
        if p["root"] not in banks:
            banks[p["root"]] = {k: np.load(Path(p["root"]) / f"{k}.npy", mmap_mode="r") for k in ("codes", "qpos", "qvel")}
        b = banks[p["root"]]
        frames = slice(p["frame_start"], p["frame_start"] + p["frames"])
        return b["codes"][p["code_start"]:p["code_start"] + p["steps"]], b["qpos"][frames], b["qvel"][frames]
    folder = Path(info["cache_dir"])
    return (np.load(info["continuous"], mmap_mode="r"), np.load(folder / "qpos.npy", mmap_mode="r"),
            np.load(folder / "qvel.npy", mmap_mode="r"))


def compute(index, codebooks, *, datasets=None, state_stride=1):
    index = index if isinstance(index, SegmentIndex) else SegmentIndex(index)
    with np.load(codebooks, allow_pickle=False) as f:
        tables = {s: np.asarray(f[s], np.float32) for s in STREAMS}
    digest = codebook_digest(tables)
    sidecar = Path(codebooks).with_suffix(".json")
    exported = read_json(sidecar)["codec"].get("checkpoint_sha256") if sidecar.exists() else None
    encoded = codec_of(index)
    if exported and encoded and exported != encoded:
        raise ValueError(f"{index.root} was encoded with codec {encoded[:12]}, {codebooks} exported from {exported[:12]}")
    names = index.vocab["datasets"]
    if datasets:
        unknown = set(datasets) - set(names)
        if unknown:
            raise ValueError(f"the index has no datasets {sorted(unknown)}; it has {names}")
    chosen = [r for r in index.records if r["split"] == "train" and (not datasets or r["dataset"] in datasets)]
    if not chosen:
        raise ValueError("no training records selected")
    latent, state, banks = Moments(304), Moments(71), {}
    for done, info in enumerate(chosen, 1):
        codes, qpos, qvel = record_arrays(info, banks)
        latent.add(latents(codes, tables))
        steps = np.arange(1, len(codes), max(1, int(state_stride)))  # step 0 has no observed history
        if len(steps):
            rows, observed = history_batch(np.asarray(qpos), np.asarray(qvel), 4 * steps,
                                           angular_frame=info.get("angular_frame", "world"))
            state.add(rows[observed])
        if done % 1000 == 0:
            print(f"{done}/{len(chosen)} records", flush=True)
    stats = {"split": "train", "codebooks": digest, "latent": latent.result("latent"), "state": state.result("state")}
    summary = {"datasets": sorted({r["dataset"] for r in chosen}), "records": len(chosen),
               "latent_steps": latent.count, "state_rows": state.count}
    return stats, summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", required=True, help="the merged segment index (data/index)")
    p.add_argument("--codebooks", required=True, help="the codec's codebooks.npz (alv.la.codec.worker export)")
    p.add_argument("--out", required=True, help="stats.json to write")
    p.add_argument("--dataset", action="append", help="restrict to this dataset of the index (repeatable)")
    p.add_argument("--state-stride", type=int, default=1, help="steps between state samples")
    a = p.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; checkpoints are bound to their statistics, so write a new file")
    stats, s = compute(a.index, a.codebooks, datasets=a.dataset, state_stride=a.state_stride)
    write_json(a.out, stats)
    print(f"{a.out}: {s['records']} records of {s['datasets']}, {s['latent_steps']} latent steps, "
          f"{s['state_rows']} state rows")


if __name__ == "__main__":
    main()
