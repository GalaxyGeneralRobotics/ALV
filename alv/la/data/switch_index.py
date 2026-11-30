"""Sampling table of caption boundaries for instruction-switch training (``WindowConfig.switch_index``).

Nothing in the index is modified. Every boundary of the train split where a segment follows a different caption gets
the motion state of the 12 steps before it and of up to 28 steps after it (body-frame mean speed: still, forward,
backward, sideways, other). Boundaries are weighted so that direction changes, other changes and unchanged states
take ``--mix`` of the draws, and inside each tier a (before, after) cell weighs count ** 0.5. A share of recordings is
held out of all training for evaluation.
"""
from __future__ import annotations

import argparse
import multiprocessing
from pathlib import Path

import numpy as np

from alv.la.data.captions import mirror_caption
from alv.la.data.index import SegmentIndex
from alv.la.data.text_cache import TextCache

SPLITS = ("train", "val", "test")
STATES = ("still", "forward", "backward", "sideways", "other")
DIRECTION = {(0, 1), (0, 2), (0, 3), (1, 0), (1, 2), (1, 3), (2, 0), (2, 1), (2, 3), (3, 0), (3, 2)}
RECORDS = None
SEGMENTS = None


def motion(q):
    w, x, y, z = q[:-1, 3:7].T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    d = np.diff(q[:, :2], axis=0) * 50
    forward = d[:, 0] * np.cos(yaw) + d[:, 1] * np.sin(yaw)
    lateral = -d[:, 0] * np.sin(yaw) + d[:, 1] * np.cos(yaw)
    return forward.mean(), lateral.mean(), np.hypot(d[:, 0], d[:, 1]).mean()


def state_of(forward, lateral, speed):
    state = np.full(len(forward), 4)
    state[speed < 0.05] = 0
    moving = speed >= 0.05
    state[moving & (forward > 0.15) & (forward >= np.abs(lateral))] = 1
    state[moving & (forward < -0.08) & (-forward >= np.abs(lateral))] = 2
    state[moving & (np.abs(lateral) > 0.08) & (np.abs(lateral) > np.abs(forward))] = 3
    return state


def record_qpos(info):
    """qpos of one index record (a packed bank slice or the record's own folder)."""
    if "packed" in info:
        p = info["packed"]
        return np.load(Path(p["root"]) / "qpos.npy", mmap_mode="r")[p["frame_start"]:p["frame_start"] + p["frames"]]
    return np.load(Path(info["cache_dir"]) / "qpos.npy", mmap_mode="r")


def record_boundaries(record):
    rows = SEGMENTS[record]
    q = record_qpos(RECORDS[record])
    out = []
    for a, b, caption, split, i in rows:
        before = [r for r in rows if r[0] <= a - 1 < r[1] and r[2] != caption]
        if split != 0 or not before or a < 12:
            continue
        previous, n = max(before, key=lambda r: r[0]), b - a
        m = min(n, 28)
        p, u = np.asarray(q[4 * (a - 12):4 * a], np.float64), np.asarray(q[4 * a:4 * (a + m)], np.float64)
        if m < 7 or len(p) < 48 or len(u) < 4 * m:
            continue
        out.append((record, a, n, previous[0], previous[2], caption, i, *motion(p), *motion(u)))
    return out


def _share(records, segments):
    global RECORDS, SEGMENTS
    RECORDS, SEGMENTS = records, segments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--text-cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mix", type=float, nargs=3, default=(0.55, 0.20, 0.25))
    parser.add_argument("--holdout", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--workers", type=int, default=8)
    a = parser.parse_args()
    index = SegmentIndex(a.index)
    segments = {}
    for s, split in enumerate(SPLITS):
        t = index.splits[split]
        for i, (r, start, n, c) in enumerate(zip(t.record, t.cont_start, t.cont_steps, t.caption)):
            segments.setdefault(int(r), []).append((int(start), int(start + n), int(c), s, i))
    for rows in segments.values():
        rows.sort()
    with multiprocessing.Pool(a.workers, initializer=_share, initargs=(index.records, segments)) as pool:
        found = [x for rows in pool.imap_unordered(record_boundaries, list(segments), chunksize=8) for x in rows]
    table = np.array(sorted(found), dtype=np.float64)
    before = state_of(table[:, 7], table[:, 8], table[:, 9])
    after = state_of(table[:, 10], table[:, 11], table[:, 12])
    record = table[:, 0].astype(np.int64)
    rng = np.random.default_rng(a.seed)
    recordings = np.unique(record)
    held = np.sort(rng.choice(recordings, int(a.holdout * len(recordings)), replace=False))
    used = ~np.isin(record, held)
    cell = before * 5 + after
    direction = np.array([(x, y) in DIRECTION for x, y in zip(before, after)])
    tier = np.where(direction, 0, np.where(before != after, 1, 2))
    weight = np.zeros(len(table))
    for k, share in enumerate(a.mix):
        mask = used & (tier == k)
        w = 1 / np.sqrt(np.bincount(cell[mask], minlength=25)[cell[mask]])
        weight[mask] = share * w / w.sum()
    text = TextCache(a.text_cache)
    captions = np.unique(table[:, 4:6].astype(np.int64))
    missing = [c for c in captions for p in (index.caption(c), mirror_caption(index.caption(c))) if p not in text]
    if missing:
        raise ValueError(f"{len(missing)} prompts are not in the text cache")
    keep = weight > 0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, record=record[keep], start=table[keep, 1].astype(np.int64), steps=table[keep, 2].astype(np.int64),
             previous_start=table[keep, 3].astype(np.int64), previous_caption=table[keep, 4].astype(np.int64),
             caption=table[keep, 5].astype(np.int64), segment=table[keep, 6].astype(np.int64), before=before[keep],
             after=after[keep], tier=tier[keep], weight=weight[keep] / weight.sum(), holdout_records=held)
    held_rows = ~used
    np.savez(Path(a.out).with_name("holdout.npz"), record=record[held_rows], start=table[held_rows, 1].astype(np.int64),
             steps=table[held_rows, 2].astype(np.int64), previous_caption=table[held_rows, 4].astype(np.int64),
             caption=table[held_rows, 5].astype(np.int64), before=before[held_rows], after=after[held_rows],
             tier=tier[held_rows])
    print({"boundaries": int(keep.sum()), "held_out": int(held_rows.sum()), "recordings_held": len(held),
           "tiers": np.bincount(tier[keep], minlength=3).tolist()})


if __name__ == "__main__":
    main()
