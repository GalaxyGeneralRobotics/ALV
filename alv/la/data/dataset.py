"""Training/validation examples: whole caption segments and continuation windows.

Window kinds
  ``full``    a whole standalone caption segment (<= ``max_horizon`` steps), so
              the caption describes exactly the target motion;
  ``cont``    an execution chunk (``chunk`` steps, committed prefix) sliced from
              the recording's continuous code bank, whose target suffix lies
              inside one caption segment; the prefix may come from the previous
              segment, i.e. a real transition into the new instruction;
  ``gap``     the same chunk shape from uncaptioned recording spans, trained
              with the null prompt;
  ``switch``  a chain of execution chunks forward from a caption boundary
              (``LADataset.switch_example``), for instruction changes.

Sampling is stateless: example ``j`` of optimizer step ``s`` is global draw
``s * global_batch + j``, and every random choice derives from (seed, draw).
All ranks share one window kind/length bucket per step, so shapes, micro-batch
sizes and accumulation counts agree without communication.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from alv.la.data.captions import NULL_PROMPT, mirror_caption
from alv.la.data.index import SegmentIndex
from alv.la.state import history

FULL_BUCKETS = (16, 32, 48, 64, 96, 128)


@dataclass
class WindowConfig:
    max_horizon: int = 128
    chunk: int = 40
    chunk_prefix: int = 12
    p_full: float = 0.6
    p_gap: float = 0.05
    """Share of continuation draws taken from uncaptioned spans (null prompt)."""
    p_production_prefix: float = 0.75
    """Continuation draws with exactly ``chunk_prefix`` committed steps; else uniform 1..chunk_prefix."""
    full_no_prefix: float = 0.5
    full_prefix_fraction: float = 0.3
    text_dropout: float = 0.1
    state_dropout: float = 0.5
    mirror: float = 0.0
    caption_temperature: float = 0.5
    """Weight segments by caption_count**-temperature; 0 keeps natural frequencies."""
    semantic_mix: tuple[float, float, float] = (0.25, 0.30, 0.45)
    """Target mass of ordered/arms/other segments (caption strata of the index)."""
    dataset_mix: dict[str, float] = field(default_factory=dict)
    """Target sampling mass per dataset of the index (its ``vocab.json`` datasets); unlisted datasets are not
    sampled. Caption, subset and semantic weighting apply within each dataset; the mass holds within full,
    continuation and gap windows alike."""
    micro_long: int = 8
    """Micro-batch for windows longer than 64 steps (accumulation grows to keep the global batch)."""
    request_period: int = 0
    """Steps between consecutive requests of a switch chain (the streaming executor's replanning period); 0 is
    ``chunk - chunk_prefix``, a replan only after the whole generated part."""
    cont_short: float = 0.0
    """Share of training continuation draws from segments too short for a full target: the window ends with its
    segment (``action_valid``), so nothing past the caption is trained on; 0 keeps only full targets."""
    cont_min_target: int = 13
    """Fewest generated rows of a short continuation window."""
    p_switch: float = 0.0
    """Share of optimizer steps on instruction-switch chains (``LADataset.switch_example``); needs ``switch_index``."""
    switch_index: str = ""
    """``alv.la.data.switch_index`` output: caption boundaries with sampling weights and held-out recordings."""
    switch_chain: int = 3
    """Windows per chain, one request period apart, all prompted with the new caption and all trained on."""
    switch_jitter: int = 3
    """The chain's first generated row is the boundary +- this many steps (caption boundaries are not exact)."""
    switch_warmup: int = 2
    """Earlier windows, prompted with the previous caption, that can generate the first window's prefix."""


class StepPlan:
    """Deterministic (kind, horizon, micro-batch, accumulation) per optimizer step."""

    def __init__(self, keys, probabilities, *, seed, global_batch, world, micro, micro_long):
        self.keys, self.p = list(keys), np.asarray(probabilities, np.float64)
        self.p /= self.p.sum()
        self.seed, self.global_batch, self.world = seed, global_batch, world
        self.micro, self.micro_long = micro, micro_long
        for key in self.keys:
            self.shape(key)

    def key(self, step: int):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 0x5EED, int(step)]))
        return self.keys[int(rng.choice(len(self.keys), p=self.p))]

    def shape(self, key):
        micro = self.micro_long if key[1] > 64 else self.micro
        if self.global_batch % (micro * self.world):
            raise ValueError(f"global batch {self.global_batch} is not divisible by {micro} x {self.world}")
        return micro, self.global_batch // (micro * self.world)

    def batches(self, start, stop, rank):
        """Per-rank micro-batches ``[(draw, kind, horizon), ...]`` for steps [start, stop)."""
        for step in range(start, stop):
            key = self.key(step)
            micro, accumulation = self.shape(key)
            for a in range(accumulation):
                first = step * self.global_batch + (a * self.world + rank) * micro
                yield [(d, key[0], key[1]) for d in range(first, first + micro)]


class LADataset(Dataset):
    def __init__(self, index: SegmentIndex | str, split: str, config: WindowConfig, *, mirror_root=None, seed=1000):
        self.index = index if isinstance(index, SegmentIndex) else SegmentIndex(index)
        self.split, self.config, self.seed = split, config, seed
        self.rows = self.index.splits[split]
        self.mirror_root = Path(mirror_root) if mirror_root else None
        if config.mirror and split == "train":  # only training draws mirror (validation is unmirrored)
            if self.mirror_root is None:
                raise ValueError("mirror sampling requires a mirror bank (data.mirror)")
            # Caption segments and uncaptioned (gap) spans both draw mirrored windows.
            gaps = self.index.gaps[self.index.gaps[:, 3] == 0, 0]
            reachable = np.unique(np.concatenate([self.rows.record, gaps]).astype(np.int64))
            mirrorable = [int(r) for r in reachable if self.index.records[int(r)].get("mirror", True)]
            if not mirrorable:
                raise ValueError(f"data.windows.mirror is {config.mirror}, but no training record may be mirrored: "
                                 "every dataset was indexed with --no-mirror. Index the datasets to mirror with "
                                 "alv.la.data.index_clips --mirror and build their bank (alv.la.codec.mirror build), "
                                 "or set data.windows.mirror: 0")
            missing = [r for r in mirrorable if not (self.mirror_root / f"{r:05d}" / "COMPLETE.json").exists()]
            if missing:
                raise ValueError(f"mirror bank is incomplete: {len(missing)} of {len(mirrorable)} mirrorable training "
                                 f"records missing in {self.mirror_root} (run alv.la.codec.mirror build)")
        self._arrays, self._banks = OrderedDict(), {}
        self._weights()

    # ----- sampling distribution -------------------------------------------------
    def _weights(self):
        cfg, rows = self.config, self.rows
        # Caption frequencies count within each dataset, so a caption another dataset shares
        # does not dilute this dataset's rows.
        train = self.index.splits["train"]
        counts = np.zeros((len(self.index.vocab["datasets"]), len(self.index.captions["captions"])))
        np.add.at(counts, (train.dataset, train.caption), 1)
        w = np.maximum(counts[rows.dataset, rows.caption], 1) ** -cfg.caption_temperature
        subsets = rows.subset
        weight = np.zeros_like(w)
        for group, mass in self._dataset_groups():
            out = np.zeros_like(w)
            for s in np.unique(subsets[group]):
                mask = group & (subsets == s)
                out[mask] = np.sqrt(mask.sum()) * w[mask] / w[mask].sum()
            mix = np.asarray(cfg.semantic_mix, np.float64)
            for k in range(3):
                mask = group & (rows.semantic == k)
                if mask.any():
                    out[mask] *= mix[k] / out[mask].sum()
            weight += mass * out / out.sum()
        self.switch = None
        if cfg.switch_index and self.split == "train":
            with np.load(cfg.switch_index) as f:
                self.switch = {k: f[k] for k in f.files}
            self.switch_cumulative = np.cumsum(self.switch["weight"])
            weight[np.isin(rows.record, self.switch["holdout_records"])] = 0  # evaluation only, in every window kind
        if cfg.p_switch and self.split == "train" and self.switch is None:
            raise ValueError("p_switch needs switch_index")
        self.weight = weight / weight.sum()
        steps = rows.steps
        self.pools = {}
        lower = 0
        for upper in FULL_BUCKETS:
            if upper > cfg.max_horizon:
                break
            ids = np.flatnonzero((steps > lower) & (steps <= upper))
            if len(ids):
                self.pools[("full", upper)] = ids
            lower = upper
        # The target suffix must fit in the segment, and the window cannot start before the bank does.
        self.pools[("cont", cfg.chunk)] = np.flatnonzero((rows.cont_steps >= cfg.chunk - cfg.chunk_prefix)
                                                         & (rows.cont_start + rows.cont_steps >= cfg.chunk))
        if cfg.cont_short:
            self.pools[("short", cfg.chunk)] = np.flatnonzero(
                (rows.cont_steps >= cfg.cont_min_target) & (rows.cont_steps < cfg.chunk - cfg.chunk_prefix)
                & (rows.cont_start + rows.cont_steps >= cfg.chunk_prefix + cfg.cont_min_target))
        split_code = ("train", "val", "test").index(self.split)
        self.gap_rows = self.index.gaps[self.index.gaps[:, 3] == split_code]
        if self.switch is not None:
            self.gap_rows = self.gap_rows[~np.isin(self.gap_rows[:, 0], self.switch["holdout_records"])]
        pool_weight = {key: self.weight[ids] for key, ids in self.pools.items()}
        # Pools admit datasets unequally (every whole clip fits the continuation pool, only part of
        # a long recording's segments do) and gap spans are drawn per row, so the dataset mass is
        # held within each window kind, not only over all rows.
        pool_weight.update(self._rebalance([k for k in self.pools if k[0] == "full"], pool_weight))
        pool_weight.update(self._rebalance([("cont", cfg.chunk)], pool_weight))
        self._mix_gaps()
        self.pool_mass = {key: w.sum() for key, w in pool_weight.items()}
        self.cumulative = {key: np.cumsum(w) for key, w in pool_weight.items()}

    def _dataset_groups(self):
        """Row masks and target masses; a dataset missing from ``dataset_mix`` is not sampled."""
        names = self.index.vocab["datasets"]
        unknown = set(self.config.dataset_mix) - set(names)
        if unknown:
            raise ValueError(f"data.windows.dataset_mix names datasets the index does not have: {sorted(unknown)}; the "
                             f"index has {names}. Name each dataset after its dataset_mix key when indexing "
                             "(alv.la.data.index_clips --dataset, merge --source NAME=DIR), or edit dataset_mix")
        column = self.rows.columns["dataset"]
        groups = []
        for code, name in enumerate(names):
            mass = float(self.config.dataset_mix.get(name, 0.0))
            if mass < 0:
                raise ValueError("dataset_mix masses must be nonnegative")
            if mass > 0 and (column == code).any():
                groups.append((column == code, mass))
        if not groups:
            raise ValueError("dataset_mix selects no rows")
        return groups

    def _rebalance(self, keys, pool_weight):
        """Rescale the pools ``keys`` so each mixed dataset holds its target share of their union."""
        groups = self._dataset_groups()
        totals = [sum(pool_weight[k][mask[self.pools[k]]].sum() for k in keys) for mask, _ in groups]
        present = sum(mass for (_, mass), total in zip(groups, totals) if total > 0)
        out = {}
        for k in keys:
            w, ids = pool_weight[k].copy(), self.pools[k]
            for (mask, mass), total in zip(groups, totals):
                if total > 0:
                    w[mask[ids]] *= mass / present / total
            out[k] = w
        return out

    def _mix_gaps(self):
        """Gap spans drawn by dataset mass, uniform within a dataset; unmixed datasets lose their gaps."""
        names = self.index.vocab["datasets"]
        code = np.asarray([names.index(self.index.records[int(r)]["dataset"]) for r in self.gap_rows[:, 0]], np.int64)
        w = np.zeros(len(self.gap_rows))
        for c, name in enumerate(names):
            mask, mass = code == c, float(self.config.dataset_mix.get(name, 0.0))
            if mask.any() and mass > 0:
                w[mask] = mass / mask.sum()
        self.gap_rows, w = self.gap_rows[w > 0], w[w > 0]
        self.gap_cumulative = np.cumsum(w) if len(w) else None

    def plan(self, *, global_batch, world, micro, seed=None):
        """Step plan over window kinds with the configured mixture."""
        cfg = self.config
        full = {k: self.pool_mass[k] for k in self.pools if k[0] == "full"}
        total = sum(full.values())
        keys = list(full) + [("cont", cfg.chunk)]
        p = [cfg.p_full * v / total for v in full.values()] + [1 - cfg.p_full - cfg.p_switch]
        if cfg.p_switch:  # switch chains (streaming) take their own share
            keys.append(("switch", cfg.chunk))
            p.append(cfg.p_switch)
        return StepPlan(keys, p, seed=self.seed if seed is None else seed, global_batch=global_batch, world=world,
                        micro=micro, micro_long=cfg.micro_long)

    def _pick(self, key, rng):
        ids = self.pools[key]
        c = self.cumulative[key]
        return int(ids[min(int(np.searchsorted(c, rng.random() * c[-1], side="right")), len(ids) - 1)])

    # ----- record arrays ----------------------------------------------------------
    def _mirrorable(self, record: int, mirrored: bool) -> bool:
        # Datasets without a mirror bank are never mirrored (the mirror draw is still made).
        return mirrored and self.index.records[record].get("mirror", True)

    def _packed(self, root):
        if root not in self._banks:
            names = ("codes", "qpos", "qvel") + (("standalone",) if (Path(root) / "standalone.npy").exists() else ())
            self._banks[root] = {name: np.load(Path(root) / f"{name}.npy", mmap_mode="r") for name in names}
        return self._banks[root]

    def arrays(self, record: int, mirrored: bool):
        key = (record, mirrored)
        if key not in self._arrays:
            info = self.index.records[record]
            if mirrored:  # the record's mirror bank (alv.la.codec.mirror), in its standalone-bank layout
                folder = self.mirror_root / f"{record:05d}"
                self._arrays[key] = {name: np.load(folder / f"{name}.npy", mmap_mode="r")
                                     for name in ("codes", "continuous", "qpos", "qvel")}
            elif "packed" in info:
                p, bank = info["packed"], self._packed(info["packed"]["root"])
                continuous = bank["codes"][p["code_start"]:p["code_start"] + p["steps"]]
                # Segmented records keep interval-only targets in their own bank; for a whole-clip
                # caption the standalone and continuous codes coincide.
                codes = (bank["standalone"][p["standalone_start"]:p["standalone_start"] + p["standalone_steps"]]
                         if "standalone_start" in p else continuous)
                self._arrays[key] = {"codes": codes, "continuous": continuous,
                                     "qpos": bank["qpos"][p["frame_start"]:p["frame_start"] + p["frames"]],
                                     "qvel": bank["qvel"][p["frame_start"]:p["frame_start"] + p["frames"]]}
            else:
                folder = Path(info["cache_dir"])
                continuous = Path(info["continuous"])
                self._arrays[key] = {"codes": np.load(folder / "codes.npy", mmap_mode="r"),
                                     "qpos": np.load(folder / "qpos.npy", mmap_mode="r"),
                                     "qvel": np.load(folder / "qvel.npy", mmap_mode="r"),
                                     "continuous": np.load(continuous, mmap_mode="r")}
            while len(self._arrays) > 16:
                self._arrays.popitem(last=False)
        self._arrays.move_to_end(key)
        return self._arrays[key]

    def _state(self, arrays, record, frame, drop):
        if drop:
            return np.zeros((4, 71), np.float32), np.zeros(4, bool)
        state, valid, _ = history(arrays["qpos"], arrays["qvel"], frame,
                                  angular_frame=self.index.records[record]["angular_frame"])
        return state, valid

    def _prompt(self, caption: str, mirrored: bool, rng, *, train: bool):
        text = mirror_caption(caption) if mirrored else caption
        if train and rng.random() < self.config.text_dropout:
            text = NULL_PROMPT
        return text

    # ----- examples -------------------------------------------------------------
    def example(self, kind, horizon, rng, *, train=True, segment=None, prefix=None, mirrored=None, state=None,
                short=False):
        """``state`` forces the observed history on (True) or off (False); None keeps the training rule."""
        cfg, rows = self.config, self.rows
        if mirrored is None:
            mirrored = bool(train and cfg.mirror and rng.random() < cfg.mirror)
        codes = np.zeros((horizon, 65), np.int64)
        drop_state = (not train) or rng.random() < cfg.state_dropout
        if state is not None:
            drop_state = not state
        if kind == "gap":
            if self.gap_cumulative is None:
                g = self.gap_rows[int(rng.integers(len(self.gap_rows)))]
            else:
                c = self.gap_cumulative
                g = self.gap_rows[min(int(np.searchsorted(c, rng.random() * c[-1], side="right")), len(c) - 1)]
            record, a, length = int(g[0]), int(g[1]), int(g[2])
            mirrored = self._mirrorable(record, mirrored)
            arrays = self.arrays(record, mirrored)
            w0 = a + int(rng.integers(length - horizon + 1))
            count = horizon
            p = self._continuation_prefix(rng)
            codes[:] = arrays["continuous"][w0:w0 + horizon]
            frame, text, seg_id = 4 * w0, NULL_PROMPT, f"gap:{record}:{w0}"
        else:
            i = self._pick(("short" if short else kind, horizon), rng) if segment is None else int(segment)
            record, steps = int(rows.record[i]), int(rows.steps[i])
            mirrored = self._mirrorable(record, mirrored)
            arrays = self.arrays(record, mirrored)
            caption = self.index.caption(rows.caption[i])
            seg_id = str(rows.segment_id[i])
            if kind == "full":
                count = steps
                codes[:steps] = arrays["codes"][rows.offset[i]:rows.offset[i] + steps]
                if prefix is not None:
                    p = prefix
                elif rng.random() < cfg.full_no_prefix or int(cfg.full_prefix_fraction * steps) < 1:
                    p = 0
                else:
                    p = int(rng.integers(1, min(int(cfg.full_prefix_fraction * steps), steps - 1) + 1))
                frame = int(rows.first_frame[i])
            elif kind == "cont":
                a, n = int(rows.cont_start[i]), int(rows.cont_steps[i])
                bank = arrays["continuous"]
                if short:  # the window stops with the segment, so every generated row is under this caption
                    p = self._continuation_prefix(rng)
                    first = max(a, p)
                    first = int(rng.integers(first, max(first, a + n - cfg.cont_min_target) + 1))
                    w0 = first - p
                    count = min(horizon, a + n - w0, len(bank) - w0)
                    codes[:count] = bank[w0:w0 + count]
                else:
                    if prefix is not None:
                        p = prefix
                    else:
                        p = self._continuation_prefix(rng)
                        p = max(p, horizon - n)  # the target suffix must lie inside the segment
                    lo, hi = max(0, a - p), min(a + n - horizon, len(bank) - horizon)
                    if hi < lo:
                        raise ValueError("continuation window does not fit its segment")
                    w0 = int(rng.integers(lo, hi + 1))  # the prefix may start in the previous segment
                    count = horizon
                    codes[:] = bank[w0:w0 + horizon]
                frame = 4 * w0
            else:
                raise ValueError(f"unknown window kind {kind}")
            text = self._prompt(caption, mirrored, rng, train=train)
        state, state_valid = self._state(arrays, record, frame, drop_state)
        p = int(min(p, count - 1))
        return {"codes": torch.from_numpy(codes), "action_valid": torch.arange(horizon) < count,
                "state": torch.from_numpy(np.ascontiguousarray(state)), "state_valid": torch.from_numpy(state_valid),
                "prefix_length": p, "prompt": text, "kind": kind, "mirrored": mirrored, "segment_id": seg_id,
                "frames": 4 * count}

    def switch_example(self, horizon, rng):
        """One instruction switch at a caption boundary, as the deployment executes it (forward from the switch).

        Window j of the chain starts ``j * period`` steps after the first, whose ``chunk_prefix`` committed rows end at
        the boundary (+- jitter). All are prompted with the new caption and trained on their rows inside the new
        segment. Up to ``switch_warmup`` earlier windows, prompted with the previous caption, can generate the first
        window's prefix; their rows from the boundary on are not valid, since the old plan cannot know the new caption.
        Generated rows are filled in by ``alv.la.train.trainer.switch_windows``.
        """
        cfg, sw = self.config, self.switch
        c, period, chain = cfg.chunk_prefix, self._period(horizon), cfg.switch_chain
        draw = rng.random() * self.switch_cumulative[-1]
        b = min(int(np.searchsorted(self.switch_cumulative, draw, side="right")), len(self.switch_cumulative) - 1)
        record, a, n, previous_start = (int(sw[k][b]) for k in ("record", "start", "steps", "previous_start"))
        mirrored = self._mirrorable(record, bool(cfg.mirror and rng.random() < cfg.mirror))
        arrays = self.arrays(record, mirrored)
        bank = arrays["continuous"]
        drop_state = rng.random() < cfg.state_dropout
        text = self._prompt(self.index.caption(sw["caption"][b]), mirrored, rng, train=True)
        previous = self.index.caption(sw["previous_caption"][b])
        previous = mirror_caption(previous) if mirrored else previous
        w0 = max(a + int(rng.integers(-cfg.switch_jitter, cfg.switch_jitter + 1)) - c, 0)
        length = min(a + n, len(bank)) - w0  # rows from w0 through the end of the new segment
        span = period * (chain - 1) + horizon
        codes = np.zeros((span, 65), np.int64)
        codes[:min(length, span)] = bank[w0:w0 + min(length, span)]
        counts = np.minimum(horizon, length - period * np.arange(chain))
        weights = (counts > c).astype(np.float32)  # windows past the segment's end stay in the batch with weight 0
        counts = np.maximum(counts, c + 1)
        states = np.zeros((chain, 4, 71), np.float32)
        state_valid = np.zeros((chain, 4), bool)
        for j in range(chain):
            states[j], state_valid[j] = self._state(arrays, record, 4 * (w0 + period * j), drop_state)
        warm = np.zeros((cfg.switch_warmup, horizon, 65), np.int64)
        warm_counts = np.ones(cfg.switch_warmup, np.int64)
        warm_states = np.zeros((cfg.switch_warmup, 4, 71), np.float32)
        warm_valid = np.zeros((cfg.switch_warmup, 4), bool)
        depth = 0
        for j in range(cfg.switch_warmup):
            u = w0 - period * (j + 1)
            if u < 0 or u + c < previous_start or u + c >= a:  # its generated rows must lie in the previous segment
                break
            warm_counts[j] = min(horizon, a - u)
            warm[j, :warm_counts[j]] = bank[u:u + warm_counts[j]]
            warm_states[j], warm_valid[j] = self._state(arrays, record, 4 * u, drop_state)
            depth = j + 1
        return {"codes": torch.from_numpy(codes[:horizon].copy()), "action_valid": torch.arange(horizon) < int(counts[0]),
                "state": torch.from_numpy(states[0].copy()), "state_valid": torch.from_numpy(state_valid[0].copy()),
                "prefix_length": c, "prompt": text, "kind": "switch", "mirrored": mirrored,
                "segment_id": f"switch:{record}:{a}", "frames": 4 * int(counts[0]),
                "previous_prompt": previous, "chain_codes": torch.from_numpy(codes),
                "chain_count": torch.from_numpy(counts.astype(np.int64)), "chain_weight": torch.from_numpy(weights),
                "chain_state": torch.from_numpy(states), "chain_state_valid": torch.from_numpy(state_valid),
                "chain_boundary": a - w0, "warm_codes": torch.from_numpy(warm), "warm_count": torch.from_numpy(warm_counts),
                "warm_state": torch.from_numpy(warm_states), "warm_state_valid": torch.from_numpy(warm_valid),
                "warm_depth": depth}

    def _continuation_prefix(self, rng):
        """Committed prefix of a continuation draw: ``chunk_prefix`` with ``p_production_prefix``, else uniform
        1..chunk_prefix."""
        cfg = self.config
        return cfg.chunk_prefix if rng.random() < cfg.p_production_prefix else int(rng.integers(1, cfg.chunk_prefix + 1))

    def _period(self, horizon):
        return self.config.request_period or horizon - self.config.chunk_prefix

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        draw, kind, horizon = item
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(draw)]))
        if kind == "cont" and rng.random() < self.config.p_gap and len(self.gap_rows):
            kind = "gap"
        if kind == "switch":
            row = self.switch_example(horizon, rng)
        else:
            # Drawn only when enabled, so configs without it keep their exact random stream.
            short = bool(kind == "cont" and self.config.cont_short and self.split == "train"
                         and rng.random() < self.config.cont_short)
            row = self.example(kind, horizon, rng, train=self.split == "train", short=short)
        row["draw"] = int(draw)
        return row


class ValidationWindows(Dataset):
    """Fixed validation windows with deterministic flow randoms; optional shuffled captions."""

    def __init__(self, dataset: LADataset, *, full=2048, cont=1024, seed=1000, state=False):
        self.ds, rows, cfg = dataset, dataset.rows, dataset.config
        self.state = state  # validation scores the text-only path unless a check asks for the observed history
        rng = np.random.default_rng(seed)
        eligible = np.flatnonzero(rows.steps <= cfg.max_horizon)
        self.items = [("full", int(i)) for i in np.sort(rng.choice(eligible, min(full, len(eligible)), replace=False))]
        cont_ok = dataset.pools[("cont", cfg.chunk)]
        self.items += [("cont", int(i)) for i in np.sort(rng.choice(cont_ok, min(cont, len(cont_ok)), replace=False))]
        captions = rows.caption[[i for _, i in self.items]]
        permutation = rng.permutation(len(self.items))
        self.shuffled = []
        for j in range(len(self.items)):  # a different caption id wherever possible
            k = permutation[j]
            while captions[k] == captions[j] and len(set(captions.tolist())) > 1:
                k = (k + 1) % len(self.items)
            self.shuffled.append(int(rows.caption[self.items[k][1]]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, j):
        kind, i = self.items[j]
        cfg, rows = self.ds.config, self.ds.rows
        rng = np.random.default_rng(np.random.SeedSequence([20261022, j]))
        if kind == "full":
            horizon = next(b for b in FULL_BUCKETS if b >= rows.steps[i])
            row = self.ds.example("full", horizon, rng, train=False, segment=i, prefix=0, mirrored=False,
                                  state=self.state)
        else:
            row = self.ds.example("cont", cfg.chunk, rng, train=False, segment=i, prefix=cfg.chunk_prefix,
                                  mirrored=False, state=self.state)
        row["shuffled_prompt"] = self.ds.index.caption(self.shuffled[j])
        row["draw"] = j
        return row
