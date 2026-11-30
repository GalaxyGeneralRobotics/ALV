"""Counter-based training draws: every draw is a pure function of the seed, its ordinal and the corpus rows."""

from __future__ import annotations

import bisect
import hashlib
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

# Of the 128 slots of an update: 64 ordinary spans (up to 240 frames with context), 32 spans that start at the
# recording's start or end at its end, 16 standalone short crops (lengths from TAILS) and 16 crops of every length
# phase modulo the 4-frame token stride.
TAILS = (1, 2, 3, 4, 79, 80, 81, 82, 127, 128, 129, 130, 157, 158, 159, 160)
CATEGORIES = ("ordinary",) * 64 + ("genuine_endpoint",) * 32 + ("standalone",) * 16 + ("cropped",) * 16


@dataclass(frozen=True)
class Draw:
    ordinal: int
    row_index: int
    source: str
    category: str
    start: int
    stop: int
    left_boundary: str
    right_boundary: str
    stride_phase: int


class CorpusDraws:
    """128 draws per update. Slots alternate over the sources (``dataset_id``, sorted by name), so every source
    gets an equal share; within a source a family is drawn with probability proportional to its longest
    duration, then one of its augmentation variants uniformly.
    """

    def __init__(self, rows: list[Any], seed: int):
        self.rows, self.seed = rows, int(seed)
        self.sources = tuple(sorted({row.dataset_id for row in rows}))
        self.families: dict[str, list[list[int]]] = {}
        self.cumulative: dict[str, list[float]] = {}
        grouped: dict[str, dict[str, list[int]]] = {s: defaultdict(list) for s in self.sources}
        for i, row in enumerate(rows):
            if row.split != "train":
                raise ValueError("training draws use training rows only")
            grouped[row.dataset_id][row.augmentation_family or row.group_id].append(i)
        for source, members in grouped.items():
            groups = [sorted(ids, key=lambda i: rows[i].motion_id) for _, ids in sorted(members.items())]
            durations = [max(rows[i].num_frames for i in ids) for ids in groups]
            total = float(sum(durations))
            running = 0.0
            cumulative = []
            for duration in durations:
                running += duration / total
                cumulative.append(running)
            cumulative[-1] = 1.0
            self.families[source], self.cumulative[source] = groups, cumulative

    def _integer(self, ordinal: int, name: str) -> int:
        return int.from_bytes(hashlib.sha256(f"{self.seed}:{ordinal}:{name}".encode()).digest()[:8], "big")

    def draw(self, ordinal: int) -> Draw:
        if type(ordinal) is not int or ordinal < 0:
            raise ValueError("nonnegative global draw ordinal required")
        update, slot = divmod(ordinal, 128)
        source = self.sources[slot % len(self.sources)]
        category = CATEGORIES[slot]
        value = self._integer(ordinal, "family") / 2**64
        family = self.families[source][bisect.bisect_right(self.cumulative[source], value)]
        index = family[self._integer(ordinal, "variant") % len(family)]
        frames = self.rows[index].num_frames
        maximum = max(0, (frames - 240 + 3) // 4)
        start = 4 * (self._integer(ordinal, "start") % (maximum + 1))
        stop = frames
        phase = 0
        left, right = "context", "context"
        if category == "genuine_endpoint":
            endpoint = ((slot - 64) // 2 + update) % 2
            start = 0 if endpoint == 0 else max(0, 4 * ((frames - 160) // 4))
            if endpoint == 0:
                left = "recording_start"
            else:
                right = "recording_end"
        elif category == "standalone":
            length = TAILS[(update * 8 + (slot - 96) // 2) % len(TAILS)]
            length = min(length, frames)
            start = 4 * (self._integer(ordinal, "tail") % (max(0, (frames - length) // 4) + 1))
            stop = start + length
            left, right = "explicit_crop", "explicit_crop"
            phase = length % 4
        elif category == "cropped":
            phase = (update + (slot - 112) // 2) % 4
            available = min(240, frames - start)
            possible = [n for n in range(1, available + 1) if n % 4 == phase]
            if possible:
                length = possible[self._integer(ordinal, "crop") % len(possible)]
            else:
                length = available
                phase = length % 4
            stop = start + length
            left, right = "explicit_crop", "explicit_crop"
        if start == 0 and left == "context":
            left = "recording_start"
        if stop == frames and right == "context" and start + 240 >= frames:
            right = "recording_end"
        return Draw(ordinal, index, source, category, start, stop, left, right, phase)

    def batch(self, update: int, *, rank: int, world: int) -> list[Draw]:
        """This rank's draws of one update; the 128 draws of an update are the same for any world size."""
        if world not in (1, 2, 4, 8) or not 0 <= rank < world:
            raise ValueError("world must be 1, 2, 4 or 8")
        return [self.draw(update * 128 + 2 * i + pair) for i in range(rank, 64, world) for pair in (0, 1)]


def materialize_draw(dataset, draw: Draw):
    """One draw as a training item: a 736-frame context, two overlapping 160-frame views and boundary labels.

    Cropped draws (``standalone``, ``cropped``) see no frames outside their crop.
    """
    import numpy as np
    import torch

    from alv.tokenizer.constants import STREAMS
    from alv.tokenizer.features import pack_motion_streams
    from alv.tokenizer.pipeline import STREAM_DIMS, normalize_streams

    row = dataset.rows[draw.row_index]
    arrays = dataset.load_motion_arrays(row)
    start = draw.start
    cropped = draw.category in ("standalone", "cropped")
    extent = min(draw.stop, start + 240)
    offsets = (0, 80) if extent - start > 80 else (0, 0)
    lo = start if cropped else max(0, start - 248)
    hi = extent if cropped else min(row.num_frames, start + 488)
    streams, _ = pack_motion_streams(arrays, lo, hi - lo)
    streams = normalize_streams(streams, dataset.stats)
    context = {s: np.zeros((736, STREAM_DIMS[s]), np.float32) for s in STREAMS}
    context_mask = np.zeros(736, bool)
    first = lo - start + 248
    context_mask[first : first + hi - lo] = True
    for name in STREAMS:
        context[name][first : first + hi - lo] = streams[name]
    windows = [dataset.materialize_window(arrays, row=row, start=start + off, stop=extent) for off in offsets]
    primary = dataset.stack_windows(windows)
    return {
        **primary,
        "partner": dataset.stack_windows(windows[::-1]),
        "motion_id": row.motion_id,
        "context_streams": {k: torch.from_numpy(v) for k, v in context.items()},
        "context_valid_mask": torch.from_numpy(context_mask),
        "view_offsets": torch.tensor(offsets, dtype=torch.long) + 176,
        "draw_ordinal": draw.ordinal,
        "cropped_boundary": cropped,
        "core_valid_frames": extent - start,
        "boundary_provenance": dict(asdict(draw), source_frames=row.num_frames, core_stop=extent),
    }
