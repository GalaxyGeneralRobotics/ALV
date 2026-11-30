"""The codec's three-stage schedule, scaled to any length; at 45k updates it is the released recipe.

==================  ============================  ==========================
quantity            45k recipe                    scaled (total N)
==================  ============================  ==========================
continuous stage    0..5000, warmup 2000          N/9, warmup 0.4 * N/9
joint stage         5000..40000, cosine to 1e-5   N/9 .. 8N/9
progressive levels  +1 level every 2000           every (7N/9) / 17.5
decoder adaptation  40000..45000, 2e-5 -> 1e-5     8N/9 .. N
validation          every 2500 within a stage     every N/18
==================  ============================  ==========================
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    name: str
    start: int
    stop: int
    peak_lr: float
    floor_lr: float
    warmup: int
    progressive_interval: int

    def lr(self, completed: int) -> float:
        """Linear warmup to the peak, then cosine decay to the floor at the stage's last update."""
        step = completed - self.start
        if not 0 <= step < self.stop - self.start:
            raise ValueError("update outside stage")
        if self.warmup and step < self.warmup:
            return self.peak_lr * (step + 1) / self.warmup
        fraction = (step - self.warmup) / max(1, self.stop - self.start - self.warmup - 1)
        return self.floor_lr + (self.peak_lr - self.floor_lr) * (1 + math.cos(math.pi * fraction)) / 2


@dataclass(frozen=True)
class Schedule:
    total: int = 45000
    max_levels: int = 4

    def __post_init__(self):
        if self.total < 900:
            raise ValueError("schedule too short")

    @property
    def continuous(self):
        return round(self.total / 9)

    @property
    def adaptation_length(self):
        return round(self.total / 9)

    @property
    def interval(self):
        return max(1, round((self.total - self.continuous - self.adaptation_length) / 17.5))

    @property
    def validation_interval(self):
        return max(100, round(self.total / 18))

    def stages(self):
        c = self.continuous
        joint_stop = self.total - self.adaptation_length
        return (
            Stage("continuous", 0, c, 2e-4, 2e-4, round(0.4 * c), 0),
            Stage("joint", c, joint_stop, 2e-4, 1e-5, 0, self.interval),
            Stage("decoder_adaptation", joint_stop, self.total, 2e-5, 1e-5, 0, 0),
        )

    def stage_at(self, completed):
        for stage in self.stages():
            if stage.start <= completed < stage.stop:
                return stage
        raise ValueError("the schedule has no update after the last one")

    def smoothness_ramp(self, completed):
        """Weight of the smoothness terms: 0 for the first 40% of the continuous stage, then linear to 1 at its end."""
        end = self.stages()[0].stop
        return min(1.0, max(0.0, (completed + 1 - 0.4 * end) / (0.6 * end)))

    def active_levels(self, completed):
        stage = self.stage_at(completed)
        if stage.name == "continuous":
            return 0
        if stage.name == "decoder_adaptation":
            return self.max_levels
        return min(self.max_levels, 1 + (completed - stage.start) // stage.progressive_interval)

    def check_due(self, completed):
        """Checkpoint and validate at each stage end and every validation interval within a stage (adaptation:
        every interval / 2.5)."""
        if completed in {s.stop for s in self.stages()}:
            return True
        stage = self.stage_at(completed - 1)
        interval = self.validation_interval
        if stage.name == "decoder_adaptation":
            interval = max(100, round(interval / 2.5))
        return completed > stage.start and (completed - stage.start) % interval == 0

    def describe(self):
        return dict(total=self.total, progressive_interval=self.interval, validation_interval=self.validation_interval,
                    stages=[dict(name=s.name, start=s.start, stop=s.stop, peak_lr=s.peak_lr, floor_lr=s.floor_lr,
                                 warmup=s.warmup, progressive_interval=s.progressive_interval)
                            for s in self.stages()])


def batch_policy(micro_windows, world):
    """(micro records, accumulation) for the fixed 128-draw x 2-view = 256-window global batch."""
    if micro_windows not in (32, 16, 8, 4, 2) or world not in (1, 2, 4, 8):
        raise ValueError("micro windows in 32/16/8/4/2, world in 1/2/4/8")
    if 256 % (world * micro_windows):
        raise ValueError("global batch must be a whole number of micro batches")
    return micro_windows // 2, 256 // (world * micro_windows)
