"""Run configuration: one YAML file per experiment, parsed into dataclasses.

Unknown keys are errors, so a typo cannot silently fall back to a default.
``policy`` is passed to ``PolicyConfig`` unchanged.
"""
from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from alv.la.data.dataset import WindowConfig


@dataclass
class DataConfig:
    index: str = ""
    text_cache: str = ""
    mirror: str = ""
    windows: WindowConfig = field(default_factory=WindowConfig)
    validation_full: int = 2048
    validation_cont: int = 1024


@dataclass
class OptimConfig:
    adapters_lr: float = 1e-4
    """State/action encoders, action decoder and position embeddings."""
    trunk_lr: float = 5e-5
    """DiT blocks."""
    conditioning_lr: float = 2e-4
    """Vision-language refiner (vlln + VL self-attention)."""
    warmup_steps: int = 500
    final_fraction: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 1e-6
    clip: float = 1.0


@dataclass
class RunConfig:
    output: str
    steps: int
    initial_checkpoint: str = ""
    """Step directory of a parent run to start from (same policy config); empty starts from a random head."""
    global_batch: int = 256
    microbatch: int = 16
    workers: int = 6
    seed: int = 1000
    zero_optimizer: bool = False
    validate_every: int = 1000
    save_every: int = 1000
    log_every: int = 20
    ema_decay: float = 0.9995
    """0 disables the EMA."""
    rollin_prob: float = 0.0
    """Final probability that a switch chain is rolled in: its later windows' committed prefixes come from the
    model's own estimates; 0 trains every chain on ground-truth prefixes."""
    rollin_ramp: int = 1
    """Steps over which the roll-in probability ramps linearly from 0 to ``rollin_prob``."""
    switch_warmup_prob: float = 0.0
    """Share of rolled-in switch chains whose first prefix is generated under the previous caption."""
    backbone_check: str = "strict"
    """Resuming or starting from a checkpoint compares ``policy.backbone_path`` with the backbone files it recorded:
    "strict" refuses a different backbone, "warn" only warns (``alv.la.checkpoint.check_backbone``)."""


@dataclass
class TrainConfig:
    policy: dict
    data: DataConfig
    run: RunConfig
    optim: OptimConfig = field(default_factory=OptimConfig)


def _build(cls, values, path="config"):
    if not dataclasses.is_dataclass(cls):
        return values
    if not isinstance(values, dict):
        raise TypeError(f"{path} must be a mapping")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - names
    if unknown:
        raise KeyError(f"unknown keys in {path}: {sorted(unknown)}")
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in values:
            continue
        value, hint = values[f.name], hints[f.name]
        if dataclasses.is_dataclass(hint):
            value = _build(hint, value, f"{path}.{f.name}")
        elif typing.get_origin(hint) is tuple and isinstance(value, list):
            value = tuple(value)
        kwargs[f.name] = value
    return cls(**kwargs)


def load_config(path) -> TrainConfig:
    return _build(TrainConfig, yaml.safe_load(Path(path).read_text()))


def to_dict(config) -> dict:
    return dataclasses.asdict(config)
