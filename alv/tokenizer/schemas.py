"""Validated codec configuration and artifact metadata (corpus index rows, statistics and checkpoint sidecars)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from alv.tokenizer.constants import STREAMS
from alv.tokenizer.features import ROOT_SCHEMA

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Split = Literal["train", "val", "test"]
StreamName = Literal["root", "lower", "upper", "contact"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FeatureSchema(StrictModel):
    name: Literal["robot_root"] = ROOT_SCHEMA
    frequency: Literal[50] = 50
    window_frames: Literal[160] = 160
    window_hop: Literal[80] = 80
    temporal_stride: Literal[4] = 4
    root_dim: Literal[11] = 11
    contact_kind: Literal["logits"] = "logits"


class PathsConfig(StrictModel):
    index_path: Path | None = None
    stats_path: Path | None = None
    training_stats_path: Path | None = None
    robot_xml: Path | None = None

    @model_validator(mode="after")
    def _resolve(self) -> PathsConfig:
        for name in type(self).model_fields:
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, Path(value).expanduser().resolve(strict=False))
        return self


class DataConfig(StrictModel):
    train_fraction: float = Field(ge=0.0, le=1.0)
    val_fraction: float = Field(ge=0.0, le=1.0)
    test_fraction: float = Field(ge=0.0, le=1.0)
    split_seed: int
    group_field: str = "group_id"

    @model_validator(mode="after")
    def _fractions(self) -> DataConfig:
        if not math.isclose(self.train_fraction + self.val_fraction + self.test_fraction, 1.0, abs_tol=1e-9):
            raise ValueError("train/val/test fractions must sum to one")
        return self


class ModelConfig(StrictModel):
    temporal_stride: Literal[4] = 4
    encoder_depths: tuple[int, int, int]
    kernel_size: int = Field(ge=3)
    stream_widths: dict[StreamName, int]
    latent_dims: dict[StreamName, int]
    mixer_width: int = Field(gt=0)
    mixer_layers: int = Field(gt=0)
    mixer_heads: int = Field(gt=0)
    mixer_ffn_dim: int = Field(gt=0)
    mixer_attention_radius: int = Field(ge=0)
    decoder_depths: tuple[int, int, int]
    decoder_refiner_blocks: int = Field(gt=0)
    decoder_context_frames: int = Field(ge=0)

    @model_validator(mode="after")
    def _stream_maps(self) -> ModelConfig:
        for name in ("stream_widths", "latent_dims"):
            if set(getattr(self, name)) != set(STREAMS):
                raise ValueError(f"{name} must contain exactly {list(STREAMS)}")
        if self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        return self


class RVQStreamConfig(StrictModel):
    levels: int = Field(gt=0)
    heads: int = Field(gt=0)
    size: int = Field(gt=1)


class QuantizerConfig(StrictModel):
    decay: float = Field(default=0.99, ge=0.0, lt=1.0)
    dead_code_threshold: float = Field(default=1.0, ge=0.0)
    revival_jitter: float = Field(default=0.001, ge=0.0)
    reservoir_size: int = Field(default=256, gt=0)
    revival_candidates: int = Field(default=32, gt=0)
    streams: dict[StreamName, RVQStreamConfig]

    @field_validator("streams")
    @classmethod
    def _all_streams(cls, value: dict[str, RVQStreamConfig]) -> dict[str, RVQStreamConfig]:
        if set(value) != set(STREAMS):
            raise ValueError(f"quantizer streams must contain exactly {list(STREAMS)}")
        return value


class LossConfig(StrictModel):
    root: float = Field(ge=0.0)
    state: float = Field(ge=0.0)
    auxiliary: float = Field(ge=0.0)
    keypoint: float = Field(ge=0.0)
    integrated_root: float = Field(ge=0.0)
    velocity: float = Field(ge=0.0)
    acceleration: float = Field(ge=0.0)
    jerk: float = Field(ge=0.0)
    spectral: float = Field(ge=0.0)
    contact: float = Field(ge=0.0)
    foot_skate: float = Field(ge=0.0)
    commitment: float = Field(ge=0.0)
    overlap: float = Field(ge=0.0)
    overlap_velocity: float = Field(ge=0.0)
    overlap_acceleration: float = Field(ge=0.0)
    latent_derivative: float = Field(ge=0.0)
    lower_foot_keypoints: tuple[int, ...] = ()


class TrainingConfig(StrictModel):
    seed: int
    total_updates: int = Field(ge=900)


class Config(StrictModel):
    """The codec configuration (``configs/tokenizer/codec.yaml``) with this machine's data paths.

    Sections are stored as plain mappings so a checkpoint's JSON copy hashes identically to the loaded model.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)

    feature_schema: FeatureSchema = Field(default_factory=FeatureSchema)
    paths: dict[str, Any] = Field(default_factory=dict)
    data: dict[str, Any]
    model: dict[str, Any]
    quantizer: dict[str, Any]
    loss: dict[str, Any]
    training: dict[str, Any]

    @field_validator("paths", mode="before")
    @classmethod
    def _paths(cls, value: Any) -> dict[str, Any]:
        return PathsConfig.model_validate(value or {}).model_dump(mode="python", exclude_none=True)

    @field_validator("data", mode="before")
    @classmethod
    def _data(cls, value: Any) -> dict[str, Any]:
        return DataConfig.model_validate(value).model_dump(mode="python")

    @field_validator("model", mode="before")
    @classmethod
    def _model(cls, value: Any) -> dict[str, Any]:
        return ModelConfig.model_validate(value).model_dump(mode="python")

    @field_validator("quantizer", mode="before")
    @classmethod
    def _quantizer(cls, value: Any) -> dict[str, Any]:
        return QuantizerConfig.model_validate(value).model_dump(mode="python")

    @field_validator("loss", mode="before")
    @classmethod
    def _loss(cls, value: Any) -> dict[str, Any]:
        return LossConfig.model_validate(value).model_dump(mode="python")

    @field_validator("training", mode="before")
    @classmethod
    def _training(cls, value: Any) -> dict[str, Any]:
        return TrainingConfig.model_validate(value).model_dump(mode="python")


class IndexRow(StrictModel):
    motion_id: str = Field(min_length=1)
    group_id: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    augmentation_family: str | None = None
    source_ids: tuple[str, ...] = Field(min_length=1)
    tracked_path: Path
    tracked_sha256: Sha256
    num_frames: int = Field(ge=1)
    split: Split

    @field_validator("tracked_path")
    @classmethod
    def _absolute_path(cls, value: Path) -> Path:
        if not Path(value).is_absolute():
            raise ValueError("tracked_path must be absolute")
        return Path(value)

    @model_validator(mode="after")
    def _safe_motion_id(self) -> IndexRow:
        path = Path(self.motion_id)
        if path.is_absolute() or ".." in path.parts or "\\" in self.motion_id:
            raise ValueError("motion_id must be a safe relative POSIX identifier")
        return self


class Stats(StrictModel):
    """Sidecar of the feature normalization ``stats.npz``: the corpus split it was computed on."""

    index_hash: Sha256
    split_hash: Sha256
    feature_schema: FeatureSchema = Field(default_factory=FeatureSchema)


class TrainingState(StrictModel):
    global_step: int = Field(ge=0)
    epoch: int = Field(ge=0)


class Checkpoint(StrictModel):
    """Sidecar of a ``checkpoint-*.pt``: the configuration and the content hashes of the payload."""

    config: Config
    config_hash: Sha256
    artifact_hashes: dict[str, Sha256]
    payload_sha256: Sha256
    model_state_hash: Sha256
    ema_state_hash: Sha256 | None = None
    training_state: TrainingState


def validate_group_safe_splits(rows: list[IndexRow]) -> None:
    """No group and no source recording may appear in two splits."""
    assignments: dict[str, str] = {}
    source_assignments: dict[str, str] = {}
    for row in rows:
        previous = assignments.setdefault(row.group_id, row.split)
        if previous != row.split:
            raise ValueError(f"group_id={row.group_id!r} leaks across splits {previous!r} and {row.split!r}")
        for source_id in row.source_ids:
            previous_source = source_assignments.setdefault(source_id, row.split)
            if previous_source != row.split:
                raise ValueError(f"source_id={source_id!r} leaks across splits {previous_source!r} and {row.split!r}")
