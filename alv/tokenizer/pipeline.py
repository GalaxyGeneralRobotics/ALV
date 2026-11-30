"""Tracked-motion corpus (index, feature statistics, training windows) and whole-recording encode/decode."""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from alv.tokenizer.artifacts import atomic_savez, atomic_write_json, canonical_json_bytes, sha256_file, sha256_json
from alv.tokenizer.codec import MotionCodec, TokenBatch
from alv.tokenizer.constants import REQUIRED_KEYS, STREAMS
from alv.tokenizer.features import CONTACT_DIM, LOWER_DIM, ROOT_DIM, UPPER_DIM, pack_motion_streams, quat_to_matrix
from alv.tokenizer.losses import PHYSICAL_DERIVATIVE_DIM, _physical_components, physical_derivative_features
from alv.tokenizer.physical import G1ForwardKinematics, motion_arrays_from_features
from alv.tokenizer.schemas import IndexRow, Split, Stats, validate_group_safe_splits
from alv.tokenizer.smoothness import high_frequency_power_by_dimension

STREAM_DIMS = {"root": ROOT_DIM, "lower": LOWER_DIM, "upper": UPPER_DIM, "contact": CONTACT_DIM}
DERIVATIVE_RMS = tuple(
    [f"{name}_h{h}" for name in ("velocity", "acceleration", "jerk") for h in (1, 2, 4)]
    + ["velocity", "acceleration", "jerk"]
)
EXPECTED_ARRAY_SHAPES = {
    "qpos": (36,),
    "qvel": (35,),
    "kpt2gv_pose": (14, 4, 4),
    "kpt_cvel_in_gv": (14, 6),
    "gv_vel": (3,),
    "gv2wrd_pose": (4, 4),
    "foot_contact": (2,),
}
METADATA_KEYS = ("motion_id", "group_id", "dataset_id", "subject_id", "source_id", "original_recording_id",
                 "augmentation_family")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _record_metadata(path: Path, npz: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Recording identity from the optional ``.json`` sidecar and scalar NPZ members (which must agree)."""
    sidecar = path.with_suffix(".json")
    metadata = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
    for key in METADATA_KEYS:
        if key in npz:
            value = np.asarray(npz[key])
            if value.size != 1 or value.dtype.kind not in "USiufb":
                raise ValueError(f"{path}: {key} must be one scalar string or number")
            value = str(value.reshape(()).item()).strip()
            if key in metadata and str(metadata[key]) != value:
                raise ValueError(f"{path}: {key} differs between NPZ and sidecar")
            metadata[key] = value
    return metadata


def _rotation_error_degrees(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    relative = np.swapaxes(predicted, -1, -2) @ target
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.0) * 0.5, -1.0, 1.0)
    skew = np.stack(
        (
            relative[..., 2, 1] - relative[..., 1, 2],
            relative[..., 0, 2] - relative[..., 2, 0],
            relative[..., 1, 0] - relative[..., 0, 1],
        ),
        axis=-1,
    )
    return np.degrees(np.arctan2(0.5 * np.linalg.norm(skew, axis=-1), cosine))


def _derived_gv_pose(qpos: np.ndarray) -> np.ndarray:
    """The gravity-aligned heading frame of the root: yaw of the root orientation at the root position."""
    rotation = quat_to_matrix(qpos[:, 3:7])
    yaw = np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0])
    cosine, sine = np.cos(yaw), np.sin(yaw)
    result = np.tile(np.eye(4, dtype=np.float32), (len(qpos), 1, 1))
    result[:, 0, 0] = cosine
    result[:, 0, 1] = -sine
    result[:, 1, 0] = sine
    result[:, 1, 1] = cosine
    result[:, :3, 3] = qpos[:, :3]
    return result


def validate_motion_file(path: str | Path) -> dict[str, Any]:
    """Check one tracked recording (arrays, 50 Hz, unit quaternions, rigid transforms, heading frame)."""
    path = Path(path).expanduser().resolve(strict=True)
    with np.load(path, allow_pickle=False) as npz:
        missing = sorted(set(REQUIRED_KEYS) - set(npz.files))
        if missing:
            raise ValueError(f"{path}: missing arrays {missing}")
        frames = int(np.asarray(npz["qpos"]).shape[0])
        if frames < 1:
            raise ValueError(f"{path}: empty recording")
        for name, trailing_shape in EXPECTED_ARRAY_SHAPES.items():
            value = np.asarray(npz[name])
            if value.shape != (frames, *trailing_shape):
                raise ValueError(f"{path}: {name} shape {value.shape}, expected {(frames, *trailing_shape)}")
            numeric = np.issubdtype(value.dtype, np.number) or np.issubdtype(value.dtype, np.bool_)
            if not (numeric if name == "foot_contact" else np.issubdtype(value.dtype, np.floating)):
                raise TypeError(f"{path}: {name} has unsupported dtype {value.dtype}")
            if not np.isfinite(value).all():
                raise ValueError(f"{path}: {name} contains NaN or Inf")
        if "frequency" not in npz.files or not math.isclose(float(np.asarray(npz["frequency"]).reshape(())), 50.0):
            raise ValueError(f"{path}: recordings must declare frequency = 50 Hz")
        qpos = np.asarray(npz["qpos"], dtype=np.float64)
        if float(np.max(np.abs(np.linalg.norm(qpos[:, 3:7], axis=-1) - 1.0))) > 1e-3:
            raise ValueError(f"{path}: root quaternion is not unit-norm")
        contact = np.asarray(npz["foot_contact"], dtype=np.float64)
        if np.any((contact < 0.0) | (contact > 1.0)):
            raise ValueError(f"{path}: foot_contact is outside [0,1]")
        for name in ("kpt2gv_pose", "gv2wrd_pose"):
            transforms = np.asarray(npz[name], dtype=np.float64)
            rotations = transforms[..., :3, :3]
            orthogonality = float(np.max(np.abs(np.swapaxes(rotations, -1, -2) @ rotations - np.eye(3))))
            determinant = float(np.max(np.abs(np.linalg.det(rotations) - 1.0)))
            homogeneous = float(np.max(np.abs(transforms[..., 3, :] - np.asarray([0.0, 0.0, 0.0, 1.0]))))
            if max(orthogonality, determinant, homogeneous) > 1e-3:
                raise ValueError(f"{path}: {name} is not a proper homogeneous rigid transform")
        expected_gv = _derived_gv_pose(qpos)
        observed_gv = np.asarray(npz["gv2wrd_pose"], dtype=np.float64)
        position_mm = float(np.max(np.linalg.norm(expected_gv[:, :3, 3] - observed_gv[:, :3, 3], axis=-1))) * 1000
        rotation_deg = float(np.max(_rotation_error_degrees(expected_gv[:, :3, :3], observed_gv[:, :3, :3])))
        if position_mm > 1.0 or rotation_deg > 0.1:
            raise ValueError(f"{path}: gv2wrd_pose is not the heading frame of qpos")
        metadata = _record_metadata(path, npz)
        fingerprint = hashlib.sha256()
        for key in ("qpos", "qvel", "foot_contact"):
            value = np.ascontiguousarray(np.asarray(npz[key]))
            fingerprint.update(key.encode())
            fingerprint.update(str(value.dtype).encode())
            fingerprint.update(np.asarray(value.shape, dtype=np.int64).tobytes())
            fingerprint.update(value.tobytes())
    return {"frames": frames, "metadata": metadata, "motion_fingerprint": fingerprint.hexdigest()}


def _split_for_group(group_id: str, *, seed: int, train_fraction: float, val_fraction: float) -> Split:
    value = int.from_bytes(hashlib.sha256(f"{seed}:{group_id}".encode()).digest()[:8], "big") / float(2**64)
    if value < train_fraction:
        return "train"
    if value < train_fraction + val_fraction:
        return "val"
    return "test"


def load_index(path: str | Path) -> list[IndexRow]:
    rows = [IndexRow.model_validate(row) for row in read_jsonl(path)]
    if not rows:
        raise RuntimeError(f"{path} contains no recordings")
    validate_group_safe_splits(rows)
    return rows


def split_hash(rows: Sequence[IndexRow]) -> str:
    return sha256_json([(row.group_id, row.motion_id, row.split) for row in rows])


def build_index(
    tracked_roots: Mapping[str, str | Path],
    index_path: str | Path,
    data: Mapping[str, Any],
    *,
    source_id_scope: str = "dataset",
) -> int:
    """Index the tracked recordings below each ``{dataset_id: root}`` with a group-safe train/val/test split.

    Every recording needs a ``group_field`` (``data.group_field``) in its sidecar or NPZ; recordings of one group
    share a split. ``motion_id`` defaults to ``<dataset_id>/<path below the root>``. Recordings that duplicate one of an earlier source (same bytes or same motion) are skipped.

    Group ids are global: recordings of different sources that show the same person or take must share one. Subject,
    recording and source ids, which the split check uses to catch leaks, are local to their source by default
    (subject "1" of two sources is two people); ``source_id_scope="global"`` compares them across sources, as
    indexes built before this option did.
    """
    index_path = Path(index_path)
    group_field = str(data.get("group_field", "group_id"))
    if source_id_scope not in ("dataset", "global"):
        raise ValueError("source_id_scope must be 'dataset' or 'global'")
    seen_motion_ids: set[str] = set()
    hash_source: dict[str, str] = {}
    fingerprint_source: dict[str, str] = {}
    duplicates = 0
    rows: list[IndexRow] = []
    for dataset_id, root in tracked_roots.items():
        root = Path(root).expanduser().resolve(strict=True)
        files = [p for p in sorted(root.rglob("*.npz")) if not any(s.startswith(".") for s in p.relative_to(root).parts)]
        for path in files:
            validated = validate_motion_file(path)
            metadata = validated["metadata"]
            if str(metadata.get("dataset_id", dataset_id)).strip() != dataset_id:
                raise ValueError(f"{path}: declared dataset_id differs from its root {dataset_id!r}")
            if not str(metadata.get(group_field, "")).strip():
                raise ValueError(f"{path}: missing split group {group_field!r}")
            motion_id = str(metadata.get("motion_id") or f"{dataset_id}/{path.relative_to(root).with_suffix('').as_posix()}")
            if motion_id in seen_motion_ids:
                raise ValueError(f"duplicate motion_id {motion_id!r}")
            seen_motion_ids.add(motion_id)
            group_id = str(metadata[group_field])
            tracked_hash = sha256_file(path)
            fingerprint = str(validated["motion_fingerprint"])
            if hash_source.get(tracked_hash, dataset_id) != dataset_id or fingerprint_source.get(
                fingerprint, dataset_id
            ) != dataset_id:
                duplicates += 1
                continue
            hash_source.setdefault(tracked_hash, dataset_id)
            fingerprint_source.setdefault(fingerprint, dataset_id)
            subject = str(metadata.get("subject_id", "")).strip()
            recording = str(metadata.get("original_recording_id", "")).strip()
            source = str(metadata.get("source_id", "")).strip()
            augmentation = str(metadata.get("augmentation_family", "")).strip()
            if augmentation and not (recording or source):
                raise ValueError(f"{path}: augmentation_family requires original_recording_id or source_id")
            scope = f"dataset:{dataset_id}/" if source_id_scope == "dataset" else ""
            typed_sources = []
            if subject:
                typed_sources.append(f"{scope}subject:{subject}")
            if recording:
                typed_sources.append(f"{scope}subject:{subject}/recording:{recording}" if subject
                                     else f"{scope}recording:{recording}")
            if source:
                typed_sources.append(f"{scope}source:{source}")
            if augmentation:
                typed_sources.append(f"{scope}recording:{recording or source or group_id}/augmentation:{augmentation}")
            if not typed_sources:
                raise ValueError(f"{path}: a subject_id, original_recording_id or source_id is required")
            rows.append(
                IndexRow(
                    motion_id=motion_id,
                    group_id=group_id,
                    dataset_id=dataset_id,
                    augmentation_family=augmentation or group_id,
                    source_ids=tuple(dict.fromkeys(typed_sources)),
                    tracked_path=path,
                    tracked_sha256=tracked_hash,
                    num_frames=int(validated["frames"]),
                    split=_split_for_group(
                        group_id,
                        seed=int(data["split_seed"]),
                        train_fraction=float(data["train_fraction"]),
                        val_fraction=float(data["val_fraction"]),
                    ),
                )
            )
    if not rows:
        raise RuntimeError("no tracked recordings found below the given roots")
    rows.sort(key=lambda row: row.motion_id)
    validate_group_safe_splits(rows)
    if not any(row.split == "train" for row in rows):
        raise RuntimeError("the split produced no training recordings")
    payload = b"".join(canonical_json_bytes(row.model_dump(mode="json")) + b"\n" for row in rows)
    if index_path.exists() and index_path.read_bytes() != payload:
        raise FileExistsError(f"{index_path} holds a different index; choose another output")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_bytes(payload)
    if duplicates:
        print(f"skipped {duplicates} recordings duplicating another source", flush=True)
    return len(rows)


def verify_index_sources(rows: Sequence[IndexRow]) -> None:
    """Refuse recordings whose bytes changed after indexing."""
    failures = []
    for row in rows:
        if not row.tracked_path.is_file():
            failures.append(f"{row.motion_id}: missing {row.tracked_path}")
        elif sha256_file(row.tracked_path) != row.tracked_sha256:
            failures.append(f"{row.motion_id}: recording changed after indexing")
    if failures:
        raise ValueError("indexed recordings failed verification: " + "; ".join(failures[:20]))


def _load_stats(path: str | Path) -> tuple[dict[str, np.ndarray], Stats, str]:
    """(arrays, sidecar, artifact hash) of a feature-statistics ``stats.npz`` and its ``stats.npz.json``."""
    path = Path(path)
    metadata = Stats.model_validate_json(path.with_suffix(path.suffix + ".json").read_text(encoding="utf-8"))
    shapes = {f"{s}_{k}": (STREAM_DIMS[s],) for s in STREAMS for k in ("mean", "std")}
    shapes.update({f"physical_{name}_rms": (PHYSICAL_DERIVATIVE_DIM,) for name in DERIVATIVE_RMS})
    shapes.update(physical_spectral_rms=(112,), physical_high_frequency_reference_rms=())
    arrays: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as archive:
        for key, shape in shapes.items():
            if key not in archive.files:
                raise ValueError(f"{path}: missing {key}")
            value = np.asarray(archive[key], dtype=np.float32)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"{path}: {key} must be finite with shape {shape}")
            if not key.endswith("_mean") and np.any(value <= 0):
                raise ValueError(f"{path}: {key} must be strictly positive")
            arrays[key] = value
    return arrays, metadata, stats_artifact_hash(path)


def stats_artifact_hash(path: str | Path) -> str:
    path = Path(path)
    return sha256_json({"payload": sha256_file(path), "metadata": sha256_file(path.with_suffix(path.suffix + ".json"))})


def normalize_streams(streams: Mapping[str, np.ndarray], stats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    output = {}
    for stream in STREAMS:
        value = np.asarray(streams[stream], dtype=np.float32)
        if stream == "contact":
            output[stream] = value
        else:
            output[stream] = (value - np.asarray(stats[f"{stream}_mean"], dtype=np.float32)) / np.asarray(
                stats[f"{stream}_std"], dtype=np.float32
            )
    return output


def family_time_sampling_weights(rows: Sequence[IndexRow]) -> list[float]:
    """Per-recording sampling mass: each augmentation family weighs its longest duration, shared by its variants,
    and every source (``dataset_id``) receives the same total mass."""
    members: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        members.setdefault(row.augmentation_family or row.group_id, []).append(index)
    weights = np.zeros(len(rows), dtype=np.float64)
    for indices in members.values():
        weights[indices] = float(max(rows[i].num_frames for i in indices)) / float(len(indices))
    datasets: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        datasets.setdefault(row.dataset_id, []).append(index)
    for indices in datasets.values():
        weights[indices] /= float(weights[indices].sum())
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise RuntimeError("family-time sampling produced invalid weights")
    return weights.tolist()


def _combine_batch_moments(
    count: float, mean: np.ndarray, second_moment: np.ndarray, values: np.ndarray, weight: float = 1.0
) -> tuple[float, np.ndarray, np.ndarray]:
    batch_count = len(values) * weight
    if batch_count <= 0:
        return count, mean, second_moment
    batch_mean = values.mean(axis=0, dtype=np.float64)
    batch_variance = values.var(axis=0, dtype=np.float64)
    if count == 0:
        return batch_count, batch_mean, batch_variance * batch_count
    combined_count = count + batch_count
    delta = batch_mean - mean
    combined_mean = mean + delta * (batch_count / combined_count)
    combined_second_moment = (
        second_moment + batch_variance * batch_count + delta * delta * (count * batch_count / combined_count)
    )
    return combined_count, combined_mean, combined_second_moment


def compute_stats(index_path: str | Path, robot_xml: str | Path, stats_path: str | Path) -> None:
    """Feature normalization of the training split, weighted like training samples it (source-balanced families).

    Writes per-stream means/stds, physical-derivative RMS scales (velocity/acceleration/jerk over 1/2/4-frame
    horizons), the spectral state scales and the high-frequency activity reference.
    """
    index_path, stats_path = Path(index_path), Path(stats_path)
    rows = load_index(index_path)
    training_rows = [row for row in rows if row.split == "train"]
    frame_coverage = sum(row.num_frames for row in training_rows)
    kinematics = G1ForwardKinematics.from_xml(robot_xml).eval()
    moment_counts = {stream: 0.0 for stream in STREAMS}
    moment_means = {stream: np.zeros(STREAM_DIMS[stream], dtype=np.float64) for stream in STREAMS}
    moment_m2 = {stream: np.zeros(STREAM_DIMS[stream], dtype=np.float64) for stream in STREAMS}
    derivative_names = DERIVATIVE_RMS[:9]
    derivative_sums = {name: np.zeros(PHYSICAL_DERIVATIVE_DIM, dtype=np.float64) for name in derivative_names}
    derivative_counts = {name: 0.0 for name in derivative_sums}
    spectral_power_sum = np.zeros(112, dtype=np.float64)
    spectral_mass = 0.0
    sampling_weights = np.asarray(family_time_sampling_weights(training_rows), dtype=np.float64)
    sampling_weights *= frame_coverage / sampling_weights.sum()
    for row, sampling_mass in zip(training_rows, sampling_weights, strict=True):
        frame_weight = float(sampling_mass) / row.num_frames
        if sha256_file(row.tracked_path) != row.tracked_sha256:
            raise ValueError(f"{row.tracked_path}: recording changed after indexing")
        with np.load(row.tracked_path, allow_pickle=False) as npz:
            streams, _ = pack_motion_streams(npz, 0, row.num_frames)
        for stream in STREAMS:
            moment_counts[stream], moment_means[stream], moment_m2[stream] = _combine_batch_moments(
                moment_counts[stream], moment_means[stream], moment_m2[stream], streams[stream], weight=frame_weight
            )
        tensor_streams = {
            stream: torch.from_numpy(np.asarray(value, dtype=np.float32)).unsqueeze(0) for stream, value in streams.items()
        }
        with torch.no_grad():
            components = _physical_components(tensor_streams, 50.0, kinematics)
            position, rotation, joints, keypoints = (value[0].numpy() for value in components)
            spectral_state = np.concatenate(
                (position, rotation.reshape(-1, 9), np.sin(joints), np.cos(joints), keypoints.reshape(-1, 42)),
                axis=-1,
            )
            if row.num_frames >= 4:
                spectral_power_sum += high_frequency_power_by_dimension(spectral_state) * float(sampling_mass)
                spectral_mass += float(sampling_mass)
            for order, name in enumerate(("velocity", "acceleration", "jerk"), start=1):
                for horizon in (1, 2, 4):
                    key = f"{name}_h{horizon}"
                    derivative = physical_derivative_features(
                        tensor_streams, order=order, horizon=horizon, frequency=50.0, components=components
                    )[0].numpy()
                    if len(derivative):
                        derivative_sums[key] += np.square(derivative, dtype=np.float64).sum(axis=0) * frame_weight
                        derivative_counts[key] += len(derivative) * frame_weight
    arrays: dict[str, np.ndarray] = {}
    for stream in STREAMS:
        arrays[f"{stream}_mean"] = moment_means[stream].astype(np.float32)
        arrays[f"{stream}_std"] = np.maximum(
            np.sqrt(moment_m2[stream] / moment_counts[stream]).astype(np.float32), 1e-6
        )
    for name in derivative_names:
        if derivative_counts[name] <= 0:
            raise RuntimeError(f"no valid frames available for {name} derivative statistics")
        rms = np.sqrt(derivative_sums[name] / derivative_counts[name]).astype(np.float32)
        # Vector quantities (root position/rotation, keypoint positions) share one scale per 3-vector.
        for begin in (0, 3, *range(35, 77, 3)):
            rms[begin : begin + 3] = np.sqrt(np.mean(np.square(rms[begin : begin + 3])))
        arrays[f"physical_{name}_rms"] = np.maximum(rms, 1e-4)
    for name in ("velocity", "acceleration", "jerk"):
        arrays[f"physical_{name}_rms"] = arrays[f"physical_{name}_h1_rms"]
    spectral_scale = np.ones(112, np.float32)
    spectral_scale[:2] = np.maximum(arrays["physical_velocity_rms"][:2] * 3.2, 0.03)
    spectral_scale[2] = max(float(arrays["root_std"][2]), 0.03)
    joint_std = np.concatenate((arrays["lower_std"][:12], arrays["upper_std"][:17]))
    spectral_scale[12:70] = np.tile(np.maximum(joint_std, 0.03), 2)
    spectral_scale[70:] = max(float(spectral_scale[:3].mean()), 0.03)
    arrays["physical_spectral_rms"] = spectral_scale
    if spectral_mass <= 0:
        raise ValueError("no training recording is long enough for high-frequency statistics")
    reference = np.sqrt(np.mean(spectral_power_sum / spectral_mass / np.square(spectral_scale, dtype=np.float64)))
    arrays["physical_high_frequency_reference_rms"] = np.asarray(np.float32(max(float(reference), 1e-8)))
    atomic_savez(stats_path, arrays)
    metadata = Stats(index_hash=sha256_file(index_path), split_hash=split_hash(rows))
    atomic_write_json(stats_path.with_suffix(stats_path.suffix + ".json"), metadata.model_dump(mode="json"))


class TrackedCorpus:
    """The recordings of one split with their feature statistics; materializes normalized training windows."""

    window_frames = 160

    def __init__(self, index_path: str | Path, stats_path: str | Path, *, split: str = "train") -> None:
        rows = load_index(index_path)
        self.split_hash = split_hash(rows)
        self.rows = [row for row in rows if row.split == split]
        if not self.rows:
            raise RuntimeError(f"no {split} rows in {index_path}")
        self.stats, self.stats_metadata, self.stats_hash = _load_stats(stats_path)
        if self.stats_metadata.index_hash != sha256_file(index_path) or self.stats_metadata.split_hash != self.split_hash:
            raise ValueError("feature statistics were computed from a different index")
        self._cached_path: Path | None = None
        self._cached_arrays: dict[str, np.ndarray] | None = None

    def load_motion_arrays(self, row: IndexRow) -> dict[str, np.ndarray]:
        """One recording's arrays, cached for the next window of the same recording."""
        path = Path(row.tracked_path)
        if self._cached_path != path or self._cached_arrays is None:
            with np.load(path, allow_pickle=False) as archive:
                self._cached_arrays = {key: np.asarray(archive[key]) for key in (*REQUIRED_KEYS, "frequency")}
            self._cached_path = path
        return self._cached_arrays

    @staticmethod
    def stack_windows(windows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "streams": {stream: torch.stack([w["streams"][stream] for w in windows], dim=0) for stream in STREAMS},
            "valid_mask": torch.stack([w["valid_mask"] for w in windows], dim=0),
            "anchor": torch.stack([w["anchor"] for w in windows], dim=0),
            "start": torch.as_tensor([w["start"] for w in windows], dtype=torch.long),
        }

    def materialize_window(
        self, npz: Mapping[str, np.ndarray], *, row: IndexRow, start: int, stop: int | None = None
    ) -> dict[str, Any]:
        end = row.num_frames if stop is None else min(row.num_frames, stop)
        valid_frames = min(self.window_frames, end - start)
        if valid_frames <= 0:
            raise RuntimeError(f"{row.motion_id}: window at {start} contains no frames")
        real_streams, anchor = pack_motion_streams(npz, start, valid_frames)
        real_streams = normalize_streams(real_streams, self.stats)
        streams = {stream: np.zeros((self.window_frames, STREAM_DIMS[stream]), dtype=np.float32) for stream in STREAMS}
        for stream in STREAMS:
            streams[stream][:valid_frames] = real_streams[stream]
        return {
            "streams": {stream: torch.from_numpy(value) for stream, value in streams.items()},
            "valid_mask": torch.arange(self.window_frames) < valid_frames,
            "anchor": torch.from_numpy(anchor.as_array()),
            "start": int(start),
        }


def complete_window_starts(frames: int, *, window_frames: int = 160, hop_frames: int = 80) -> list[int]:
    """Stride-aligned window starts covering every frame (the last window may be padded)."""
    if frames <= 0:
        raise ValueError("frames must be positive")
    if frames <= window_frames:
        return [0]
    last = math.ceil((frames - window_frames) / hop_frames) * hop_frames
    return list(range(0, last + 1, hop_frames))


def _padded_stream_window(
    streams: Mapping[str, np.ndarray], start: int, window_frames: int
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    frames = len(streams["root"])
    indices = np.arange(window_frames) + start
    mask = (indices >= 0) & (indices < frames)
    output: dict[str, np.ndarray] = {}
    for stream in STREAMS:
        value = np.zeros((window_frames, streams[stream].shape[-1]), dtype=np.float32)
        value[mask] = streams[stream][indices[mask]]
        output[stream] = value
    return output, mask


@torch.no_grad()
def encode_recording(codec: MotionCodec, streams: Mapping[str, np.ndarray], *, device: torch.device) -> TokenBatch:
    """Codes of one normalized recording: 160-frame cores with 72-frame context on each side, every token taken
    from the window it is most central in."""
    frames = int(len(streams["root"]))
    token_length = math.ceil(frames / codec.temporal_stride)
    selected: dict[str, torch.Tensor] = {}
    best_score = torch.full((token_length,), -1, device=device, dtype=torch.long)
    for start in complete_window_starts(frames):
        window, frame_mask_np = _padded_stream_window(streams, start - 72, 304)
        tensor_streams = {stream: torch.from_numpy(value).unsqueeze(0).to(device) for stream, value in window.items()}
        tokens = codec.encode_context(tensor_streams, torch.from_numpy(frame_mask_np).unsqueeze(0).to(device))
        local_count = int(tokens.lengths[0])
        if not selected:
            selected = {
                stream: torch.zeros((token_length, *tokens.codes[stream].shape[2:4]), dtype=torch.long, device=device)
                for stream in STREAMS
            }
        global_start = start // codec.temporal_stride
        for local_index in range(local_count):
            global_index = global_start + local_index
            if global_index >= token_length or not bool(tokens.valid_mask[0, local_index]):
                continue
            score = min(local_index, local_count - 1 - local_index)
            if score > int(best_score[global_index]):
                best_score[global_index] = score
                for stream in STREAMS:
                    selected[stream][global_index] = tokens.codes[stream][0, local_index]
    if bool((best_score < 0).any()):
        raise RuntimeError("windowed encoding left token positions uncovered")
    return TokenBatch(
        codes={stream: value.unsqueeze(0) for stream, value in selected.items()},
        lengths=torch.tensor([token_length], dtype=torch.long, device=device),
        frame_lengths=torch.tensor([frames], dtype=torch.long, device=device),
        schema_version=codec.schema_version,
        codec_hash=codec.codec_hash,
        valid_mask=torch.ones((1, token_length), dtype=torch.bool, device=device),
        target_length=frames,
    )


def diagnostic_boundaries(frames: int) -> np.ndarray:
    """Frames where decoded motion can be discontinuous: window blends, token-owner changes and the last frame."""
    starts = complete_window_starts(frames)
    count = math.ceil(frames / 4)
    owners = np.zeros(count, dtype=np.int32)
    scores = np.full(count, -1, dtype=np.int32)
    for start in starts:
        local_count = min(40, count - start // 4)
        for local in range(local_count):
            index = start // 4 + local
            score = min(local, local_count - 1 - local)
            if score > scores[index]:
                scores[index], owners[index] = score, start
    transitions = 4 * (np.flatnonzero(np.diff(owners)) + 1)
    blend = [value for start in starts[1:] for value in (start, min(frames - 1, start + 80))]
    return np.asarray(sorted(set([*blend, *transitions, frames - 1])), dtype=np.int32)


@torch.no_grad()
def _decode_context_recording(codec: MotionCodec, tokens: TokenBatch, device: torch.device) -> dict[str, torch.Tensor]:
    """Normalized features of one recording: 160-frame cores decoded with their context halo, blended."""
    from alv.tokenizer.context import blend_feature_windows

    if tokens.batch_size != 1 or tokens.codec_hash != codec.codec_hash or tokens.schema_version != codec.schema_version:
        raise ValueError("recording token identity mismatch")
    frames, token_length = int(tokens.frame_lengths[0]), int(tokens.lengths[0])
    if token_length != math.ceil(frames / 4):
        raise ValueError("recording token/frame lengths disagree")
    starts = complete_window_starts(frames)
    halo = codec.decoder_context_frames
    tile_frames = 160 + 2 * halo
    tile_tokens = tile_frames // 4
    cores: dict[str, list[torch.Tensor]] = {name: [] for name in STREAMS}
    masks = []
    codes = {name: value.to(device) for name, value in tokens.codes.items()}
    for start in starts:
        positions = (start - halo) // 4 + torch.arange(tile_tokens, device=device)
        latent_mask = ((positions >= 0) & (positions < token_length))[None]
        indices = positions.clamp(0, token_length - 1)
        code_tile = {name: value[:, indices] for name, value in codes.items()}
        frame_positions = start - halo + torch.arange(tile_frames, device=device)
        frame_mask = ((frame_positions >= 0) & (frame_positions < frames))[None]
        decoded = codec.decode_latents(
            codec.codes_to_latents(code_tile, latent_mask),
            target_length=tile_frames,
            valid_mask=latent_mask,
            frame_mask=frame_mask,
        )
        for name in STREAMS:
            cores[name].append(decoded[name][:, halo : halo + 160].float().cpu())
        masks.append(frame_mask[:, halo : halo + 160].cpu())
    blended, _ = blend_feature_windows(
        {name: torch.stack(values, dim=1) for name, values in cores.items()},
        torch.tensor([starts]),
        torch.stack(masks, dim=1),
        length=frames,
    )
    return blended


@torch.no_grad()
def decode_recording_physical(
    codec: MotionCodec, tokens: TokenBatch, anchor: Any, *, device: torch.device
) -> dict[str, np.ndarray]:
    """Motion of one recording from its tokens: blend, denormalize, then joint angles -> FK-consistent arrays."""
    blended = {k: v.to(device) for k, v in _decode_context_recording(codec, tokens, device).items()}
    native = codec.denormalize_features(blended)
    frames = int(tokens.frame_lengths[0])
    anchor_value = anchor.as_array() if hasattr(anchor, "as_array") else anchor
    arrays = motion_arrays_from_features(
        native,
        valid_mask=torch.ones(1, frames, dtype=torch.bool, device=device),
        anchor=torch.as_tensor(anchor_value, device=device).reshape(1, 3),
        contact_kind="logits",
        kinematics=codec.kinematics,
    )
    fields = {
        name: getattr(arrays, name)[0].cpu().numpy()
        for name in ("qpos", "qvel", "kpt2gv_pose", "kpt_cvel_in_gv", "gv_vel", "gv2wrd_pose", "foot_contact", "valid_mask")
    }
    fields["foot_contact_logits"] = arrays.foot_contact_logits[0].cpu().numpy()
    fields["foot_contact_prob"] = arrays.foot_contact_probability[0].cpu().numpy()
    return fields
