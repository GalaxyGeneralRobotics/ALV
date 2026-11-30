from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from alv.tokenizer.constants import KPT_LOWER, KPT_UPPER, LOWER_JOINTS, UPPER_JOINTS
from alv.tokenizer.geometry import project_rotation_6d_numpy

ROOT_SCHEMA = "robot_root"
ROOT_DIM = 11
LOWER_DIM = 129
UPPER_DIM = 139
CONTACT_DIM = 2


def is_supported_root_schema(value: object) -> bool:
    return str(value) == ROOT_SCHEMA


@dataclass(frozen=True)
class RootAnchor:
    """World placement of a recording's first frame, stored outside the token sequence."""

    x: float
    y: float
    yaw: float

    def __post_init__(self) -> None:
        values = np.asarray((self.x, self.y, self.yaw), dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("root anchor values must be finite")

    def as_array(self) -> np.ndarray:
        return np.asarray((self.x, self.y, self.yaw), dtype=np.float32)

    def as_dict(self) -> dict[str, float]:
        return {"x": float(self.x), "y": float(self.y), "yaw": float(self.yaw)}


def wrap_angle(x: np.ndarray | float) -> np.ndarray:
    value = np.asarray(x)
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"quaternion must use wxyz shape [...,4], got {q.shape}")
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(~np.isfinite(norm)) or np.any(norm < 1e-8):
        raise ValueError("quaternions must be finite and non-zero")
    w, x, y, z = np.moveaxis(q / norm, -1, 0)
    return np.stack(
        (
            np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), axis=-1),
            np.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), axis=-1),
            np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), axis=-1),
        ),
        axis=-2,
    )


def matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix)
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"rotation matrices must have shape [...,3,3], got {matrix.shape}")
    return np.concatenate((matrix[..., :, 0], matrix[..., :, 1]), axis=-1)


def rotation_6d_to_matrix(value: np.ndarray) -> np.ndarray:
    return project_rotation_6d_numpy(value)


def _yaw_matrix(yaw: np.ndarray) -> np.ndarray:
    yaw = np.asarray(yaw, dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    zeros, ones = np.zeros_like(c), np.ones_like(c)
    return np.stack(
        (
            np.stack((c, -s, zeros), axis=-1),
            np.stack((s, c, zeros), axis=-1),
            np.stack((zeros, zeros, ones), axis=-1),
        ),
        axis=-2,
    )


def remove_yaw_from_rotation_matrix(matrix: np.ndarray) -> np.ndarray:
    """Project a rotation onto the yaw-free tilt convention of ``robot_root``.

    A decoded tilt can contain a heading component, which would otherwise alter the integrated yaw.
    """

    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"rotation matrix must end in [3,3], got {matrix.shape}")
    residual_yaw = np.arctan2(matrix[..., 1, 0], matrix[..., 0, 0])
    return np.matmul(_yaw_matrix(-residual_yaw), matrix)


def _validate_mask(valid_mask: np.ndarray | None, length: int) -> tuple[np.ndarray, int]:
    mask = np.ones((length,), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if mask.shape != (length,):
        raise ValueError(f"valid_mask must have shape ({length},), got {mask.shape}")
    if not np.any(mask):
        raise ValueError("at least one frame must be valid")
    valid_count = int(mask.sum())
    if not np.all(mask[:valid_count]) or np.any(mask[valid_count:]):
        raise ValueError("valid_mask must describe one contiguous valid prefix")
    return mask, valid_count


def pack_robot_root(
    qpos: np.ndarray,
    frequency: float = 50.0,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, RootAnchor]:
    """Pack root qpos into the 11-D anchor-relative root feature.

    Planar velocity at frame ``t`` is expressed in frame ``t`` heading coordinates.
    Frame zero carries neutral velocity/yaw-delta values because its world placement
    is represented by ``RootAnchor``.
    """

    qpos = np.asarray(qpos, dtype=np.float64)
    if qpos.ndim != 2 or qpos.shape[1] < 7:
        raise ValueError(f"qpos must have shape [T,>=7], got {qpos.shape}")
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("frequency must be finite and positive")
    if not np.all(np.isfinite(qpos[:, :7])):
        raise ValueError("root qpos contains NaN or Inf")
    mask, n = _validate_mask(valid_mask, len(qpos))
    rotations = quat_to_matrix(qpos[:n, 3:7])
    yaw = np.unwrap(np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0]))
    anchor = RootAnchor(float(qpos[0, 0]), float(qpos[0, 1]), float(wrap_angle(yaw[0])))

    features = np.zeros((len(qpos), ROOT_DIM), dtype=np.float32)
    features[0, 4] = 1.0
    if n > 1:
        delta_yaw = wrap_angle(np.diff(yaw))
        features[1:n, 3] = np.sin(delta_yaw)
        features[1:n, 4] = np.cos(delta_yaw)
        world_delta = qpos[1:n, :2] - qpos[: n - 1, :2]
        c, s = np.cos(yaw[1:n]), np.sin(yaw[1:n])
        features[1:n, 0] = (c * world_delta[:, 0] + s * world_delta[:, 1]) * frequency
        features[1:n, 1] = (-s * world_delta[:, 0] + c * world_delta[:, 1]) * frequency
    features[:n, 2] = qpos[:n, 2]
    yaw_removed_tilt = np.einsum("tij,tjk->tik", np.swapaxes(_yaw_matrix(yaw), -1, -2), rotations)
    features[:n, 5:11] = matrix_to_rotation_6d(yaw_removed_tilt).astype(np.float32)
    features[~mask] = 0.0
    return features, anchor


def _frequency_from_npz(npz: Mapping[str, np.ndarray]) -> float:
    if "frequency" not in npz:
        raise ValueError("robot_root input must declare frequency explicitly")
    frequency = float(np.asarray(npz["frequency"]).reshape(-1)[0])
    if not np.isclose(frequency, 50.0, rtol=0.0, atol=1e-6):
        raise ValueError(f"robot_root requires 50 Hz input, got {frequency}")
    return frequency


def _pack_body(
    qpos: np.ndarray,
    qvel: np.ndarray,
    keypoint_pose: np.ndarray,
    keypoint_velocity: np.ndarray,
    joints: list[int],
    keypoints: list[int],
) -> np.ndarray:
    joints_array = np.asarray(joints, dtype=np.int64)
    keypoints_array = np.asarray(keypoints, dtype=np.int64)
    length = len(qpos)
    # ``array[:, advanced_index, ...]`` can move the advanced axis ahead of
    # the frame axis under NumPy's mixed-indexing rules. Explicit ``take``
    # preserves [T,K,...], making features invariant to cropping/window length.
    keypoint_positions = np.take(keypoint_pose[..., :3, 3], keypoints_array, axis=1)
    keypoint_rotations = np.take(keypoint_pose[..., :3, :3], keypoints_array, axis=1)
    selected_keypoint_velocity = np.take(keypoint_velocity, keypoints_array, axis=1)
    return np.concatenate(
        (
            qpos[:, 7 + joints_array],
            qvel[:, 6 + joints_array],
            keypoint_positions.reshape(length, -1),
            matrix_to_rotation_6d(keypoint_rotations).reshape(length, -1),
            selected_keypoint_velocity.reshape(length, -1),
        ),
        axis=-1,
    ).astype(np.float32)


def pack_motion_streams(
    npz: Mapping[str, np.ndarray],
    start: int,
    length: int,
    valid_mask: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], RootAnchor]:
    """Pack a tracked recording into root/lower/upper/contact streams."""

    required = ("qpos", "qvel", "kpt2gv_pose", "kpt_cvel_in_gv", "foot_contact")
    missing = [key for key in required if key not in npz]
    if missing:
        raise KeyError(f"motion record is missing keys {missing}")
    if start < 0 or length <= 0:
        raise ValueError("start must be non-negative and length must be positive")
    end = start + length
    qpos = np.asarray(npz["qpos"][start:end], dtype=np.float32)
    qvel = np.asarray(npz["qvel"][start:end], dtype=np.float32)
    keypoint_pose = np.asarray(npz["kpt2gv_pose"][start:end], dtype=np.float32)
    keypoint_velocity = np.asarray(npz["kpt_cvel_in_gv"][start:end], dtype=np.float32)
    contact = np.asarray(npz["foot_contact"][start:end], dtype=np.float32)
    expected_shapes = {
        "qpos": (length, 36),
        "qvel": (length, 35),
        "kpt2gv_pose": (length, 14, 4, 4),
        "kpt_cvel_in_gv": (length, 14, 6),
        "foot_contact": (length, 2),
    }
    values = {
        "qpos": qpos,
        "qvel": qvel,
        "kpt2gv_pose": keypoint_pose,
        "kpt_cvel_in_gv": keypoint_velocity,
        "foot_contact": contact,
    }
    for name, expected in expected_shapes.items():
        if values[name].shape != expected:
            raise ValueError(f"{name} slice must have shape {expected}, got {values[name].shape}")
        if not np.all(np.isfinite(values[name])):
            raise ValueError(f"{name} contains NaN or Inf")
    if np.any((contact < 0.0) | (contact > 1.0)):
        raise ValueError("input foot_contact must contain probabilities/labels in [0,1]")
    mask, _ = _validate_mask(valid_mask, length)
    frequency = _frequency_from_npz(npz)
    root, anchor = pack_robot_root(
        qpos,
        frequency=frequency,
        valid_mask=mask,
    )
    if start > 0:
        context_qpos = np.asarray(npz["qpos"][start - 1 : end], dtype=np.float32)
        if context_qpos.shape != (length + 1, 36):
            raise ValueError("root boundary context is missing from the source record")
        context_mask = np.concatenate((np.ones(1, dtype=bool), mask))
        contextual_root, _ = pack_robot_root(
            context_qpos,
            frequency=frequency,
            valid_mask=context_mask,
        )
        # Keep the crop anchor at its first frame, but retain the same incoming
        # velocity/yaw increment seen when the complete recording is packed.
        root = contextual_root[1:]
    lower = _pack_body(qpos, qvel, keypoint_pose, keypoint_velocity, LOWER_JOINTS, KPT_LOWER)
    upper = _pack_body(qpos, qvel, keypoint_pose, keypoint_velocity, UPPER_JOINTS, KPT_UPPER)
    for stream in (lower, upper, contact):
        stream[~mask] = 0.0
    return {
        "root": root,
        "lower": lower,
        "upper": upper,
        "contact": contact.astype(np.float32, copy=True),
    }, anchor


