"""Causal full-joint state; all coordinate conversions are explicit."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from alv.la.contract import STATE_OFFSETS


def history(qpos, qvel, target_frame, *, angular_frame="world"):
    """State history ``[4, 71]`` before ``target_frame``, its availability mask and the anchor [x, y, yaw].

    Tracked recordings store world-frame linear and angular root velocity (``angular_frame='world'``); raw
    MuJoCo qvel has body-frame angular velocity (``'body'``). Missing observations are masked.
    """
    if qpos.shape != (len(qvel), 36) or qvel.shape[1:] != (35,):
        raise ValueError("expected qpos[N,36] and qvel[N,35]")
    if angular_frame not in ("body", "world"):
        raise ValueError("angular_frame must be body or world")
    indices = int(target_frame) + np.asarray(STATE_OFFSETS)
    mask = (indices >= 0) & (indices < len(qpos)) & (indices < target_frame)
    out = np.zeros((4, 71), np.float32)
    if not mask.any():
        return out, mask, np.zeros(3, np.float32)
    pose = np.asarray(qpos[indices[mask]], np.float64).copy()
    vel = np.asarray(qvel[indices[mask]], np.float64).copy()
    if not np.isfinite(pose).all() or not np.isfinite(vel).all():
        raise ValueError("nonfinite observed state")
    rot = Rotation.from_quat(pose[:, [4, 5, 6, 3]])
    matrices = rot.as_matrix()
    yaw = np.arctan2(matrices[-1, 1, 0], matrices[-1, 0, 0])
    anchor = np.array([pose[-1, 0], pose[-1, 1], yaw], np.float32)
    inv = Rotation.from_euler("z", -yaw)
    pose[:, :2] -= anchor[:2]
    pose[:, :3] = inv.apply(pose[:, :3])
    quat = (inv * rot).as_quat(canonical=True)
    pose[:, 3:7] = quat[:, [3, 0, 1, 2]]
    vel[:, :3] = inv.apply(vel[:, :3])
    angular = rot.apply(vel[:, 3:6]) if angular_frame == "body" else vel[:, 3:6]
    vel[:, 3:6] = inv.apply(angular)
    out[mask] = np.concatenate((pose, vel), axis=-1)
    return out, mask, anchor


def history_batch(qpos, qvel, target_frames, *, angular_frame="world"):
    """``history`` at many target frames at once: states ``[F, 4, 71]`` and availability ``[F, 4]``."""
    if qpos.shape != (len(qvel), 36) or qvel.shape[1:] != (35,):
        raise ValueError("expected qpos[N,36] and qvel[N,35]")
    if angular_frame not in ("body", "world"):
        raise ValueError("angular_frame must be body or world")
    frames = np.asarray(target_frames, np.int64).reshape(-1)
    indices = frames[:, None] + np.asarray(STATE_OFFSETS)[None]
    mask = (indices >= 0) & (indices < len(qpos)) & (indices < frames[:, None])
    out = np.zeros((len(frames), 4, 71), np.float32)
    f, k = np.nonzero(mask)  # observed rows, ordered by frame then history slot
    if not len(f):
        return out, mask
    pose = np.asarray(qpos, np.float64)[indices[f, k]]
    vel = np.asarray(qvel, np.float64)[indices[f, k]]
    if not np.isfinite(pose).all() or not np.isfinite(vel).all():
        raise ValueError("nonfinite observed state")
    rot = Rotation.from_quat(pose[:, [4, 5, 6, 3]])
    matrices = rot.as_matrix()
    last = (np.cumsum(mask.sum(1)) - 1)[f]  # each row's anchor: the last observed row of its frame
    yaw = np.arctan2(matrices[last, 1, 0], matrices[last, 0, 0])
    anchor = pose[last, :2].astype(np.float32)  # as in history(), the anchor is float32
    inv = Rotation.from_euler("z", -yaw[:, None])  # one angle per row: shape [V, 1]
    pose[:, :2] -= anchor
    pose[:, :3] = inv.apply(pose[:, :3])
    quat = (inv * rot).as_quat(canonical=True)
    pose[:, 3:7] = quat[:, [3, 0, 1, 2]]
    vel[:, :3] = inv.apply(vel[:, :3])
    angular = rot.apply(vel[:, 3:6]) if angular_frame == "body" else vel[:, 3:6]
    vel[:, 3:6] = inv.apply(angular)
    out[f, k] = np.concatenate((pose, vel), axis=-1)
    return out, mask
