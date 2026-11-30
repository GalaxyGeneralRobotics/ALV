"""Representation contract of the language stage: codec latent layout, robot state format and generation geometry.

``contract()`` is stored in every checkpoint and compared on load. The codec itself is identified by the content of
its codebooks (``codebook_digest``), which the normalization statistics record and the codec bridge checks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

STREAMS = ("root", "lower", "upper", "contact")
# levels, heads, codebook size, concatenated latent dimension
LAYOUT = {"root": (2, 4, 512, 64), "lower": (4, 6, 1024, 96),
          "upper": (4, 8, 1024, 128), "contact": (1, 1, 64, 16)}
STREAM_WIDTHS = tuple(LAYOUT[s][3] for s in STREAMS)
STATE_OFFSETS = (-13, -9, -5, -1)
FPS, STRIDE = 50, 4

# Generation geometry. HORIZON/PREFIX are the execution chunk: 40 steps (3.2 s) with a 12-step committed prefix.
# Training also covers whole caption segments of up to 128 steps (``WindowConfig.max_horizon``).
HORIZON, PREFIX = 40, 12

JOINT_ORDER = tuple(f"{side}_{joint}_joint" for side in ("left", "right")
                    for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")) + (
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint") + tuple(
    f"{side}_{joint}_joint" for side in ("left", "right") for joint in (
        "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"))


def sha256(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def codebook_digest(tables) -> str:
    """Content identity of the codec's RVQ codebooks ``{stream: [levels, heads, size, dim]}`` (float32 values)."""
    h = hashlib.sha256()
    for s in STREAMS:
        value = np.ascontiguousarray(np.asarray(tables[s], np.float32))
        h.update(f"{s}:{value.shape}".encode())
        h.update(value.tobytes())
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value) -> None:
    """Atomically replace ``path``; readers never observe a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def contract() -> dict:
    return {"streams": LAYOUT, "fps": FPS, "stride": STRIDE, "state_offsets": STATE_OFFSETS,
            "joint_order": JOINT_ORDER, "quaternion": "wxyz, root to world before heading reanchoring",
            "state": "root_xyz, root_wxyz, 29_joint_q, root_linear_world, root_angular_world, 29_joint_dq; "
                     "expressed in last-observation xy/yaw frame",
            "normalization": "train-only mean/std; codec normalization unchanged"}
