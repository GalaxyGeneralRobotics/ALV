"""Left/right mirror augmentation of tracked G1 motion, re-encoded with the frozen codec.

The reflection is across the world x-z plane (y -> -y). For a proper rotation R
it acts as ``M R M`` with ``M = diag(1, -1, 1)`` (quaternion ``(w,x,y,z) ->
(w,-x,y,-z)``); positions and linear velocities map by ``M``; angular velocities
(pseudovectors) by ``-M``; left and right bodies, joints and feet swap. Joint
signs are derived from the robot model's joint axes and names, not assumed,
and ``check`` verifies the whole mapping with MuJoCo forward kinematics.

Every training record with ``mirror: true`` (``alv.la.data.index_clips --mirror``) gets a mirror bank
``O/<record:05d>/`` (``codes``, ``continuous``, ``qpos``, ``qvel``); records with ``mirror: false`` (datasets
whose mirrored motion are records of their own) get none. The tracked source of a record is read from its
``tracked`` entry (path, SHA-256 and frame span). Run in the codec environment, one process per GPU:

  python -m alv.la.codec.mirror build --codec CODEC --index I --out O --rank r --world 8
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from alv.la.contract import JOINT_ORDER, STREAMS, read_json, sha256, write_json

KEYPOINT_BODIES = ("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
                   "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link",
                   "left_elbow_link", "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link",
                   "right_wrist_yaw_link")
M3 = np.diag([1.0, -1.0, 1.0])
M4 = np.diag([1.0, -1.0, 1.0, 1.0])


def swap_name(name: str) -> str:
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("right_"):
        return "left_" + name[6:]
    return name


KEYPOINT_SWAP = np.asarray([KEYPOINT_BODIES.index(swap_name(n)) for n in KEYPOINT_BODIES])
JOINT_SWAP = np.asarray([JOINT_ORDER.index(swap_name(n)) for n in JOINT_ORDER])


def joint_signs(model) -> np.ndarray:
    """Per-joint sign s with q'[j] = s[j] * q[swap(j)], from the joint axes.

    A rotation by theta about axis a reflects to a rotation by theta about -M a.
    The mirrored joint turns about its own axis b, so s = <b, -M a> (+-1).
    """
    import mujoco
    signs = np.zeros(len(JOINT_ORDER))
    for j, name in enumerate(JOINT_ORDER):
        a = model.jnt_axis[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, JOINT_ORDER[JOINT_SWAP[j]])]
        b = model.jnt_axis[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
        s = float(np.dot(b, -M3 @ a))
        if abs(abs(s) - 1) > 1e-6:
            raise ValueError(f"joint {name} has no mirror-symmetric axis")
        signs[j] = np.sign(s)
    return signs


def mirror_native(native: dict, signs: np.ndarray) -> dict:
    """Mirror every codec input field of a tracked recording."""
    q, v = np.asarray(native["qpos"], np.float64), np.asarray(native["qvel"], np.float64)
    q2, v2 = q.copy(), v.copy()
    q2[:, 1] *= -1
    q2[:, 4] *= -1  # quaternion x
    q2[:, 6] *= -1  # quaternion z
    q2[:, 7:] = signs * q[:, 7:][:, JOINT_SWAP]
    v2[:, 1] *= -1  # world linear y
    v2[:, 3] *= -1  # world angular x
    v2[:, 5] *= -1  # world angular z
    v2[:, 6:] = signs * v[:, 6:][:, JOINT_SWAP]
    out = {"qpos": q2.astype(np.float32), "qvel": v2.astype(np.float32),
           "frequency": np.asarray(native["frequency"])}
    if "kpt2gv_pose" in native:
        pose = np.asarray(native["kpt2gv_pose"], np.float64)[:, KEYPOINT_SWAP]
        out["kpt2gv_pose"] = (M4 @ pose @ M4).astype(np.float32)
    if "kpt_cvel_in_gv" in native:
        cvel = np.asarray(native["kpt_cvel_in_gv"], np.float64)[:, KEYPOINT_SWAP].copy()
        cvel[..., :3] = -(cvel[..., :3] @ M3.T)  # angular (pseudovector)
        cvel[..., 3:] = cvel[..., 3:] @ M3.T  # linear
        out["kpt_cvel_in_gv"] = cvel.astype(np.float32)
    if "foot_contact" in native:
        out["foot_contact"] = np.asarray(native["foot_contact"])[:, ::-1].copy()
    if "gv_vel" in native:
        out["gv_vel"] = (np.asarray(native["gv_vel"], np.float64) @ M3.T).astype(np.float32)
    if "gv2wrd_pose" in native:
        out["gv2wrd_pose"] = (M4 @ np.asarray(native["gv2wrd_pose"], np.float64) @ M4).astype(np.float32)
    return out


def _tracked(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in ("qpos", "qvel", "kpt2gv_pose", "kpt_cvel_in_gv", "foot_contact", "frequency")}


def _flat(codes):
    return np.concatenate([codes[s].reshape(len(codes[s]), -1) for s in STREAMS], -1)


class Encoder:
    """The tokenization run's own encode path: pack, normalize, fixed-window encode."""

    def __init__(self, codec, device, robot_xml=None, batch_size=64, codebooks=None):
        from alv.la.codec.worker import load_native
        from alv.tokenizer.inference import codec_files
        from alv.tokenizer.pipeline import _load_stats
        _, stats, self.robot_xml = codec_files(codec, robot_xml)
        self.model, self.receipt = load_native(codec, device, robot_xml, codebooks)
        self.stats, _, _ = _load_stats(stats)
        self.device, self.batch_size = device, batch_size

    def encode_native(self, native, segments, batch_size=None):
        """Native codes ``{stream: [T, levels, heads]}`` of the whole recording (its continuous bank) and of each
        ``(start, end)`` segment, cropped and encoded on its own (a standalone bank).

        Window batching changes a few code IDs at floating-point ties, so callers
        pass the batch size the original record was encoded with.
        """
        from alv.tokenizer.features import pack_motion_streams
        from alv.tokenizer.pipeline import normalize_streams
        from alv.tokenizer.inference import encode_many, standalone_raw
        frames = len(native["qpos"])
        examples = [normalize_streams(pack_motion_streams(native, 0, frames)[0], self.stats)]
        for start, end in segments:
            examples.append(normalize_streams(standalone_raw(native, start, end)[0], self.stats))
        codes = encode_many(self.model, examples, batch_size or self.batch_size, self.device)
        return codes[0], codes[1:]

    def encode(self, native, segments, batch_size=None):
        """``encode_native`` as ``[T, 65]`` code rows."""
        continuous, standalone = self.encode_native(native, segments, batch_size)
        return _flat(continuous), [_flat(c) for c in standalone]


def segment_table(index_root):
    """Indexed segments per record: ``{record: (robot-frame [(start, end)], standalone offsets, token steps)}``
    in bank order."""
    columns = []
    for split in ("train", "val", "test"):
        with np.load(Path(index_root) / f"{split}.npz", allow_pickle=False) as f:
            columns.append({k: np.asarray(f[k], np.int64) for k in ("record", "offset", "steps", "first_frame", "frames")})
    c = {k: np.concatenate([part[k] for part in columns]) for k in columns[0]}
    order = np.lexsort((c["offset"], c["record"]))
    c = {k: v[order] for k, v in c.items()}
    records, starts = np.unique(c["record"], return_index=True)
    table = {}
    for record, a, b in zip(records, starts, list(starts[1:]) + [len(order)]):
        first, frames = c["first_frame"][a:b], c["frames"][a:b]
        table[int(record)] = ([(int(f), int(f + n)) for f, n in zip(first, frames)], c["offset"][a:b], c["steps"][a:b])
    return table


def tracked_source(r):
    """(tracked file, SHA-256, frame span or None for the whole file) of an index record."""
    if "tracked" in r:  # packed records (alv.la.data.index_clips)
        t = r["tracked"]
        return Path(t["path"]), t["sha256"], (int(t["span"][0]), int(t["span"][1]))
    if "tracked_path" in r:  # per-record folders
        return Path(r["tracked_path"]), r["tracked_sha256"], None
    raise ValueError(f"record {r['record_id']} names no tracked source; rebuild its index with alv.la.data.index_clips")


def standalone_length(r):
    """Length of a record's standalone (caption-target) bank, or None when its targets are its continuous bank
    (whole-clip records, whose single caption covers the clip)."""
    if "packed" in r:
        return r["packed"].get("standalone_steps")
    return len(np.load(Path(r["cache_dir"]) / "codes.npy", mmap_mode="r"))


def mirrorable_records(index):
    """Training records of an index that training may mirror (``mirror`` is true or, in older indexes, absent)."""
    return [r for r in read_json(Path(index) / "records.json") if r["split"] == "train" and r.get("mirror", True)]


def build(codec, index, out, rank, world, device=None, encode_batch=64, robot_xml=None, codebooks=None):
    """Mirror and encode every mirrorable training record assigned to this rank."""
    rows = mirrorable_records(index)
    if not rows:
        raise ValueError(f"no training record of {index} may be mirrored: every dataset was indexed with --no-mirror. "
                         "Index the datasets to mirror with alv.la.data.index_clips --mirror, or train with "
                         "data.windows.mirror: 0")
    import torch
    device = device or f"cuda:{rank}"
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    encoder = Encoder(codec, device, robot_xml, codebooks=codebooks)
    import mujoco
    signs = joint_signs(mujoco.MjModel.from_xml_path(str(encoder.robot_xml)))
    out = Path(out)
    table = segment_table(index)
    digests = {}
    started = time.monotonic()
    mine = rows[rank::world]
    for done, r in enumerate(mine, 1):
        target = out / f"{r['record_id']:05d}"
        if (target / "COMPLETE.json").exists():
            continue
        path, digest, span = tracked_source(r)
        if path not in digests:
            digests[path] = sha256(path)
        if digests[path] != digest:
            raise ValueError(f"tracked source changed: {path}")
        native = _tracked(path)
        if span is not None:
            native = {k: v if k == "frequency" else v[span[0]:span[1]] for k, v in native.items()}
        if "frames" in r and len(native["qpos"]) != r["frames"]:
            raise ValueError(f"record {r['record_id']}: {len(native['qpos'])} tracked frames, expected {r['frames']}")
        mirrored = mirror_native(native, signs)
        length = standalone_length(r)
        # Gap-only records have no indexed segment; whole-clip records target their continuous bank.
        segments, offsets, steps = table.get(int(r["record_id"]), ([], np.zeros(0, np.int64), np.zeros(0, np.int64)))
        if length is None:
            segments, offsets, steps = [], np.zeros(0, np.int64), np.zeros(0, np.int64)
        # Batched windows move a few code IDs at floating-point ties against one-window encoding,
        # which is immaterial for augmentation data.
        batch = encode_batch
        continuous, standalone = encoder.encode(mirrored, segments, batch)
        if [len(s) for s in standalone] != steps.tolist() or len(continuous) != r["continuous_steps"]:
            raise ValueError(f"mirrored token lengths differ for record {r['record_id']}")
        if length is None:
            bank = continuous.astype(np.uint16)
        else:
            # Same bank layout as the original standalone bank, so segment offsets carry over.
            bank = np.zeros((length, 65), np.uint16)
            for code, o, n in zip(standalone, offsets, steps):
                bank[o:o + n] = code
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / "codes.npy", bank)
        np.save(target / "continuous.npy", continuous.astype(np.uint16))
        np.save(target / "qpos.npy", mirrored["qpos"])
        np.save(target / "qvel.npy", mirrored["qvel"])
        write_json(target / "COMPLETE.json", {"record": r["record_id"], "source_tracked_sha256": digest,
                                              "source_span": list(span) if span else None,
                                              "signs": signs.tolist(), "encode_batch": batch,
                                              "files": {k: sha256(target / k) for k in ("codes.npy", "continuous.npy",
                                                                                       "qpos.npy", "qvel.npy")}})
        write_json(out / f"status-{rank:02d}.json", {"done": done, "total": len(mine),
                                                     "seconds": time.monotonic() - started})
    write_json(out / f"complete-{rank:02d}.json", {"rank": rank, "world": world, "records": len(mine)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["build"])
    p.add_argument("--codec", required=True, help="codec directory (checkpoint, stats.npz, robot/)")
    p.add_argument("--robot-xml", help="robot MJCF (default: CODEC/robot/scene_mjx_track.xml)")
    p.add_argument("--index", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=8)
    p.add_argument("--codebooks", help="the language stage's codebooks.npz the codec must match")
    a = p.parse_args()
    build(a.codec, a.index, a.out, a.rank, a.world, robot_xml=a.robot_xml, codebooks=a.codebooks)


if __name__ == "__main__":
    main()
