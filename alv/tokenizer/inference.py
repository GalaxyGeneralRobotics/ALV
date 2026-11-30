"""The frozen motion codec at inference: load it, encode tracker-executed motion into tokens, batch tokens to decode.

A codec directory holds one ``checkpoint-*.pt`` with its ``.json`` sidecar, the feature normalization
``stats.npz`` with its sidecar, and (unless ``--robot-xml`` is given) the robot model the motion was tracked with
as ``robot/scene_mjx_track.xml``. Tokens are 4 streams (root, lower, upper, contact) of residual codes per 80 ms
step (4 frames at 50 Hz).

  python -m alv.tokenizer.inference encode --codec DIR --input TRACKED.npz --output CODES.npz [--device cuda:0]

``TRACKED.npz`` is one tracker-executed recording at 50 Hz with ``qpos``, ``qvel``, ``kpt2gv_pose``,
``kpt_cvel_in_gv`` and ``foot_contact``. Decoding tokens back to motion: ``python -m alv.la.codec.worker decode``.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path

import numpy as np

STREAMS = ("root", "lower", "upper", "contact")
CODE_SHAPES = {"root": (2, 4, 512), "lower": (4, 6, 1024), "upper": (4, 8, 1024), "contact": (1, 1, 64)}
NATIVE_KEYS = ("qpos", "qvel", "kpt2gv_pose", "kpt_cvel_in_gv", "foot_contact")
ROBOT_XML = Path("robot") / "scene_mjx_track.xml"


def codec_files(codec_dir, robot_xml=None):
    """(checkpoint, stats, robot_xml) of a codec directory."""
    codec_dir = Path(codec_dir)
    checkpoints = sorted(codec_dir.glob("checkpoint-*.pt"))
    if len(checkpoints) != 1:
        raise FileNotFoundError(f"{codec_dir} must hold exactly one checkpoint-*.pt, found {len(checkpoints)}")
    stats = codec_dir / "stats.npz"
    if not stats.is_file():
        raise FileNotFoundError(f"{stats} not found")
    robot = Path(robot_xml) if robot_xml else codec_dir / ROBOT_XML
    if not robot.is_file():
        raise FileNotFoundError(f"robot model {robot} not found (pass --robot-xml)")
    return checkpoints[0], stats, robot


def load(codec_dir, robot_xml=None, *, device="cpu", weights="ema"):
    """The frozen codec (eval mode, codebooks frozen), its normalization statistics and a load receipt.

    The checkpoint bytes and its configuration are checked against its sidecar, and the statistics, the robot model
    and the contact geometry against the identities recorded in the checkpoint.
    """
    import torch

    from alv.tokenizer.artifacts import sha256_tensor_tree
    from alv.tokenizer.codec import MotionCodec
    from alv.tokenizer.contact import CapsuleFootContacts
    from alv.tokenizer.pipeline import _load_stats
    from alv.tokenizer.pretraining_state import representation_state
    from alv.tokenizer.runtime import configure_deterministic_runtime
    from alv.tokenizer.training import load_checkpoint_payload

    checkpoint, stats_path, robot = codec_files(codec_dir, robot_xml)
    configure_deterministic_runtime()
    torch.set_num_threads(1)
    sidecar, payload = load_checkpoint_payload(checkpoint)  # verifies the bytes and the configuration hash
    artifacts = payload["artifact_hashes"]
    stats, _, stats_hash = _load_stats(stats_path)
    if artifacts["stats"] != stats_hash:
        raise ValueError("checkpoint normalization mismatch: stats.npz is not the one the codec was trained with")
    resolved = copy.deepcopy(payload["resolved_config"])
    resolved["paths"] = {"robot_xml": str(robot)}
    model = MotionCodec(resolved)
    if model.kinematics.xml_sha256 != artifacts["robot_model"]:
        raise ValueError(f"{robot} is not the robot model the codec was trained with")
    contact = CapsuleFootContacts.from_xml(str(robot)).geometry_hash
    if contact != artifacts["contact_geometry"]:
        raise ValueError("checkpoint contact geometry mismatch")
    if weights == "ema":
        if payload.get("ema") is None:
            raise ValueError("checkpoint has no EMA weights")
        model.load_state_dict(payload["ema"]["model"], strict=True)
        representation = sha256_tensor_tree(representation_state(model))
        if representation != payload["ema"]["representation_identity"]:
            raise ValueError("frozen representation identity mismatch")
    elif weights == "raw":
        model.load_state_dict(payload["model"], strict=True)
    else:
        raise ValueError("weights must be ema or raw")
    for s in STREAMS:
        if not np.array_equal(stats[s + "_mean"], getattr(model, "_normalization_" + s + "_mean").numpy()):
            raise ValueError("embedded normalization mean differs: " + s)
        if not np.array_equal(stats[s + "_std"], getattr(model, "_normalization_" + s + "_std").numpy()):
            raise ValueError("embedded normalization std differs: " + s)
    model.set_codec_hash(sidecar.payload_sha256)
    model.requires_grad_(False).eval().freeze_codebooks()
    model.to(device)
    receipt = {"checkpoint_sha256": sidecar.payload_sha256, "config_hash": sidecar.config_hash,
               "stats_hash": stats_hash, "robot_hash": artifacts["robot_model"], "contact_hash": contact,
               "weights": weights, "precision": "float32",
               "runtime": {"torch": torch.__version__, "numpy": np.__version__}}
    del payload
    gc.collect()
    return model, stats, receipt


def starts(frames):
    if frames < 1:
        raise ValueError("empty token target")
    return [0] if frames <= 160 else list(range(0, ((frames - 160 + 79) // 80) * 80 + 1, 80))


def winner_map(frames):
    """Which 160-frame window encodes each token: the window it is most central in (earlier wins ties)."""
    n = (frames + 3) // 4
    score = np.full(n, -1, np.int32)
    owner = np.zeros(n, np.int32)
    local = np.zeros(n, np.int32)
    for slot, start in enumerate(starts(frames)):
        count = (min(160, frames - start) + 3) // 4
        loc = np.arange(count)
        indices = start // 4 + loc
        distance = np.minimum(loc, count - 1 - loc)
        take = distance > score[indices]
        score[indices[take]] = distance[take]
        owner[indices[take]] = slot
        local[indices[take]] = loc[take]
    if (score < 0).any():
        raise ValueError("uncovered token positions")
    return owner, local


def window(streams, start):
    length = len(streams["root"])
    positions = start - 72 + np.arange(304)
    mask = (positions >= 0) & (positions < length)
    values = {}
    for s in STREAMS:
        x = np.zeros((304, streams[s].shape[-1]), np.float32)
        x[mask] = streams[s][positions[mask]]
        values[s] = x
    return values, mask


def encode_many(model, examples, batch_size, device):
    """Codes of normalized stream recordings, encoded in fixed context windows (no padding across examples)."""
    import torch

    output, maps = [], []
    for streams in examples:
        n = (len(streams["root"]) + 3) // 4
        output.append({s: np.empty((n, *CODE_SHAPES[s][:2]), np.uint16) for s in STREAMS})
        maps.append(winner_map(len(streams["root"])))
    pending = []

    def flush():
        if not pending:
            return
        tensors = {s: torch.from_numpy(np.stack([x[3][s] for x in pending])).to(device) for s in STREAMS}
        masks = torch.from_numpy(np.stack([x[4] for x in pending])).to(device)
        with torch.inference_mode():
            tokens = model.encode_context(tensors, masks)
        codes = {s: tokens.codes[s].cpu().numpy().astype(np.uint16) for s in STREAMS}
        for j, (example, slot, _, _, _) in enumerate(pending):
            owner, local = maps[example]
            indices = np.flatnonzero(owner == slot)
            for s in STREAMS:
                output[example][s][indices] = codes[s][j, local[indices]]
        pending.clear()

    for i, streams in enumerate(examples):
        for slot, start in enumerate(starts(len(streams["root"]))):
            values, mask = window(streams, start)
            pending.append((i, slot, start, values, mask))
            if len(pending) == batch_size:
                flush()
    flush()
    return output


def standalone_raw(native, start, end):
    """Raw streams of the crop ``[start, end)`` packed on its own (no dependency on earlier frames)."""
    from alv.tokenizer.features import pack_motion_streams

    cropped = {k: np.asarray(native[k][start:end]) for k in NATIVE_KEYS}
    cropped["frequency"] = np.asarray(50)
    return pack_motion_streams(cropped, 0, end - start)


def encode_motion(model, stats, native, device, batch_size=1):
    """(codes, anchor) of one tracker-executed recording (``native``: the ``NATIVE_KEYS`` arrays at 50 Hz)."""
    from alv.tokenizer.features import pack_motion_streams
    from alv.tokenizer.pipeline import normalize_streams

    frames = len(native["qpos"])
    raw, anchor = pack_motion_streams({**{k: np.asarray(native[k]) for k in NATIVE_KEYS},
                                       "frequency": np.asarray(50)}, 0, frames)
    codes = encode_many(model, [normalize_streams(raw, stats)], batch_size, device)[0]
    return codes, anchor


def to_token_batch(codes, frames, device, codec_hash):
    """A one-recording ``TokenBatch`` of native codes ``{stream: [T, levels, heads]}`` for ``frames`` frames."""
    import torch

    from alv.tokenizer.codec import TokenBatch

    n = (frames + 3) // 4
    return TokenBatch(codes={s: torch.from_numpy(np.asarray(codes[s]).astype(np.int64)).unsqueeze(0).to(device)
                             for s in STREAMS},
                      lengths=torch.tensor([n], device=device), frame_lengths=torch.tensor([frames], device=device),
                      schema_version="robot_root", codec_hash=codec_hash,
                      valid_mask=torch.ones((1, n), dtype=torch.bool, device=device), target_length=frames)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["encode"])
    p.add_argument("--codec", required=True, help="codec directory (checkpoint, stats.npz, robot/)")
    p.add_argument("--robot-xml", help="robot MJCF (default: CODEC/robot/scene_mjx_track.xml)")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    model, stats, receipt = load(args.codec, args.robot_xml, device=args.device)
    with np.load(args.input, allow_pickle=False) as data:
        native = {k: data[k] for k in NATIVE_KEYS}
    codes, anchor = encode_motion(model, stats, native, args.device)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **codes, frames=np.asarray(len(native["qpos"])), anchor=anchor.as_array())
    out.with_suffix(".json").write_text(json.dumps({"codec": receipt, "frames": len(native["qpos"]),
                                                    "anchor": anchor.as_dict()}, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
