"""The frozen codec for the language stage, run in the codec's own Python environment (separate from the policy's).

  python -m alv.la.codec.worker export --codec DIR --output assets/codebooks.npz
  python -m alv.la.codec.worker decode --codec DIR --input codes.npz --output motion.npz [--decoder STUDENT.pt]

``export`` writes the frozen RVQ codebooks the language stage's action space is built from. ``decode`` turns
native codes (``{stream}``, ``frames``, ``anchor`` [x, y, yaw]) into robot motion (qpos, qvel, keypoints, foot
contact at 50 Hz) through the frozen decoder, or through a causal student (``alv.la.codec.causal``).

A policy is bound to the codec by its codebooks: with ``--codebooks`` (the policy's ``codebooks.npz``), a codec
whose codebooks differ is refused.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from alv.la.contract import STREAMS, codebook_digest, write_json


def codec_codebooks(model):
    """The codec's RVQ codebooks ``{stream: [levels, heads, size, dim]}``."""
    import torch
    return {s: torch.stack([b.embed for b in model.quantizers[s].codebooks]).cpu().numpy() for s in STREAMS}


def load_native(codec, device, robot_xml=None, codebooks=None):
    """(frozen codec, load receipt) from a codec directory (``alv.tokenizer.inference``). With ``codebooks`` (a
    policy's ``codebooks.npz``), a codec whose codebooks differ is refused."""
    from alv.tokenizer.inference import load
    model, _stats, receipt = load(codec, robot_xml, device=device, weights="ema")
    if codebooks is not None:
        with np.load(codebooks, allow_pickle=False) as f:
            expected = codebook_digest({s: f[s] for s in STREAMS})
        if codebook_digest(codec_codebooks(model)) != expected:
            raise ValueError(f"{codec} is not the codec of {codebooks}: its codebooks differ")
    return model, receipt


def physical_decoder(codec, decoder, device):
    """``(codes {stream: [T, levels, heads]}, frames, anchor) -> motion`` through the frozen decoder ("noncausal")
    or a causal student checkpoint (``alv.la.codec.causal``); both return decode_recording_physical's fields. The
    function's ``lookahead`` is how many latent steps after a frame's own token its value still moves."""
    import torch
    from alv.tokenizer.inference import to_token_batch
    from alv.tokenizer.pipeline import decode_recording_physical
    from alv.la.realtime import LOOKAHEAD
    torch_device = torch.device(device)
    if decoder == "noncausal":
        def decode(codes, frames, anchor):
            return decode_recording_physical(codec, to_token_batch(codes, frames, str(device), codec.codec_hash),
                                             anchor, device=torch_device)
        decode.lookahead = LOOKAHEAD  # measured, to 0.01 rad
        return decode
    from alv.la.codec.causal import decode_physical_causal, load_student
    student, _ = load_student(codec, decoder, torch_device)

    def decode(codes, frames, anchor):
        return decode_physical_causal(codec, student, codes, frames, anchor, torch_device)
    decode.lookahead = student.lookahead  # exact: frame f is final once token f // 4 + lookahead exists
    return decode


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["export", "decode"])
    p.add_argument("--codec", required=True, help="codec directory (checkpoint, stats.npz, robot/)")
    p.add_argument("--robot-xml", help="robot MJCF (default: CODEC/robot/scene_mjx_track.xml)")
    p.add_argument("--output", required=True)
    p.add_argument("--input", help="decode: codes .npz")
    p.add_argument("--device", default="cpu")
    p.add_argument("--decoder", default="noncausal",
                   help="decode: 'noncausal' (the frozen codec decoder) or a causal student checkpoint")
    p.add_argument("--codebooks", help="decode: the policy's codebooks.npz the codec must match")
    args = p.parse_args()
    model, receipt = load_native(args.codec, args.device, args.robot_xml, args.codebooks)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "export":
        tables = codec_codebooks(model)
        np.savez(out, **tables)
        write_json(out.with_suffix(".json"), {"codebooks": codebook_digest(tables), "codec": receipt})
        return
    if not args.input:
        p.error("decode needs --input")
    decode_physical = physical_decoder(model, args.decoder, args.device)
    with np.load(args.input, allow_pickle=False) as data:
        codes = {s: data[s].astype(np.uint16) for s in STREAMS}
        frames = int(data["frames"])
        anchor = data["anchor"].astype(np.float32)
    result = decode_physical(codes, frames, anchor)
    np.savez_compressed(out, **result, frames=np.asarray(frames))
    write_json(out.with_suffix(".json"), {"codec": receipt, "frames": frames, "decoder": args.decoder})


if __name__ == "__main__":
    main()
