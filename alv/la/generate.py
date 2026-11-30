"""Buffered public generation API; it returns native motion codes.

A request no longer than one window is generated in a single pass. Longer
requests are generated window by window, each window keeping the last
``committed`` steps of the codes so far as an exact, pinned prefix. With
``window=40, committed=12`` this is the online chunk execution.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from alv.la.contract import HORIZON, LAYOUT, PREFIX, STREAMS, write_json
from alv.la.data.captions import NULL_PROMPT
from alv.la.data.collate import Collate
from alv.la.data.dataset import FULL_BUCKETS
from alv.la.normalization import latent_space


@dataclass
class GenerationRequest:
    instruction: str
    num_frames: int
    seed: int = 0
    state: np.ndarray | None = None
    state_valid: np.ndarray | None = None
    prefix_codes: np.ndarray | None = None
    anchor: np.ndarray | None = None
    guidance_scale: float = 1.0
    """Classifier-free guidance weight; 1.0 disables guidance."""
    window: int | None = None
    """Steps per generation window; None uses the trained horizon (``chunk_size``)."""
    committed: int | None = None
    """Committed prefix steps carried into each later window; None picks 12 for 40-step windows, else 25%."""


class NativeDecoder:
    """Decode native codes to robot motion with the frozen codec, in the codec's own Python (``python``).

    ``codebooks`` (the policy's ``codebooks.npz``) makes the codec bridge refuse a codec with other codebooks.
    """

    def __init__(self, codec, python=None, *, device="cpu", decoder="noncausal", robot_xml=None, codebooks=None):
        self.codec, self.python, self.device, self.decoder = codec, python or sys.executable, device, decoder
        self.robot_xml, self.codebooks = robot_xml, codebooks

    def __call__(self, codes, frames, anchor):
        with tempfile.TemporaryDirectory(prefix="la-decode-") as temp:
            source, target = Path(temp) / "codes.npz", Path(temp) / "motion.npz"
            write_codes(source, codes, frames, anchor)
            options = ["--robot-xml", str(self.robot_xml)] if self.robot_xml else []
            options += ["--codebooks", str(Path(self.codebooks).resolve())] if self.codebooks else []
            subprocess.run([self.python, "-m", "alv.la.codec.worker", "decode", "--codec", str(self.codec),
                            "--input", str(source), "--output", str(target), "--device", self.device,
                            "--decoder", self.decoder, *options],
                           check=True, cwd=Path(__file__).resolve().parents[2])
            with np.load(target, allow_pickle=False) as data:
                return {k: data[k].copy() for k in data.files}


def native_codes(codes):
    """Code IDs ``[T, 65]`` -> the codec's ``{stream: [T, levels, heads]}``."""
    native, offset = {}, 0
    for s in STREAMS:
        levels, heads, _, _ = LAYOUT[s]
        native[s] = np.asarray(codes[:, offset:offset + levels * heads], np.uint16).reshape(-1, levels, heads)
        offset += levels * heads
    return native


def write_codes(path, codes, frames, anchor):
    np.savez_compressed(path, **native_codes(codes), frames=np.asarray(frames), anchor=np.asarray(anchor, np.float32))


def _move(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def text_conditions(policy, prompt):
    """Conditioning for one prompt through the same path training's text cache used."""
    device = next(policy.parameters()).device
    collate = Collate(backbone_path=policy.config.backbone_path)
    return policy.conditions(_move(collate.conditioning([prompt]), device))


@torch.no_grad()
def sample_window(policy, condition, unconditional, prefix_codes, count, *, codebooks, normalizer, seed, guidance_scale,
                  width=None, state=None, state_valid=None):
    """One generation window of ``count`` steps whose leading ``prefix_codes`` are pinned (the committed prefix).

    ``state`` is unnormalized ``[4, 71]`` with availability ``state_valid`` ``[4]`` (absent: no observation).
    Returns the new steps' native codes, raw and normalized latents, and the summed quantization error per
    latent dimension.
    """
    device = next(policy.parameters()).device
    retained = len(prefix_codes)
    width = width or count
    if state is None:
        state, state_valid = torch.zeros((4, 71), device=device), torch.zeros(4, dtype=torch.bool, device=device)
    valid = torch.arange(width, device=device)[None] < count
    inputs = {**condition, "action_valid": valid,
              "state": normalizer.normalize("state", state[None], state_valid[None]), "state_valid": state_valid[None]}
    uncond = None
    if unconditional is not None:
        uncond = {k: unconditional[k] for k in ("vl_embeds", "vl_valid")}
    prefix = normalizer.normalize("latent", codebooks(prefix_codes[None])) if retained else None
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        sampled = policy.sample_chunk(inputs, prefix=prefix, seed=seed, guidance_scale=guidance_scale,
                                      unconditional=uncond)
    new_normalized = sampled[:, retained:count]
    new_raw = normalizer.unnormalize("latent", new_normalized)
    new_codes = codebooks.quantize(new_raw)
    error = (codebooks(new_codes) - new_raw).square().sum((0, 1))
    return new_codes[0], new_raw[0], new_normalized[0], error


@torch.no_grad()
def generate_codes(policy, request, *, codebooks=None, normalizer=None, conditioner=None):
    """Return the whole requested sequence, including any supplied committed prefix.

    Supplied state is unnormalized and expressed in the last observation's
    xy/yaw frame; it applies to the first generated window only.
    """
    cfg = policy.config
    if not isinstance(request.num_frames, (int, np.integer)) or request.num_frames < 1 or not request.instruction.strip():
        raise ValueError("a nonempty instruction and positive frame count are required")
    device = next(policy.parameters()).device
    books, norm = (codebooks, normalizer) if codebooks is not None else latent_space(cfg, device)
    guidance = float(request.guidance_scale)
    window = int(request.window or cfg.chunk_size)
    if not 1 < window <= cfg.chunk_size:
        raise ValueError(f"window must be in [2, {cfg.chunk_size}]")
    committed = request.committed if request.committed is not None else (PREFIX if window == HORIZON else window // 4)
    if not 0 <= committed < window:
        raise ValueError("committed prefix must leave room in each window")
    total = (request.num_frames + 3) // 4
    codes = torch.empty((0, 65), dtype=torch.long, device=device)
    if request.prefix_codes is not None:
        supplied = torch.as_tensor(request.prefix_codes, device=device)
        if supplied.is_floating_point() or supplied.is_complex() or supplied.dtype == torch.bool:
            raise ValueError("committed prefixes require native integer code IDs")
        codes = supplied.long().clone()
        if codes.ndim != 2 or codes.shape[1] != 65 or len(codes) > total:
            raise ValueError("invalid committed prefix")
        books(codes[None])  # range/layout validation
        if len(codes) * 4 > request.num_frames:
            raise ValueError("requested frames truncate a committed full-token prefix")
    state = torch.zeros((4, 71), device=device) if request.state is None else torch.as_tensor(request.state, device=device, dtype=torch.float32)
    state_valid = torch.zeros(4, dtype=torch.bool, device=device) if request.state is None else torch.ones(4, dtype=torch.bool, device=device)
    if request.state_valid is not None:
        state_valid = torch.as_tensor(request.state_valid, device=device, dtype=torch.bool)
        if request.state is None and state_valid.any():
            raise ValueError("valid state observations require state values")
    if state.shape != (4, 71) or state_valid.shape != (4,) or not torch.isfinite(state).all():
        raise ValueError("state must be finite [4,71], with a [4] availability mask")
    anchor = np.zeros(3, np.float32) if request.anchor is None else np.asarray(request.anchor, np.float32)
    if anchor.shape != (3,) or not np.isfinite(anchor).all():
        raise ValueError("anchor must be finite [x,y,yaw]")
    was_training = policy.training
    policy.eval()
    try:
        condition = conditioner(request) if conditioner is not None else text_conditions(policy, request.instruction)
        unconditional = text_conditions(policy, NULL_PROMPT) if guidance != 1 else None
        normalized_latents, raw_latents, errors = [], [], []
        if len(codes):
            initial = books(codes[None])[0]
            raw_latents.append(initial)
            normalized_latents.append(norm.normalize("latent", initial))
        chunk = 0
        while len(codes) < total:
            retained = min(committed, len(codes))
            count = min(window, retained + total - len(codes))
            # A chunk-mode window keeps its fixed width; a
            # whole-segment window uses the training length bucket.
            width = window if request.window else next(b for b in FULL_BUCKETS + (cfg.chunk_size,) if b >= count)
            mask = state_valid if chunk == 0 else torch.zeros_like(state_valid)
            new_codes, new_raw, new_normalized, error = sample_window(
                policy, condition, unconditional, codes[len(codes) - retained:], count, codebooks=books,
                normalizer=norm, seed=request.seed + chunk, guidance_scale=guidance, width=width, state=state,
                state_valid=mask)
            errors.append((error, count - retained))
            codes = torch.cat((codes, new_codes), 0)
            raw_latents.append(new_raw)
            normalized_latents.append(new_normalized)
            chunk += 1
        return {"codes": codes.cpu().numpy().astype(np.uint16),
                "latents": torch.cat(raw_latents).cpu().numpy(),
                "normalized_latents": torch.cat(normalized_latents).cpu().numpy(),
                "frames": request.num_frames, "anchor": anchor,
                "quantization_mse_by_dimension": (sum(e for e, _ in errors) / sum(n for _, n in errors)).cpu().numpy() if errors else np.zeros(304),
                "settings": {"instruction": request.instruction, "seed": request.seed, "guidance_scale": guidance,
                             "window": window, "committed": committed, "generated_chunks": chunk}}
    finally:
        policy.train(was_training)


def generate(policy, request, *, decoder, **kwargs):
    result = generate_codes(policy, request, **kwargs)
    result["motion"] = decoder(result["codes"], result["frames"], result["anchor"])
    return result


def main():
    from alv.la.checkpoint import load_policy
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ema", action="store_true", help="use <step>/ema_model when present")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--window", type=int)
    parser.add_argument("--committed", type=int)
    parser.add_argument("--state", help="npz containing canonical state[4,71], state_valid[4], anchor[3]")
    parser.add_argument("--prefix", help="native four-stream codes npz; prefix frames must be a multiple of four")
    parser.add_argument("--codec", required=True, help="codec directory (checkpoint, stats.npz, robot/)")
    parser.add_argument("--codec-python", help="Python of the codec environment (default: this one)")
    parser.add_argument("--robot-xml", help="robot MJCF (default: CODEC/robot/scene_mjx_track.xml)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0", help="device of the policy and of the codec decode")
    parser.add_argument("--decoder", default="noncausal", help="'noncausal' or a causal decoder checkpoint")
    parser.add_argument("--backbone-check", choices=["strict", "warn"], default="strict",
                        help="'warn' accepts a backbone whose files differ from the ones the checkpoint recorded")
    args = parser.parse_args()
    policy = load_policy(args.checkpoint, ema=args.ema, device=args.device, backbone_check=args.backbone_check)
    request = GenerationRequest(args.instruction, args.frames, args.seed, guidance_scale=args.guidance,
                                window=args.window, committed=args.committed)
    if args.state:
        with np.load(args.state, allow_pickle=False) as data:
            request.state, request.state_valid, request.anchor = data["state"], data["state_valid"], data["anchor"]
    if args.prefix:
        with np.load(args.prefix, allow_pickle=False) as data:
            if int(data["frames"]) % 4:
                raise ValueError("continuation prefix must contain complete four-frame steps")
            request.prefix_codes = np.concatenate([data[s].reshape(len(data[s]), -1) for s in STREAMS], -1)
            if request.anchor is None:
                request.anchor = data["anchor"]
    result = generate(policy, request, decoder=NativeDecoder(args.codec, args.codec_python, device=args.device,
                                                             decoder=args.decoder, robot_xml=args.robot_xml,
                                                             codebooks=policy.config.codebooks_path))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    write_codes(out / "codes.npz", result["codes"], result["frames"], result["anchor"])
    np.savez_compressed(out / "latents.npz", normalized=result["normalized_latents"], raw=result["latents"],
                        quantization_mse_by_dimension=result["quantization_mse_by_dimension"])
    np.savez_compressed(out / "motion.npz", **result["motion"])
    write_json(out / "generation.json", result["settings"])


if __name__ == "__main__":
    main()
