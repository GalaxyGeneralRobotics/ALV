"""Causal decoder for the frozen motion codec: frame f depends only on the codes of tokens <= f // 4.

The encoder, codebooks and every stored code stay unchanged; only the codes -> motion path changes. The student
mirrors the frozen non-causal decoder layer by layer and starts from its weights: local mixer attention looks back
only (offsets -r..0), every temporal convolution is left-padded, and the x2 upsampling uses the current and
previous step only ("current": even = 0.75 v[t] + 0.25 v[t-1], odd = v[t], no delay; "delayed": the teacher's
interpolation shifted by one sample).
A student trained with `lookahead` L > 0 emits every frame 4 * L frames late: the network itself is still
strictly causal, but frame f of the motion is final once token f // 4 + L has been generated (80 ms per token
of latency). Strictly causal decoding (L = 0) has to extrapolate the last frames of a token before the next one
arrives, which leaves a token-rate ripple; a token of lookahead lets it interpolate like the teacher.
Decoding starts from `warmup` copies of the first token as context, dropped afterwards: a causal decoder started
on empty context jerks for its first frames; the copies, i.e. "the first pose was held", remove that transient
without using any later code.
It is trained by distillation from the non-causal decoder on original codes (alv.la.codec.causal_train).
Runs in the codec environment (alv.tokenizer importable).
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

from alv.la.contract import STREAMS


def causal_conv(x, conv):
    """Apply a stride-1 Conv1d with all of its padding on the left."""
    kernel, dilation = conv.kernel_size[0], conv.dilation[0]
    return F.conv1d(F.pad(x, ((kernel - 1) * dilation, 0)), conv.weight, conv.bias, dilation=dilation, groups=conv.groups)


def convnext(block, x, mask):
    residual = x
    x = causal_conv(x, block.depthwise).transpose(1, 2)
    x = block.contract(F.gelu(block.expand(block.norm(x))))
    x = residual + (x * block.layer_scale).transpose(1, 2)
    return x if mask is None else x * mask[:, None]


def mixer_block(block, x, mask):
    """RotaryMixerBlock with a backward-only neighbourhood (same relative-offset RoPE on keys)."""
    batch, length, width = x.shape
    q, k, v = block.qkv(block.norm1(x)).reshape(batch, length, 3, block.heads, width // block.heads).unbind(2)
    q, k, v = (value.transpose(1, 2) for value in (q, k, v))
    offset = torch.arange(-block.radius, 1, device=x.device)
    index = torch.arange(length, device=x.device)[:, None] + offset
    inside = index >= 0
    safe = index.clamp(0, length - 1)
    neighbors_k, neighbors_v = k[:, :, safe], v[:, :, safe]
    dimension = q.shape[-1]
    with torch.autocast(device_type=x.device.type, enabled=False):
        frequencies = torch.exp(torch.arange(0, dimension, 2, device=x.device).float() * (-math.log(10000.0) / dimension))
        phase = offset.float()[:, None] * frequencies
        a, b = neighbors_k.float()[..., 0::2], neighbors_k.float()[..., 1::2]
        rotated = torch.stack((a * phase.cos() - b * phase.sin(), a * phase.sin() + b * phase.cos()), -1).flatten(-2)
        score = (q.float().unsqueeze(-2) * rotated).sum(-1) / math.sqrt(dimension)
        keys = mask[:, None, safe] & inside[None, None]
        score = score.masked_fill(~keys, -torch.inf)
        score = torch.where(keys.any(-1, keepdim=True), score, torch.zeros_like(score))
        probability = score.softmax(-1) * keys
        attended = (probability[..., None] * neighbors_v.float()).sum(-2)
    x = x + block.projection(attended.transpose(1, 2).reshape(batch, length, width).to(x.dtype))
    x = x + block.ffn(block.norm2(x))
    return x * mask[..., None]


def causal_upsample_twice(x, valid_mask, mode="current"):
    """x2 upsampling from the current and previous step (see the module docstring for the two modes)."""
    value = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    previous = torch.cat((value[..., :1], value[..., :-1]), dim=-1)
    previous_valid = torch.cat((valid_mask[..., :1], valid_mask[..., :-1]), dim=-1)
    previous = torch.where(previous_valid[:, None], previous, value)
    if mode == "current":
        pair = (0.75 * value + 0.25 * previous, value)
    elif mode == "delayed":
        pair = (0.75 * previous + 0.25 * value, 0.25 * previous + 0.75 * value)
    else:
        raise ValueError(f"unknown upsampling mode {mode}")
    output = torch.stack(pair, dim=-1).flatten(-2).to(x.dtype)
    return output * valid_mask.repeat_interleave(2, dim=-1)[:, None]


class CausalDecoder(nn.Module):
    """Codes' latents -> normalized stream features, causally. Holds copies of the codec's mixer and decoder."""

    def __init__(self, codec, upsample="current"):
        super().__init__()
        self.upsample = upsample
        if not codec.mixer.layers[0].radius:
            raise ValueError("the causal student mirrors a codec with bounded mixer attention only")
        self.mixer = copy.deepcopy(codec.mixer)
        self.decoder = copy.deepcopy(codec.decoder)
        self.requires_grad_(True)

    def forward(self, latents, latent_mask, target_length, frame_mask):
        fused = torch.cat([latents[s] for s in STREAMS], dim=-1)
        mixer = self.mixer
        x = mixer.input_projection(fused)
        for layer in mixer.layers:
            x = mixer_block(layer, x, latent_mask)
        x = mixer.norm(x) * latent_mask[..., None]
        return self._decode(x, latent_mask, target_length, frame_mask)

    def _decode(self, x, latent_mask, target_length, frame_mask):
        dec = self.decoder
        x, mask = x.transpose(1, 2), latent_mask
        for stage_idx, stage in enumerate(dec.stages):
            if stage_idx == 2:
                with torch.autocast(device_type=x.device.type, enabled=False):
                    x = x.float()
                    for block in stage:
                        x = convnext(block, x, mask)
            else:
                for block in stage:
                    x = convnext(block, x, mask)
            if stage_idx < len(dec.upsample_convs):
                x = causal_upsample_twice(x, mask, self.upsample)
                stride = 2 ** (len(dec.upsample_convs) - stage_idx - 1)
                extent = x.shape[-1] * stride
                padded = F.pad(frame_mask[:, :extent], (0, max(0, extent - frame_mask.shape[1])))
                actual = F.max_pool1d(padded[:, None].float(), stride, stride)[:, 0].bool()
                mask = mask.repeat_interleave(2, dim=-1) & actual
                x = causal_conv(x * mask[:, None], dec.upsample_convs[stage_idx]) * mask[:, None]
        if x.shape[-1] < target_length:
            x = F.pad(x, (0, target_length - x.shape[-1]))
        x = x[..., :target_length].transpose(1, 2)
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = dec.head_norm(x.float())
            coarse = {s: head(x) * frame_mask[..., None] for s, head in dec.heads.items()}
            return self._refine(x, coarse, frame_mask)

    def _refine(self, trunk, coarse, frame_mask):
        from alv.tokenizer.context import heading_local_state
        dec = self.decoder
        native = {s: coarse[s].float() * getattr(dec, f"{s}_std").float() + getattr(dec, f"{s}_mean").float() for s in STREAMS}
        native["contact"] = coarse["contact"].float()
        state, velocity, acceleration = heading_local_state(native, frame_mask)
        state = (state - dec.state_mean) / dec.state_scale
        velocity, acceleration = velocity / dec.velocity_scale, acceleration / dec.acceleration_scale
        state, velocity, acceleration = (v * frame_mask[..., None] for v in (state, velocity, acceleration))
        x = dec.refiner_input(torch.cat((trunk.float(), state, velocity, acceleration), dim=-1).transpose(1, 2))
        x = x * frame_mask[:, None]
        for block in dec.refiner:
            x = convnext(block, x, frame_mask)
        x = dec.refiner_norm(x.transpose(1, 2))
        output = {s: v.float().clone() for s, v in coarse.items()}
        for s in STREAMS:
            width = dec.refined_dims[s]
            output[s][..., :width] = output[s][..., :width] + dec.residual_heads[s](x)
            output[s] = output[s] * frame_mask[..., None]
        return output


def load_student(codec, path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = state["meta"]
    student = CausalDecoder(codec, upsample=meta["upsample"])
    student.lookahead = int(meta["lookahead"])
    student.load_state_dict(state["model"])
    return student.to(device).eval(), meta


@torch.no_grad()
def decode_codes_causal(codec, student, codes, frames, device, warmup=12):
    """Whole-sequence causal decode of native codes {stream: [T, levels, heads]} -> normalized features,
    started from `warmup` copies of the first token (dropped from the output)."""
    tokens = {s: torch.as_tensor(codes[s].astype("int64"), device=device)[None] for s in STREAMS}
    lookahead = getattr(student, "lookahead", 0)
    if warmup:
        tokens = {s: torch.cat((v[:, :1].expand(-1, warmup, *v.shape[2:]), v), 1) for s, v in tokens.items()}
    if lookahead:                        # flush: repeat the last token so the final frames are emitted
        tokens = {s: torch.cat((v, v[:, -1:].expand(-1, lookahead, *v.shape[2:])), 1) for s, v in tokens.items()}
    length = tokens["root"].shape[1]
    latent_mask = torch.ones(1, length, dtype=torch.bool, device=device)
    start = 4 * (warmup + lookahead)
    frame_mask = torch.arange(4 * length, device=device)[None] < frames + start
    features = student(codec.codes_to_latents(tokens, latent_mask), latent_mask, 4 * length, frame_mask)
    return {s: v[:, start:start + frames] for s, v in features.items()}


@torch.no_grad()
def decode_physical_causal(codec, student, codes, frames, anchor, device):
    """Same outputs as alv.tokenizer.pipeline.decode_recording_physical, through the causal student."""
    import numpy as np
    from alv.tokenizer.physical import motion_arrays_from_features
    native = codec.denormalize_features(decode_codes_causal(codec, student, codes, frames, device))
    arrays = motion_arrays_from_features(native, valid_mask=torch.ones(1, frames, dtype=torch.bool, device=device),
                                         anchor=torch.as_tensor(np.asarray(anchor, np.float32), device=device).reshape(1, 3),
                                         contact_kind="logits", kinematics=codec.kinematics)
    fields = {name: getattr(arrays, name)[0].cpu().numpy() for name in
              ("qpos", "qvel", "kpt2gv_pose", "kpt_cvel_in_gv", "gv_vel", "gv2wrd_pose", "foot_contact", "valid_mask")}
    fields["foot_contact_logits"] = arrays.foot_contact_logits[0].cpu().numpy()
    fields["foot_contact_prob"] = arrays.foot_contact_probability[0].cpu().numpy()
    return fields
