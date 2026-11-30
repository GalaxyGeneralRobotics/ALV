"""Finite-context decoding primitives shared by training and deployment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch.nn import functional as F

from alv.tokenizer.geometry import project_rotation_6d, rotation_log, safe_atan2
from alv.tokenizer.physical import _remove_yaw

def decoder_dependency_radius(
    depths: Sequence[int], *, kernel: int, mixer_layers: int, attention_radius: int, refiner_blocks: int
) -> int:
    """Frames on either side of a frame that its decoded value can depend on (the decoder halo it needs).

    Propagates integer dependencies backwards through the refiner, the decoder stages with their x2 upsampling
    stencil, and the local-attention mixer.
    """
    if len(depths) != 3 or kernel % 2 != 1 or attention_radius <= 0:
        raise ValueError("finite decoder support requires three stages and local attention")
    radius = kernel // 2

    def expand(indices: set[int], amount: int) -> set[int]:
        return {i + d for i in indices for d in range(-amount, amount + 1)}

    def parents(indices: set[int]) -> set[int]:
        return {p for i in indices for p in (i // 2, i // 2 + (-1 if i % 2 == 0 else 1))}

    reach = 0
    for phase in range(4):
        center = 4096 + phase
        # Four refiner convolutions plus two backward physical differences.
        refiner_radius = radius * refiner_blocks
        indices = set(range(center - refiner_radius - 2, center + refiner_radius + 1))
        for stage in (2, 1, 0):
            indices = expand(indices, radius * int(depths[stage]))
            if stage:
                indices = parents(expand(indices, 1))  # post-upsampling kernel three
        indices = expand(indices, mixer_layers * attention_radius)
        reach = max(reach, center - 4 * min(indices), 4 * max(indices) - center)
    return reach


def yaw_matrix(angle: torch.Tensor) -> torch.Tensor:
    c, s = angle.cos(), angle.sin()
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, o), -1).reshape(*angle.shape, 3, 3)


def heading_local_state(
    native: Mapping[str, torch.Tensor], mask: torch.Tensor, *, frequency: float = 50.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Refiner inputs (state, velocity, acceleration) of decoded features, without root integration.

    Angular increments and vector transport are expressed in the current heading frame, so each frame depends
    only on itself and the two preceding frames.
    """
    root = native["root"].float()
    joints = torch.cat((native["lower"][..., :12], native["upper"][..., :17]), -1).float()
    tilt = _remove_yaw(project_rotation_6d(root[..., 5:11]))
    rot6 = torch.cat((tilt[..., :, 0], tilt[..., :, 1]), -1)
    state = torch.cat(
        (root[..., :2] / frequency, root[..., 2:3], rot6, joints, native["contact"].float().sigmoid()), -1
    )
    dyaw = safe_atan2(root[..., 3], root[..., 4])
    pair = mask[:, 1:] & mask[:, :-1]
    local_relative = tilt[:, 1:] @ tilt[:, :-1].transpose(-1, -2) @ yaw_matrix(dyaw[:, 1:])
    angular = rotation_log(local_relative) * frequency
    linear = torch.cat((root[:, 1:, :2], (root[:, 1:, 2:3] - root[:, :-1, 2:3]) * frequency), -1)
    delta = joints[:, 1:] - joints[:, :-1]
    joint_velocity = torch.atan2(delta.sin(), delta.cos()) * frequency
    velocity = F.pad(torch.cat((linear, angular, joint_velocity), -1) * pair[..., None], (0, 0, 1, 0))
    transport = yaw_matrix(-dyaw[:, 1:])
    previous = velocity[:, :-1]
    previous = torch.cat(
        (
            (transport @ previous[..., :3, None])[..., 0],
            (transport @ previous[..., 3:6, None])[..., 0],
            previous[..., 6:],
        ),
        -1,
    )
    acceleration = F.pad((velocity[:, 1:] - previous) * frequency, (0, 0, 1, 0))
    triple = F.pad(mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2], (2, 0))[:, : mask.shape[1]]
    return state * mask[..., None], velocity * mask[..., None], acceleration * triple[..., None]


def quintic_fade(length: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if length <= 0:
        raise ValueError("positive overlap length required")
    if length == 1:
        return torch.full((1,), 0.5, device=device, dtype=dtype)
    u = torch.linspace(0, 1, length, device=device, dtype=dtype)
    return u**3 * (10 - 15 * u + 6 * u**2)


def blend_feature_windows(
    windows: Mapping[str, torch.Tensor], starts: torch.Tensor, masks: torch.Tensor, *, length: int
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Differentiable C2 blend without overlapping scatter/atomic additions.

    Inputs are [batch, windows, frames, channels], relative nonnegative starts,
    and real-frame prefix masks. Zero-support output positions stay masked.
    """
    if masks.ndim != 3 or masks.dtype != torch.bool or starts.shape != masks.shape[:2] or length <= 0:
        raise ValueError("invalid blend shapes, mask or output length")
    if bool((starts < 0).any()) or bool((starts[:, 1:] < starts[:, :-1]).any()):
        raise ValueError("blend starts must be nonnegative and ordered")
    if bool((masks[..., 1:] & ~masks[..., :-1]).any()):
        raise ValueError("core masks must be contiguous real-frame prefixes")
    if any(v.shape[:3] != masks.shape for v in windows.values()):
        raise ValueError("feature windows and masks disagree")
    output: dict[str, list[torch.Tensor]] = {k: [] for k in windows}
    output_masks = []
    for batch in range(masks.shape[0]):
        offsets = starts[batch].tolist()
        lengths = masks[batch].sum(-1).tolist()
        mass = torch.zeros(length, device=masks.device, dtype=torch.float32)
        values = {k: tensor.new_zeros((length, tensor.shape[-1]), dtype=torch.float32) for k, tensor in windows.items()}
        for slot, (start, real) in enumerate(zip(offsets, lengths, strict=True)):
            real = min(real, max(0, length - start))
            if not real:
                continue
            w = torch.ones(real, device=masks.device, dtype=torch.float32)
            if slot:
                overlap = min(real, max(0, offsets[slot - 1] + lengths[slot - 1] - start))
                if overlap:
                    w = torch.cat((quintic_fade(overlap, device=w.device, dtype=w.dtype), w[overlap:]))
            if slot + 1 < len(offsets):
                overlap = min(real, max(0, start + real - offsets[slot + 1]))
                if overlap:
                    fade = 1 - quintic_fade(overlap, device=w.device, dtype=w.dtype)
                    w = w * F.pad(fade, (real - overlap, 0), value=1)
            next_mass = mass[start : start + real] + w
            alpha = (w / next_mass.clamp_min(1e-12))[:, None]
            for name, tensor in windows.items():
                # Weighted running mean in lerp form: identical overlapping predictions stay bit-identical.
                previous = values[name][start : start + real].clone()
                values[name][start : start + real] = torch.lerp(
                    previous,
                    tensor[batch, slot, :real].float(),
                    alpha,
                )
            mass[start : start + real] = next_mass
        if not bool((mass > 0).any()):
            raise ValueError("each blend item must contain real frames")
        covered = mass > 0
        expected = torch.arange(length, device=mass.device) < max(s + n for s, n in zip(offsets, lengths, strict=True))
        if bool((expected & ~covered).any()):
            raise ValueError("C2 blend left a real frame uncovered")
        for name in windows:
            output[name].append(values[name])
        output_masks.append(covered)
    return {k: torch.stack(v) for k, v in output.items()}, torch.stack(output_masks)
