from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from alv.tokenizer.contact import CapsuleFootContacts
from alv.tokenizer.geometry import project_rotation_6d, rotation_log

# Terms that compare decoded motion (no regularizers or auxiliary predictions).
RECONSTRUCTION_LOSS_TERMS = (
    "root",
    "state",
    "keypoint",
    "integrated_root",
    "velocity",
    "acceleration",
    "jerk",
    "spectral",
    "contact",
    "foot_skate",
)


def reconstruction_objective(terms: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Weighted sum of the reconstruction terms, used to compare quantized and continuous decoding."""
    return torch.stack([terms[f"weighted_{name}"] for name in RECONSTRUCTION_LOSS_TERMS]).sum()


def geodesic_rotation_loss(pred_6d: torch.Tensor, target_6d: torch.Tensor) -> torch.Tensor:
    pred = project_rotation_6d(pred_6d)
    target = project_rotation_6d(target_6d)
    relative = pred.transpose(-1, -2) @ target
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    # atan2 has an exact zero at identity without acos's artificial clamp floor.
    skew = torch.stack(
        (
            relative[..., 2, 1] - relative[..., 1, 2],
            relative[..., 0, 2] - relative[..., 2, 0],
            relative[..., 1, 0] - relative[..., 0, 1],
        ),
        dim=-1,
    )
    sine = 0.5 * torch.linalg.vector_norm(skew, dim=-1)
    return torch.atan2(sine, cosine).abs()


def masked_mean(value: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return value.mean()
    expanded = mask.to(device=value.device, dtype=value.dtype)
    while expanded.ndim < value.ndim:
        expanded = expanded.unsqueeze(-1)
    expanded = expanded.expand_as(value)
    return (value * expanded).sum() / expanded.sum().clamp_min(1.0)


def masked_smooth_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    return masked_mean(F.smooth_l1_loss(pred, target, reduction="none"), mask)


PHYSICAL_DERIVATIVE_DIM = 77


def _physical_components(
    streams: Mapping[str, torch.Tensor],
    frequency: float,
    kinematics: Any | None = None,
    *,
    cache: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from alv.tokenizer.physical import _root_from_features

    root = streams["root"].float()
    xyz, quaternion, planar_rotation, orientation = _root_from_features(
        root, root.new_zeros((len(root), 3)), frequency=frequency
    )
    joints = torch.cat((streams["lower"][..., :12], streams["upper"][..., :17]), dim=-1).float()
    if kinematics is not None:
        qpos = torch.cat((xyz, quaternion, joints), dim=-1)
        world_keypoints, world_rotations = kinematics(qpos)
        if cache is not None:
            cache["keypoint_rotations"] = world_rotations
        return xyz, orientation, joints, world_keypoints
    local = []
    for stream, joint_count in (("lower", 12), ("upper", 17)):
        start = 2 * joint_count
        local.append(streams[stream][..., start : start + 21].reshape(*root.shape[:2], 7, 3).float())
    local_keypoints = torch.cat(local, dim=-2)
    world_keypoints = torch.einsum("btij,btkj->btki", planar_rotation, local_keypoints) + xyz.unsqueeze(-2)
    return xyz, orientation, joints, world_keypoints


def physical_derivative_features(
    streams: Mapping[str, torch.Tensor],
    *,
    order: int,
    horizon: int,
    frequency: float = 50.0,
    kinematics: Any | None = None,
    components: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Physical derivatives with geodesic root rotation and wrapped joints."""

    if order not in (1, 2, 3) or horizon <= 0:
        raise ValueError("physical derivative order must be 1, 2 or 3 and horizon must be positive")
    xyz, orientation, joints, keypoints = (
        _physical_components(streams, frequency, kinematics) if components is None else components
    )
    if xyz.shape[1] <= order * horizon:
        return xyz.new_empty((xyz.shape[0], 0, PHYSICAL_DERIVATIVE_DIM))
    scale = float(frequency) / float(horizon)
    linear = (xyz[:, horizon:] - xyz[:, :-horizon]) * scale
    relative = orientation[:, horizon:] @ orientation[:, :-horizon].transpose(-1, -2)
    angular = rotation_log(relative) * scale
    joint_delta = joints[:, horizon:] - joints[:, :-horizon]
    joint = torch.atan2(torch.sin(joint_delta), torch.cos(joint_delta)) * scale
    keypoint = (keypoints[:, horizon:] - keypoints[:, :-horizon]) * scale
    derivative = torch.cat((linear, angular, joint, keypoint.flatten(-2)), dim=-1)
    for _ in range(1, order):
        derivative = (derivative[:, horizon:] - derivative[:, :-horizon]) * scale
    return derivative


def _horizon_mask(mask: torch.Tensor | None, order: int, horizon: int) -> torch.Tensor | None:
    if mask is None:
        return None
    output = mask.bool()
    for _ in range(order):
        output = output[:, horizon:] & output[:, :-horizon]
    return output


def high_frequency_spectral_loss(
    prediction: Mapping[str, torch.Tensor],
    target: Mapping[str, torch.Tensor],
    valid_mask: torch.Tensor | None,
    *,
    frequency: float,
    cutoff_hz: float = 6.0,
    prediction_components: Any | None = None,
    target_components: Any | None = None,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    def spectral_state(streams: Mapping[str, torch.Tensor], components: Any | None) -> torch.Tensor:
        xyz, orientation, joints, keypoints = (
            _physical_components(streams, frequency) if components is None else components
        )
        return torch.cat(
            (xyz, orientation.flatten(-2), torch.sin(joints), torch.cos(joints), keypoints.flatten(-2)),
            dim=-1,
        )

    pred = spectral_state(prediction, prediction_components)
    truth = spectral_state(target, target_components)
    if scale is not None:
        pred, truth = pred / scale, truth / scale
    if valid_mask is None:
        lengths = torch.full((len(pred),), pred.shape[1], device=pred.device, dtype=torch.long)
    else:
        if valid_mask.shape != pred.shape[:2] or valid_mask.dtype != torch.bool:
            raise ValueError("spectral mask must be bool [B, T]")
        if bool((valid_mask[:, 1:] & ~valid_mask[:, :-1]).any()):
            raise ValueError("spectral mask must be a contiguous prefix")
        lengths = valid_mask.sum(-1)
    # Use the real temporal extent for Hann endpoints, FFT bins and power
    # normalization. Zero-padding before windowing introduces a false edge.
    total = pred.sum() * 0.0
    for length_value in lengths.unique().tolist():
        length = int(length_value)
        if length < 4:
            continue
        rows = (lengths == length).nonzero(as_tuple=False).flatten()
        a, b = pred[rows, :length], truth[rows, :length]
        a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
        window = torch.hann_window(length, periodic=False, device=pred.device, dtype=pred.dtype)
        pred_power = torch.fft.rfft(a * window[None, :, None], dim=1).abs().square()
        target_power = torch.fft.rfft(b * window[None, :, None], dim=1).abs().square()
        normalization = (window.square().sum() * length).clamp_min(1)
        frequencies = torch.fft.rfftfreq(length, d=1.0 / float(frequency)).to(pred.device)
        high = frequencies > float(cutoff_hz)
        weights = pred.new_full((len(frequencies),), 2.0)
        if length % 2 == 0:
            weights[-1] = 1.0
        pred_energy = (pred_power[:, high] * weights[high, None]).sum(1) / normalization
        target_energy = (target_power[:, high] * weights[high, None]).sum(1) / normalization
        loss = F.smooth_l1_loss(torch.log1p(pred_energy / 0.0025), torch.log1p(target_energy / 0.0025))
        total = total + loss * rows.numel()
    return total / max(len(pred), 1)


@dataclass(frozen=True)
class CodecLossWeights:
    root: float = 1.0
    state: float = 1.0
    auxiliary: float = 0.1
    keypoint: float = 2.0
    integrated_root: float = 1.0
    velocity: float = 0.5
    acceleration: float = 0.25
    jerk: float = 0.05
    spectral: float = 0.05
    contact: float = 0.5
    foot_skate: float = 0.5
    commitment: float = 0.25
    overlap: float = 0.1
    overlap_velocity: float = 0.2
    overlap_acceleration: float = 0.1
    latent_derivative: float = 0.1


class CodecLoss(nn.Module):
    """Codec loss used for evaluation, and the base of the training objective."""

    contact_pos_weight: torch.Tensor
    root_scale: torch.Tensor
    lower_scale: torch.Tensor
    upper_scale: torch.Tensor
    spectral_scale: torch.Tensor

    def __init__(
        self,
        *,
        weights: CodecLossWeights | None = None,
        frequency: float = 50.0,
        contact_pos_weight: Sequence[float] | None = None,
        lower_foot_keypoints: Sequence[int] | None = None,
        derivative_rms: Mapping[str, Sequence[float]] | None = None,
        normalization: Mapping[str, Any] | None = None,
        contact_geometry: CapsuleFootContacts | None = None,
    ) -> None:
        super().__init__()
        self.weights = weights or CodecLossWeights()
        self.frequency = float(frequency)
        if contact_pos_weight is None:
            self.register_buffer("contact_pos_weight", torch.ones(2), persistent=False)
        else:
            self.register_buffer(
                "contact_pos_weight",
                torch.as_tensor(contact_pos_weight, dtype=torch.float32).clamp(0.1, 10.0),
                persistent=False,
            )
        self.lower_foot_keypoints = tuple(int(x) for x in (lower_foot_keypoints or ()))
        self.contact_geometry = contact_geometry
        if self.lower_foot_keypoints:
            if self.lower_foot_keypoints != (3, 6):
                raise ValueError("material-contact supervision requires G1 ankle keypoints (3, 6)")
            if contact_geometry is None:
                raise ValueError("foot skating requires the foot contact geometry")
        derivative_rms = derivative_rms or {}
        normalization = normalization or {}
        for name, width in (("root", 11), ("lower", 129), ("upper", 139)):
            self.register_buffer(
                f"{name}_scale",
                torch.as_tensor(normalization.get(f"{name}_std", [1.0] * width), dtype=torch.float32).clamp_min(0.01),
                persistent=False,
            )
        self.register_buffer(
            "spectral_scale",
            torch.as_tensor(normalization.get("physical_spectral_rms", [1.0] * 112), dtype=torch.float32).clamp_min(
                1e-4
            ),
            persistent=False,
        )
        self.smoothness_multiplier = 1.0
        for name in ("velocity", "acceleration", "jerk"):
            value = torch.as_tensor(
                derivative_rms.get(name, [1.0] * PHYSICAL_DERIVATIVE_DIM),
                dtype=torch.float32,
            ).reshape(-1)
            if value.numel() != PHYSICAL_DERIVATIVE_DIM:
                raise ValueError(f"{name} derivative RMS must have width {PHYSICAL_DERIVATIVE_DIM}")
            if not torch.isfinite(value).all() or bool((value <= 0).any()):
                raise ValueError(f"{name} derivative RMS must be finite and positive")
            self.register_buffer(f"{name}_rms", value.clamp_min(1e-4), persistent=False)
            for horizon in (1, 2, 4):
                hvalue = torch.as_tensor(derivative_rms.get(f"{name}_h{horizon}", value), dtype=torch.float32)
                if hvalue.numel() != PHYSICAL_DERIVATIVE_DIM or not torch.isfinite(hvalue).all() or (hvalue <= 0).any():
                    raise ValueError(f"invalid {name} horizon-{horizon} derivative RMS")
                self.register_buffer(f"{name}_h{horizon}_rms", hvalue.clamp_min(1e-4), persistent=False)

    def _mean(self, value: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Masked mean over frames; the training objective weights clips equally instead."""
        return masked_mean(value, mask)

    def _smooth_l1(self, prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        return self._mean(F.smooth_l1_loss(prediction, target, reduction="none"), mask)

    def _latent_scale(self, difference: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (
            ((difference.detach().square() * mask[..., None]).sum((0, 1)) / mask.sum().clamp_min(1))
            .sqrt()
            .clamp_min(1e-4)
        )

    def _overlap_reduce(self, values: list[torch.Tensor], counts: list[int], total: int) -> torch.Tensor:
        return torch.stack(values).mean()

    def forward(
        self,
        recon: Mapping[str, torch.Tensor],
        target: Mapping[str, torch.Tensor],
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with torch.autocast(device_type=recon["root"].device.type, enabled=False):
            return self._physical_loss(
                {k: v.float() for k, v in recon.items()},
                {k: v.float() for k, v in target.items()},
                **kwargs,
            )

    def _physical_loss(
        self,
        recon: Mapping[str, torch.Tensor],
        target: Mapping[str, torch.Tensor],
        *,
        valid_mask: torch.Tensor | None = None,
        commitment: torch.Tensor | None = None,
        overlap_pair: tuple[Mapping[str, torch.Tensor], Mapping[str, torch.Tensor], torch.Tensor] | None = None,
        latent_pair: tuple[Mapping[str, torch.Tensor], Mapping[str, torch.Tensor], torch.Tensor] | None = None,
        kinematics: Any | None = None,
        physical_cache: Any | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        from alv.tokenizer.physical import _remove_yaw

        prediction_cache: dict[str, torch.Tensor] = {}
        target_cache: dict[str, torch.Tensor] = {}
        if physical_cache is None:
            pred = _physical_components(recon, self.frequency, kinematics, cache=prediction_cache)
            truth = _physical_components(target, self.frequency, kinematics, cache=target_cache)
        else:
            (pred, prediction_cache), (truth, target_cache) = physical_cache
        xyz, orientation, joints, keypoints = pred
        target_xyz, target_orientation, target_joints, target_keypoints = truth
        root = recon["root"]
        zero = root.new_zeros(())
        terms: dict[str, torch.Tensor] = {}
        pred_tilt = _remove_yaw(project_rotation_6d(root[..., 5:]))
        target_tilt = _remove_yaw(project_rotation_6d(target["root"][..., 5:]))
        terms["root"] = self._smooth_l1(
            root[..., :5] / self.root_scale[:5], target["root"][..., :5] / self.root_scale[:5], valid_mask
        ) + self._mean(rotation_log(pred_tilt @ target_tilt.transpose(-1, -2)).norm(dim=-1), valid_mask)

        joint_scale = torch.cat((self.lower_scale[:12], self.upper_scale[:17]))
        error = joints - target_joints
        error = torch.atan2(error.sin(), error.cos()) / joint_scale
        terms["state"] = self._smooth_l1(error, torch.zeros_like(error), valid_mask)
        auxiliary = []
        kp_scales = []
        for name, n in (("lower", 12), ("upper", 17)):
            scale = getattr(self, f"{name}_scale")
            rotation_start = 2 * n + 21
            for begin, end in ((n, rotation_start), (rotation_start + 42, recon[name].shape[-1])):
                auxiliary.append(
                    self._smooth_l1(
                        recon[name][..., begin:end] / scale[begin:end],
                        target[name][..., begin:end] / scale[begin:end],
                        valid_mask,
                    )
                )
            auxiliary.append(
                self._mean(
                    geodesic_rotation_loss(
                        recon[name][..., rotation_start : rotation_start + 42].reshape(*root.shape[:2], 7, 6),
                        target[name][..., rotation_start : rotation_start + 42].reshape(*root.shape[:2], 7, 6),
                    ),
                    valid_mask,
                )
            )
            kp_scales.append(scale[2 * n : 2 * n + 21].reshape(7, 3).square().mean(-1).sqrt().clamp_min(0.03))
        terms["auxiliary"] = torch.stack(auxiliary).mean()
        kp_scale = torch.cat(kp_scales)[..., None]
        terms["keypoint"] = self._smooth_l1(keypoints / kp_scale, target_keypoints / kp_scale, valid_mask)

        lengths = (
            torch.full((len(root),), root.shape[1], device=root.device, dtype=torch.long)
            if valid_mask is None
            else valid_mask.long().sum(-1).clamp_min(1)
        )
        batch = torch.arange(len(root), device=root.device)
        integrated = []
        for horizon in (10, 40, root.shape[1]):
            index = lengths.clamp_max(horizon) - 1
            scale = torch.cat((self.root_scale[:2] * (horizon / self.frequency), self.root_scale[2:3])).clamp_min(0.01)
            integrated.append(F.smooth_l1_loss(xyz[batch, index] / scale, target_xyz[batch, index] / scale))
            integrated.append(
                rotation_log(orientation[batch, index] @ target_orientation[batch, index].transpose(-1, -2))
                .norm(dim=-1)
                .mean()
            )
        terms["integrated_root"] = torch.stack(integrated).mean()
        terms.update(self._temporal_terms(recon, target, valid_mask, pred, truth))
        contact = F.binary_cross_entropy_with_logits(
            recon["contact"], target["contact"], pos_weight=self.contact_pos_weight, reduction="none"
        )
        terms["contact"] = self._mean(contact, valid_mask)
        terms["foot_skate"] = zero
        if self.lower_foot_keypoints and root.shape[1] > 1:
            if self.contact_geometry is None or "keypoint_rotations" not in prediction_cache:
                raise ValueError("foot skating requires forward-kinematics poses")
            mask = (
                torch.ones(root.shape[:2], dtype=torch.bool, device=root.device) if valid_mask is None else valid_mask
            )
            speed = self.contact_geometry(
                keypoints[..., self.lower_foot_keypoints, :],
                prediction_cache["keypoint_rotations"][..., self.lower_foot_keypoints, :, :],
                target_position=target_keypoints[..., self.lower_foot_keypoints, :],
                target_rotation=target_cache["keypoint_rotations"][..., self.lower_foot_keypoints, :, :],
                target_contact=target["contact"].bool(),
                valid_mask=mask,
                frequency=self.frequency,
            )
            terms["foot_skate"] = self._mean(speed, _horizon_mask(valid_mask, 1, 1))

        terms["commitment"] = zero if commitment is None else commitment
        terms["overlap"] = zero
        terms["overlap_velocity"] = zero
        terms["overlap_acceleration"] = zero
        if overlap_pair is not None:
            left, right, overlap_mask = overlap_pair
            poses: list[torch.Tensor] = []
            velocities: list[torch.Tensor] = []
            accelerations: list[torch.Tensor] = []
            pose_counts: list[int] = []
            velocity_counts: list[int] = []
            acceleration_counts: list[int] = []
            overlap_lengths = overlap_mask.sum(-1)
            begins = overlap_mask.long().argmax(-1)
            for size in overlap_lengths.unique().tolist():
                if size == 0:
                    continue
                rows = (overlap_lengths == size).nonzero().flatten()
                positions = begins[rows, None] + torch.arange(size, device=root.device)[None]
                if not bool(overlap_mask[rows[:, None], positions].all()):
                    raise ValueError("overlap must be one contiguous physical interval")
                left_interval = {k: v[rows[:, None], positions].float() for k, v in left.items()}
                right_interval = {k: v[rows[:, None], positions].float() for k, v in right.items()}
                # Both intervals are integrated from the same anchor.
                ap = _physical_components(left_interval, self.frequency, kinematics)
                bp = _physical_components(right_interval, self.frequency, kinematics)
                angle_error = ap[2] - bp[2]
                poses.append(
                    F.smooth_l1_loss(ap[0], bp[0])
                    + F.smooth_l1_loss(
                        torch.atan2(angle_error.sin(), angle_error.cos()) / joint_scale, torch.zeros_like(angle_error)
                    )
                    + rotation_log(ap[1] @ bp[1].transpose(-1, -2)).norm(dim=-1).mean()
                    + F.smooth_l1_loss(left_interval["contact"], right_interval["contact"])
                )
                pose_counts.append(len(rows))
                for order, name, output in ((1, "velocity", velocities), (2, "acceleration", accelerations)):
                    da = physical_derivative_features(
                        left_interval, order=order, horizon=1, frequency=self.frequency, components=ap
                    )
                    db = physical_derivative_features(
                        right_interval, order=order, horizon=1, frequency=self.frequency, components=bp
                    )
                    if da.shape[1]:
                        output.append(
                            F.smooth_l1_loss(da / getattr(self, f"{name}_h1_rms"), db / getattr(self, f"{name}_h1_rms"))
                        )
                        (velocity_counts if order == 1 else acceleration_counts).append(len(rows))
            terms["overlap"] = self._overlap_reduce(poses, pose_counts, len(root)) if poses else zero
            terms["overlap_velocity"] = (
                self._overlap_reduce(velocities, velocity_counts, len(root)) if velocities else zero
            )
            terms["overlap_acceleration"] = (
                self._overlap_reduce(accelerations, acceleration_counts, len(root)) if accelerations else zero
            )

        terms["latent_derivative"] = zero
        if latent_pair is not None:
            continuous, quantized, mask = latent_pair
            values = []
            for stream in ("root", "lower", "upper", "contact"):
                a = continuous[stream][:, 1:].float() - continuous[stream][:, :-1].float()
                b = quantized[stream][:, 1:].float() - quantized[stream][:, :-1].float()
                pair_mask = _horizon_mask(mask, 1, 1)
                assert pair_mask is not None
                scale = self._latent_scale(a, pair_mask)
                values.append(self._smooth_l1(b / scale, a.detach() / scale, pair_mask))
            terms["latent_derivative"] = torch.stack(values).mean()
        scheduled = {"velocity", "acceleration", "jerk", "spectral", "overlap_velocity", "overlap_acceleration"}
        weighted = {
            name: getattr(self.weights, name) * value * (self.smoothness_multiplier if name in scheduled else 1.0)
            for name, value in terms.items()
        }
        terms.update({f"weighted_{name}": value for name, value in weighted.items()})
        return torch.stack(list(weighted.values())).sum(), terms

    def _temporal_terms(
        self,
        recon: Mapping[str, torch.Tensor],
        target: Mapping[str, torch.Tensor],
        valid_mask: torch.Tensor | None,
        pred: Any,
        truth: Any,
    ) -> dict[str, torch.Tensor]:
        """Derivative and spectral terms; the training objective overrides them."""
        terms = {}
        for order, name in enumerate(("velocity", "acceleration", "jerk"), 1):
            values = []
            for horizon in (1, 2, 4):
                a = physical_derivative_features(
                    recon, order=order, horizon=horizon, frequency=self.frequency, components=pred
                )
                b = physical_derivative_features(
                    target, order=order, horizon=horizon, frequency=self.frequency, components=truth
                )
                if a.shape[1] == 0:
                    continue
                rms = getattr(self, f"{name}_h{horizon}_rms")
                values.append(masked_smooth_l1(a / rms, b / rms, _horizon_mask(valid_mask, order, horizon)))
            terms[name] = torch.stack(values).mean() if values else recon["root"].new_zeros(())
        terms["spectral"] = high_frequency_spectral_loss(
            recon,
            target,
            valid_mask,
            frequency=self.frequency,
            prediction_components=pred,
            target_components=truth,
            scale=self.spectral_scale,
        )
        return terms
