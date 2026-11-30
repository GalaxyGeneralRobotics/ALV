"""Foot-skate supervision from the robot's floor-paired foot capsules.

The lowest support point changes during rolling, so differencing successive support positions is not a slip
velocity. Instead, a body-local point is selected from the target pose at the interval midpoint, and that same
point is moved with the predicted poses at both ends of the interval.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from alv.tokenizer.geometry import rotation_log


def _rotation_exp(vector: torch.Tensor) -> torch.Tensor:
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*vector.shape[:-1], 3, 3)
    angle = vector.norm(dim=-1)
    a = torch.sinc(angle / torch.pi)[..., None, None]
    b = (0.5 * torch.sinc(angle / (2 * torch.pi)).square())[..., None, None]
    return torch.eye(3, dtype=vector.dtype, device=vector.device) + a * skew + b * (skew @ skew)


class CapsuleFootContacts(nn.Module):
    """Six endpoint-sphere candidates per foot, from three floor-paired capsules."""

    endpoints: torch.Tensor
    radii: torch.Tensor
    normal: torch.Tensor

    def __init__(
        self,
        endpoints: torch.Tensor,
        radii: torch.Tensor,
        normal: torch.Tensor,
        *,
        geometry_hash: str,
        patch_tolerance_m: float = 0.001,
    ) -> None:
        super().__init__()
        if endpoints.shape != (2, 6, 3) or radii.shape != (2, 6) or normal.shape != (3,):
            raise ValueError("expected endpoints [2,6,3], radii [2,6], normal [3]")
        if not all(bool(torch.isfinite(x).all()) for x in (endpoints, radii, normal)):
            raise ValueError("contact geometry must be finite")
        if bool((radii <= 0).any()) or not bool(normal.norm() > 0):
            raise ValueError("positive capsule radii and a nonzero ground normal are required")
        if not math.isfinite(patch_tolerance_m) or patch_tolerance_m < 0:
            raise ValueError("patch tolerance must be finite and nonnegative")
        self.register_buffer("endpoints", endpoints.detach().clone())
        self.register_buffer("radii", radii.detach().clone())
        self.register_buffer("normal", (normal / normal.norm()).detach().clone())
        self.geometry_hash = geometry_hash
        self.patch_tolerance_m = patch_tolerance_m

    @classmethod
    def from_xml(cls, path: str | Path) -> CapsuleFootContacts:
        import mujoco  # type: ignore[import-untyped]

        xml = Path(path).expanduser().resolve(strict=True)
        model = mujoco.MjModel.from_xml_path(str(xml))
        floor = model.geom("floor").id
        if model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE or model.geom_bodyid[floor] != 0:
            raise ValueError("contact geometry requires a static world-attached ground plane")
        floor_rotation = np.zeros(9)
        mujoco.mju_quat2Mat(floor_rotation, model.geom_quat[floor])
        normal = floor_rotation.reshape(3, 3)[:, 2]
        pairs = {
            int(b if a == floor else a)
            for a, b in zip(model.pair_geom1, model.pair_geom2, strict=True)
            if floor in (a, b)
        }
        endpoints, radii = [], []
        for side in ("left", "right"):
            body = model.body(f"{side}_ankle_roll_link").id
            foot_endpoints, foot_radii = [], []
            expected = {model.geom(f"{side}_foot{n}_collision").id for n in (1, 2, 3)}
            if {g for g in pairs if model.geom_bodyid[g] == body} != expected:
                raise ValueError("expected exactly three floor-paired foot capsules per ankle")
            for geom in sorted(expected):
                if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_CAPSULE:
                    raise ValueError("only explicit floor-paired capsules are supported")
                rotation = np.zeros(9)
                mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
                radius, half_length = model.geom_size[geom, :2]
                axis = rotation.reshape(3, 3)[:, 2]
                for sign in (-1, 1):
                    foot_endpoints.append(model.geom_pos[geom] + sign * half_length * axis)
                    foot_radii.append(radius)
            endpoints.append(foot_endpoints)
            radii.append(foot_radii)
        hasher = hashlib.sha256(b"capsule-material-midpoint-v1\0" + xml.read_bytes())
        for array in (
            model.geom_type,
            model.geom_bodyid,
            model.geom_pos,
            model.geom_quat,
            model.geom_size,
            model.pair_geom1,
            model.pair_geom2,
        ):
            hasher.update(array.tobytes())
        return cls(
            torch.tensor(np.asarray(endpoints)),
            torch.tensor(radii),
            torch.tensor(normal),
            geometry_hash=hasher.hexdigest(),
        )

    def forward(
        self,
        predicted_position: torch.Tensor,
        predicted_rotation: torch.Tensor,
        *,
        target_position: torch.Tensor,
        target_rotation: torch.Tensor,
        target_contact: torch.Tensor,
        valid_mask: torch.Tensor,
        frequency: float,
    ) -> torch.Tensor:
        """Tangential foot speeds [B,T-1,2], zero unless the target foot is in contact at both frames.

        Contact points are selected from the target poses without gradient.
        """
        if predicted_position.ndim != 4 or predicted_position.shape[-2:] != (2, 3):
            raise ValueError("foot positions must have shape [B,T,2,3]")
        batch, frames = predicted_position.shape[:2]
        if target_position.shape != predicted_position.shape:
            raise ValueError("target/prediction position shapes must match")
        if predicted_rotation.shape != (batch, frames, 2, 3, 3) or target_rotation.shape != predicted_rotation.shape:
            raise ValueError("foot rotations must have shape [B,T,2,3,3]")
        if target_contact.shape != (batch, frames, 2) or target_contact.dtype != torch.bool:
            raise ValueError("target contacts must be Boolean [B,T,2], not logits or probabilities")
        if valid_mask.shape != (batch, frames) or valid_mask.dtype != torch.bool:
            raise ValueError("valid mask must be Boolean [B,T]")
        if not math.isfinite(frequency) or frequency <= 0:
            raise ValueError("frequency must be finite and positive")
        if frames < 2:
            return predicted_position[:, :0, :, 0]
        # FP32 minimum, including when caller is under BF16 autocast.
        dtype = torch.float64 if predicted_position.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=predicted_position.device.type, enabled=False):
            position = predicted_position.to(dtype)
            rotation = predicted_rotation.to(dtype)
            normal = self.normal.to(position)
            with torch.no_grad():
                truth_rotation = target_rotation.to(position)
                relative = truth_rotation[:, 1:] @ truth_rotation[:, :-1].transpose(-1, -2)
                midpoint = _rotation_exp(0.5 * rotation_log(relative)) @ truth_rotation[:, :-1]
                truth_position = target_position.to(position)
                midpoint_position = 0.5 * (truth_position[:, 1:] + truth_position[:, :-1])
                local_normal = torch.einsum("btfji,j->btfi", midpoint, normal)
                local_points = (
                    self.endpoints.to(position) - self.radii.to(position)[..., None] * local_normal[..., None, :]
                )
                world_points = midpoint_position[..., None, :] + torch.einsum(
                    "btfij,btfpj->btfpi", midpoint, local_points
                )
                height = (world_points * normal).sum(-1)
                selected = height <= height.amin(-1, keepdim=True) + self.patch_tolerance_m
            displacement = position[:, 1:] - position[:, :-1]
            point_displacement = displacement[..., None, :] + torch.einsum(
                "btfij,btfpj->btfpi", rotation[:, 1:] - rotation[:, :-1], local_points
            )
            tangential = point_displacement - (point_displacement * normal).sum(-1, keepdim=True) * normal
            speed = tangential.norm(dim=-1) * frequency
            speed = (speed * selected).sum(-1) / selected.sum(-1).clamp_min(1)
            active = target_contact[:, 1:] & target_contact[:, :-1]
            active = active & (valid_mask[:, 1:] & valid_mask[:, :-1])[..., None]
            return torch.where(active, speed, torch.zeros_like(speed))
