from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from alv.tokenizer.constants import LOWER_JOINTS, UPPER_JOINTS
from alv.tokenizer.geometry import project_rotation_6d, rotation_log, safe_atan2

G1_KEYPOINT_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)


def _quaternion_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    quaternion = F.normalize(quaternion, dim=-1)
    w, x, y, z = quaternion.unbind(dim=-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*quaternion.shape[:-1], 3, 3)


def _axis_angle_matrix(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    axis = F.normalize(axis, dim=-1)
    x, y, z = axis.unbind(dim=-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*axis.shape[:-1], 3, 3)
    identity = torch.eye(3, device=angle.device, dtype=angle.dtype)
    identity = identity.expand(*angle.shape, 3, 3)
    sine = torch.sin(angle)[..., None, None]
    cosine = torch.cos(angle)[..., None, None]
    return identity + sine * skew + (1.0 - cosine) * (skew @ skew)


class G1ForwardKinematics(nn.Module):
    """Pure-Torch G1 forward kinematics whose buffers are generated from the MuJoCo model."""

    body_parent: torch.Tensor
    body_position: torch.Tensor
    body_quaternion: torch.Tensor
    body_joint_index: torch.Tensor
    body_joint_axis: torch.Tensor
    body_joint_position: torch.Tensor
    keypoint_body: torch.Tensor

    def __init__(
        self,
        *,
        body_parent: torch.Tensor,
        body_position: torch.Tensor,
        body_quaternion: torch.Tensor,
        body_joint_index: torch.Tensor,
        body_joint_axis: torch.Tensor,
        body_joint_position: torch.Tensor,
        keypoint_body: torch.Tensor,
        root_body: int,
        xml_sha256: str,
    ) -> None:
        super().__init__()
        self.register_buffer("body_parent", body_parent.long())
        self.register_buffer("body_position", body_position.float())
        self.register_buffer("body_quaternion", body_quaternion.float())
        self.register_buffer("body_joint_index", body_joint_index.long())
        self.register_buffer("body_joint_axis", body_joint_axis.float())
        self.register_buffer("body_joint_position", body_joint_position.float())
        self.register_buffer("keypoint_body", keypoint_body.long())
        self.root_body = int(root_body)
        self.xml_sha256 = str(xml_sha256)
        self._cache_topology()

    def _cache_topology(self) -> None:
        # Host-side copies of the integer tree, so the forward pass never reads device tensors per body.
        self._parents = tuple(self.body_parent.cpu().tolist())
        self._joints = tuple(self.body_joint_index.cpu().tolist())

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._cache_topology()

    @classmethod
    def from_xml(cls, path: str | Path) -> G1ForwardKinematics:
        import mujoco  # type: ignore[import-untyped]

        xml_path = Path(path).expanduser().resolve(strict=True)
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        if model.nq != 36 or model.nv != 35:
            raise ValueError(f"{xml_path}: expected G1 nq=36/nv=35, got {model.nq}/{model.nv}")
        body_joint_index = torch.full((model.nbody,), -1, dtype=torch.long)
        body_joint_axis = torch.zeros(model.nbody, 3, dtype=torch.float32)
        body_joint_position = torch.zeros(model.nbody, 3, dtype=torch.float32)
        root_body = -1
        for body in range(1, model.nbody):
            joint_count = int(model.body_jntnum[body])
            joint_start = int(model.body_jntadr[body])
            for joint in range(joint_start, joint_start + joint_count):
                qpos_address = int(model.jnt_qposadr[joint])
                if qpos_address == 0:
                    root_body = body
                    continue
                joint_index = qpos_address - 7
                if not 0 <= joint_index < 29:
                    raise ValueError(f"{xml_path}: unsupported joint qpos address {qpos_address}")
                if int(body_joint_index[body]) >= 0:
                    raise ValueError(f"{xml_path}: multiple hinge joints on body {body}")
                body_joint_index[body] = joint_index
                body_joint_axis[body] = torch.as_tensor(model.jnt_axis[joint], dtype=torch.float32)
                body_joint_position[body] = torch.as_tensor(model.jnt_pos[joint], dtype=torch.float32)
        if root_body < 0:
            raise ValueError(f"{xml_path}: no free root joint found")
        keypoint_body = torch.as_tensor([model.body(name).id for name in G1_KEYPOINT_BODIES], dtype=torch.long)
        hasher = hashlib.sha256(xml_path.read_bytes())
        for array in (
            model.body_parentid,
            model.body_pos,
            model.body_quat,
            model.jnt_qposadr,
            model.jnt_axis,
            model.jnt_pos,
            model.qpos0,
            model.jnt_range,
        ):
            hasher.update(array.tobytes())
        digest = hasher.hexdigest()
        return cls(
            body_parent=torch.as_tensor(model.body_parentid, dtype=torch.long),
            body_position=torch.as_tensor(model.body_pos, dtype=torch.float32),
            body_quaternion=torch.as_tensor(model.body_quat, dtype=torch.float32),
            body_joint_index=body_joint_index,
            body_joint_axis=body_joint_axis,
            body_joint_position=body_joint_position,
            keypoint_body=keypoint_body,
            root_body=root_body,
            xml_sha256=digest,
        )

    def forward(self, qpos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if qpos.shape[-1] != 36:
            raise ValueError("G1 FK requires qpos width 36")
        positions: list[torch.Tensor] = []
        rotations: list[torch.Tensor] = []
        identity = torch.eye(3, device=qpos.device, dtype=qpos.dtype).expand(*qpos.shape[:-1], 3, 3)
        positions.append(torch.zeros(*qpos.shape[:-1], 3, device=qpos.device, dtype=qpos.dtype))
        rotations.append(identity)
        rest_rotation = _quaternion_to_matrix(self.body_quaternion.to(qpos))
        for body in range(1, len(self._parents)):
            if body == self.root_body:
                positions.append(qpos[..., :3])
                rotations.append(_quaternion_to_matrix(qpos[..., 3:7]))
                continue
            parent_position, parent_rotation = positions[self._parents[body]], rotations[self._parents[body]]
            offset = self.body_position[body].to(qpos)
            base_position = parent_position + torch.einsum("...ij,j->...i", parent_rotation, offset)
            base_rotation = parent_rotation @ rest_rotation[body]
            joint_index = self._joints[body]
            if joint_index >= 0:
                joint_rotation = _axis_angle_matrix(
                    self.body_joint_axis[body].to(qpos).expand(*qpos.shape[:-1], 3), qpos[..., 7 + joint_index]
                )
                joint_position = self.body_joint_position[body].to(qpos)
                rotated_joint_position = torch.einsum("...ij,j->...i", joint_rotation, joint_position)
                base_position = base_position + torch.einsum(
                    "...ij,...j->...i", base_rotation, joint_position - rotated_joint_position
                )
                base_rotation = base_rotation @ joint_rotation
            positions.append(base_position)
            rotations.append(base_rotation)
        all_positions = torch.stack(positions, dim=-2)
        all_rotations = torch.stack(rotations, dim=-3)
        return all_positions[..., self.keypoint_body, :], all_rotations[..., self.keypoint_body, :, :]


@dataclass(frozen=True)
class MotionArrays:
    qpos: torch.Tensor
    qvel: torch.Tensor
    kpt2gv_pose: torch.Tensor
    kpt_cvel_in_gv: torch.Tensor
    gv_vel: torch.Tensor
    gv2wrd_pose: torch.Tensor
    foot_contact_logits: torch.Tensor
    foot_contact_probability: torch.Tensor
    foot_contact: torch.Tensor
    valid_mask: torch.Tensor


def _matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """Differentiable rotation matrix to wxyz quaternion (nonnegative w) conversion.

    Only the numerically best-conditioned quaternion component is used.  This
    avoids differentiating through ``sqrt(0)`` for the three inactive branches
    at identity and at exact half-turn rotations.
    """

    m00, m01, m02 = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 0, 2]
    m10, m11, m12 = matrix[..., 1, 0], matrix[..., 1, 1], matrix[..., 1, 2]
    m20, m21, m22 = matrix[..., 2, 0], matrix[..., 2, 1], matrix[..., 2, 2]
    squared_components = torch.stack(
        (
            1.0 + m00 + m11 + m22,
            1.0 + m00 - m11 - m22,
            1.0 - m00 + m11 - m22,
            1.0 - m00 - m11 + m22,
        ),
        dim=-1,
    )
    # A finite floor is important even for branches that are later deselected:
    # autograd can otherwise encounter an infinite sqrt derivative multiplied
    # by a zero branch gradient.
    component_floor = torch.finfo(matrix.dtype).eps
    component_magnitude = torch.sqrt(squared_components.clamp_min(component_floor))
    candidates = torch.stack(
        (
            torch.stack(
                (
                    component_magnitude[..., 0].square(),
                    m21 - m12,
                    m02 - m20,
                    m10 - m01,
                ),
                dim=-1,
            ),
            torch.stack(
                (
                    m21 - m12,
                    component_magnitude[..., 1].square(),
                    m10 + m01,
                    m02 + m20,
                ),
                dim=-1,
            ),
            torch.stack(
                (
                    m02 - m20,
                    m10 + m01,
                    component_magnitude[..., 2].square(),
                    m12 + m21,
                ),
                dim=-1,
            ),
            torch.stack(
                (
                    m10 - m01,
                    m02 + m20,
                    m12 + m21,
                    component_magnitude[..., 3].square(),
                ),
                dim=-1,
            ),
        ),
        dim=-2,
    )
    candidates = candidates / (2.0 * component_magnitude.clamp_min(0.1).unsqueeze(-1))
    best_component = component_magnitude.argmax(dim=-1)
    selector = F.one_hot(best_component, num_classes=4).to(device=matrix.device, dtype=matrix.dtype)
    quaternion = (candidates * selector.unsqueeze(-1)).sum(dim=-2)
    quaternion = F.normalize(quaternion, dim=-1)
    return torch.where(quaternion[..., :1] < 0.0, -quaternion, quaternion)


def _yaw_matrix(yaw: torch.Tensor) -> torch.Tensor:
    cosine, sine = torch.cos(yaw), torch.sin(yaw)
    zero, one = torch.zeros_like(yaw), torch.ones_like(yaw)
    return torch.stack(
        (
            torch.stack((cosine, -sine, zero), dim=-1),
            torch.stack((sine, cosine, zero), dim=-1),
            torch.stack((zero, zero, one), dim=-1),
        ),
        dim=-2,
    )


def _remove_yaw(matrix: torch.Tensor) -> torch.Tensor:
    """Differentiably remove the heading from a rotation (the tilt part of robot_root)."""

    residual_yaw = safe_atan2(matrix[..., 1, 0], matrix[..., 0, 0])
    return _yaw_matrix(-residual_yaw) @ matrix


def _root_from_features(
    root: torch.Tensor,
    anchor: torch.Tensor,
    *,
    frequency: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, frames = root.shape[:2]
    if root.shape[-1] != 11:
        raise ValueError("robot_root root features must have width 11")
    if anchor.shape != (batch, 3):
        raise ValueError(f"anchor must have shape [{batch},3] containing x,y,yaw")
    delta_yaw = safe_atan2(root[..., 3], root[..., 4])
    delta_yaw = torch.cat((torch.zeros_like(delta_yaw[:, :1]), delta_yaw[:, 1:]), dim=1)
    yaw = anchor[:, 2:3] + torch.cumsum(delta_yaw, dim=1)
    local_velocity = torch.cat((torch.zeros_like(root[:, :1, :2]), root[:, 1:, :2]), dim=1)
    cosine, sine = torch.cos(yaw), torch.sin(yaw)
    world_displacement = torch.stack(
        (
            cosine * local_velocity[..., 0] - sine * local_velocity[..., 1],
            sine * local_velocity[..., 0] + cosine * local_velocity[..., 1],
        ),
        dim=-1,
    ) / float(frequency)
    xy = anchor[:, None, :2] + torch.cumsum(world_displacement, dim=1)
    position = torch.cat((xy, root[..., 2:3]), dim=-1)
    tilt = _remove_yaw(project_rotation_6d(root[..., 5:11]))
    gravity_rotation = _yaw_matrix(yaw)
    body_rotation = gravity_rotation @ tilt
    quaternion = _matrix_to_quaternion(body_rotation)
    return position, quaternion, gravity_rotation, body_rotation


def _root_velocity(position: torch.Tensor, body_rotation: torch.Tensor, *, frequency: float) -> torch.Tensor:
    velocity = torch.zeros((*position.shape[:2], 6), device=position.device, dtype=position.dtype)
    if position.shape[1] < 2:
        return velocity
    linear = (position[:, 1:] - position[:, :-1]) * float(frequency)
    relative = body_rotation[:, 1:] @ body_rotation[:, :-1].transpose(-1, -2)
    angular = rotation_log(relative) * float(frequency)
    velocity[:, 1:, :3] = linear
    velocity[:, 1:, 3:6] = angular
    return velocity


def _motion_arrays_from_features_fp32(
    streams: Mapping[str, torch.Tensor],
    *,
    valid_mask: torch.Tensor,
    anchor: torch.Tensor,
    contact_kind: str,
    frequency: float,
    kinematics: G1ForwardKinematics,
) -> MotionArrays:
    first = streams["root"]
    batch, frames = first.shape[:2]
    if valid_mask.shape != (batch, frames) or valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must be a bool [B,T] tensor")
    if contact_kind != "logits":
        raise ValueError("decoded codec contacts must be declared explicitly as logits")
    position, quaternion, gravity_rotation, body_rotation = _root_from_features(first, anchor, frequency=frequency)
    root_velocity = _root_velocity(position, body_rotation, frequency=frequency)
    qpos = first.new_zeros((batch, frames, 36))
    qvel = first.new_zeros((batch, frames, 35))
    qpos[..., :3] = position
    qpos[..., 3:7] = quaternion
    qvel[..., :6] = root_velocity
    for stream_name, joints in (("lower", LOWER_JOINTS), ("upper", UPPER_JOINTS)):
        qpos[..., 7 + torch.as_tensor(joints, device=first.device)] = streams[stream_name][..., : len(joints)]
    if frames > 1:
        joint_delta = qpos[:, 1:, 7:] - qpos[:, :-1, 7:]
        qvel[:, 1:, 6:] = torch.atan2(torch.sin(joint_delta), torch.cos(joint_delta)) * float(frequency)
    # Keypoint poses and velocities come from forward kinematics of the decoded qpos, in the gravity frame.
    world_position, world_rotation = kinematics(qpos)
    inverse_gravity = gravity_rotation.transpose(-1, -2)
    keypoint_pose = (
        torch.eye(4, device=first.device, dtype=first.dtype).view(1, 1, 1, 4, 4).expand(batch, frames, 14, 4, 4).clone()
    )
    keypoint_pose[..., :3, :3] = torch.einsum("btij,btkjl->btkil", inverse_gravity, world_rotation)
    local_position = world_position - position.unsqueeze(-2)
    keypoint_pose[..., :3, 3] = torch.einsum("btij,btkj->btki", inverse_gravity, local_position)
    keypoint_velocity = first.new_zeros((batch, frames, 14, 6))
    if frames > 1:
        world_linear = (world_position[:, 1:] - world_position[:, :-1]) * float(frequency)
        relative = world_rotation[:, 1:] @ world_rotation[:, :-1].transpose(-1, -2)
        world_angular = rotation_log(relative) * float(frequency)
        current_inverse_gravity = inverse_gravity[:, 1:]
        keypoint_velocity[:, 1:, :, :3] = torch.einsum("btij,btkj->btki", current_inverse_gravity, world_angular)
        keypoint_velocity[:, 1:, :, 3:] = torch.einsum("btij,btkj->btki", current_inverse_gravity, world_linear)
    gv_pose = torch.eye(4, device=first.device, dtype=first.dtype).view(1, 1, 4, 4).expand(batch, frames, 4, 4).clone()
    gv_pose[..., :3, :3] = gravity_rotation
    gv_pose[..., :3, 3] = position
    contact_logits = streams["contact"]
    contact_probability = torch.sigmoid(contact_logits)
    frame_weight = valid_mask.unsqueeze(-1).to(first)
    return MotionArrays(
        qpos=qpos * frame_weight,
        qvel=qvel * frame_weight,
        kpt2gv_pose=keypoint_pose * valid_mask[..., None, None, None].to(first),
        kpt_cvel_in_gv=keypoint_velocity * valid_mask[..., None, None].to(first),
        gv_vel=root_velocity[..., :3] * frame_weight,
        gv2wrd_pose=gv_pose * valid_mask[..., None, None].to(first),
        foot_contact_logits=contact_logits * frame_weight,
        foot_contact_probability=contact_probability * frame_weight,
        foot_contact=(contact_logits >= 0.0) & valid_mask.unsqueeze(-1),
        valid_mask=valid_mask,
    )


def motion_arrays_from_features(
    streams: Mapping[str, torch.Tensor],
    *,
    valid_mask: torch.Tensor,
    anchor: torch.Tensor,
    contact_kind: str,
    kinematics: G1ForwardKinematics,
    frequency: float = 50.0,
) -> MotionArrays:
    """Differentiable reconstruction of tracked-motion arrays from (denormalized) stream features.

    Runs in FP32 regardless of autocast, so decoding is identical in training, evaluation and export.
    """

    if set(streams) != {"root", "lower", "upper", "contact"}:
        raise ValueError("streams must contain root/lower/upper/contact exactly")
    first = streams["root"]
    with torch.autocast(device_type=first.device.type, enabled=False):
        return _motion_arrays_from_features_fp32(
            {name: value.float() for name, value in streams.items()},
            valid_mask=valid_mask,
            anchor=anchor.float(),
            contact_kind=contact_kind,
            frequency=frequency,
            kinematics=kinematics,
        )
