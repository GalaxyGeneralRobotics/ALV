"""Reconstruction terms of the training objective, without the auxiliary, overlap and commitment terms.

Same operations, reductions and scales as ``CodecLoss``; used for the comparison and stitched paths.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from alv.tokenizer.geometry import project_rotation_6d, rotation_log
from alv.tokenizer.losses import RECONSTRUCTION_LOSS_TERMS, _horizon_mask
from alv.tokenizer.physical import _remove_yaw
from alv.tokenizer.target_memo import memoized


def reconstruction_terms(objective, recon, target, *, valid_mask, physical_cache, memo):
    with torch.autocast(device_type=recon["root"].device.type, enabled=False):
        recon, target = ({k: v.float() for k, v in state.items()} for state in (recon, target))
        (pred, prediction_cache), (truth, target_cache) = physical_cache
        xyz, orientation, joints, keypoints = pred
        target_xyz, target_orientation, target_joints, target_keypoints = truth
        root = recon["root"]
        zero = root.new_zeros(())
        terms = {}
        pred_tilt = _remove_yaw(project_rotation_6d(root[..., 5:]))
        target_tilt = memoized(
            memo,
            "root_tilt",
            target["root"],
            lambda: _remove_yaw(project_rotation_6d(target["root"][..., 5:])),
        )
        terms["root"] = objective._smooth_l1(
            root[..., :5] / objective.root_scale[:5],
            target["root"][..., :5] / objective.root_scale[:5],
            valid_mask,
        ) + objective._mean(rotation_log(pred_tilt @ target_tilt.transpose(-1, -2)).norm(dim=-1), valid_mask)
        joint_scale = torch.cat((objective.lower_scale[:12], objective.upper_scale[:17]))
        error = joints - target_joints
        error = torch.atan2(error.sin(), error.cos()) / joint_scale
        terms["state"] = objective._smooth_l1(error, torch.zeros_like(error), valid_mask)

        def kp_scale():
            values = []
            for name, n in (("lower", 12), ("upper", 17)):
                scale = getattr(objective, f"{name}_scale")
                values.append(scale[2 * n : 2 * n + 21].reshape(7, 3).square().mean(-1).sqrt().clamp_min(0.03))
            return torch.cat(values)[..., None]

        keypoint_scale = memoized(memo, "keypoint_scale", (objective.lower_scale, objective.upper_scale), kp_scale)
        terms["keypoint"] = objective._smooth_l1(
            keypoints / keypoint_scale, target_keypoints / keypoint_scale, valid_mask
        )
        lengths = (
            torch.full((len(root),), root.shape[1], device=root.device, dtype=torch.long)
            if valid_mask is None
            else valid_mask.long().sum(-1).clamp_min(1)
        )
        batch = torch.arange(len(root), device=root.device)
        integrated = []
        for horizon in (10, 40, root.shape[1]):
            index = lengths.clamp_max(horizon) - 1
            scale = torch.cat(
                (objective.root_scale[:2] * (horizon / objective.frequency), objective.root_scale[2:3])
            ).clamp_min(0.01)
            integrated.append(F.smooth_l1_loss(xyz[batch, index] / scale, target_xyz[batch, index] / scale))
            integrated.append(
                rotation_log(orientation[batch, index] @ target_orientation[batch, index].transpose(-1, -2))
                .norm(dim=-1)
                .mean()
            )
        terms["integrated_root"] = torch.stack(integrated).mean()
        terms.update(objective._temporal_terms(recon, target, valid_mask, pred, truth))
        contact = F.binary_cross_entropy_with_logits(
            recon["contact"], target["contact"], pos_weight=objective.contact_pos_weight, reduction="none"
        )
        terms["contact"] = objective._mean(contact, valid_mask)
        terms["foot_skate"] = zero
        if objective.lower_foot_keypoints and root.shape[1] > 1:
            if objective.contact_geometry is None or "keypoint_rotations" not in prediction_cache:
                raise ValueError("foot skating requires forward-kinematics poses")
            mask = (
                torch.ones(root.shape[:2], dtype=torch.bool, device=root.device) if valid_mask is None else valid_mask
            )
            speed = objective.contact_geometry(
                keypoints[..., objective.lower_foot_keypoints, :],
                prediction_cache["keypoint_rotations"][..., objective.lower_foot_keypoints, :, :],
                target_position=target_keypoints[..., objective.lower_foot_keypoints, :],
                target_rotation=target_cache["keypoint_rotations"][..., objective.lower_foot_keypoints, :, :],
                target_contact=target["contact"].bool(),
                valid_mask=mask,
                frequency=objective.frequency,
            )
            terms["foot_skate"] = objective._mean(speed, _horizon_mask(valid_mask, 1, 1))
        if tuple(terms) != RECONSTRUCTION_LOSS_TERMS:
            raise ValueError("reconstruction terms differ from RECONSTRUCTION_LOSS_TERMS")
        scheduled = {"velocity", "acceleration", "jerk", "spectral", "overlap_velocity", "overlap_acceleration"}
        weighted = {
            name: getattr(objective.weights, name)
            * value
            * (objective.smoothness_multiplier if name in scheduled else 1.0)
            for name, value in terms.items()
        }
        terms.update({f"weighted_{name}": value for name, value in weighted.items()})
        return terms
