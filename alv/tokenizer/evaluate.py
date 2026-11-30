"""Whole-recording reconstruction evaluation of a codec on one split of its corpus.

Every recording is encoded and decoded exactly as at inference and scored against the tracked motion: joint
angles, keypoints and root motion over 160-frame horizons (after one SE(2) alignment each), contact F1,
smoothness, overlap agreement of neighbouring windows, code usage and residual energies. Recordings are sharded
over ranks; rank 0 writes and returns the report.
"""
from __future__ import annotations

import math
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from alv.tokenizer.artifacts import atomic_savez, atomic_write_json, finite_json, sha256_file, sha256_tensor_tree
from alv.tokenizer.codec import MotionCodec, TokenBatch
from alv.tokenizer.constants import STREAMS
from alv.tokenizer.contact import CapsuleFootContacts
from alv.tokenizer.evaluation_join import EvaluationJoin
from alv.tokenizer.features import pack_motion_streams, quat_to_matrix, wrap_angle
from alv.tokenizer.losses import CodecLoss, CodecLossWeights, reconstruction_objective
from alv.tokenizer.metrics import ContactCounts
from alv.tokenizer.pipeline import (
    DERIVATIVE_RMS,
    _load_stats,
    _padded_stream_window,
    _rotation_error_degrees,
    complete_window_starts,
    decode_recording_physical,
    diagnostic_boundaries,
    encode_recording,
    load_index,
    normalize_streams,
)
from alv.tokenizer.smoothness import fk_export_disagreement, motion_smoothness_metrics, summarize_group_bootstrap
from alv.tokenizer.training import distributed_ready

TARGET_KEYS = ("qpos", "qvel", "kpt2gv_pose", "kpt_cvel_in_gv", "gv_vel", "gv2wrd_pose", "foot_contact")
ERROR_ARRAYS = ("joint_error", "keypoint_error", "endpoint_error", "orientation_error")


def _rank() -> int:
    return dist.get_rank() if distributed_ready() else 0


def _world() -> int:
    return dist.get_world_size() if distributed_ready() else 1


def _denormalize_torch(streams: Mapping[str, torch.Tensor], stats: Mapping[str, np.ndarray]) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    for stream in STREAMS:
        value = streams[stream].float()
        if stream == "contact":
            output[stream] = value
        else:
            mean = torch.as_tensor(stats[f"{stream}_mean"], device=value.device, dtype=value.dtype)
            std = torch.as_tensor(stats[f"{stream}_std"], device=value.device, dtype=value.dtype)
            output[stream] = value * std + mean
    return output


def _world_keypoints(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    local = np.asarray(arrays["kpt2gv_pose"], dtype=np.float64)[..., :3, 3]
    transform = np.asarray(arrays["gv2wrd_pose"], dtype=np.float64)
    return np.einsum("tij,tkj->tki", transform[:, :3, :3], local) + transform[:, None, :3, 3]


def _yaw_rotation(yaw: float) -> np.ndarray:
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return np.asarray(((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64)


def _window_aligned_physical_errors(
    predicted: Mapping[str, np.ndarray], target: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Keypoint, 3.2 s root-endpoint and orientation errors over 160-frame horizons.

    Each horizon is aligned once (yaw and planar position at its first frame), so drift accumulated before the
    horizon does not count; otherwise a 3.2 s score would grow with the recording's duration.
    """
    predicted_qpos = np.asarray(predicted["qpos"], dtype=np.float64)
    target_qpos = np.asarray(target["qpos"], dtype=np.float64)
    predicted_world = _world_keypoints(predicted)
    target_world = _world_keypoints(target)
    predicted_rotation = quat_to_matrix(predicted_qpos[:, 3:7]).astype(np.float64)
    target_rotation = quat_to_matrix(target_qpos[:, 3:7]).astype(np.float64)
    keypoint_errors, endpoint_errors, orientation_errors = [], [], []
    for start in complete_window_starts(len(target_qpos)):
        end = min(start + 160, len(target_qpos))
        predicted_yaw = math.atan2(predicted_rotation[start, 1, 0], predicted_rotation[start, 0, 0])
        target_yaw = math.atan2(target_rotation[start, 1, 0], target_rotation[start, 0, 0])
        alignment = _yaw_rotation(target_yaw - predicted_yaw)
        predicted_origin = np.array([*predicted_qpos[start, :2], 0.0])
        target_origin = np.array([*target_qpos[start, :2], 0.0])
        aligned = np.einsum("ij,tkj->tki", alignment, predicted_world[start:end] - predicted_origin) + target_origin
        keypoint_errors.append(np.linalg.norm(aligned - target_world[start:end], axis=-1).reshape(-1))
        aligned_rotation = np.einsum("ij,tjk->tik", alignment, predicted_rotation[start:end])
        orientation_errors.append(_rotation_error_degrees(aligned_rotation, target_rotation[start:end]))
        if end - start == 160:
            predicted_delta = predicted_qpos[end - 1, :2] - predicted_qpos[start, :2]
            target_delta = target_qpos[end - 1, :2] - target_qpos[start, :2]
            endpoint_errors.append(float(np.linalg.norm(alignment[:2, :2] @ predicted_delta - target_delta)))
    return {
        "keypoint_error": np.concatenate(keypoint_errors).astype(np.float32),
        "endpoint_error": np.asarray(endpoint_errors, dtype=np.float32),
        "orientation_error": np.concatenate(orientation_errors).astype(np.float32),
    }


def _update_code_usage(usage: Mapping[str, torch.Tensor], tokens: TokenBatch, codec: MotionCodec) -> None:
    for stream in STREAMS:
        quantizer = codec.quantizers[stream]
        value = tokens.codes[stream][0, : int(tokens.lengths[0])]
        for level in range(quantizer.active_levels):
            for head in range(quantizer.heads):
                usage[stream][level, head] += torch.bincount(
                    value[:, level, head], minlength=quantizer.codebook_size
                ).to(dtype=torch.float64)


def _window_diagnostics(
    codec: MotionCodec,
    normalized: Mapping[str, np.ndarray],
    stats: Mapping[str, np.ndarray],
    loss_module: CodecLoss,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Per-window quantized vs. continuous objective, RVQ residual energies and overlap agreement."""
    objective = np.zeros(3, dtype=np.float64)
    residual_sums = {
        stream: torch.zeros(codec.quantizers[stream].levels + 1, device=device, dtype=torch.float64)
        for stream in STREAMS
    }
    residual_counts = {stream: torch.zeros_like(value) for stream, value in residual_sums.items()}
    encoded_windows = []
    for start in complete_window_starts(len(normalized["root"])):
        window, mask_np = _padded_stream_window(normalized, start, 160)
        tensor_streams = {stream: torch.from_numpy(value).unsqueeze(0).to(device) for stream, value in window.items()}
        frame_mask = torch.from_numpy(mask_np).unsqueeze(0).to(device)
        context, context_mask = _padded_stream_window(normalized, start - 72, 304)
        context_kwargs = {
            "context_streams": {name: torch.from_numpy(value).unsqueeze(0).to(device) for name, value in context.items()},
            "context_valid_mask": torch.from_numpy(context_mask).unsqueeze(0).to(device),
            "view_offsets": torch.zeros((1, 1), device=device, dtype=torch.long),
        }
        # Full precision, as in encoding: BF16 encoder activations can change nearest-code assignments.
        with torch.no_grad():
            quantized = codec(tensor_streams, frame_mask, quantize=True, **context_kwargs)
            continuous = codec(tensor_streams, frame_mask, quantize=False, **context_kwargs)
            embeddings = codec.codes_to_latents(quantized["codes"], quantized["valid_mask"])
            target = _denormalize_torch(tensor_streams, stats)
            _, quantized_terms = loss_module(
                _denormalize_torch(quantized["recon"], stats), target, valid_mask=frame_mask, commitment=None,
                kinematics=codec.kinematics,
            )
            _, continuous_terms = loss_module(
                _denormalize_torch(continuous["recon"], stats), target, valid_mask=frame_mask, commitment=None,
                kinematics=codec.kinematics,
            )
        frame_count = int(frame_mask.sum())
        token_count = int(quantized["valid_mask"].sum())
        objective += (
            float(reconstruction_objective(quantized_terms)) * frame_count,
            float(reconstruction_objective(continuous_terms)) * frame_count,
            frame_count,
        )
        for stream in STREAMS:
            residual_sums[stream] += quantized["quantizer_outputs"][stream].residual_energy.double() * token_count
            residual_counts[stream] += token_count
        encoded_windows.append(
            (
                start // codec.temporal_stride,
                token_count,
                {stream: quantized["codes"][stream][0, :token_count].detach().cpu() for stream in STREAMS},
                {stream: embeddings[stream][0, :token_count].detach().float().cpu() for stream in STREAMS},
            )
        )

    # Agreement of neighbouring windows on the tokens they share: over the whole overlap, and over its central half.
    counts = np.zeros(10, dtype=np.float64)
    for (left_start, left_count, left_codes, left_embeddings), (right_start, right_count, right_codes, right_embeddings) in zip(
        encoded_windows, encoded_windows[1:], strict=False
    ):
        overlap_start = max(left_start, right_start)
        overlap_end = min(left_start + left_count, right_start + right_count)
        margin = (overlap_end - overlap_start) // 4
        for global_index in range(overlap_start, overlap_end):
            position_equal = embedding_equal = True
            for stream in STREAMS:
                active = codec.quantizers[stream].active_levels
                matches = (
                    left_codes[stream][global_index - left_start, :active]
                    == right_codes[stream][global_index - right_start, :active]
                )
                counts[2] += int(matches.sum())
                counts[3] += matches.numel()
                position_equal = position_equal and bool(matches.all())
                embedding_equal = embedding_equal and torch.equal(
                    left_embeddings[stream][global_index - left_start],
                    right_embeddings[stream][global_index - right_start],
                )
            counts[[0, 6]] += (int(position_equal), int(embedding_equal))
            counts[[1, 7]] += 1
            if overlap_start + margin <= global_index < overlap_end - margin:
                counts[[4, 8]] += (int(position_equal), int(embedding_equal))
                counts[[5, 9]] += 1
    return {"objective": objective, "residual_sums": residual_sums, "residual_counts": residual_counts, "overlap": counts}


def _mean(values: np.ndarray) -> float | None:
    return float(np.mean(values)) if values.size else None


def _p95(values: np.ndarray) -> float | None:
    return float(np.quantile(values, 0.95)) if values.size else None


def _ratio(numerator: Any, denominator: Any) -> float | None:
    return float(numerator / denominator) if denominator > 0 else None


def evaluate_codec(
    codec: MotionCodec, config: Any, output: str | Path, *, device: torch.device, split: str = "val"
) -> dict[str, Any] | None:
    """Evaluate ``codec`` on ``split`` of the corpus in ``config.paths``; rank 0 writes and returns the report."""
    output = Path(output).expanduser().resolve()
    rows = [row for row in load_index(config.paths["index_path"]) if row.split == split]
    if not rows:
        raise RuntimeError(f"no {split} recordings to evaluate")
    stats, _, _ = _load_stats(config.paths["stats_path"])
    was_training = codec.training
    codec.eval()
    before = sha256_tensor_tree(codec.state_dict())
    digests: list[str | None] = [before]
    if distributed_ready():
        digests = [None] * _world()
        dist.all_gather_object(digests, before)
    if len(set(digests)) != 1:
        raise RuntimeError("codec state differs across evaluation ranks")
    shard_dir = output.parent / f".{output.name}.shards"
    if distributed_ready():
        # The join directory's identity is agreed now, while the ranks are still in step: once they work through
        # their uneven shards, they must meet through files only, not in a timed collective (NCCL's timeout would
        # end the ranks that finish first).
        invocation = [uuid.uuid4().hex if _rank() == 0 else None]
        dist.broadcast_object_list(invocation, src=0)
        shard_dir = shard_dir / str(invocation[0])

    loss_config = config.loss
    positive_rate = np.asarray(stats["contact_mean"], dtype=np.float32)
    loss_module = CodecLoss(
        weights=CodecLossWeights(**{name: float(loss_config[name]) for name in CodecLossWeights.__dataclass_fields__}),
        frequency=50.0,
        contact_pos_weight=np.clip((1.0 - positive_rate) / np.maximum(positive_rate, 1e-6), 0.1, 10.0).tolist(),
        lower_foot_keypoints=loss_config["lower_foot_keypoints"],
        derivative_rms={name: stats[f"physical_{name}_rms"].tolist() for name in DERIVATIVE_RMS},
        normalization=stats,
        contact_geometry=CapsuleFootContacts.from_xml(config.paths["robot_xml"])
        if loss_config["lower_foot_keypoints"]
        else None,
    ).to(device)
    derivative_rms = {name: stats[f"physical_{name}_rms"] for name in ("velocity", "acceleration", "jerk")}

    errors: dict[str, list[np.ndarray]] = {name: [] for name in ERROR_ARRAYS}
    contact = ContactCounts.zeros(2, device=device)
    usage = {
        stream: torch.zeros(q.levels, q.heads, q.codebook_size, device=device, dtype=torch.float64)
        for stream, q in codec.quantizers.items()
    }
    objective = torch.zeros(3, device=device, dtype=torch.float64)
    residual_sums = {s: torch.zeros(codec.quantizers[s].levels + 1, device=device, dtype=torch.float64) for s in STREAMS}
    residual_counts = {stream: torch.zeros_like(value) for stream, value in residual_sums.items()}
    overlap = torch.zeros(10, device=device, dtype=torch.float64)
    records: list[dict[str, Any]] = []
    for row in rows[_rank() :: _world()]:
        if sha256_file(row.tracked_path) != row.tracked_sha256:
            raise ValueError(f"{row.tracked_path}: recording changed after indexing")
        with np.load(row.tracked_path, allow_pickle=False) as archive:
            raw_streams, anchor = pack_motion_streams(archive, 0, row.num_frames)
            target = {name: np.asarray(archive[name]).copy() for name in TARGET_KEYS}
        normalized = normalize_streams(raw_streams, stats)
        tokens = encode_recording(codec, normalized, device=device)
        _update_code_usage(usage, tokens, codec)
        predicted = decode_recording_physical(codec, tokens, anchor, device=device)
        if not all(np.isfinite(np.asarray(v)).all() for v in predicted.values() if np.asarray(v).dtype.kind in "fci"):
            raise FloatingPointError(f"{row.motion_id}: decoded motion is non-finite")
        record: dict[str, Any] = {
            "motion_id": row.motion_id,
            "group_id": row.group_id,
            "dataset_id": row.dataset_id,
            **motion_smoothness_metrics(
                predicted,
                target,
                window_starts=diagnostic_boundaries(row.num_frames).tolist(),
                derivative_rms=derivative_rms,
                spectral_rms=np.asarray(stats["physical_spectral_rms"]),
                high_frequency_reference_rms=float(stats["physical_high_frequency_reference_rms"]),
                frequency=50.0,
            ),
        }
        with torch.no_grad():
            fk_position, fk_rotation = codec.kinematics(
                torch.from_numpy(np.asarray(predicted["qpos"], dtype=np.float32)).unsqueeze(0).to(device)
            )
        record["fk_export_position_max_m"], record["fk_export_orientation_max_deg"] = fk_export_disagreement(
            predicted, fk_position[0].float().cpu().numpy(), fk_rotation[0].float().cpu().numpy()
        )
        joint_delta = wrap_angle(predicted["qpos"][:, 7:36] - target["qpos"][:, 7:36])
        record["joint_angle_mae_rad"] = float(np.abs(joint_delta).mean())
        records.append(record)
        errors["joint_error"].append(np.abs(joint_delta).reshape(-1).astype(np.float32))
        for name, values in _window_aligned_physical_errors(predicted, target).items():
            errors[name].append(values)
        contact.update(
            torch.from_numpy(predicted["foot_contact_logits"]).unsqueeze(0).to(device),
            torch.from_numpy(target["foot_contact"]).unsqueeze(0).to(device),
        )
        diagnostics = _window_diagnostics(codec, normalized, stats, loss_module, device=device)
        objective += torch.from_numpy(diagnostics["objective"]).to(device)
        overlap += torch.from_numpy(diagnostics["overlap"]).to(device)
        for stream in STREAMS:
            residual_sums[stream] += diagnostics["residual_sums"][stream]
            residual_counts[stream] += diagnostics["residual_counts"][stream]

    if distributed_ready():
        # Ranks finish uneven shards at different times; join through files rather than a timed collective.
        EvaluationJoin(shard_dir / "ready", _rank(), _world()).wait()
    atomic_savez(
        shard_dir / f"rank_{_rank():04d}.npz",
        {name: np.concatenate(values) if values else np.empty(0, np.float32) for name, values in errors.items()},
    )
    gathered_records: list[list[dict[str, Any]] | None] = [records]
    if distributed_ready():
        for tensor in (objective, overlap, contact.true_positive, contact.false_positive,
                       contact.false_negative, contact.true_negative, *usage.values(), *residual_sums.values(),
                       *residual_counts.values()):
            dist.all_reduce(tensor)
        gathered_records = [None] * _world()
        dist.all_gather_object(gathered_records, records)
        dist.barrier()
    if sha256_tensor_tree(codec.state_dict()) != before:
        raise RuntimeError("evaluation changed the codec state")
    codec.train(was_training)
    if _rank() != 0:
        return None

    arrays: dict[str, list[np.ndarray]] = {name: [] for name in ERROR_ARRAYS}
    for process_rank in range(_world()):
        path = shard_dir / f"rank_{process_rank:04d}.npz"
        with np.load(path, allow_pickle=False) as archive:
            for name in ERROR_ARRAYS:
                if archive[name].size:
                    arrays[name].append(np.asarray(archive[name], dtype=np.float64))
    shutil.rmtree(output.parent / f".{output.name}.shards", ignore_errors=True)
    error = {name: np.concatenate(chunks) if chunks else np.empty(0) for name, chunks in arrays.items()}
    quantized_objective = float(objective[0] / objective[2].clamp_min(1.0))
    continuous_objective = float(objective[1] / objective[2].clamp_min(1.0))

    first_active, head_active, dead_values, residual_decreases, usage_report, residual_report = [], [], [], [], {}, {}
    for stream in STREAMS:
        quantizer = codec.quantizers[stream]
        fractions = []
        for level in range(quantizer.active_levels):
            fractions.append([])
            for head in range(quantizer.heads):
                fraction = float((usage[stream][level, head] > 0).sum() / quantizer.codebook_size)
                fractions[-1].append(fraction)
                head_active.append(fraction)
                if level == 0:
                    first_active.append(fraction)
                book = quantizer.codebooks[level]
                dead_values.append(float((book.ema_cluster_size[head] < book.dead_code_threshold).float().mean()))
        usage_report[stream] = {"active_levels": quantizer.active_levels, "active_code_fraction": fractions}
        energies = (residual_sums[stream] / residual_counts[stream].clamp_min(1.0)).cpu().tolist()
        enabled = energies[: quantizer.active_levels + 1]
        decreases = [bool(enabled[i + 1] < enabled[i]) for i in range(len(enabled) - 1)]
        residual_decreases.extend(decreases)
        residual_report[stream] = {"energy": enabled, "strictly_decreases_by_level": decreases}
    bits = sum(q.levels * q.heads * math.log2(q.codebook_size) for q in codec.quantizers.values())

    records = sorted(
        (record for rank_records in gathered_records for record in rank_records or []),
        key=lambda record: (record["dataset_id"], record["group_id"], record["motion_id"]),
    )
    report = {
        "split": split,
        "recordings": len(records),
        "metrics": {
            "joint_angle_mae_mean_rad": _mean(error["joint_error"]),
            "joint_angle_mae_p95_rad": _p95(error["joint_error"]),
            "world_keypoint_error_mean_m": _mean(error["keypoint_error"]),
            "world_keypoint_error_p95_m": _p95(error["keypoint_error"]),
            "root_endpoint_3p2s_xy_error_mean_m": _mean(error["endpoint_error"]),
            "root_endpoint_3p2s_xy_error_p95_m": _p95(error["endpoint_error"]),
            "root_orientation_error_mean_deg": _mean(error["orientation_error"]),
            **contact.compute(),
            "quantized_composite_objective": quantized_objective,
            "continuous_composite_objective": continuous_objective,
            "quantized_to_continuous_ratio": quantized_objective / max(continuous_objective, 1e-12),
            "overlap_token_exact_agreement": _ratio(overlap[4], overlap[5]),
            "overlap_all_token_exact_agreement": _ratio(overlap[0], overlap[1]),
            "overlap_id_agreement": _ratio(overlap[2], overlap[3]),
            "overlap_embedding_exact_agreement": _ratio(overlap[6], overlap[7]),
            "overlap_center_embedding_exact_agreement": _ratio(overlap[8], overlap[9]),
        },
        "smoothness": {"overall": summarize_group_bootstrap(records), "recordings": records},
        "quantizer": {
            "maximum_theoretical_bitrate_kbps": bits * (50.0 / codec.temporal_stride) / 1000.0,
            "first_level_active_code_fraction": float(np.mean(first_active)) if first_active else 0.0,
            "minimum_head_active_code_fraction": min(head_active, default=0.0),
            "dead_code_fraction": float(np.mean(dead_values)) if dead_values else 1.0,
            "usage": usage_report,
            "residual_energy": residual_report,
        },
        "checks": {
            "all_rvq_levels_active": all(q.active_levels == q.levels for q in codec.quantizers.values()),
            "all_codebooks_initialized": all(bool(b.initialized) for q in codec.quantizers.values() for b in q.codebooks),
            "residual_energy_decreases_each_enabled_level": bool(residual_decreases and all(residual_decreases)),
        },
    }
    report = finite_json(report)
    atomic_write_json(output, report)
    return report
