"""Codec reconstruction validation of a training checkpoint (``alv.tokenizer.evaluate``).

  torchrun --nproc_per_node 8 -m alv.tokenizer.train.validate --checkpoint RUN/checkpoint-*.pt --split test --out O.json
      [--weights ema|raw]

The report (metrics, smoothness, code usage, residual energies) is written to ``--out`` with the checkpoint's
selection ranking. The corpus, statistics and robot model are the ones recorded in the checkpoint and must be
unchanged.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch

from alv.tokenizer.artifacts import atomic_write_json
from alv.tokenizer.evaluate import evaluate_codec

from .spec import artifact_hashes, load_checkpoint


def quality_ranking(report):
    """Checkpoint-selection key of an evaluation report (lower is better).

    (worst ratio of any metric to its target, mean normalized smoothness error, joint-angle MAE). A metric that is
    undefined or a failed structural check ranks as infinitely bad.
    """
    m, q, s = report["metrics"], report["quantizer"], report["smoothness"]["overall"]
    ratios = []

    def upper(value, limit):
        ratios.append(float(value) / limit if value is not None and math.isfinite(float(value)) else math.inf)

    def lower(value, limit):
        ratios.append(
            limit / max(float(value), 1e-15) if value is not None and math.isfinite(float(value)) else math.inf
        )

    for key, limit in (
        ("joint_angle_mae_mean_rad", 0.008),
        ("joint_angle_mae_p95_rad", 0.025),
        ("world_keypoint_error_mean_m", 0.012),
        ("world_keypoint_error_p95_m", 0.035),
        ("root_endpoint_3p2s_xy_error_mean_m", 0.012),
        ("root_endpoint_3p2s_xy_error_p95_m", 0.035),
        ("root_orientation_error_mean_deg", 0.35),
        ("quantized_to_continuous_ratio", 1.10),
    ):
        upper(m[key], limit)
    lower(m["contact_f1"], 0.96)
    for key, lo, hi, p95 in (
        ("acceleration_energy_ratio", 0.85, 1.15, 1.5),
        ("jerk_energy_ratio", 0.8, 1.2, 1.75),
        ("high_frequency_energy_ratio", 0.8, 1.2, 1.5),
    ):
        if s.get(key, {}).get("median") is not None:
            lower(s[key]["median"], lo)
            upper(s[key]["median"], hi)
            upper(s[key]["p95"], p95)
    for key, stat, limit in (
        ("normalized_acceleration_error", "mean", 0.35),
        ("normalized_jerk_error", "mean", 0.5),
        ("joint_qvel_consistency_rmse", "mean", 0.1),
        ("joint_qvel_consistency_rmse", "p95", 0.25),
        ("window_boundary_acceleration_ratio", "p95", 1.10),
        ("window_boundary_jerk_ratio", "p95", 1.15),
    ):
        if s.get(key, {}).get(stat) is not None:
            upper(s[key][stat], limit)
    for key, mean, p95 in (
        ("acceleration_stationary_error", 0.1, 0.2),
        ("jerk_stationary_error", 0.15, 0.3),
        ("high_frequency_stationary_error", 0.02, 0.05),
    ):
        if s.get(key, {}).get("mean") is not None:
            upper(s[key]["mean"], mean)
            upper(s[key]["p95"], p95)
    for key, limit in (
        ("window_boundary_acceleration_stationary_error", 0.2),
        ("window_boundary_jerk_stationary_error", 0.3),
    ):
        if s.get(key, {}).get("p95") is not None:
            upper(s[key]["p95"], limit)
    for key, limit in (
        ("overlap_token_exact_agreement", 0.95),
        ("overlap_all_token_exact_agreement", 0.75),
        ("overlap_embedding_exact_agreement", 0.75),
        ("overlap_center_embedding_exact_agreement", 0.95),
    ):
        lower(m[key], limit)
    lower(q["first_level_active_code_fraction"], 0.3)
    lower(q["minimum_head_active_code_fraction"], 0.1)
    upper(q["dead_code_fraction"], 0.05)
    upper(q["maximum_theoretical_bitrate_kbps"], 8.0)
    records = report["smoothness"]["recordings"]
    upper(max((r.get("fk_export_position_max_m", math.inf) for r in records), default=math.inf), 0.001)
    upper(max((r.get("fk_export_orientation_max_deg", math.inf) for r in records), default=math.inf), 0.1)
    procedural = ("all_rvq_levels_active", "all_codebooks_initialized", "residual_energy_decreases_each_enabled_level")
    if not all(report["checks"][k] for k in procedural):
        ratios.append(math.inf)
    active = [
        float(r["high_frequency_energy_ratio"]) for r in records if r.get("high_frequency_energy_ratio") is not None
    ]
    spectral = (
        float(np.abs(np.log(np.maximum(active, 1e-12))).mean())
        if active
        else float(s["high_frequency_stationary_error"]["mean"] or 0) / 0.02
    )
    score = float(
        np.mean([s["normalized_acceleration_error"]["mean"] / 0.35, s["normalized_jerk_error"]["mean"] / 0.5, spectral])
    )
    return max(ratios), score, float(m["joint_angle_mae_mean_rad"])


def main():
    from alv.tokenizer.runtime import configure_deterministic_runtime, device_for_local_rank, initialize_distributed

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="a checkpoint written by alv.tokenizer.train.train")
    p.add_argument("--weights", default="ema", choices=["ema", "raw"])
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    configure_deterministic_runtime()
    _, _, local_rank = initialize_distributed("nccl")
    device = device_for_local_rank(local_rank)
    torch.set_num_threads(4)
    model, config, info = load_checkpoint(a.checkpoint, device, a.weights)
    if artifact_hashes(config) != info["artifact_hashes"]:
        raise ValueError("the corpus, statistics or robot model differ from the ones the checkpoint was trained on")
    report = evaluate_codec(model, config, a.out, device=device, split=a.split)
    if report is not None:
        report.update(checkpoint=dict(sha256=info["sha256"], weights=a.weights, completed_updates=info["completed"]),
                      selection_ranking=list(quality_ranking(report)))
        atomic_write_json(a.out, report)
        m = report["metrics"]
        print(json.dumps({k: m[k] for k in ("joint_angle_mae_mean_rad", "world_keypoint_error_mean_m",
                                            "root_endpoint_3p2s_xy_error_mean_m", "contact_f1")}, indent=1))


if __name__ == "__main__":
    main()
