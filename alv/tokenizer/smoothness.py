from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from alv.tokenizer.features import quat_to_matrix, wrap_angle
from alv.tokenizer.geometry import rotation_log_numpy

DERIVATIVE_NAMES = ("velocity", "acceleration", "jerk")
DERIVATIVE_DIM = 77


def _world_keypoints(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    local = np.asarray(arrays["kpt2gv_pose"], dtype=np.float64)[..., :3, 3]
    transform = np.asarray(arrays["gv2wrd_pose"], dtype=np.float64)
    return np.einsum("tij,tkj->tki", transform[:, :3, :3], local) + transform[:, None, :3, 3]


def deterministic_qvel(qpos: np.ndarray, *, frequency: float = 50.0) -> np.ndarray:
    qpos = np.asarray(qpos, dtype=np.float64)
    if qpos.ndim != 2 or qpos.shape[1] != 36:
        raise ValueError("qpos must have shape [T,36]")
    qvel = np.zeros((len(qpos), 35), dtype=np.float64)
    if len(qpos) < 2:
        return qvel
    qvel[1:, :3] = np.diff(qpos[:, :3], axis=0) * float(frequency)
    rotation = quat_to_matrix(qpos[:, 3:7]).astype(np.float64)
    relative = rotation[1:] @ np.swapaxes(rotation[:-1], -1, -2)
    qvel[1:, 3:6] = rotation_log_numpy(relative) * float(frequency)
    qvel[1:, 6:] = wrap_angle(np.diff(qpos[:, 7:], axis=0)) * float(frequency)
    return qvel


def physical_derivatives(
    arrays: Mapping[str, np.ndarray],
    *,
    order: int,
    frequency: float = 50.0,
) -> np.ndarray:
    if order not in (1, 2, 3):
        raise ValueError("derivative order must be 1, 2 or 3")
    qpos = np.asarray(arrays["qpos"], dtype=np.float64)
    keypoints = _world_keypoints(arrays)
    if len(qpos) <= order:
        return np.empty((0, DERIVATIVE_DIM), dtype=np.float64)
    velocity = deterministic_qvel(qpos, frequency=frequency)
    result = np.concatenate(
        (
            velocity[1:, :6],
            velocity[1:, 6:],
            np.diff(keypoints, axis=0).reshape(len(qpos) - 1, -1) * frequency,
        ),
        axis=-1,
    )
    for _ in range(1, order):
        result = np.diff(result, axis=0) * float(frequency)
    return result


def _spectral_state(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    qpos = np.asarray(arrays["qpos"], dtype=np.float64)
    rotation = quat_to_matrix(qpos[:, 3:7]).astype(np.float64).reshape(len(qpos), 9)
    joints = qpos[:, 7:]
    return np.concatenate(
        (qpos[:, :3], rotation, np.sin(joints), np.cos(joints), _world_keypoints(arrays).reshape(len(qpos), -1)),
        axis=-1,
    )


def _high_frequency_energy(
    arrays: Mapping[str, np.ndarray],
    frequency: float,
    cutoff_hz: float = 6.0,
    scale: np.ndarray | None = None,
) -> float:
    state = _spectral_state(arrays)
    if scale is not None:
        state = state / np.asarray(scale)
    return _high_frequency_state_energy(state, frequency, cutoff_hz)


def _high_frequency_state_energy(state: np.ndarray, frequency: float, cutoff_hz: float = 6.0) -> float:
    return float(high_frequency_power_by_dimension(state, frequency, cutoff_hz).mean())


def high_frequency_power_by_dimension(state: np.ndarray, frequency: float = 50.0, cutoff_hz: float = 6.0) -> np.ndarray:
    """Hann-corrected band power, used identically for training statistics and scoring."""
    if len(state) < 4:
        return np.zeros(state.shape[-1], dtype=np.float64)
    state = state - state.mean(axis=0, keepdims=True)
    spectrum = np.fft.rfft(state * np.hanning(len(state))[:, None], axis=0)
    power = np.square(np.abs(spectrum))
    frequencies = np.fft.rfftfreq(len(state), d=1.0 / float(frequency))
    normalization = max(float(np.square(np.hanning(len(state))).sum()) * len(state), 1)
    selected = frequencies > cutoff_hz
    weights = np.full(len(frequencies), 2.0)
    # A real FFT's Nyquist bin has no negative-frequency partner.
    if len(state) % 2 == 0:
        weights[-1] = 1.0
    return (power[selected] * weights[selected, None]).sum(axis=0) / normalization


def _safe_energy_ratio(prediction: np.ndarray, target: np.ndarray, threshold: float = 1e-8) -> tuple[float, float]:
    predicted_energy = float(np.mean(np.square(prediction))) if prediction.size else 0.0
    target_energy = float(np.mean(np.square(target))) if target.size else 0.0
    absolute_error = float(np.sqrt(np.mean(np.square(prediction - target)))) if prediction.size else 0.0
    if target_energy <= threshold:
        return math.nan, absolute_error
    return predicted_energy / target_energy, absolute_error


def motion_smoothness_metrics(
    prediction: Mapping[str, np.ndarray],
    target: Mapping[str, np.ndarray],
    *,
    window_starts: Sequence[int],
    derivative_rms: Mapping[str, np.ndarray] | None = None,
    spectral_rms: np.ndarray | None = None,
    high_frequency_reference_rms: float = 1.0,
    frequency: float = 50.0,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    derivative_rms = derivative_rms or {}
    predicted_derivatives: dict[str, np.ndarray] = {}
    target_derivatives: dict[str, np.ndarray] = {}
    for order, name in enumerate(DERIVATIVE_NAMES, start=1):
        predicted = physical_derivatives(prediction, order=order, frequency=frequency)
        truth = physical_derivatives(target, order=order, frequency=frequency)
        predicted_derivatives[name] = predicted
        target_derivatives[name] = truth
        rms = np.asarray(derivative_rms.get(name, np.ones(DERIVATIVE_DIM)), dtype=np.float64).reshape(1, -1)
        normalized_truth, normalized_prediction = truth / rms, predicted / rms
        ratio, _ = _safe_energy_ratio(normalized_prediction, normalized_truth, threshold=0.05**2)
        absolute = float(np.sqrt(np.mean(np.square(predicted - truth)))) if predicted.size else math.nan
        metrics[f"{name}_energy_ratio"] = ratio
        metrics[f"{name}_absolute_rmse"] = absolute
        metrics[f"normalized_{name}_error"] = float(np.sqrt(np.mean(np.square((predicted - truth) / rms))))
        target_activity = float(np.sqrt(np.mean(normalized_truth**2))) if truth.size else math.nan
        stationary = math.isfinite(target_activity) and target_activity < 0.05
        metrics[f"{name}_target_activity"] = target_activity
        metrics[f"{name}_stationary"] = float(stationary)
        metrics[f"{name}_stationary_error"] = metrics[f"normalized_{name}_error"] if stationary else math.nan
        for component, component_slice in (("root", slice(0, 6)), ("joint", slice(6, 35)), ("keypoint", slice(35, 77))):
            metrics[f"{component}_{name}_rmse"] = float(
                np.sqrt(np.mean(np.square(predicted[:, component_slice] - truth[:, component_slice])))
            )
    predicted_hf = _high_frequency_energy(prediction, frequency, scale=spectral_rms)
    target_hf = _high_frequency_energy(target, frequency, scale=spectral_rms)
    if not math.isfinite(high_frequency_reference_rms) or high_frequency_reference_rms <= 0:
        raise ValueError("high-frequency reference RMS must be finite and positive")
    target_hf_activity = math.sqrt(target_hf) / high_frequency_reference_rms
    hf_stationary = target_hf_activity < 0.05
    metrics["high_frequency_energy_ratio"] = predicted_hf / target_hf if not hf_stationary else math.nan
    metrics["high_frequency_absolute_error"] = abs(predicted_hf - target_hf)
    metrics["high_frequency_target_activity"] = target_hf_activity
    metrics["high_frequency_target_normalized_amplitude_rms"] = math.sqrt(target_hf)
    metrics["high_frequency_training_reference_rms"] = high_frequency_reference_rms
    metrics["high_frequency_stationary"] = float(hf_stationary)
    metrics["high_frequency_stationary_error"] = (
        math.sqrt(
            _high_frequency_state_energy(
                (_spectral_state(prediction) - _spectral_state(target))
                / (np.ones(112) if spectral_rms is None else spectral_rms),
                frequency,
            )
        )
        / high_frequency_reference_rms
        if hf_stationary
        else math.nan
    )
    expected_qvel = deterministic_qvel(np.asarray(prediction["qpos"]), frequency=frequency)
    exported_qvel = np.asarray(prediction["qvel"], dtype=np.float64)
    metrics["joint_qvel_consistency_rmse"] = float(
        np.sqrt(np.mean(np.square(exported_qvel[:, 6:] - expected_qvel[:, 6:])))
    )
    predicted_world = _world_keypoints(prediction)
    contact = np.asarray(prediction["foot_contact"], dtype=bool)
    if len(predicted_world) > 1:
        foot_speed = np.linalg.norm(np.diff(predicted_world[:, (3, 6), :], axis=0), axis=-1) * frequency
        active = contact[1:]
        metrics["contact_foot_speed_mean"] = float(foot_speed[active].mean()) if active.any() else 0.0
        metrics["contact_foot_speed_p95"] = float(np.quantile(foot_speed[active], 0.95)) if active.any() else 0.0
    else:
        metrics["contact_foot_speed_mean"] = 0.0
        metrics["contact_foot_speed_p95"] = 0.0
    for order, name in ((2, "acceleration"), (3, "jerk")):
        values, targets = predicted_derivatives[name], target_derivatives[name]
        rms = np.asarray(derivative_rms.get(name, np.ones(DERIVATIVE_DIM))).reshape(1, -1)
        active_ratios, quiet_errors = [], []
        for start in window_starts:
            if start <= 0:
                continue
            center = start - order
            lo, hi = max(0, center - 2), min(len(values), center + 3)
            if hi <= lo:
                continue
            a, b = values[lo:hi] / rms, targets[lo:hi] / rms
            activity = float(np.sqrt(np.mean(b * b)))
            if activity < 0.05:
                quiet_errors.append(float(np.sqrt(np.mean((a - b) ** 2))))
            else:
                # Boundary energy relative to the target's boundary energy.
                active_ratios.append(float(np.mean(a * a) / np.mean(b * b)))
        metrics[f"window_boundary_{name}_ratio"] = (
            float(np.quantile(active_ratios, 0.95)) if active_ratios else math.nan
        )
        metrics[f"window_boundary_{name}_stationary_error"] = (
            float(np.quantile(quiet_errors, 0.95)) if quiet_errors else math.nan
        )
        metrics[f"window_boundary_{name}_active_count"] = float(len(active_ratios))
        metrics[f"window_boundary_{name}_stationary_count"] = float(len(quiet_errors))
    return metrics


def fk_export_disagreement(
    prediction: Mapping[str, np.ndarray],
    fk_world_position: np.ndarray,
    fk_world_rotation: np.ndarray,
) -> tuple[float, float]:
    exported_world_position = _world_keypoints(prediction)
    gv = np.asarray(prediction["gv2wrd_pose"], dtype=np.float64)
    local_rotation = np.asarray(prediction["kpt2gv_pose"], dtype=np.float64)[..., :3, :3]
    exported_world_rotation = np.einsum("tij,tkjl->tkil", gv[:, :3, :3], local_rotation)
    position_error = float(np.max(np.linalg.norm(exported_world_position - fk_world_position, axis=-1)))
    relative = np.swapaxes(exported_world_rotation, -1, -2) @ fk_world_rotation
    orientation_error = float(np.degrees(np.linalg.norm(rotation_log_numpy(relative), axis=-1)).max())
    return position_error, orientation_error


def summarize_group_bootstrap(
    records: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int = 1_000,
    seed: int = 0,
) -> dict[str, dict[str, float | int | None]]:
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    metric_names = sorted(
        {
            key
            for record in records
            for key, value in record.items()
            if key not in {"group_id", "dataset_id", "motion_id"} and isinstance(value, (float, int))
        }
    )
    output: dict[str, dict[str, float | int | None]] = {}
    generator = np.random.default_rng(seed)
    for metric in metric_names:
        values = np.asarray(
            [float(record[metric]) for record in records if isinstance(record.get(metric), (float, int))],
            dtype=np.float64,
        )
        values = values[np.isfinite(values)]
        groups: dict[str, list[float]] = {}
        for record in records:
            if not isinstance(record.get(metric), (float, int)) or not math.isfinite(float(record[metric])):
                continue
            groups.setdefault(str(record["group_id"]), []).append(float(record[metric]))
        group_values = np.asarray([np.median(value) for value in groups.values()], dtype=np.float64)
        if values.size == 0 or group_values.size == 0:
            output[metric] = {
                "count": 0,
                "excluded_count": sum(metric in record for record in records),
                "groups": 0,
                "mean": None,
                "median": None,
                "p95": None,
                "mean_ci95_low": None,
                "mean_ci95_high": None,
                "p95_ci95_low": None,
                "p95_ci95_high": None,
                "median_ci95_low": None,
                "median_ci95_high": None,
            }
            continue
        group_arrays = [np.asarray(value) for value in groups.values()]
        draws = generator.integers(0, len(group_arrays), size=(bootstrap_samples, len(group_arrays)))
        bootstraps = [np.concatenate([group_arrays[i] for i in draw]) for draw in draws]
        medians = np.asarray([np.median(value) for value in bootstraps])
        means = np.asarray([np.mean(value) for value in bootstraps])
        p95s = np.asarray([np.quantile(value, 0.95) for value in bootstraps])
        output[metric] = {
            "count": int(values.size),
            "excluded_count": sum(metric in record for record in records) - int(values.size),
            "groups": int(group_values.size),
            "median": float(np.median(values)),
            "p95": float(np.quantile(values, 0.95)),
            "mean": float(np.mean(values)),
            "median_ci95_low": float(np.quantile(medians, 0.025)),
            "median_ci95_high": float(np.quantile(medians, 0.975)),
            "mean_ci95_low": float(np.quantile(means, 0.025)),
            "mean_ci95_high": float(np.quantile(means, 0.975)),
            "p95_ci95_low": float(np.quantile(p95s, 0.025)),
            "p95_ci95_high": float(np.quantile(p95s, 0.975)),
        }
    return output
