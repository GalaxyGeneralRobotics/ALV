"""Training statistics: moments of the decoder refiner's state inputs and spectral band scales of the objective.

Computed from 4096 training draws (``CorpusDraws``); used by training only, never by inference.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from alv.tokenizer.artifacts import atomic_write_json
from alv.tokenizer.context import heading_local_state
from alv.tokenizer.features import pack_motion_streams
from alv.tokenizer.losses import _physical_components
from alv.tokenizer.pipeline import verify_index_sources
from alv.tokenizer.pretraining_data import CorpusDraws
from alv.tokenizer.training_terms import (
    SPECTRAL_BANDS,
    SPECTRAL_LENGTHS,
    hann_spectra,
    spectral_segments,
    spectral_state,
)


def load_training_statistics(path, inputs):
    """Training statistics computed from exactly these corpus/statistics/robot artifacts (``inputs``)."""
    value = json.loads(Path(path).read_text())
    if value.get("kind") != "training-statistics" or value["input_hashes"] != inputs:
        raise ValueError(f"{path} was computed from other corpus artifacts")
    for name, shape in (
        ("refiner_state_mean", (40,)),
        ("refiner_state_scale", (40,)),
        ("refiner_velocity_scale", (35,)),
        ("refiner_acceleration_scale", (35,)),
        ("band_rms", (3, 2, 112)),
    ):
        array = np.asarray(value[name])
        if array.shape != shape or not np.isfinite(array).all() or "mean" not in name and (array <= 0).any():
            raise ValueError("invalid training statistics: " + name)
    return value


@torch.no_grad()
def build_training_statistics(dataset, kinematics, inputs, output, seed):
    output = Path(output)
    if output.exists():
        return load_training_statistics(output, inputs)
    sampler = CorpusDraws(dataset.rows, seed)
    sums = [torch.zeros(n, dtype=torch.float64) for n in (40, 35, 35)]
    squares = [torch.zeros_like(v) for v in sums]
    counts = [0, 0, 0]
    powers = torch.zeros(3, 2, 112, dtype=torch.float64)
    band_counts = torch.zeros(3, 2, dtype=torch.int64)
    spectral_scale = torch.as_tensor(dataset.stats["physical_spectral_rms"], dtype=torch.float32).clamp_min(1e-4)
    verified = set()
    for ordinal in range(4096):
        draw = sampler.draw(ordinal)
        row = dataset.rows[draw.row_index]
        if row.motion_id not in verified:
            verify_index_sources([row])
            verified.add(row.motion_id)
        arrays = dataset.load_motion_arrays(row)
        length = min(240, draw.stop - draw.start)
        native, _ = pack_motion_streams(arrays, draw.start, length)
        streams = {k: torch.from_numpy(v)[None] for k, v in native.items()}
        mask = torch.ones(1, length, dtype=torch.bool)
        descriptors = heading_local_state(
            {**streams, "contact": torch.where(streams["contact"].bool(), 20.0, -20.0)}, mask
        )
        for i, value in enumerate(descriptors):
            real = value[0, i:].double()
            sums[i] += real.sum(0)
            squares[i] += real.square().sum(0)
            counts[i] += len(real)
        state = spectral_state(_physical_components(streams, 50.0, kinematics))[0] / spectral_scale
        for resolution, requested in enumerate(SPECTRAL_LENGTHS):
            for start, width in spectral_segments(length, requested):
                spectrum = hann_spectra(state[start : start + width], width)
                frequencies = torch.fft.rfftfreq(width, 0.02)
                for band, (lo, hi) in enumerate(SPECTRAL_BANDS):
                    selected = (frequencies > lo) & (frequencies <= hi)
                    powers[resolution, band] += spectrum[selected].abs().double().square().sum(0)
                    band_counts[resolution, band] += int(selected.sum())
        if (ordinal + 1) % 256 == 0:
            print(f"training statistics: {ordinal + 1}/4096", flush=True)
    mean = sums[0] / counts[0]
    result = dict(
        kind="training-statistics",
        input_hashes=inputs,
        draws=4096,
        refiner_state_mean=mean.tolist(),
        refiner_state_scale=(squares[0] / counts[0] - mean.square()).clamp_min(0).sqrt().clamp_min(0.01).tolist(),
        refiner_velocity_scale=(squares[1] / counts[1]).sqrt().clamp_min(1e-4).tolist(),
        refiner_acceleration_scale=(squares[2] / counts[2]).sqrt().clamp_min(1e-4).tolist(),
        band_rms=(powers / band_counts.clamp_min(1)[..., None]).sqrt().clamp_min(1e-4).tolist(),
    )
    atomic_write_json(output, result)
    return load_training_statistics(output, inputs)
