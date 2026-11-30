"""Codec training checkpoints: complete training state plus a sidecar of content hashes."""

from __future__ import annotations

from pathlib import Path

import torch.distributed as dist

from alv.tokenizer.artifacts import atomic_write_json, sha256_file, sha256_json, sha256_tensor_tree
from alv.tokenizer.pretraining_state import freeze_representation
from alv.tokenizer.schemas import Checkpoint, TrainingState
from alv.tokenizer.training import (
    atomic_torch_save,
    capture_rng_state,
    distributed_ready,
    is_main_process,
    load_checkpoint_payload,
)

FORMAT_VERSION = 2


def statistics_input_hashes(hashes):
    """The artifacts training statistics are computed from (all bound artifacts but the statistics themselves)."""
    return {key: value for key, value in hashes.items() if key != "training_statistics"}


def quantizer_books(model):
    return [book for q in model.quantizers.values() for book in q.codebooks]


def restore_quantizer_counters(model, counters):
    for book, values in zip(quantizer_books(model), counters, strict=True):
        for name, value in values.items():
            setattr(book, name, value)


def write_sidecar(path, payload, config):
    """``<checkpoint>.json``: the configuration and the hashes ``load_checkpoint_payload`` verifies."""
    sidecar = Checkpoint(
        config=config,
        config_hash=sha256_json(config),
        artifact_hashes=payload["artifact_hashes"],
        payload_sha256=sha256_file(path),
        model_state_hash=sha256_tensor_tree(payload["model"]),
        ema_state_hash=None if payload.get("ema") is None else sha256_tensor_tree(payload["ema"]["model"]),
        training_state=TrainingState(global_step=payload["global_step"], epoch=payload["epoch"]),
    )
    atomic_write_json(str(path) + ".json", sidecar.model_dump(mode="json"))


def save_checkpoint(path, *, model, optimizer, ema, config, hashes, metadata, completed):
    """Collective: every rank contributes its RNG state; rank 0 writes the checkpoint and its sidecar."""
    path = Path(path)
    if path.exists():  # every rank, before the collective, so no rank is left waiting when this one raises
        raise FileExistsError(f"{path} exists")
    rng = capture_rng_state()
    rngs: list = [rng]
    if distributed_ready():
        rngs = [None] * dist.get_world_size()
        dist.all_gather_object(rngs, rng)
    metadata = {
        **metadata,
        "rng_state_by_rank": rngs,
        "quantizer_counters": [
            {name: getattr(book, name) for name in ("diagnostic_updates", "diagnostic_revivals", "diagnostic_displacement")}
            for book in quantizer_books(model)
        ],
    }
    if ema is not None:
        ema.verify(model)
    if not is_main_process():
        return
    payload = {
        "format_version": FORMAT_VERSION,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "resolved_config": config.model_dump(mode="json"),
        "epoch": 0,
        "global_step": int(completed),
        "artifact_hashes": dict(hashes),
        "metadata": metadata,
    }
    if ema is not None:
        payload["ema"] = ema.state_dict()
    atomic_torch_save(payload, path)
    write_sidecar(path, payload, config)


def load_adaptation_parent(path, *, model, optimizer, hashes):
    """Start decoder adaptation from a joint-stage checkpoint (weights, optimizer, codebook counters).

    The run's RNG and draw counter continue; they are not rewound to the parent's.
    """
    _, parent = load_checkpoint_payload(path)
    if parent["artifact_hashes"] != hashes:
        raise ValueError("adaptation parent was trained on other artifacts")
    model.load_state_dict(parent["model"], strict=True)
    optimizer.load_state_dict(parent["optimizer"])
    restore_quantizer_counters(model, parent["metadata"]["quantizer_counters"])
    freeze_representation(model)
    return dict(path=str(path), sha256=sha256_file(path), parent_update=parent["global_step"])
