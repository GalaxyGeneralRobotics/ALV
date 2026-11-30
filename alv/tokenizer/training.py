from __future__ import annotations

import os
import random
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.distributed as dist
from torch import nn


def distributed_ready() -> bool:
    return dist.is_available() and dist.is_initialized()


def rank() -> int:
    return dist.get_rank() if distributed_ready() else 0


def world_size() -> int:
    return dist.get_world_size() if distributed_ready() else 1


def is_main_process() -> bool:
    return rank() == 0


def synchronized_stop(local_stop: bool, device: torch.device) -> bool:
    """Make one update-boundary stop decision shared by every DDP rank."""

    if not distributed_ready():
        return bool(local_stop)
    decision = torch.tensor(int(local_stop), device=device, dtype=torch.int32)
    dist.all_reduce(decision, op=dist.ReduceOp.MAX)
    return bool(decision.item())


def assert_distributed_state_identical(module: nn.Module) -> str:
    """Fail if DDP ranks do not own byte-identical model and buffer state."""

    from alv.tokenizer.artifacts import sha256_tensor_tree

    digest = sha256_tensor_tree(unwrap(module).state_dict())
    if distributed_ready():
        gathered: list[str | None] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, digest)
        if any(value != digest for value in gathered):
            raise RuntimeError(f"model/codebook state diverged across ranks: {gathered}")
    return digest


def unwrap(module: nn.Module) -> nn.Module:
    wrapped = getattr(module, "module", None)
    return cast(nn.Module, wrapped) if isinstance(wrapped, nn.Module) else module


def seed_process(seed: int, *, process_rank: int | None = None) -> None:
    process_rank = rank() if process_rank is None else int(process_rank)
    process_seed = int(seed) + 1_000_003 * process_rank
    random.seed(process_seed)
    np.random.seed(process_seed % (2**32))
    torch.manual_seed(process_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(process_seed)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def restore_rank_rng(
    checkpoint: Mapping[str, Any],
    *,
    process_rank: int,
    process_world: int,
) -> None:
    states = checkpoint.get("metadata", {}).get("rng_state_by_rank")
    if not isinstance(states, list) or len(states) != process_world:
        raise ValueError(
            "exact resume requires one saved RNG state per current rank; "
            f"checkpoint has {len(states) if isinstance(states, list) else 'none'}, "
            f"runtime has {process_world}"
        )
    restore_rng_state(states[process_rank])


def atomic_torch_save(payload: Mapping[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    tmp = Path(tmp_name)
    try:
        torch.save(dict(payload), tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_checkpoint_payload(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[Any, dict[str, Any]]:
    """Load and verify the complete checkpoint plus model/EMA state digests."""

    from alv.tokenizer.artifacts import (
        sha256_file,
        sha256_json,
        sha256_tensor_tree,
    )
    from alv.tokenizer.schemas import Checkpoint

    checkpoint_path = Path(path)
    sidecar_path = Path(str(checkpoint_path) + ".json")
    if not sidecar_path.is_file():
        raise ValueError(f"{checkpoint_path} is missing its strict Checkpoint sidecar")
    sidecar = Checkpoint.model_validate_json(sidecar_path.read_text(encoding="utf-8"))
    if sha256_json(sidecar.config) != sidecar.config_hash:
        raise ValueError(f"{checkpoint_path} sidecar config does not match its config hash")
    if sidecar.payload_sha256 != sha256_file(checkpoint_path):
        raise ValueError(f"{checkpoint_path} bytes do not match its Checkpoint sidecar")
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    if int(checkpoint.get("format_version", 0)) != 2:
        raise ValueError(f"{checkpoint_path} has an unsupported checkpoint format")
    if not isinstance(checkpoint.get("model"), Mapping):
        raise ValueError(f"{checkpoint_path} has no model state")
    if sidecar.model_state_hash != sha256_tensor_tree(checkpoint["model"]):
        raise ValueError(f"{checkpoint_path} model state differs from its sidecar")
    if sha256_json(checkpoint.get("resolved_config")) != sidecar.config_hash:
        raise ValueError(f"{checkpoint_path} resolved config differs from its sidecar")
    if dict(checkpoint.get("artifact_hashes", {})) != sidecar.artifact_hashes:
        raise ValueError(f"{checkpoint_path} artifact hashes differ from its sidecar")
    if sidecar.ema_state_hash is not None:
        ema = checkpoint.get("ema")
        ema_model = ema.get("model") if isinstance(ema, Mapping) else None
        if not isinstance(ema_model, Mapping):
            raise ValueError(f"{checkpoint_path} sidecar declares EMA state, but none is stored")
        if sidecar.ema_state_hash != sha256_tensor_tree(ema_model):
            raise ValueError(f"{checkpoint_path} EMA state differs from its sidecar")
    if (
        int(checkpoint.get("global_step", -1)) != sidecar.training_state.global_step
        or int(checkpoint.get("epoch", -1)) != sidecar.training_state.epoch
    ):
        raise ValueError(f"{checkpoint_path} training progress differs from its sidecar")
    return sidecar, checkpoint
