"""Atomic, complete checkpoints: policy weights, EMA, training state, rank RNGs.

A step directory holds ``pretrained_model/`` (raw weights; the resume source),
optionally ``ema_model/`` (the EMA policy, itself a loadable policy directory),
``training_state.pt`` and one ``rng-rank-XX.pt`` per rank. ``COMPLETE.json`` is
written last; incomplete directories are never loaded, and runs resume from the
newest complete one (``latest``).

A policy directory holds ``model.safetensors`` (everything but the frozen backbone), ``config.json``, the
``stats.json`` and ``codebooks.npz`` it was trained with, and ``latent_contract.json``: the representation
contract, the SHA-256 of those files and of the backbone files.
"""
from __future__ import annotations

import dataclasses
import json
import random
import shutil
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from alv.la.contract import contract, read_json, sha256, write_json
from alv.la.models.policy.config import PATH_FIELDS

FILES = ("model.safetensors", "config.json", "stats.json", "codebooks.npz")


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}


def restore_rng(value):
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch"])
    if value["cuda"] is not None:
        torch.cuda.set_rng_state(value["cuda"])


def policy_directory(path) -> Path:
    path = Path(path)
    return path / "pretrained_model" if (path / "pretrained_model").exists() else path


def backbone_digests(backbone_path) -> dict:
    """SHA-256 of the backbone's weights, configuration and tokenizer files."""
    return {asset.name: sha256(asset) for asset in sorted(Path(backbone_path).iterdir())
            if asset.is_file() and asset.suffix in (".json", ".safetensors", ".txt")}


BACKBONE_CHECKS = ("strict", "warn")


def check_backbone(recorded: dict, backbone_path, mode="strict") -> list:
    """Compare a backbone directory with the file digests a checkpoint recorded; returns the differing files.

    ``mode="strict"`` refuses a different backbone; ``"warn"`` only warns (instruction features, and with them the
    generated motion, may then differ from the checkpoint's).
    """
    if mode not in BACKBONE_CHECKS:
        raise ValueError(f"backbone check must be one of {BACKBONE_CHECKS}")
    digests = backbone_digests(backbone_path)
    differ = sorted(name for name, digest in recorded.items() if digests.get(name) != digest)
    if differ:
        message = (f"{backbone_path} differs from the backbone the checkpoint was trained with in {differ}. Prepare "
                   "it as README.md describes (alv.la.prepare_backbone ... --expect CHECKPOINT reports the match), or "
                   "load with backbone_check='warn' (--backbone-check warn) to use this backbone anyway")
        if mode == "strict":
            raise ValueError(message)
        warnings.warn(message, stacklevel=2)
    return differ


def latest(out):
    """The newest complete step directory of a run, or None. ``<out>/last`` names it too, except after a crash
    between a step directory's rename and the link's update, when ``last`` is one save behind."""
    steps = [p for p in Path(out).glob("[0-9]" * 7) if p.is_dir() and (p / "COMPLETE.json").is_file()]
    return max(steps, key=lambda p: int(p.name)) if steps else None


def validate_artifacts(path):
    path = policy_directory(path)
    metadata = read_json(path / "latent_contract.json")
    if metadata["contract"] != json.loads(json.dumps(contract())):
        raise ValueError("checkpoint representation contract mismatch")
    for name, digest in metadata["files"].items():
        if sha256(path / name) != digest:
            raise ValueError(f"checkpoint artifact changed: {name}")
    return metadata


def validate_config(folder, config):
    """A checkpoint's network semantics must match ``config``; only the paths of the frozen inputs may differ."""
    stored = read_json(Path(folder) / "config.json")
    for field in dataclasses.fields(config):
        if field.name not in PATH_FIELDS and getattr(config, field.name) != stored.get(field.name, ValueError):
            raise ValueError(f"checkpoint config differs: {field.name}")


def transfer_weights(policy, checkpoint, *, backbone_check="strict"):
    """Load a policy directory's weights into ``policy`` after checking every artifact; the policy's stats and
    codebooks paths are pointed at the checkpoint's own copies. ``backbone_check``: see ``check_backbone``."""
    from safetensors.torch import load_file
    folder = policy_directory(checkpoint)
    metadata = validate_artifacts(folder)
    validate_config(folder, policy.config)
    if policy.config.backbone_path:
        check_backbone(metadata["backbone_sha256"], policy.config.backbone_path, backbone_check)
    for attr, name in [("stats_path", "stats.json"), ("codebooks_path", "codebooks.npz")]:
        existing = getattr(policy.config, attr, "")
        if existing and Path(existing).exists() and sha256(existing) != sha256(folder / name):
            raise ValueError(f"transfer cannot change {name}")
        setattr(policy.config, attr, str(folder / name))
    state = load_file(str(folder / "model.safetensors"), device="cpu")
    expected = {k: v for k, v in policy.state_dict().items() if not k.startswith("backbone.")}
    if set(state) != set(expected):
        raise ValueError(f"transfer key mismatch: missing={sorted(set(expected)-set(state))[:10]}, "
                         f"unexpected={sorted(set(state)-set(expected))[:10]}")
    mismatched = [k for k in state if state[k].shape != expected[k].shape]
    if mismatched:
        raise ValueError(f"transfer shape mismatch: {mismatched}")
    policy.load_state_dict(state, strict=False)
    return metadata


def load_policy(checkpoint, *, config=None, backbone=None, ema=False, device="cpu", backbone_check="strict"):
    """Load a policy directory (or step directory) with strict artifact checks.

    ``ema=True`` selects ``<step>/ema_model`` when it exists. ``config`` (default: the stored one) may only
    change the paths of the frozen inputs. ``backbone`` is passed to ``LatentPolicy``. ``backbone_check="warn"``
    accepts a backbone whose files differ from the recorded ones (see ``check_backbone``).
    """
    from alv.la.models.policy.config import PolicyConfig
    from alv.la.models.policy.model import LatentPolicy
    path = Path(checkpoint)
    folder = path / "ema_model" if ema and (path / "ema_model").exists() else policy_directory(path)
    if config is None:
        config = PolicyConfig.from_pretrained(folder)
    metadata = validate_artifacts(folder)
    validate_config(folder, config)  # before the backbone loads
    if config.backbone_path:  # before the backbone loads, too
        check_backbone(metadata["backbone_sha256"], config.backbone_path, backbone_check)
    policy = LatentPolicy(config, backbone=backbone)
    with warnings.catch_warnings():  # a mismatch was reported once, above
        warnings.simplefilter("ignore")
        transfer_weights(policy, folder, backbone_check=backbone_check)
    return policy.to(device).eval()


def write_policy_directory(target: Path, policy, state: dict, *, step: int) -> None:
    """Write a complete, independently loadable policy directory."""
    from safetensors.torch import save_file
    target.mkdir(parents=True, exist_ok=True)
    save_file(state, str(target / "model.safetensors"))
    policy.config.save(target / "config.json")
    for attr, name in [("stats_path", "stats.json"), ("codebooks_path", "codebooks.npz")]:
        shutil.copyfile(getattr(policy.config, attr), target / name)
    write_json(target / "latent_contract.json", {
        "contract": contract(), "step": step,
        "backbone_sha256": backbone_digests(policy.config.backbone_path) if policy.config.backbone_path else {},
        "files": {name: sha256(target / name) for name in FILES}})


def save(out, step, policy, optimizer, settings, *, ema=None):
    """Write ``<out>/<step:07d>`` atomically and repoint ``<out>/last``."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    out = Path(out)
    target, temporary = out / f"{step:07d}", out / f".{step:07d}.partial"
    if target.exists():  # every rank, before the first barrier, so a refusal stops all ranks alike
        raise FileExistsError(f"checkpoint already exists: {target}")
    if rank == 0:
        if temporary.exists():
            shutil.rmtree(temporary)  # a crashed save of this same step; never loaded
        temporary.mkdir(parents=True)
    if world > 1:
        dist.barrier()
    torch.save(capture_rng(), temporary / f"rng-rank-{rank:02d}.pt")
    if hasattr(optimizer, "consolidate_state_dict"):
        from alv.la.train.zero_io import consolidate_state_dict
        consolidate_state_dict(optimizer, to=0)
    if rank == 0:
        state = {k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()
                 if not k.startswith("backbone.")}
        write_policy_directory(temporary / "pretrained_model", policy, state, step=step)
        if ema is not None:
            write_policy_directory(temporary / "ema_model", policy, ema.full_state(state), step=step)
        torch.save({"step": step, "optimizer": optimizer.state_dict(), "settings": settings,
                    "world_size": world}, temporary / "training_state.pt")
        write_json(temporary / "COMPLETE.json", {"step": step, "world_size": world, "ema": ema is not None})
    if world > 1:
        dist.barrier()
    if rank == 0:
        temporary.rename(target)
        link_last(out, target)
    if world > 1:
        dist.barrier()
    return target


def link_last(out, target):
    """Atomically point ``<out>/last`` at the step directory ``target``."""
    out = Path(out)
    link = out / "last.tmp"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(Path(target).name)
    link.replace(out / "last")
