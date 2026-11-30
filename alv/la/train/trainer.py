"""Resumable multi-GPU training of the language stage: DDP (optional ZeRO-1), BF16, bucketed windows, EMA.

Every optimizer step is logged (``metrics.jsonl``), including per-window-kind losses.

``--resume`` continues from the newest complete step directory. With the same world size and micro-batches it
restores every rank's RNG streams and continues the run exactly. The step plan fixes each step's draws and global
batch for any world size, so a run may also resume on another number of GPUs (or with other micro-batches); the
flow-matching noise and times are then drawn from fresh, seeded per-rank streams.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from alv.la import checkpoint
from alv.la.contract import STREAMS, STREAM_WIDTHS, write_json
from alv.la.data.collate import Collate
from alv.la.data.dataset import LADataset, ValidationWindows
from alv.la.data.index import SegmentIndex
from alv.la.data.text_cache import TextCache
from alv.la.normalization import latent_space
from alv.la.train.config import TrainConfig, load_config, to_dict
from alv.la.train.ema import EMA
from alv.la.models.policy.config import PolicyConfig
from alv.la.models.policy.model import LatentPolicy

KINDS = ("full", "cont", "gap", "switch0", "switch1", "switch2")
ADAPTER_PREFIXES = ("state_encoder.", "action_encoder.", "action_decoder.", "state_position_embedding.",
                    "position_embedding.")


def period_of(windows):
    return windows.chunk - windows.chunk_prefix


def move(batch, device):
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def normalized(batch, books, normalizer):
    batch["actions"] = normalizer.normalize("latent", books(batch["codes"], batch["action_valid"]), batch["action_valid"])
    batch["state"] = normalizer.normalize("state", batch["state"], batch["state_valid"])
    return batch


def deterministic_randoms(batch, horizon):
    """Validation noise/time keyed by window identity, independent of rank and batch."""
    noises, times = [], []
    for i, key in enumerate(batch["segment_id"]):
        seed = int.from_bytes(hashlib.sha256(f"{key}:{int(batch['draw'][i])}:flow-v4".encode()).digest()[:8], "little")
        gen = torch.Generator().manual_seed(seed)
        noises.append(torch.randn(horizon, 304, generator=gen))
        times.append((1 - torch.rand((), generator=gen).pow(1 / 1.5)) * .999)
    return torch.stack(noises), torch.stack(times)


def rollin_probability(run, step):
    """Roll-in probability of a switch chain at ``step``: a linear ramp to ``rollin_prob``."""
    return run.rollin_prob * min(1.0, (step + 1) / max(run.rollin_ramp, 1))


def snapped(estimate, books, norm):
    """Normalized latents of the nearest codes, as inference pins codes."""
    return norm.normalize("latent", books(books.quantize(norm.unnormalize("latent", estimate))))


def switch_warmup(head, batch, apply, plan, books, norm, chunk_prefix, period):
    """Replace ``plan``'s committed rows before the boundary by what the old plan generated under the previous caption.

    Warm window j starts ``(j + 1) * period`` steps before the chain, outermost first. Every committed row holds what
    the last window that generated it wrote: row r < C of window j comes from window j + m at row r + m * period, m
    the smallest with r + m * period >= C (C = ``chunk_prefix``). Generated rows are the one-forward clean estimate
    ``x_t + (1 - t) v`` at a random flow time, snapped to codes as inference pins codes. Rows from the boundary on
    are invalid in these windows, so nothing of the new segment reaches the old plan (attention is bidirectional).
    Returns how many samples were replaced.
    """
    depth = torch.where(apply, batch["warm_depth"], 0)
    windows, width = batch["warm_codes"].shape[1:3]
    rows = torch.arange(width, device=depth.device)
    vl = head.encode_conditions(batch["previous_vl_embeds"], batch["previous_vl_valid"])
    generated, have = None, torch.zeros((windows, len(depth)), dtype=torch.bool, device=depth.device)
    for j in reversed(range(windows)):
        idx = (depth > j).nonzero(as_tuple=True)[0]
        if not len(idx):
            continue
        actions = norm.normalize("latent", books(batch["warm_codes"][idx, j]))
        for r in range(chunk_prefix):
            m = -(-(chunk_prefix - r) // period)
            if j + m < windows:
                take = have[j + m, idx]
                if take.any():
                    actions[take, r] = generated[j + m, idx[take], r + m * period]
        valid = rows[None] < batch["warm_count"][idx, j, None]
        t = head.sample_time(len(idx), actions.device, torch.float32)
        prefix = rows[None] < chunk_prefix
        noisy = (1 - t[:, None, None]) * torch.randn_like(actions) + t[:, None, None] * actions
        x = torch.where(prefix[..., None], actions, noisy)
        per_time = torch.where(prefix, 1.0, t[:, None])
        state_valid = batch["warm_state_valid"][idx, j]
        velocity = head.denoise(x, t, per_time, norm.normalize("state", batch["warm_state"][idx, j], state_valid),
                                state_valid, valid, vl[idx], batch["previous_vl_valid"][idx])
        out = snapped(x + (1 - t[:, None, None]) * velocity.float(), books, norm)
        if generated is None:
            generated = torch.zeros((windows, len(depth), width, out.shape[-1]), device=out.device, dtype=out.dtype)
        generated[j, idx] = out
        have[j, idx] = True
    if generated is None:
        return 0
    for r in range(chunk_prefix):
        m = -(-(chunk_prefix - r) // period)
        if m - 1 < windows:
            use = have[m - 1] & (r < batch["chain_boundary"])
            plan[use, r] = generated[m - 1, use, r + m * period].to(plan.dtype)
    return int((depth > 0).sum())


def switch_windows(batch, run_window, final, head, books, norm, chunk_prefix, period, rollin_p, warmup_prob, autocast):
    """Train one micro-batch of switch chains, forward from the switch, as the deployment's first requests after it.

    ``plan`` is what the robot would execute, from the first window's start: ground truth until rolled in. Each window
    takes its committed rows from ``plan``, is trained against ground truth, and (rolled-in samples) its estimate of
    rows ``chunk_prefix .. chunk_prefix + period - 1`` goes into ``plan``, the rows the next request commits. No
    gradient crosses windows. ``run_window`` does forward and backward; every rank runs the same windows.
    """
    b, width = batch["actions"].shape[:2]
    device = batch["actions"].device
    chain = batch["chain_count"].shape[1]
    truth = norm.normalize("latent", books(batch["chain_codes"]))
    plan = truth.clone()
    apply = torch.rand(b, device=device) < rollin_p
    replaced = 0
    if rollin_p and warmup_prob:
        warm = apply & (torch.rand(b, device=device) < warmup_prob)
        with torch.no_grad(), autocast():
            replaced = switch_warmup(head, batch, warm, plan, books, norm, chunk_prefix, period)
    rows = torch.arange(width, device=device)
    common = {k: batch[k] for k in ("vl_embeds", "vl_valid", "prefix_length")}
    for j in range(chain):
        first = period * j
        actions = truth[:, first:first + width].clone()
        actions[:, :chunk_prefix] = plan[:, first:first + chunk_prefix]
        valid = batch["chain_state_valid"][:, j]
        window = {**common, "actions": actions, "action_valid": rows[None] < batch["chain_count"][:, j, None],
                  "state": norm.normalize("state", batch["chain_state"][:, j], valid), "state_valid": valid,
                  "flow_noise": torch.randn_like(actions), "flow_time": head.sample_time(b, device, torch.float32),
                  "example_weight": batch["chain_weight"][:, j], "kind": [f"switch{min(j, 2)}"] * b,
                  "return_estimate": j + 1 < chain}
        metrics = run_window(window, final and j + 1 == chain)
        if j + 1 < chain:
            rows_new = snapped(metrics["estimate"][:, chunk_prefix:chunk_prefix + period], books, norm)
            keep = apply[:, None] & (chunk_prefix + rows[None, :period] < batch["chain_count"][:, j, None])
            target = plan[:, first + chunk_prefix:first + chunk_prefix + period]
            plan[:, first + chunk_prefix:first + chunk_prefix + period] = torch.where(keep[..., None], rows_new.to(plan.dtype), target)
    return replaced + int(apply.sum())


def parameter_group(name):
    name = name.removeprefix("action_head.")
    if name.startswith(ADAPTER_PREFIXES):
        return "adapters"
    if name.startswith(("vlln.", "vl_self_attention.")):
        return "conditioning"
    return "trunk"


def learning_rate(group, step, total, optim):
    """Warmup then cosine to ``final_fraction`` of the peak."""
    peak = {"adapters": optim.adapters_lr, "trunk": optim.trunk_lr, "conditioning": optim.conditioning_lr}[group]
    if step < optim.warmup_steps:
        return peak * (step + 1) / optim.warmup_steps
    fraction = min(1., (step + 1 - optim.warmup_steps) / max(1, total - optim.warmup_steps))
    return peak * (optim.final_fraction + (1 - optim.final_fraction) * .5 * (1 + math.cos(math.pi * fraction)))


def make_optimizer(policy, optim, zero):
    from torch.distributed.optim import ZeroRedundancyOptimizer
    grouped = {}
    for name, parameter in policy.named_parameters():
        if parameter.requires_grad:
            grouped.setdefault(parameter_group(name), []).append(parameter)
    groups = [{"params": ps, "name": name, "lr": 0.0} for name, ps in sorted(grouped.items())]
    kwargs = dict(lr=0.0, betas=tuple(optim.betas), eps=optim.eps, weight_decay=optim.weight_decay)
    if zero:
        return ZeroRedundancyOptimizer(groups, optimizer_class=torch.optim.AdamW, **kwargs)
    return torch.optim.AdamW(groups, **kwargs)


def frozen_digest(policy):
    h = hashlib.sha256()
    for name, parameter in policy.action_head.named_parameters():
        if not parameter.requires_grad:
            h.update(name.encode())
            h.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Batches:
    """Iterable over this rank's micro-batches for steps [start, stop)."""

    def __init__(self, plan, start, stop, rank):
        self.plan, self.start, self.stop, self.rank = plan, start, stop, rank

    def __iter__(self):
        return self.plan.batches(self.start, self.stop, self.rank)

    def __len__(self):
        return sum(self.plan.shape(self.plan.key(s))[1] for s in range(self.start, self.stop))


@torch.no_grad()
def validate(policy, loader, books, norm, device):
    """Matched and shuffled-caption flow loss per window kind (the language-reliance gap)."""
    was = policy.training
    policy.eval()
    keys = ("full", "cont")
    totals = torch.zeros(len(keys), 2, 2, dtype=torch.float64, device=device)  # kind, variant, (sum, count)
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        for raw in loader:
            batch = normalized(move(raw, device), books, norm)
            noise, time_ = deterministic_randoms(raw, batch["actions"].shape[1])
            batch["flow_noise"], batch["flow_time"] = noise.to(device), time_.to(device)
            for variant in range(2 if "shuffled_vl_embeds" in batch else 1):
                if variant:
                    batch.update({k[len("shuffled_"):]: v for k, v in batch.items() if k.startswith("shuffled_vl")})
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    _, m = policy(batch)
                for i, kind in enumerate(raw["kind"]):
                    k = keys.index(kind)
                    totals[k, variant, 0] += m["example_loss_sum"][i].double()
                    totals[k, variant, 1] += m["example_loss_count"][i].double()
    if dist.is_initialized():
        dist.all_reduce(totals)
    policy.train(was)
    out = {}
    for k, kind in enumerate(keys):
        if totals[k, 0, 1] == 0:
            continue
        matched, shuffled = (float(totals[k, v, 0] / totals[k, v, 1].clamp_min(1)) for v in range(2))
        out[kind] = {"matched": matched}
        if totals[k, 1, 1] > 0:
            out[kind].update(shuffled=shuffled, gap=shuffled - matched)
    count = totals[:, 0, 1].sum().clamp_min(1)
    out["loss"] = float(totals[:, 0, 0].sum() / count)
    return out


def reseed(seed, rank, step):
    """Seeded RNG streams of a rank for a run resumed with another world size or other micro-batches."""
    value = int(np.random.SeedSequence([int(seed), int(rank), int(step), 0x2E5EED]).generate_state(1)[0])
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)  # also seeds every CUDA device


def train(cfg: TrainConfig, *, resume=False):
    run, data, optim = cfg.run, cfg.data, cfg.optim
    rank, local_rank, world = (int(os.getenv(k, d)) for k, d in (("RANK", "0"), ("LOCAL_RANK", "0"), ("WORLD_SIZE", "1")))
    if world > 1:
        dist.init_process_group("nccl")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    seed = run.seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out = Path(run.output)
    out.mkdir(parents=True, exist_ok=True)
    if run.microbatch * world > run.global_batch:
        raise ValueError("microbatch x world exceeds the global batch")

    # Conditioning comes from the text cache, so the frozen backbone is never loaded.
    policy_cfg = PolicyConfig(**cfg.policy)
    # The newest complete step directory: <out>/last may be one save behind after a crash during a save.
    source = checkpoint.latest(out) if resume else None
    if resume and source is None:
        raise FileNotFoundError(f"{out} holds no complete checkpoint to resume from")
    if resume:
        policy = checkpoint.load_policy(source, config=policy_cfg, backbone=False, backbone_check=run.backbone_check)
    elif run.initial_checkpoint:
        policy = checkpoint.load_policy(run.initial_checkpoint, config=policy_cfg, backbone=False,
                                        backbone_check=run.backbone_check)
    else:
        policy = LatentPolicy(policy_cfg, backbone=False)
    policy = policy.to(device)
    policy.train()
    books, norm = latent_space(policy.config, device)
    optimizer = make_optimizer(policy, optim, zero=world > 1 and run.zero_optimizer)
    ema = EMA(policy, run.ema_decay) if run.ema_decay else None
    start = 0
    if resume:
        state = torch.load(source / "training_state.pt", map_location="cpu", weights_only=False)
        for key in ("steps", "seed", "global_batch"):
            if state["settings"][key] != getattr(run, key):
                raise ValueError(f"resume cannot change run setting {key}")
        optimizer.load_state_dict(state["optimizer"])  # the consolidated state, partitioned anew under ZeRO
        start = state["step"]
        if ema is not None:
            from safetensors.torch import load_file
            ema.load(load_file(str(source / "ema_model" / "model.safetensors"), device="cpu"))
        saved = (state["world_size"], state["settings"]["microbatch"],
                 state["settings"].get("micro_long", data.windows.micro_long))
        current = (world, run.microbatch, data.windows.micro_long)
        if saved == current:  # each rank draws the same examples as before: continue its RNG streams exactly
            checkpoint.restore_rng(torch.load(source / f"rng-rank-{rank:02d}.pt", map_location="cpu",
                                              weights_only=False))
        else:
            reseed(run.seed, rank, start)
            if rank == 0:
                print(json.dumps({"resume": str(source), "step": start, "exact": False,
                                  "saved_world_micro_long": list(saved), "world_micro_long": list(current),
                                  "note": "same draws and global batch per step; flow noise reseeded"}), flush=True)
        if rank == 0 and (out / "last").resolve() != source.resolve():
            checkpoint.link_last(out, source)
    model = DDP(policy, device_ids=[local_rank], gradient_as_bucket_view=True,
                find_unused_parameters=False) if world > 1 else policy

    collate = Collate(text_cache=TextCache(data.text_cache))
    index = SegmentIndex(data.index)
    train_ds = LADataset(index, "train", data.windows, mirror_root=data.mirror or None, seed=run.seed)
    val_ds = ValidationWindows(LADataset(index, "val", data.windows, seed=run.seed),
                               full=data.validation_full, cont=data.validation_cont)
    plan = train_ds.plan(global_batch=run.global_batch, world=world, micro=run.microbatch)
    # A loader without its own generator draws its base seed from the global RNG
    # when iterated, which would shift the restored noise stream on resume.
    options = dict(num_workers=run.workers, collate_fn=collate, pin_memory=device.type == "cuda",
                   persistent_workers=run.workers > 0, generator=torch.Generator().manual_seed(seed))
    loader = iter(DataLoader(train_ds, batch_sampler=Batches(plan, start, run.steps, rank), **options))
    val_loader = DataLoader(val_ds, batch_size=16, sampler=list(range(rank, len(val_ds), world)), **options)
    initial_frozen = frozen_digest(policy)
    if rank == 0:
        write_json(out / "config.json", to_dict(cfg))
        write_json(out / "plan.json", {"keys": [list(k) for k in plan.keys], "probabilities": plan.p.tolist()})
    started = time.monotonic()
    for step in range(start, run.steps):
        begin = time.monotonic()
        key = plan.key(step)
        micro, accumulation = plan.shape(key)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(group["name"], step, run.steps, optim)
        batches = [normalized(move(next(loader), device), books, norm) for _ in range(accumulation)]
        rollin_p, replaced = rollin_probability(run, step), 0
        for batch in batches:
            b = len(batch["actions"])
            batch["flow_noise"] = torch.randn_like(batch["actions"])
            batch["flow_time"] = policy.action_head.sample_time(b, device, torch.float32)
        examples = torch.tensor(float(sum(float(b["chain_weight"].sum()) if "chain_weight" in b else len(b["actions"])
                                          for b in batches)), device=device, dtype=torch.float64)
        if world > 1:
            dist.all_reduce(examples)
        optimizer.zero_grad(set_to_none=True)
        sums = torch.zeros(4 + len(STREAMS) + 2 * len(KINDS), device=device, dtype=torch.float64)
        autocast = lambda: torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

        def run_window(batch, final):
            sync = model.no_sync() if world > 1 and not final else contextlib.nullcontext()
            with sync, autocast():
                loss, m = model(batch)
                scaled = loss * len(batch["actions"]) * world / examples
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss at step {step}")
            scaled.backward()
            sums[0] += m["loss_sum"].double()
            sums[1] += m["loss_count"].double()
            per_example = (m["example_loss_sum"] / m["example_loss_count"].clamp_min(1)).double()
            sums[2] += per_example.sum()
            sums[3] += len(per_example)
            for j, width in enumerate(STREAM_WIDTHS):
                sums[4 + j] += m[STREAMS[j] + "_loss_sum"].double()
            weights = batch.get("example_weight")
            # Per-kind sums (logging only); an example of weight 0 is not counted.
            slots = 4 + len(STREAMS) + 2 * torch.tensor([KINDS.index(kind) for kind in batch["kind"]], device=device)
            counted = (torch.ones_like(per_example) if weights is None
                       else (weights > 0).to(device=per_example.device, dtype=per_example.dtype))
            sums.index_add_(0, slots, per_example * counted)
            sums.index_add_(0, slots + 1, counted)
            return m

        for i, batch in enumerate(batches):
            if "chain_codes" in batch:
                replaced += switch_windows(batch, run_window, i + 1 == accumulation, policy.action_head, books, norm,
                                           data.windows.chunk_prefix, data.windows.request_period or period_of(data.windows),
                                           rollin_p, run.switch_warmup_prob, autocast)
            else:
                run_window(batch, i + 1 == accumulation)
        grad_norm = torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], optim.clip,
                                                   error_if_nonfinite=True)
        optimizer.step()
        if ema is not None:
            ema.update(policy, step)
        if world > 1:
            dist.all_reduce(sums)
        current = step + 1
        totals, grad_value = sums.tolist(), grad_norm.item()  # one device->host transfer for the step record
        record = {"step": current, "kind": key[0], "horizon": key[1], "micro": micro, "accumulation": accumulation,
                  "loss": totals[0] / totals[1], "objective": totals[2] / totals[3], "grad_norm": grad_value,
                  "seconds": time.monotonic() - begin, "learning_rates": {g["name"]: g["lr"] for g in optimizer.param_groups}}
        if run.rollin_prob:
            record.update(rollin_p=rollin_p, rollin_replaced_rank0=replaced)
        for j, (s, width) in enumerate(zip(STREAMS, STREAM_WIDTHS)):
            record[s + "_loss"] = totals[4 + j] / (totals[1] / 304 * width)
        record["kinds"] = {kind: totals[4 + len(STREAMS) + 2 * k] / totals[5 + len(STREAMS) + 2 * k]
                           for k, kind in enumerate(KINDS) if totals[5 + len(STREAMS) + 2 * k] > 0}
        record["peak_vram_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        if rank == 0:
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            if current == start + 1 or current % run.log_every == 0:
                print(json.dumps(record), flush=True)
        if current % run.validate_every == 0 or current == run.steps:
            result = {"step": current, "raw": validate(policy, val_loader, books, norm, device)}
            if not math.isfinite(result["raw"]["loss"]):
                raise FloatingPointError("nonfinite validation loss")
            if ema is not None:
                backup = {n: p.detach().clone() for n, p in policy.named_parameters() if n in ema.shadow}
                with torch.no_grad():
                    for n, p in policy.named_parameters():
                        if n in ema.shadow:
                            p.copy_(ema.shadow[n].to(p.dtype))
                result["ema"] = validate(policy, val_loader, books, norm, device)
                with torch.no_grad():
                    for n, p in policy.named_parameters():
                        if n in backup:
                            p.copy_(backup[n])
            if rank == 0:
                write_json(out / "validation" / f"{current:07d}.json", result)
                print(json.dumps({"validation": result}), flush=True)
        if current % run.save_every == 0 or current == run.steps:
            if frozen_digest(policy) != initial_frozen:
                raise RuntimeError("frozen image cross-attention weights changed")
            checkpoint.save(out, current, policy, optimizer, {**to_dict(run), "micro_long": data.windows.micro_long},
                            ema=ema)
        if rank == 0:
            write_json(out / "status.json", {"step": current, "steps": run.steps,
                                             "elapsed_seconds": time.monotonic() - started})
    if world > 1:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config)
    try:
        train(cfg, resume=a.resume)
    except Exception as error:
        write_json(Path(cfg.run.output) / f"failure-rank-{os.getenv('RANK', '0')}.json",
                   {"error": f"{type(error).__name__}: {error}", "oom": isinstance(error, torch.cuda.OutOfMemoryError),
                    "time": time.time()})
        raise


if __name__ == "__main__":
    main()
