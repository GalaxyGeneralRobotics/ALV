"""Train the motion codec with the three-stage recipe (or a proportionally scaled one).

  torchrun --nproc_per_node 8 -m alv.tokenizer.train.train --spec configs/tokenizer/codec.yaml \\
      --index CORPUS/tracked.jsonl --stats CORPUS/stats.npz --training-stats CORPUS/training-statistics.json \\
      --robot-xml G1.xml --run-dir RUN [--micro-windows 16] [--total-updates N] [--max-updates N]

Every update draws the same 256 windows (128 counter-based draws, two overlapping views each) for any world size;
the world size and ``--micro-windows`` only change gradient accumulation. Joint-stage checkpoints are validated
and the best one (``validate.quality_ranking``) becomes the parent of decoder adaptation, which trains the mixer
and decoder over the frozen representation and keeps their EMA.

Outputs in the run directory: ``checkpoint-XXXXXXXX.pt`` (+ ``.json`` sidecar), validation reports under
``validation/``, ``train-log.jsonl``, ``status.json`` and ``final.json``. Only the newest checkpoint, the selected
joint checkpoint and the final checkpoint are kept (``--keep-all`` keeps every one). A run resumes from its newest
checkpoint with the same world size and micro windows.
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from alv.tokenizer.artifacts import atomic_write_json
from alv.tokenizer.contact import CapsuleFootContacts
from alv.tokenizer.evaluate import evaluate_codec
from alv.tokenizer.losses import CodecLossWeights
from alv.tokenizer.objective import TrainingObjective
from alv.tokenizer.physical import G1ForwardKinematics
from alv.tokenizer.pipeline import DERIVATIVE_RMS, TrackedCorpus
from alv.tokenizer.pretraining_data import CorpusDraws
from alv.tokenizer.pretraining_io import (
    load_adaptation_parent,
    restore_quantizer_counters,
    save_checkpoint,
    statistics_input_hashes,
)
from alv.tokenizer.pretraining_state import DecoderEMA, bind_training_statistics, freeze_representation
from alv.tokenizer.pretraining_statistics import load_training_statistics
from alv.tokenizer.runtime import (
    configure_deterministic_runtime,
    device_for_local_rank,
    initialize_distributed,
    wrap_ddp,
)
from alv.tokenizer.training import (
    assert_distributed_state_identical,
    distributed_ready,
    is_main_process,
    load_checkpoint_payload,
    restore_rank_rng,
    seed_process,
    synchronized_stop,
)

from .loop import DrawBatches, DrawDataset, collate_draws, make_optimizer
from .schedule import Schedule, batch_policy
from .spec import artifact_hashes, build_codec, load_spec, resolve_config, spec_hash
from .step import update
from .validate import quality_ranking

_STOP = False


def _stop(_signal, _frame):
    global _STOP
    _STOP = True


def corpus(config):
    """The training split of the corpus, checked against the feature statistics."""
    dataset = TrackedCorpus(config.paths["index_path"], config.paths["stats_path"], split="train")
    if dataset.stats_metadata.feature_schema != config.feature_schema:
        raise ValueError("feature statistics were computed for another feature schema")
    return dataset


def _checkpoints(run):
    return sorted(run.glob("checkpoint-*.pt")) + sorted(run.glob("recovery-*.pt"))


def _completed_of(path):
    return int(path.stem.split("-")[1])


def latest_checkpoint(run):
    found = [p for p in _checkpoints(run) if Path(str(p) + ".json").is_file()]
    return max(found, key=lambda p: (_completed_of(p), p.name.startswith("recovery"))) if found else None


def prune(run, keep):
    keep = {str(Path(k).resolve()) for k in keep if k}
    for path in _checkpoints(run):
        if str(path.resolve()) not in keep:
            for victim in (path, Path(str(path) + ".json")):
                victim.unlink(missing_ok=True)


def json_safe(value):
    """Non-finite floats as strings for the run's JSON reports (an undefined ranking is inf)."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def append_log(run, rows):
    if rows and is_main_process():
        with (run / "train-log.jsonl").open("a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", required=True, help="spec file, e.g. configs/tokenizer/codec.yaml")
    p.add_argument("--index", required=True, help="tracked-motion corpus index (tracked.jsonl)")
    p.add_argument("--stats", required=True, help="feature statistics (.npz with its sidecar)")
    p.add_argument("--training-stats", required=True, help="training statistics (training-statistics.json)")
    p.add_argument("--robot-xml", required=True, help="the robot MJCF the motion was tracked with")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--micro-windows", type=int, default=16)
    p.add_argument("--total-updates", type=int, help="override the spec's length (the schedule scales with it)")
    p.add_argument("--max-updates", type=int, help="stop after this many updates (smoke test; no validation)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--keep-all", action="store_true")
    a = p.parse_args()

    configure_deterministic_runtime()
    spec = load_spec(a.spec)
    if a.total_updates:
        spec["training"]["total_updates"] = int(a.total_updates)
    identity = spec_hash(spec)
    schedule = Schedule(total=int(spec["training"]["total_updates"]))
    rank, world, local_rank = initialize_distributed("nccl")
    device = device_for_local_rank(local_rank)
    micro_records, accumulation = batch_policy(a.micro_windows, world)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, _stop)
    run = Path(a.run_dir)
    spec_path = run / "spec.json"
    # Every rank checks (rank 0 writes the file only after its own check), so a mismatch stops all ranks alike
    # instead of leaving the others waiting at the barrier below.
    if spec_path.exists() and json.loads(spec_path.read_text())["spec_hash"] != identity:
        raise SystemExit(f"{run} belongs to a different spec; use another --run-dir")
    if is_main_process():
        (run / "validation").mkdir(parents=True, exist_ok=True)
        atomic_write_json(spec_path, dict(spec=spec, spec_hash=identity, schedule=schedule.describe()))
    if distributed_ready():
        dist.barrier()

    config = resolve_config(spec, index=a.index, stats=a.stats, training_stats=a.training_stats, robot_xml=a.robot_xml)
    hashes = artifact_hashes(config)
    dataset = corpus(config)
    statistics = load_training_statistics(config.paths["training_stats_path"], statistics_input_hashes(hashes))
    seed = int(spec["training"]["seed"])
    seed_process(seed, process_rank=0)
    model = build_codec(config)
    model.kinematics = G1ForwardKinematics.from_xml(config.paths["robot_xml"])
    model.set_normalization(dataset.stats)
    bind_training_statistics(model, statistics)
    model = model.to(device)
    rate = np.asarray(dataset.stats["contact_mean"], dtype=np.float32)
    objective = TrainingObjective(
        weights=CodecLossWeights(**{n: float(config.loss[n]) for n in CodecLossWeights.__dataclass_fields__}),
        frequency=50.0,
        contact_pos_weight=np.clip((1 - rate) / np.maximum(rate, 1e-6), 0.1, 10).tolist(),
        lower_foot_keypoints=list(config.loss["lower_foot_keypoints"]),
        contact_geometry=CapsuleFootContacts.from_xml(config.paths["robot_xml"]),
        derivative_rms={n: dataset.stats["physical_" + n + "_rms"].tolist() for n in DERIVATIVE_RMS},
        normalization=dataset.stats, band_rms=statistics["band_rms"]).to(device)
    optimizer = make_optimizer(model)
    sampler = CorpusDraws(dataset.rows, seed)
    metadata = dict(spec_hash=identity, world_size=world, micro_windows=a.micro_windows, stage="continuous",
                    stage_origin=None, best_joint=None, best_joint_ranking=None, last_joint=None, validations=[])
    completed, ema, resume_state = 0, None, None
    source = latest_checkpoint(run)
    if source is not None:
        _, payload = load_checkpoint_payload(source)
        saved = payload["metadata"]
        if saved["spec_hash"] != identity or payload["artifact_hashes"] != hashes:
            raise ValueError(f"{source} was written for another spec or corpus")
        if (saved["world_size"], saved["micro_windows"]) != (world, a.micro_windows):
            raise ValueError("resuming needs the same world size and micro windows")
        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        restore_quantizer_counters(model, saved["quantizer_counters"])
        metadata = {k: saved[k] for k in metadata}
        completed = int(payload["global_step"])
        if saved["stage"] == "decoder_adaptation":
            freeze_representation(model)
            resume_state = payload["ema"]
        restore_rank_rng(payload, process_rank=rank, process_world=world)
        del payload
        if is_main_process():
            print(f"resumed {source} at update {completed}", flush=True)
    else:
        seed_process(seed, process_rank=rank)
    saved_at = completed if source is not None else None  # the update the newest checkpoint on disk holds
    wrapped = wrap_ddp(model, device)
    if resume_state is not None:
        ema = DecoderEMA(model)
        ema.load_state_dict(resume_state, model)
    stop = schedule.total if a.max_updates is None else min(schedule.total, completed + int(a.max_updates))
    if completed >= stop:
        if is_main_process():
            print(f"{run}: already complete at {completed}", flush=True)
        return 0
    loader = DataLoader(DrawDataset(dataset, sampler),
                        batch_sampler=DrawBatches(sampler, completed, stop, rank, world, micro_records),
                        num_workers=a.num_workers, prefetch_factor=2 if a.num_workers else None,
                        persistent_workers=a.num_workers > 0, pin_memory=device.type == "cuda",
                        collate_fn=collate_draws, generator=torch.Generator().manual_seed(seed + rank))
    iterator = iter(loader)
    validate = a.max_updates is None
    log_rows = []

    def save(path):
        save_checkpoint(path, model=model, optimizer=optimizer, ema=ema, config=config, hashes=hashes,
                        metadata=metadata, completed=completed)

    while completed < stop:
        began = time.monotonic()
        stage = schedule.stage_at(completed)
        if stage.name == "decoder_adaptation" and ema is None:
            parent = metadata["best_joint"] or metadata["last_joint"]
            if not parent:
                raise RuntimeError("no joint checkpoint to adapt from")
            del wrapped
            origin = load_adaptation_parent(parent, model=model, optimizer=optimizer, hashes=hashes)
            wrapped = wrap_ddp(model, device)
            ema = DecoderEMA(model)
            metadata.update(stage_origin=origin)
        metadata["stage"] = stage.name
        if synchronized_stop(_STOP, device):
            append_log(run, log_rows)
            # A stop before any update since the last save (e.g. right after resuming) needs no recovery
            # checkpoint; writing it again would collide with the one this run resumed from.
            if completed != saved_at:
                save(run / f"recovery-{completed:08d}.pt")
            if is_main_process():
                atomic_write_json(run / "status.json", dict(outcome="stopped", completed_updates=completed))
            if distributed_ready():
                dist.barrier()  # no rank exits (and makes torchrun kill the rest) before rank 0 has written
            return 130
        row = update(model=model, wrapped=wrapped, optimizer=optimizer, objective=objective,
                     batches=[next(iterator) for _ in range(accumulation)], schedule=schedule, completed=completed,
                     device=device, ema=ema)
        completed += 1
        row["wall_seconds"] = time.monotonic() - began
        log_rows.append(row)
        if is_main_process() and completed % 20 == 0:
            print(json.dumps({k: row[k] for k in ("completed_update", "stage", "active_levels", "wall_seconds",
                                                  "peak_allocated_bytes")}
                             | {"total": row["losses"].get("total")}), flush=True)
        if len(log_rows) >= 100:
            append_log(run, log_rows)
            log_rows = []
        if not (schedule.check_due(completed) or completed == stop):
            continue
        append_log(run, log_rows)
        log_rows = []
        assert_distributed_state_identical(model)
        path = run / f"checkpoint-{completed:08d}.pt"
        if path.exists():
            raise FileExistsError(f"{path} exists; the run directory holds another history")
        # Validate first and save after, so the checkpoint's metadata already names it as the last (and, when it
        # ranks best, the best) joint checkpoint. Pruning, after the save, then never deletes a checkpoint that the
        # newest checkpoint's metadata still points to (a resumed run adapts the decoder from that parent).
        if stage.name == "joint":
            metadata["last_joint"] = str(path)
        entry = dict(completed=completed, stage=stage.name, checkpoint=str(path))
        if validate:
            target, weights = (ema.module, "ema") if ema is not None else (model, "raw")
            out = run / "validation" / f"{completed:08d}-{weights}.json"
            report = evaluate_codec(target, config, out, device=device, split="val")
            ranking = None
            if is_main_process():
                ranking = list(quality_ranking(report))
                m = report["metrics"]
                entry.update(weights=weights, report=str(out), ranking=ranking,
                             joint_angle_mae_mean_rad=m["joint_angle_mae_mean_rad"],
                             world_keypoint_error_mean_m=m["world_keypoint_error_mean_m"])
            shared = [ranking]
            if distributed_ready():
                dist.broadcast_object_list(shared, src=0)
            ranking = shared[0]
            full_depth = all(q.active_levels == q.levels for q in model.quantizers.values())
            if stage.name == "joint" and full_depth and (
                    metadata["best_joint_ranking"] is None or tuple(ranking) < tuple(metadata["best_joint_ranking"])):
                metadata.update(best_joint=str(path), best_joint_ranking=ranking)
            model.train()
        metadata["validations"].append(entry)
        save(path)
        saved_at = completed
        if distributed_ready():
            dist.barrier()
        if is_main_process():
            atomic_write_json(run / "status.json", json_safe(dict(
                outcome="running", completed_updates=completed, stage=stage.name, best_joint=metadata["best_joint"],
                last_joint=metadata["last_joint"], validations=metadata["validations"])))
            if not a.keep_all:
                origin = (metadata["stage_origin"] or {}).get("path")
                prune(run, [path, metadata["best_joint"], metadata["last_joint"], origin])
        if distributed_ready():
            dist.barrier()
    if is_main_process():
        final = json_safe(dict(
            outcome="complete" if completed == schedule.total else "partial (--max-updates)",
            completed_updates=completed, final=str(run / f"checkpoint-{completed:08d}.pt"),
            final_weights="ema" if ema is not None else "raw", best_joint=metadata["best_joint"],
            best_joint_ranking=metadata["best_joint_ranking"], last_joint=metadata["last_joint"],
            adaptation_origin=metadata["stage_origin"], schedule=schedule.describe(),
            validations=metadata["validations"]))
        atomic_write_json(run / "final.json", final)
        atomic_write_json(run / "status.json", final)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
