"""Distil the frozen non-causal codec decoder into a causal one (alv.la.codec.causal) on original codes.

  python -m alv.la.codec.causal_train pack --data-run TOKENS_RUN --bank DIR
  python -m torch.distributed.run --standalone --nproc_per_node 8 -m alv.la.codec.causal_train train \
      --codec CODEC --bank DIR --output OUT [--steps 20000]
  python -m alv.la.codec.causal_train validate --codec CODEC --bank DIR --student OUT/student.pt

Inputs are the continuous-bank codes of a tokenization run (``alv.la.codec.tokens``: whole recordings, the same
code space the language stage generates), so no tracked features or contact labels are needed. Targets are the teacher's normalized
stream features for the same codes, decoded with a symmetric 44-token halo (above its 165-frame dependency
radius, so equal to the teacher's recording decode). The student sees only the window and up to 48 tokens
before it, and starts from the teacher's weights; the loss is SmoothL1 on features and on their first, second
and third differences (the higher orders keep the student as smooth as the teacher), and BCE on contact
probabilities. Model selection uses the distillation val loss.

Options:
  --lookahead L       tokens of lookahead: frame f is final once token f // 4 + L exists (each adds 80 ms)
  --upsample MODE     "current" or "delayed" x2 upsampling (alv.la.codec.causal)
  --keep best         keep only best.pt (lowest selection loss) instead of student-STEP.pt at every validation
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import queue
import threading
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from alv.la.codec.causal import STREAMS, CausalDecoder, decode_codes_causal
from alv.la.codec.worker import codec_codebooks, load_native
from alv.la.contract import LAYOUT, codebook_digest, write_json

WINDOW, CONTEXT, HALO = 96, 48, 44          # tokens: supervised window, student left context, teacher halo
WIDTHS = [LAYOUT[s][0] * LAYOUT[s][1] for s in STREAMS]


def run_recordings(run):
    """``[(split, name, codes [T, 65] uint16, frames)]`` of a tokenization run's continuous banks.

    Reads token runs of ``alv.la.codec.tokens`` (``indexes/clips.jsonl``: each clip's ``token_range`` in its shard's
    ``tokens.npz``) and runs with one ``motion.tokens.npz`` per recording (``indexes/continuous.jsonl``).
    """
    run = Path(run)
    legacy = run / "indexes" / "continuous.jsonl"
    if legacy.exists():
        for r in (json.loads(line) for line in legacy.read_text().splitlines() if line.strip()):
            with np.load(run / r["record_path"] / "motion.tokens.npz") as f:
                codes = np.concatenate([f[s].reshape(len(f[s]), -1) for s in STREAMS], 1).astype(np.uint16)
            yield r["split"], r["record_path"], codes, r["frames"]
        return
    complete = run / "COMPLETE.json"
    if not complete.exists() or not json.loads(complete.read_text()).get("passed"):
        raise ValueError(f"{run} is not a complete token run (alv.la.codec.tokens finalize)")
    rows = [json.loads(line) for line in (run / "indexes" / "clips.jsonl").read_text().splitlines() if line.strip()]
    shard, bank = None, None
    for r in sorted(rows, key=lambda r: (r["record_path"], r["token_range"][0])):
        if r["record_path"] != shard:
            shard = r["record_path"]
            with np.load(run / shard / "tokens.npz") as f:
                bank = np.concatenate([f[s].reshape(len(f[s]), -1) for s in STREAMS], 1).astype(np.uint16)
        a, b = r["token_range"]
        yield r["split"], f"{shard}:{r['clip_id']}", bank[a:b], r["frames"]


def pack(args):
    """Concatenate continuous-bank codes per split into one [N, 65] uint16 array plus a record table."""
    run, out = Path(args.data_run), Path(args.bank)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        table, chunks, offset = [], [], 0
        for _, name, codes, frames in (r for r in run_recordings(run) if r[0] == split):
            chunks.append(codes)
            table.append({"record_path": name, "offset": offset, "tokens": len(codes), "frames": frames})
            offset += len(codes)
        if not chunks:
            raise ValueError(f"{run} has no {split} recordings")
        np.save(out / f"{split}.npy", np.concatenate(chunks))
        write_json(out / f"{split}.json", {"records": table, "tokens": offset})
        print(split, len(table), "records", offset, "tokens", flush=True)


def unpack(codes):
    out, offset = {}, 0
    for s, width in zip(STREAMS, WIDTHS):
        levels, heads = LAYOUT[s][:2]
        out[s] = codes[..., offset:offset + width].reshape(*codes.shape[:-1], levels, heads)
        offset += width
    return out


class Windows:
    def __init__(self, bank, split, seed, records=None):
        self.codes = np.load(Path(bank) / f"{split}.npy", mmap_mode="r")
        self.table = json.loads((Path(bank) / f"{split}.json").read_text())["records"]
        self.table = [r for r in self.table if r["tokens"] >= WINDOW and (records is None or r["record_path"] in records)]
        lengths = np.array([r["tokens"] for r in self.table], float)
        self.p = lengths / lengths.sum()
        self.rng = np.random.default_rng(seed)

    start_probability = .1

    def draw(self):
        r = self.table[self.rng.choice(len(self.table), p=self.p)]
        start = 0 if self.rng.random() < self.start_probability else int(self.rng.integers(0, r["tokens"] - WINDOW + 1))
        return r, start

    def tile(self, r, lo, hi):
        """Codes for token positions [lo, hi) of record r, clamped, with the in-record mask."""
        positions = np.arange(lo, hi)
        mask = (positions >= 0) & (positions < r["tokens"])
        codes = np.asarray(self.codes[r["offset"] + positions.clip(0, r["tokens"] - 1)], np.int64)
        return codes, mask


def draw_batch(windows, size):
    """Host arrays of one batch: teacher codes/mask (halo) and student codes/mask (left context)."""
    teacher_codes, teacher_mask, student_codes, student_mask = [], [], [], []
    for _ in range(size):
        r, s = windows.draw()
        codes, mask = windows.tile(r, s - HALO, s + WINDOW + HALO)
        teacher_codes.append(codes); teacher_mask.append(mask)
        codes, mask = windows.tile(r, s - CONTEXT, s + WINDOW)
        student_codes.append(codes); student_mask.append(mask)
    return [np.stack(teacher_codes), np.stack(teacher_mask), np.stack(student_codes), np.stack(student_mask)]


def to_device(arrays, device):
    as_t = lambda x, dtype: torch.as_tensor(x, dtype=dtype, device=device)
    return (unpack(as_t(arrays[0], torch.long)), as_t(arrays[1], torch.bool),
            unpack(as_t(arrays[2], torch.long)), as_t(arrays[3], torch.bool))


def batch(windows, size, device):
    return to_device(draw_batch(windows, size), device)


class Prefetch:
    """Draw the next batches on a background thread (host work and reads overlap the GPU step)."""

    def __init__(self, make, depth=3):
        self.queue, self.error = queue.Queue(depth), None
        threading.Thread(target=self._run, args=(make,), daemon=True).start()

    def _run(self, make):
        try:
            while True:
                self.queue.put(make())
        except BaseException as error:      # surfaced on the training thread
            self.error = error
            self.queue.put(None)

    def next(self):
        item = self.queue.get()
        if item is None:
            raise RuntimeError("batch prefetch failed") from self.error
        return item


def frame_mask(token_mask):
    return token_mask.repeat_interleave(4, dim=1)


@torch.no_grad()
def teacher_targets(codec, codes, mask):
    frames = frame_mask(mask)
    out = codec.decode_latents(codec.codes_to_latents(codes, mask), target_length=frames.shape[1], valid_mask=mask, frame_mask=frames)
    lo = 4 * HALO
    return {s: v[:, lo:lo + 4 * WINDOW].float() for s, v in out.items()}, frames[:, lo:lo + 4 * WINDOW]


def student_outputs(codec, student, codes, mask):
    frames = frame_mask(mask)
    with torch.no_grad():
        latents = codec.codes_to_latents(codes, mask)
    out = student(latents, mask, frames.shape[1], frames)
    lo = 4 * CONTEXT
    return {s: v[:, lo:].float() for s, v in out.items()}


def distillation_loss(prediction, target, valid):
    terms = {}
    m = valid[..., None].float()
    for s in STREAMS:
        if s == "contact":                  # logits: match the teacher's contact probabilities
            value = F.binary_cross_entropy_with_logits(prediction[s], target[s].sigmoid(), reduction="none")
            value = value - F.binary_cross_entropy_with_logits(target[s], target[s].sigmoid(), reduction="none")
            terms[s] = (value * m).sum() / (m.sum() * value.shape[-1]).clamp_min(1)
            continue
        value = F.smooth_l1_loss(prediction[s], target[s], reduction="none", beta=.1)
        terms[s] = (value * m).sum() / (m.sum() * value.shape[-1]).clamp_min(1)
        for order, weight in ((1, 1.0), (2, 1.0), (3, .5)):
            run = valid.clone()
            for k in range(1, order + 1):
                run[:, k:] &= valid[:, :-k]
            run = run[:, order:, None].float()
            dv = F.smooth_l1_loss(prediction[s].diff(n=order, dim=1), target[s].diff(n=order, dim=1), reduction="none", beta=.1)
            terms[f"{s}_d{order}"] = weight * (dv * run).sum() / (run.sum() * dv.shape[-1]).clamp_min(1)
    return sum(terms.values()) / len(STREAMS), terms


def delayed(prediction, target, valid, lookahead):
    """Pair student frame f with teacher frame f - 4 * lookahead (the student emits frames one token late)."""
    if not lookahead:
        return prediction, target, valid
    d = 4 * lookahead
    return {s: v[:, d:] for s, v in prediction.items()}, {s: v[:, :-d] for s, v in target.items()}, valid[:, :-d] & valid[:, d:]


def joint_error(codec, prediction, target, valid):
    """Mean absolute joint-angle difference (rad) between two normalized feature sets."""
    return native_joint_error(codec.denormalize_features(prediction), codec.denormalize_features(target), valid)


def native_joint_error(p, t, valid):
    pj = torch.cat((p["lower"][..., :12], p["upper"][..., :17]), -1)
    tj = torch.cat((t["lower"][..., :12], t["upper"][..., :17]), -1)
    delta = torch.atan2(torch.sin(pj - tj), torch.cos(pj - tj)).abs().mean(-1)
    return float((delta * valid).sum() / valid.sum())


def objective_loss(args, codec, prediction, parts):
    """Training loss of one batch: the distillation loss against the teacher's decode."""
    target, valid = teacher_targets(codec, parts[0], parts[1])
    value, extra = distillation_loss(*delayed(prediction, target, valid, args.lookahead))
    return value, {**extra, "distill": value}


def train(args):
    rank, world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    local = int(os.getenv("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl")
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed + rank)
    codec, receipt = load_native(args.codec, str(device), args.robot_xml)
    codec.eval().requires_grad_(False)
    student = CausalDecoder(codec, upsample=args.upsample).to(device)
    student.train()
    model = torch.nn.parallel.DistributedDataParallel(student, device_ids=[local]) if world > 1 else student
    optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=args.lr, betas=(.9, .99), weight_decay=0.0)
    windows = Windows(args.bank, "train", args.seed + 1000 * rank)
    windows.start_probability = args.start_prob
    val = Windows(args.bank, "val", 7)
    fixed = [batch(val, args.batch, device) for _ in range(4)]
    select = "val_loss"
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "TRAINING_COMPLETE.json").exists():
        print(f"{out}: training already complete", flush=True)
        return
    start, best = 0, math.inf
    if (out / "student.pt").exists():
        state = torch.load(out / "student.pt", map_location="cpu", weights_only=False)
        student.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"]); start = state["meta"]["step"]
        best = state["meta"].get("best_val_loss", math.inf)
        windows.rng = np.random.default_rng(args.seed + 1000 * rank + start)
    teacher_codebooks = codebook_digest(codec_codebooks(codec))
    if rank == 0:
        write_json(out / "config.json", {**vars(args), "window": WINDOW, "context": CONTEXT, "halo": HALO,
                                          "selection": select, "teacher_codebooks": teacher_codebooks,
                                          "teacher": receipt})
    stream = Prefetch(lambda: draw_batch(windows, args.batch))
    for step in range(start, args.steps):
        began = time.monotonic()
        warm = min(1.0, (step + 1) / args.warmup)
        cosine = .1 + .9 * .5 * (1 + math.cos(math.pi * min(1.0, step / args.steps)))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * warm * cosine
        parts = to_device(stream.next(), device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = student_outputs(codec, model, parts[2], parts[3])
        loss, terms = objective_loss(args, codec, prediction, parts)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        if rank == 0 and (step + 1) % 50 == 0:
            record = {"step": step + 1, "loss": float(loss.detach()), "grad_norm": float(grad), "lr": optimizer.param_groups[0]["lr"],
                      "seconds": time.monotonic() - began, **{k: float(v.detach()) for k, v in terms.items()}}
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
        if (step + 1) % args.every == 0 or step + 1 == args.steps:
            if rank == 0:
                student.eval()
                errors, losses = [], []
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for parts in fixed:
                        decoded = student_outputs(codec, student, parts[2], parts[3])
                        target, valid = teacher_targets(codec, parts[0], parts[1])
                        prediction, target, valid = delayed(decoded, target, valid, args.lookahead)
                        losses.append(float(distillation_loss(prediction, target, valid)[0]))
                        errors.append(joint_error(codec, prediction, target, valid.float()))
                student.train()
                summary = {"step": step + 1, "val_loss": float(np.mean(losses)), "val_joint_error_rad_vs_teacher": float(np.mean(errors))}
                with (out / "validation.jsonl").open("a") as f:
                    f.write(json.dumps(summary) + "\n")
                improved = summary[select] < best
                best = min(best, summary[select])
                state = {"model": student.state_dict(), "optimizer": optimizer.state_dict(),
                         "meta": {"step": step + 1, "teacher_codebooks": teacher_codebooks, "upsample": args.upsample,
                                  "lookahead": args.lookahead, "context": CONTEXT, "selection": select,
                                  "start_probability": args.start_prob, **summary, "best_val_loss": best}}
                weights = {"model": student.state_dict(), "meta": state["meta"]}
                # Weights before the resume state: a run stopped in between resumes from the older student.pt and
                # validates this step again, instead of resuming with a best_val_loss whose weights were never saved.
                if args.keep == "all":
                    torch.save(weights, out / f"student-{step + 1:06d}.pt")
                elif improved:                      # best only: one weights file, rewritten when the selection loss improves
                    torch.save(weights, out / ".best.pt.tmp")
                    os.replace(out / ".best.pt.tmp", out / "best.pt")
                torch.save(state, out / ".student.pt.tmp")
                os.replace(out / ".student.pt.tmp", out / "student.pt")
                print(json.dumps({**summary, "best": improved}), flush=True)
            if world > 1:
                dist.barrier()
    if rank == 0 and args.keep == "best":           # keep best.pt only: drop the resume state (optimizer included)
        write_json(out / "TRAINING_COMPLETE.json", {"steps": args.steps, "selection": select, "best_val_loss": best, "weights": "best.pt"})
        (out / "student.pt").unlink(missing_ok=True)
    if world > 1:
        dist.destroy_process_group()


@torch.no_grad()
def validate(args):
    """Whole val recordings: causal student vs the teacher's recording decode, plus a causality check."""
    from alv.tokenizer.inference import to_token_batch
    from alv.tokenizer.pipeline import _decode_context_recording
    from alv.la.codec.causal import load_student
    device = torch.device(args.device)
    codec, _ = load_native(args.codec, args.device, args.robot_xml)
    codec.eval()
    student, meta = load_student(codec, args.student, device)
    val = Windows(args.bank, "val", 0)
    rng = np.random.default_rng(0)
    picks = rng.choice(len(val.table), min(args.records, len(val.table)), replace=False)
    joint, rootvel, contact, causality, streaming = [], [], [], [], []
    jerk_teacher, jerk_student = [], []

    for i in picks:
        r = val.table[int(i)]
        tokens = min(r["tokens"], 750)                       # first 60 s of each recording
        codes = np.asarray(val.codes[r["offset"]:r["offset"] + tokens])
        native = {s: v.astype(np.uint16) for s, v in unpack(codes).items()}
        frames = 4 * tokens
        teacher = _decode_context_recording(codec, to_token_batch(native, frames, args.device, codec.codec_hash), device)
        teacher = {s: v.to(device) for s, v in teacher.items()}
        student_features = decode_codes_causal(codec, student, native, frames, device)
        valid = torch.ones(1, frames, device=device)
        joint.append(joint_error(codec, student_features, teacher, valid))
        t, s = codec.denormalize_features(teacher), codec.denormalize_features(student_features)
        rootvel.append(float((t["root"][..., :2] - s["root"][..., :2]).norm(dim=-1).mean()))
        contact.append(float(((t["contact"] >= 0) == (s["contact"] >= 0)).float().mean()))
        for decoded, sink in ((t, jerk_teacher), (s, jerk_student)):     # joint-angle jerk, rad/s^3 at 50 Hz
            angles = torch.cat((decoded["lower"][..., :12], decoded["upper"][..., :17]), -1)[0]
            jerk = angles.diff(n=3, dim=0).abs().mean(-1) * 50 ** 3
            steady = jerk[100:]
            phases = [float(steady[k::4].mean()) for k in range(4)]       # a token-rate ripple shows up here
            sink.append((float(jerk[:20].mean()), float(steady.mean()), phases))
        # Causality, exactly: same length, every code from token `cut` on replaced -> frames before 4 * cut must be
        # bit-identical (equal shapes run the same kernels, so float rounding cannot hide or fake a dependency).
        cut = tokens // 2
        changed = {k: v.copy() for k, v in native.items()}
        for k in changed:
            changed[k][cut:] = changed[k][cut:][::-1]
        other = decode_codes_causal(codec, student, changed, frames, device)
        final = 4 * (cut - getattr(student, "lookahead", 0))  # frames that must already be final
        causality.append(max(float((other[k][:, :final] - student_features[k][:, :final]).abs().max()) for k in STREAMS))
        # Streaming: decoding only the prefix gives the same frames up to float rounding of the shorter shapes.
        prefix = decode_codes_causal(codec, student, {k: v[:cut] for k, v in native.items()}, 4 * cut, device)
        streaming.append(max(float((prefix[k][:, :final] - student_features[k][:, :final]).abs().max()) for k in STREAMS))
    report = {"student": str(args.student), "meta": meta, "records": len(picks),
              "joint_error_rad_vs_noncausal_teacher": float(np.mean(joint)),
              "root_planar_velocity_error_mps_vs_teacher": float(np.mean(rootvel)),
              "contact_agreement_vs_teacher": float(np.mean(contact)),
              "joint_jerk_rad_s3_first_20_frames": {"noncausal_teacher": float(np.mean([j[0] for j in jerk_teacher])),
                                                    "causal_student": float(np.mean([j[0] for j in jerk_student]))},
              "joint_jerk_rad_s3_after_100_frames": {"noncausal_teacher": float(np.mean([j[1] for j in jerk_teacher])),
                                                     "causal_student": float(np.mean([j[1] for j in jerk_student]))},
              "joint_jerk_by_frame_phase_after_100_frames": {
                  "noncausal_teacher": np.mean([j[2] for j in jerk_teacher], 0).round(1).tolist(),
                  "causal_student": np.mean([j[2] for j in jerk_student], 0).round(1).tolist()},
              "max_past_change_when_future_codes_change": float(np.max(causality)),
              "max_prefix_decode_difference_float_rounding": float(np.max(streaming))}
    print(json.dumps(report, indent=1))
    if args.output:
        write_json(args.output, report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["pack", "train", "validate"])
    p.add_argument("--data-run", help="pack: the tokenization run whose continuous banks are packed")
    p.add_argument("--codec", help="train/validate: codec directory of the frozen teacher (checkpoint, stats.npz, robot/)")
    p.add_argument("--robot-xml", help="robot MJCF (default: CODEC/robot/scene_mjx_track.xml)")
    p.add_argument("--bank", required=True)
    p.add_argument("--output")
    p.add_argument("--student")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--records", type=int, default=40)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--upsample", default="current", choices=["current", "delayed"])
    p.add_argument("--start-prob", type=float, default=.1, help="share of training windows that start a recording")
    p.add_argument("--lookahead", type=int, default=0, help="tokens of lookahead (each adds 80 ms of latency); 0 = strictly causal")
    p.add_argument("--keep", default="all", choices=["all", "best"],
                   help="all: student-STEP.pt at every validation; best: only best.pt (lowest selection loss), student.pt removed at the end")
    args = p.parse_args()
    if args.command == "pack" and not args.data_run:
        p.error("pack needs --data-run")
    if args.command != "pack" and not args.codec:
        p.error(f"{args.command} needs --codec")
    {"pack": pack, "train": train, "validate": validate}[args.command](args)


if __name__ == "__main__":
    main()
