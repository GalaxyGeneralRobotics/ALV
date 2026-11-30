"""Tokenize tracked recordings with the frozen codec into a token run, the input of ``alv.la.data.index_clips``.

  python -m alv.la.codec.tokens encode --codec CODEC --corpus CORPUS/tracked.jsonl --out TOKENS \\
      [--source SOURCE ...] [--captions CAPTIONS.jsonl] [--schema clip|segment] --rank r --world 8
  python -m alv.la.codec.tokens finalize --out TOKENS

Run in the codec environment: ``encode`` once per GPU (each rank encodes its share of the recordings; a rerun
keeps the recordings already encoded), then ``finalize`` once, which checks every recording, writes the run's
indexes and marks the run complete.

Every recording of the codec's corpus index (``alv.tokenizer.train.corpus index``; ``--source`` keeps the
recordings of the named tracked roots) is one clip, encoded whole into its continuous bank. Its split, group
(``family_id``) and source come from the corpus index, so the language stage keeps the codec's group-safe split.

Captions (``--captions``, JSON lines) are matched to recordings by ``motion_id``:

  {"motion_id": "mocap/walk_01", "caption": "walk forward"}
  {"motion_id": "mocap/walk_01", "caption": "wave the right hand", "frames": [120, 260], "semantic": "arms"}

``--schema clip`` (for ``index_clips build``) takes at most one caption per recording, describing the whole
recording. ``--schema segment`` (for ``index_clips build-segments``) takes any number per recording, each over
``frames`` ``[start, end)`` at 50 Hz (default: the whole recording), whose crop is encoded on its own as the
caption's target; ``semantic`` is ``ordered``, ``arms`` or ``other`` (the default). A row may set ``subset``
(default: the recording's source), which must agree across a recording's rows. Recordings without a caption are
motion-only: their uncaptioned spans train the null prompt. Caption rows of recordings outside the run are
counted in ``validation.json`` and otherwise ignored.

Layout: one ``shards/<n>/`` per recording (``tokens.npz``, ``segments.npz`` for segments, ``clips.jsonl``,
``segments.jsonl``), ``indexes/clips.jsonl`` (and ``indexes/{train,val,test}.jsonl`` for segments),
``config.json``, ``checksums.json``, ``validation.json`` and ``COMPLETE.json``. ``alv.la.codec.causal_train pack``
reads the same run.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

from alv.la.contract import LAYOUT, STREAMS, read_json, sha256, write_json

CLIP_SCHEMA, SEGMENT_SCHEMA = "clip-tokens-v1", "segment-tokens-v1"  # alv.la.data.index_clips
SCHEMAS = {"clip": CLIP_SCHEMA, "segment": SEGMENT_SCHEMA}
SEMANTIC = ("ordered", "arms", "other")  # alv.la.data.index.SEMANTIC
SPLITS = ("train", "val", "test")
TRACKED_KEYS = ("qpos", "qvel", "kpt2gv_pose", "kpt_cvel_in_gv", "foot_contact", "frequency")
SHARD_FILES = {CLIP_SCHEMA: ("tokens.npz", "clips.jsonl", "segments.jsonl"),
               SEGMENT_SCHEMA: ("tokens.npz", "segments.npz", "clips.jsonl", "segments.jsonl")}


def _jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path, rows):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    os.replace(temporary, path)


def _write_shared(path, value):
    """Atomic write of a file every rank writes with the same content (per-process temporary names)."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def shard_name(position):
    return f"shards/{position:06d}"


def plan(corpus, captions, sources, schema):
    """The run's recordings in shard order, each with its caption targets; the same on every rank.

    Returns ``(recordings, unmatched)``: corpus rows (``motion_id``, ``group_id``, ``dataset_id``, ``split``,
    ``tracked_path``, ``tracked_sha256``, ``num_frames``) with ``targets`` and ``subset`` added, and the number of
    caption rows naming no recording of the run.
    """
    rows = sorted(_jsonl(corpus), key=lambda r: r["motion_id"])
    if sources:
        unknown = set(sources) - {r["dataset_id"] for r in rows}
        if unknown:
            raise ValueError(f"--source names no tracked root of {corpus}: {sorted(unknown)}")
        rows = [r for r in rows if r["dataset_id"] in set(sources)]
    if not rows:
        raise ValueError(f"no recordings selected from {corpus}")
    by_motion = {r["motion_id"]: r for r in rows}
    targets, subsets, unmatched = {m: [] for m in by_motion}, {}, 0
    for line, c in enumerate(_jsonl(captions) if captions else [], 1):
        motion = c.get("motion_id")
        if motion not in by_motion:
            unmatched += 1
            continue
        text = c.get("caption")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{captions}:{line}: a caption must be nonempty text (the empty prompt is the null prompt)")
        frames = int(by_motion[motion]["num_frames"])
        span = c.get("frames", [0, frames])
        if (not isinstance(span, (list, tuple)) or len(span) != 2 or not all(isinstance(v, int) for v in span)
                or not 0 <= span[0] < span[1] <= frames):
            raise ValueError(f"{captions}:{line}: frames must be [start, end) within the recording's {frames} frames")
        if schema == CLIP_SCHEMA and list(span) != [0, frames]:
            raise ValueError(f"{captions}:{line}: --schema clip captions describe whole recordings; timed captions "
                             "need --schema segment")
        semantic = c.get("semantic", "other")
        if semantic not in SEMANTIC:
            raise ValueError(f"{captions}:{line}: semantic must be one of {SEMANTIC}")
        if "subset" in c and subsets.setdefault(motion, str(c["subset"])) != str(c["subset"]):
            raise ValueError(f"{captions}:{line}: the rows of {motion} name different subsets")
        targets[motion].append({"caption": text, "frames": [int(span[0]), int(span[1])],
                                "semantic": SEMANTIC.index(semantic)})
    if schema == CLIP_SCHEMA:
        several = [m for m, t in targets.items() if len(t) > 1]
        if several:
            raise ValueError(f"{len(several)} recordings have several captions (e.g. {several[0]}); --schema clip "
                             "takes one per recording, --schema segment any number")
    recordings = [dict(r, targets=targets[r["motion_id"]], subset=subsets.get(r["motion_id"], r["dataset_id"]))
                  for r in rows]
    return recordings, unmatched


def source_root(recordings):
    """The directory the run's tracked paths are relative to (``config.json``: ``settings.source_run``)."""
    return Path(os.path.commonpath([str(Path(r["tracked_path"]).parent) for r in recordings]))


def check_codes(codes, steps, what):
    for s in STREAMS:
        levels, heads, size, _ = LAYOUT[s]
        value = np.asarray(codes[s])
        if value.shape != (steps, levels, heads):
            raise ValueError(f"{what}: {s} codes have shape {value.shape}, expected {(steps, levels, heads)}")
        if value.size and (int(value.min()) < 0 or int(value.max()) >= size):
            raise ValueError(f"{what}: {s} code IDs outside [0, {size})")


def write_shard(out, position, recording, encode, root, schema, codec_sha256):
    """Encode one recording into ``out/shards/<position>``; False if it is already complete.

    ``encode(native, [(start, end), ...])`` returns the continuous codes of the recording and the standalone codes
    of each crop, as ``{stream: [steps, levels, heads]}``.
    """
    name = shard_name(position)
    folder = Path(out) / name
    if (folder / "COMPLETE.json").exists():
        return False
    path = Path(recording["tracked_path"])
    digest = sha256(path)
    if digest != recording["tracked_sha256"]:
        raise ValueError(f"{path} changed after the corpus was indexed")
    with np.load(path, allow_pickle=False) as f:
        native = {k: np.asarray(f[k]) for k in TRACKED_KEYS}
    frames = len(native["qpos"])
    if frames != int(recording["num_frames"]):
        raise ValueError(f"{path}: {frames} frames, the corpus index has {recording['num_frames']}")
    targets = recording["targets"] if schema == SEGMENT_SCHEMA else []
    continuous, standalone = encode(native, [tuple(t["frames"]) for t in targets])
    steps = (frames + 3) // 4
    check_codes(continuous, steps, recording["motion_id"])
    caption = recording["targets"][0]["caption"] if schema == CLIP_SCHEMA and recording["targets"] else None
    clip = {"clip_id": recording["motion_id"], "record_path": name, "token_range": [0, steps], "token_steps": steps,
            "frames": frames, "tracked": {"path": path.relative_to(root).as_posix(), "sha256": digest,
                                          "span": [0, frames]},
            "split": recording["split"], "subset": recording["subset"], "family_id": recording["group_id"],
            "source": recording["dataset_id"], "caption_pair_eligible": caption is not None, "raw_caption": caption}
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "tokens.npz", **{s: np.asarray(continuous[s], np.uint16) for s in STREAMS})
    segments = []
    if schema == SEGMENT_SCHEMA:
        if len(standalone) != len(targets):
            raise ValueError(f"{recording['motion_id']}: {len(standalone)} standalone encodings for {len(targets)}")
        offset = 0
        for k, (target, codes) in enumerate(zip(targets, standalone)):
            f0, f1 = target["frames"]
            n = (f1 - f0 + 3) // 4
            check_codes(codes, n, f"{recording['motion_id']} frames {f0}-{f1}")
            # Continuous steps whose frames overlap the caption's frames.
            segments.append({"segment_id": f"{recording['motion_id']}#{k:03d}", "clip_id": recording["motion_id"],
                             "split": recording["split"], "caption_pair_eligible": True,
                             "token_range": [offset, offset + n], "token_steps": n, "frame_range": [f0, f1],
                             "continuous_token_range": [f0 // 4, min((f1 + 3) // 4, steps)],
                             "raw_caption": target["caption"], "family_id": recording["group_id"],
                             "semantic": target["semantic"]})
            offset += n
        bank = {s: (np.concatenate([np.asarray(c[s], np.uint16) for c in standalone]) if standalone
                    else np.zeros((0, *LAYOUT[s][:2]), np.uint16)) for s in STREAMS}
        np.savez(folder / "segments.npz", **bank)
    _write_jsonl(folder / "clips.jsonl", [clip])
    _write_jsonl(folder / "segments.jsonl", segments)
    write_json(folder / "COMPLETE.json", {"clip_id": recording["motion_id"], "codec_sha256": codec_sha256,
                                          "files": {f: sha256(folder / f) for f in SHARD_FILES[schema]}})
    return True


def settings_of(args):
    return {"schema": SCHEMAS[args.schema], "corpus": str(Path(args.corpus).resolve()),
            "corpus_sha256": sha256(args.corpus), "sources": sorted(args.source or []),
            "captions": str(Path(args.captions).resolve()) if args.captions else None,
            "captions_sha256": sha256(args.captions) if args.captions else None,
            "codec": str(Path(args.codec).resolve()), "encode_batch": int(args.encode_batch)}


def encode(args):
    out = Path(args.out)
    settings = settings_of(args)
    if (out / "run.json").exists() and read_json(out / "run.json") != settings:
        raise FileExistsError(f"{out} holds a token run with other inputs; choose another --out")
    if (out / "COMPLETE.json").exists():
        print(f"{out}: already complete", flush=True)
        return
    recordings, _ = plan(args.corpus, args.captions, args.source, settings["schema"])
    out.mkdir(parents=True, exist_ok=True)
    _write_shared(out / "run.json", settings)
    import torch
    from alv.la.codec.mirror import Encoder
    device = args.device or f"cuda:{args.rank}"
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    encoder = Encoder(args.codec, device, args.robot_xml, batch_size=args.encode_batch, codebooks=args.codebooks)
    root = source_root(recordings)
    mine = list(range(args.rank, len(recordings), args.world))
    started = time.monotonic()
    for done, position in enumerate(mine, 1):
        write_shard(out, position, recordings[position], encoder.encode_native, root, settings["schema"],
                    encoder.receipt["checkpoint_sha256"])
        if done % 50 == 0 or done == len(mine):
            write_json(out / f"status-{args.rank:02d}.json", {"done": done, "total": len(mine),
                                                              "seconds": time.monotonic() - started})
    print(f"rank {args.rank}: {len(mine)} recordings encoded", flush=True)


def finalize(out):
    """Check every shard, then write the run's indexes, checksums, validation report and completion receipt."""
    out = Path(out)
    if (out / "COMPLETE.json").exists():
        raise FileExistsError(f"{out} is already complete")
    settings = read_json(out / "run.json")
    schema = settings["schema"]
    if sha256(settings["corpus"]) != settings["corpus_sha256"] or (
            settings["captions"] and sha256(settings["captions"]) != settings["captions_sha256"]):
        raise ValueError("the corpus index or the captions changed since encoding began")
    recordings, unmatched = plan(settings["corpus"], settings["captions"], settings["sources"], schema)
    missing = [p for p in range(len(recordings)) if not (out / shard_name(p) / "COMPLETE.json").exists()]
    if missing:
        raise ValueError(f"{len(missing)} of {len(recordings)} recordings are not encoded yet (e.g. "
                         f"{recordings[missing[0]]['motion_id']}); run encode on every rank first")
    clips, segments, checksums, codecs = [], {s: [] for s in SPLITS}, {}, set()
    for position, recording in enumerate(recordings):
        name = shard_name(position)
        folder = out / name
        receipt = read_json(folder / "COMPLETE.json")
        for f, digest in receipt["files"].items():
            if sha256(folder / f) != digest:
                raise ValueError(f"{name}/{f} changed after it was written")
            checksums[f"{name}/{f}"] = digest
        codecs.add(receipt["codec_sha256"])
        (clip,) = _jsonl(folder / "clips.jsonl")
        if clip["clip_id"] != recording["motion_id"] or clip["split"] != recording["split"]:
            raise ValueError(f"{name} holds {clip['clip_id']}, expected {recording['motion_id']}")
        with np.load(folder / "tokens.npz", allow_pickle=False) as f:
            check_codes({s: f[s] for s in STREAMS}, clip["token_steps"], clip["clip_id"])
        clips.append(clip)
        rows = _jsonl(folder / "segments.jsonl")
        if schema == SEGMENT_SCHEMA:
            with np.load(folder / "segments.npz", allow_pickle=False) as f:
                bank = {s: f[s] for s in STREAMS}
            if len(rows) != len(recording["targets"]) or len(bank["root"]) != sum(
                    r["token_range"][1] - r["token_range"][0] for r in rows):
                raise ValueError(f"{name}: its segments differ from the captions")
            check_codes(bank, len(bank["root"]), f"{clip['clip_id']} segments")
            for r in rows:
                segments[r["split"]].append(r)
    if len(codecs) != 1:
        raise ValueError(f"the recordings were encoded with {len(codecs)} different codecs")
    (out / "indexes").mkdir(exist_ok=True)
    _write_jsonl(out / "indexes" / "clips.jsonl", clips)
    if schema == SEGMENT_SCHEMA:
        for split in SPLITS:
            _write_jsonl(out / "indexes" / f"{split}.jsonl", segments[split])
    write_json(out / "checksums.json", checksums)
    captioned = sum(bool(r["targets"]) for r in recordings)
    write_json(out / "validation.json", {
        "passed": True, "schema": schema, "clips": len(clips), "captioned_clips": captioned,
        "motion_only_clips": len(clips) - captioned, "segments": {s: len(v) for s, v in segments.items()},
        "clips_by_split": dict(Counter(c["split"] for c in clips)), "unmatched_caption_rows": unmatched,
        "checks": ["tracked recordings match the corpus index (SHA-256, frame count)",
                   "token counts are ceil(frames / 4) for every clip and caption crop",
                   "code IDs lie within the codebook sizes", "shard files match their receipts"]})
    write_json(out / "config.json", {"schema": schema, "settings": {
        **settings, "source_run": str(source_root(recordings)), "checkpoint_sha256": codecs.pop()}})
    write_json(out / "COMPLETE.json", {"passed": True, "validation_sha256": sha256(out / "validation.json"),
                                       "clips": len(clips)})
    print(f"{out}: {len(clips)} clips ({captioned} captioned), {unmatched} caption rows outside the run", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("encode", help="encode this rank's share of the recordings")
    e.add_argument("--codec", required=True, help="codec directory (checkpoint, stats.npz, robot/)")
    e.add_argument("--corpus", required=True, help="the codec's corpus index (tracked.jsonl)")
    e.add_argument("--out", required=True, help="token run directory")
    e.add_argument("--source", action="append", help="keep the recordings of this tracked root (repeatable)")
    e.add_argument("--captions", help="captions (JSON lines; see above)")
    e.add_argument("--schema", choices=sorted(SCHEMAS), default="clip",
                   help="clip: one whole-recording caption (index_clips build); segment: timed captions "
                        "(index_clips build-segments)")
    e.add_argument("--robot-xml", help="robot MJCF (default: CODEC/robot/scene_mjx_track.xml)")
    e.add_argument("--codebooks", help="the language stage's codebooks.npz the codec must match")
    e.add_argument("--rank", type=int, default=int(os.getenv("RANK", "0")))
    e.add_argument("--world", type=int, default=int(os.getenv("WORLD_SIZE", "1")))
    e.add_argument("--device", help="default: cuda:RANK")
    e.add_argument("--encode-batch", type=int, default=64, help="context windows per codec forward")
    f = sub.add_parser("finalize", help="check all shards and complete the run")
    f.add_argument("--out", required=True)
    a = p.parse_args()
    if a.command == "encode":
        encode(a)
    else:
        finalize(a.out)


if __name__ == "__main__":
    main()
