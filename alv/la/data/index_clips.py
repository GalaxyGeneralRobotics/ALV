"""Whole-clip datasets as a segment index, and merging indexes into one.

``build`` reads a clip token run (schema ``clip-tokens-v1``) and
the accepted tracked shards it links. Each accepted clip is one record whose
caption covers the whole clip, so its standalone and continuous codes are the
same array. Codes, qpos and qvel are packed into three memmaps with per-record
offsets instead of one folder per clip. Captions with an eligible pair become
segments of their split; motion-only clips of at least one chunk become
uncaptioned (null-prompt) spans. Nothing in the inputs is modified.

``merge`` concatenates indexes with record/caption/family/subset ids offset and
a ``dataset`` column; the first index's rows keep their order and values. The
dataset names given to ``build``/``build-segments`` and ``merge`` are the keys of
``data.windows.dataset_mix`` (e.g. ``source_a``).

Token runs are written by ``alv.la.codec.tokens``. A token run records the SHA-256
of the codec checkpoint it was encoded with; the index keeps it (``COMPLETE.json``),
and every merged index must share one codec.

Every record names its tracked source (``tracked``: absolute path, SHA-256 and
frame span) and whether training may mirror it (``mirror``, from ``--mirror`` /
``--no-mirror``). Mirrorable records get a mirrored bank from
``alv.la.codec.mirror build``; use ``--no-mirror`` for datasets whose mirrored
motions are already records of their own.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from alv.la.contract import LAYOUT, STREAMS, read_json, sha256, write_json
from alv.la.data.index import FIELDS, SPLITS, SegmentIndex

CLIP_SCHEMA = "clip-tokens-v1"
GAP_STEPS = 40


def _rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _flat(arrays, a, b):
    parts = []
    for s in STREAMS:
        levels, heads, size, _ = LAYOUT[s]
        ids = arrays[s][a:b]
        if ids.dtype != np.uint16 or ids.shape[1:] != (levels, heads) or (ids.size and int(ids.max()) >= size):
            raise ValueError(f"invalid {s} codes")
        parts.append(ids.reshape(len(ids), -1))
    return np.concatenate(parts, -1)


def _tracked(source, r):
    """A record's tracked source: absolute path (for the mirror bank), SHA-256 and frame span within the file."""
    t = r["tracked"]
    return {"path": str((source / t["path"]).resolve()), "sha256": t["sha256"], "span": [int(v) for v in t["span"]]}


def build(tokens_run, out, *, dataset, mirror):
    tokens_run, out = Path(tokens_run), Path(out)
    if (out / "COMPLETE.json").exists():
        raise FileExistsError(f"index already complete: {out}")
    complete, validation = read_json(tokens_run / "COMPLETE.json"), read_json(tokens_run / "validation.json")
    cfg = read_json(tokens_run / "config.json")
    if not complete.get("passed") or not validation.get("passed") or sha256(tokens_run / "validation.json") != complete["validation_sha256"]:
        raise ValueError("token run is not complete and validated")
    if cfg["schema"] != CLIP_SCHEMA:
        raise ValueError("token run uses a different schema")
    checks = read_json(tokens_run / "checksums.json")
    source = Path(cfg["settings"]["source_run"])
    clips = _rows(tokens_run / "indexes" / "clips.jsonl")
    steps_total, frames_total = sum(r["token_steps"] for r in clips), sum(r["frames"] for r in clips)
    packed = out.resolve() / "packed"
    packed.mkdir(parents=True, exist_ok=True)
    codes = np.lib.format.open_memmap(packed / "codes.npy", "w+", np.uint16, (steps_total, 65))
    qpos = np.lib.format.open_memmap(packed / "qpos.npy", "w+", np.float32, (frames_total, 36))
    qvel = np.lib.format.open_memmap(packed / "qvel.npy", "w+", np.float32, (frames_total, 35))
    records, gaps, tables = [], [], {s: {k: [] for k in FIELDS} | {"segment_id": []} for s in SPLITS}
    captions, families, subsets, train_counts = {}, {}, {}, Counter()
    step, frame = 0, 0
    by_shard = {}
    for r in clips:
        by_shard.setdefault(r["record_path"], []).append(r)
    for shard, members in sorted(by_shard.items()):
        for name in ("tokens.npz", "segments.jsonl"):
            if checks.get(f"{shard}/{name}") != sha256(tokens_run / shard / name):
                raise ValueError(f"token shard changed: {shard}/{name}")
        tracked = {r["tracked"]["path"]: r["tracked"]["sha256"] for r in members}
        if len(tracked) != 1:
            raise ValueError(f"token shard links several tracked shards: {shard}")
        (path, digest), = tracked.items()
        if sha256(source / path) != digest:
            raise ValueError(f"tracked shard changed: {path}")
        with np.load(tokens_run / shard / "tokens.npz", allow_pickle=False) as f:
            bank = {s: f[s] for s in STREAMS}
        with np.load(source / path, allow_pickle=False) as f:
            native = {k: f[k] for k in ("qpos", "qvel")}
        for r in members:
            a, b = r["token_range"]
            n = r["frames"]
            if b - a != (n + 3) // 4:
                raise ValueError(f"token/frame count mismatch: {r['clip_id']}")
            u, v = r["tracked"]["span"]
            if v - u != n:
                raise ValueError(f"tracked span mismatch: {r['clip_id']}")
            codes[step:step + b - a] = _flat(bank, a, b)
            qpos[frame:frame + n], qvel[frame:frame + n] = native["qpos"][u:v], native["qvel"][u:v]
            record = len(records)
            records.append({"record_id": record, "clip_id": r["clip_id"], "dataset": dataset, "split": r["split"],
                            "subset": f"{dataset}-{r['subset']}", "group_id": r["family_id"], "angular_frame": "world",
                            "mirror": bool(mirror), "frames": n, "continuous_steps": b - a,
                            "tracked": _tracked(source, r),
                            "packed": {"root": str(packed), "code_start": step, "steps": b - a,
                                       "frame_start": frame, "frames": n}})
            if r["caption_pair_eligible"]:
                t = tables[r["split"]]
                values = dict(record=record, offset=0, steps=b - a, first_frame=0, frames=n, cont_start=0,
                              cont_steps=b - a, caption=captions.setdefault(r["raw_caption"], len(captions)),
                              family=families.setdefault(r["family_id"], len(families)),
                              subset=subsets.setdefault(records[-1]["subset"], len(subsets)), semantic=2)
                for k, value in values.items():
                    t[k].append(value)
                t["segment_id"].append(r["clip_id"])
                if r["split"] == "train":
                    train_counts[r["raw_caption"]] += 1
            elif b - a >= GAP_STEPS:
                gaps.append((record, 0, b - a, SPLITS.index(r["split"])))
            step, frame = step + b - a, frame + n
    if (step, frame) != (steps_total, frames_total):
        raise ValueError("packed arrays are not fully written")
    for array in (codes, qpos, qvel):
        array.flush()
    del codes, qpos, qvel
    for split in SPLITS:
        t = tables[split]
        np.savez(out / f"{split}.npz", **{k: np.asarray(t[k], np.int64) for k in FIELDS},
                 segment_id=np.asarray(t["segment_id"], dtype=str))
    np.save(out / "gaps.npy", np.asarray(gaps, np.int64).reshape(-1, 4))
    caption_list = sorted(captions, key=captions.get)
    write_json(out / "captions.json", {"captions": caption_list, "train_counts": [train_counts[c] for c in caption_list]})
    write_json(out / "vocab.json", {"families": sorted(families, key=families.get),
                                    "subsets": sorted(subsets, key=subsets.get),
                                    "semantic": ["ordered", "arms", "other"], "datasets": [dataset]})
    write_json(out / "records.json", records)
    files = {name: sha256(out / name) for name in ("train.npz", "val.npz", "test.npz", "gaps.npy", "captions.json",
                                                   "vocab.json", "records.json")}
    # Packed banks are verified once here, not on every index load.
    banks = {name: {"sha256": sha256(packed / name)} for name in ("codes.npy", "qpos.npy", "qvel.npy")}
    write_json(out / "COMPLETE.json", {"sources": {"tokens_run": str(tokens_run), "tracked_run": str(source),
                                                   "tokens_complete_sha256": sha256(tokens_run / "COMPLETE.json"),
                                                   "codec_sha256": cfg["settings"]["checkpoint_sha256"]},
                                       "dataset": dataset, "mirror": bool(mirror), "records": len(records),
                                       "counts": {s: len(tables[s]["record"]) for s in SPLITS},
                                       "captions": len(caption_list), "gaps": len(gaps), "files": files, "packed": banks})


SEGMENT_SCHEMA = "segment-tokens-v1"


def build_segments(tokens_run, out, *, dataset, mirror):
    """A segmented clip run (schema ``segment-tokens-v1``) as a packed segment index.

    Each accepted motion is one record with its continuous bank, interval-only segment
    targets, qpos and qvel packed into four memmaps. Every eligible segment (timed event
    or whole-motion composite) is a row; continuous steps that no segment covers become
    uncaptioned spans of at least one chunk. ``mirror`` marks the records as mirrorable;
    pass False for datasets whose native mirrors are records of their own.
    """
    tokens_run, out = Path(tokens_run), Path(out)
    if (out / "COMPLETE.json").exists():
        raise FileExistsError(f"index already complete: {out}")
    complete, validation = read_json(tokens_run / "COMPLETE.json"), read_json(tokens_run / "validation.json")
    cfg = read_json(tokens_run / "config.json")
    if not complete.get("passed") or not validation.get("passed") or sha256(tokens_run / "validation.json") != complete["validation_sha256"]:
        raise ValueError("token run is not complete and validated")
    if cfg["schema"] != SEGMENT_SCHEMA:
        raise ValueError("token run uses a different schema")
    checks = read_json(tokens_run / "checksums.json")
    source = Path(cfg["settings"]["source_run"])
    clips = _rows(tokens_run / "indexes" / "clips.jsonl")
    segments = {s: _rows(tokens_run / "indexes" / f"{s}.jsonl") for s in SPLITS}
    by_clip = {}
    for split, rows in segments.items():
        for r in rows:
            if r["split"] != split or not r["caption_pair_eligible"]:
                raise ValueError(f"segment in the wrong split index: {r['segment_id']}")
            by_clip.setdefault(r["clip_id"], []).append(r)
    steps_total, frames_total = sum(r["token_steps"] for r in clips), sum(r["frames"] for r in clips)
    standalone_total = sum(r["token_steps"] for rows in segments.values() for r in rows)
    packed = out.resolve() / "packed"
    packed.mkdir(parents=True, exist_ok=True)
    codes = np.lib.format.open_memmap(packed / "codes.npy", "w+", np.uint16, (steps_total, 65))
    standalone = np.lib.format.open_memmap(packed / "standalone.npy", "w+", np.uint16, (standalone_total, 65))
    qpos = np.lib.format.open_memmap(packed / "qpos.npy", "w+", np.float32, (frames_total, 36))
    qvel = np.lib.format.open_memmap(packed / "qvel.npy", "w+", np.float32, (frames_total, 35))
    records, gaps, tables = [], [], {s: {k: [] for k in FIELDS} | {"segment_id": []} for s in SPLITS}
    captions, families, subsets, train_counts = {}, {}, {}, Counter()
    step, frame, sstep = 0, 0, 0
    by_shard = {}
    for r in clips:
        by_shard.setdefault(r["record_path"], []).append(r)
    for shard, members in sorted(by_shard.items()):
        for name in ("tokens.npz", "segments.npz", "clips.jsonl", "segments.jsonl"):
            if checks.get(f"{shard}/{name}") != sha256(tokens_run / shard / name):
                raise ValueError(f"token shard changed: {shard}/{name}")
        tracked = {r["tracked"]["path"]: r["tracked"]["sha256"] for r in members}
        if len(tracked) != 1:
            raise ValueError(f"token shard links several tracked shards: {shard}")
        (path, digest), = tracked.items()
        if sha256(source / path) != digest:
            raise ValueError(f"tracked shard changed: {path}")
        with np.load(tokens_run / shard / "tokens.npz", allow_pickle=False) as f:
            bank = {s: f[s] for s in STREAMS}
        with np.load(tokens_run / shard / "segments.npz", allow_pickle=False) as f:
            targets = {s: f[s] for s in STREAMS}
        with np.load(source / path, allow_pickle=False) as f:
            native = {k: f[k] for k in ("qpos", "qvel")}
        for r in members:
            a, b = r["token_range"]
            n = r["frames"]
            if b - a != (n + 3) // 4:
                raise ValueError(f"token/frame count mismatch: {r['clip_id']}")
            u, v = r["tracked"]["span"]
            if v - u != n:
                raise ValueError(f"tracked span mismatch: {r['clip_id']}")
            codes[step:step + b - a] = _flat(bank, a, b)
            qpos[frame:frame + n], qvel[frame:frame + n] = native["qpos"][u:v], native["qvel"][u:v]
            record = len(records)
            rows = sorted(by_clip.get(r["clip_id"], []), key=lambda s: s["token_range"])
            local = 0
            subset = f"{dataset}-{r['subset']}"
            covered = []
            for s in rows:
                c0, c1 = s["token_range"]
                f0, f1 = s["frame_range"]
                if c1 - c0 != (f1 - f0 + 3) // 4 or not 0 <= f0 < f1 <= n:
                    raise ValueError(f"segment escapes its record: {s['segment_id']}")
                standalone[sstep + local:sstep + local + c1 - c0] = _flat(targets, c0, c1)
                k0, k1 = s["continuous_token_range"]
                t = tables[s["split"]]
                values = dict(record=record, offset=local, steps=c1 - c0, first_frame=f0, frames=f1 - f0, cont_start=k0,
                              cont_steps=k1 - k0, caption=captions.setdefault(s["raw_caption"], len(captions)),
                              family=families.setdefault(s["family_id"], len(families)),
                              subset=subsets.setdefault(subset, len(subsets)), semantic=int(s["semantic"]))
                for key, value in values.items():
                    t[key].append(value)
                t["segment_id"].append(s["segment_id"])
                if s["split"] == "train":
                    train_counts[s["raw_caption"]] += 1
                covered.append((k0, k1))
                local += c1 - c0
            cursor = 0
            for k0, k1 in sorted(covered) + [(b - a, b - a)]:
                if k0 - cursor >= GAP_STEPS:
                    gaps.append((record, cursor, k0 - cursor, SPLITS.index(r["split"])))
                cursor = max(cursor, k1)
            records.append({"record_id": record, "clip_id": r["clip_id"], "dataset": dataset, "split": r["split"],
                            "subset": subset, "group_id": r["family_id"], "angular_frame": "world",
                            "mirror": bool(mirror), "frames": n, "continuous_steps": b - a,
                            "tracked": _tracked(source, r),
                            "packed": {"root": str(packed), "code_start": step, "steps": b - a, "frame_start": frame,
                                       "frames": n, "standalone_start": sstep, "standalone_steps": local}})
            step, frame, sstep = step + b - a, frame + n, sstep + local
    if (step, frame, sstep) != (steps_total, frames_total, standalone_total):
        raise ValueError("packed arrays are not fully written")
    for array in (codes, standalone, qpos, qvel):
        array.flush()
    del codes, standalone, qpos, qvel
    for split in SPLITS:
        t = tables[split]
        np.savez(out / f"{split}.npz", **{k: np.asarray(t[k], np.int64) for k in FIELDS},
                 segment_id=np.asarray(t["segment_id"], dtype=str))
    np.save(out / "gaps.npy", np.asarray(gaps, np.int64).reshape(-1, 4))
    caption_list = sorted(captions, key=captions.get)
    write_json(out / "captions.json", {"captions": caption_list, "train_counts": [train_counts[c] for c in caption_list]})
    write_json(out / "vocab.json", {"families": sorted(families, key=families.get),
                                    "subsets": sorted(subsets, key=subsets.get),
                                    "semantic": ["ordered", "arms", "other"], "datasets": [dataset]})
    write_json(out / "records.json", records)
    files = {name: sha256(out / name) for name in ("train.npz", "val.npz", "test.npz", "gaps.npy", "captions.json",
                                                   "vocab.json", "records.json")}
    banks = {name: {"sha256": sha256(packed / name)} for name in ("codes.npy", "standalone.npy", "qpos.npy", "qvel.npy")}
    write_json(out / "COMPLETE.json", {"sources": {"tokens_run": str(tokens_run), "tracked_run": str(source),
                                                   "tokens_complete_sha256": sha256(tokens_run / "COMPLETE.json"),
                                                   "codec_sha256": cfg["settings"]["checkpoint_sha256"]},
                                       "dataset": dataset, "mirror": bool(mirror), "records": len(records),
                                       "counts": {s: len(tables[s]["record"]) for s in SPLITS},
                                       "captions": len(caption_list), "gaps": len(gaps), "files": files, "packed": banks})


def codec_of(index):
    """SHA-256 of the codec checkpoint an index's tokens were encoded with, when recorded."""
    sources = index.receipt["sources"]
    return sources.get("codec_sha256") if isinstance(sources, dict) else index.receipt.get("codec_sha256")


def merge(sources, out):
    """``sources``: ordered ``[(dataset_name, index_dir), ...]``; the first is the reference dataset."""
    out = Path(out)
    if (out / "COMPLETE.json").exists():
        raise FileExistsError(f"index already complete: {out}")
    indexes = [(name, SegmentIndex(path)) for name, path in sources]
    names = [name for name, _ in indexes]
    if len(set(names)) != len(names):
        raise ValueError("dataset names must be distinct")
    codecs = {codec_of(i) for _, i in indexes} - {None}
    if len(codecs) > 1:
        raise ValueError("the indexes were encoded with different codecs")
    records, gaps, captions, families, subsets = [], [], {}, {}, {}
    tables = {s: [] for s in SPLITS}
    for code, (name, index) in enumerate(indexes):
        offset = len(records)
        for position, r in enumerate(index.records):
            if r["record_id"] != position:
                raise ValueError(f"{name} records are not stored by record id")
            if r.get("dataset", name) != name:
                raise ValueError(f"record of {r.get('dataset')} in the {name} index")
            records.append({**r, "dataset": name, "record_id": offset + r["record_id"]})
        caption_map = np.asarray([captions.setdefault(c, len(captions)) for c in index.captions["captions"]], np.int64)
        family_map = np.asarray([families.setdefault(f, len(families)) for f in index.vocab["families"]], np.int64)
        subset_map = np.asarray([subsets.setdefault(s, len(subsets)) for s in index.vocab["subsets"]], np.int64)
        for split in SPLITS:
            c = {k: index.splits[split].columns[k] for k in FIELDS + ("segment_id",)}
            c["record"] = c["record"] + offset
            c["caption"], c["family"], c["subset"] = caption_map[c["caption"]], family_map[c["family"]], subset_map[c["subset"]]
            c["dataset"] = np.full(len(c["record"]), code, np.int64)
            tables[split].append(c)
        g = index.gaps.copy()
        g[:, 0] += offset
        gaps.append(g)
    out.mkdir(parents=True, exist_ok=True)
    train_counts = Counter()
    for split in SPLITS:
        merged = {k: np.concatenate([t[k] for t in tables[split]]) for k in tables[split][0]}
        np.savez(out / f"{split}.npz", **merged)
        if split == "train":
            train_counts.update(merged["caption"].tolist())
    caption_list = sorted(captions, key=captions.get)
    np.save(out / "gaps.npy", np.concatenate(gaps).astype(np.int64).reshape(-1, 4))
    write_json(out / "captions.json", {"captions": caption_list, "train_counts": [train_counts[i] for i in range(len(caption_list))]})
    write_json(out / "vocab.json", {"families": sorted(families, key=families.get), "subsets": sorted(subsets, key=subsets.get),
                                    "semantic": ["ordered", "arms", "other"], "datasets": names})
    write_json(out / "records.json", records)
    files = {name: sha256(out / name) for name in ("train.npz", "val.npz", "test.npz", "gaps.npy", "captions.json",
                                                   "vocab.json", "records.json")}
    write_json(out / "COMPLETE.json", {"sources": [{"dataset": n, "index": str(i.root), "identity": i.identity}
                                                   for n, i in indexes],
                                       "codec_sha256": next(iter(codecs), None),
                                       "counts": {s: sum(len(t["record"]) for t in tables[s]) for s in SPLITS},
                                       "captions": len(caption_list), "records": len(records),
                                       "gaps": int(sum(len(g) for g in gaps)), "files": files})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("build", "build-segments"):
        b = sub.add_parser(command)
        b.add_argument("--tokens-run", required=True, help="token run written by alv.la.codec.tokens")
        b.add_argument("--out", required=True)
        b.add_argument("--dataset", required=True, help="dataset name: a key of data.windows.dataset_mix, e.g. source_a")
        b.add_argument("--mirror", action=argparse.BooleanOptionalAction, required=True,
                       help="whether training may mirror this dataset's records (data.windows.mirror); --no-mirror for "
                            "datasets whose mirrored motions are already records of their own")
    m = sub.add_parser("merge")
    m.add_argument("--source", action="append", required=True, help="NAME=INDEX_DIR, reference dataset first")
    m.add_argument("--out", required=True)
    a = p.parse_args()
    if a.command == "build":
        build(a.tokens_run, a.out, dataset=a.dataset, mirror=a.mirror)
    elif a.command == "build-segments":
        build_segments(a.tokens_run, a.out, dataset=a.dataset, mirror=a.mirror)
    else:
        merge([tuple(s.split("=", 1)) for s in a.source], a.out)


if __name__ == "__main__":
    main()
