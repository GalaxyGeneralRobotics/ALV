"""Corpus index and feature statistics of tracked motion: the ``--index`` and ``--stats`` of codec training.

  python -m alv.tokenizer.train.corpus index --spec configs/tokenizer/codec.yaml \\
      --tracked-root SOURCE=DIR [--tracked-root SOURCE2=DIR2] --output CORPUS/tracked.jsonl
  python -m alv.tokenizer.train.corpus stats --index CORPUS/tracked.jsonl --robot-xml G1.xml --output CORPUS/stats.npz

A tracked recording is one ``.npz`` at 50 Hz with ``qpos``, ``qvel``, ``kpt2gv_pose``, ``kpt_cvel_in_gv``,
``gv_vel``, ``gv2wrd_pose``, ``foot_contact`` and ``frequency``. Its identity (``group_id``, used for the split,
and at least one of ``subject_id``, ``original_recording_id``, ``source_id``; optionally ``motion_id`` and
``augmentation_family``) comes from a ``.json`` sidecar next to it or from scalar NPZ members. Each
``--tracked-root`` is one source; training draws the sources equally often.

The split is drawn per ``group_id``, which is global: recordings of different sources showing the same person
or take must share one. Subject, recording and source ids belong to their source, so two sources may both
number their subjects from "1"; ``--source-id-scope global`` compares them across sources (as indexes built
before this option did).
"""
from __future__ import annotations

import argparse

from alv.tokenizer.pipeline import build_index, compute_stats

from .spec import load_spec


def tracked_roots(items):
    roots = {}
    for item in items:
        name, sep, root = item.partition("=")
        if not sep or not name or not root:
            raise SystemExit(f"--tracked-root {item!r} is not SOURCE=DIR")
        roots[name] = root
    return roots


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index", help="index tracked recordings with a group-safe train/val/test split")
    index.add_argument("--spec", required=True, help="spec file (its data section sets the split)")
    index.add_argument("--tracked-root", action="append", required=True, help="SOURCE=DIR of tracked recordings")
    index.add_argument("--output", required=True, help="tracked.jsonl to write")
    index.add_argument("--source-id-scope", choices=["dataset", "global"], default="dataset",
                       help="whether subject/recording/source ids are local to their source (default) or global")
    stats = sub.add_parser("stats", help="feature statistics of the training split")
    stats.add_argument("--index", required=True)
    stats.add_argument("--robot-xml", required=True, help="the robot MJCF the motion was tracked with")
    stats.add_argument("--output", required=True, help="stats.npz to write (with its stats.npz.json sidecar)")
    a = p.parse_args()
    if a.command == "index":
        rows = build_index(tracked_roots(a.tracked_root), a.output, load_spec(a.spec)["data"],
                           source_id_scope=a.source_id_scope)
        print(f"{a.output}: {rows} recordings")
    else:
        compute_stats(a.index, a.robot_xml, a.output)
        print(a.output)


if __name__ == "__main__":
    main()
