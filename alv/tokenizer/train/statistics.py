"""Training statistics of a tracked-motion corpus: the ``--training-stats`` file of ``alv.tokenizer.train.train``.

  python -m alv.tokenizer.train.statistics --spec configs/tokenizer/codec.yaml \\
      --index CORPUS/tracked.jsonl --stats CORPUS/stats.npz --robot-xml G1.xml \\
      --output CORPUS/training-statistics.json

4096 training draws (the training sampler's own ``CorpusDraws``) give the moments of the decoder refiner's state
inputs and the spectral band scales of the training objective. The file records the hashes of the artifacts it was
computed from (corpus index, feature statistics, robot model, contact geometry); training refuses it for any other.
An existing file is validated, not rewritten.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from alv.tokenizer.physical import G1ForwardKinematics
from alv.tokenizer.pretraining_io import statistics_input_hashes
from alv.tokenizer.pretraining_statistics import build_training_statistics

from .spec import artifact_hashes, load_spec, resolve_config
from .train import corpus


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", required=True, help="spec file, e.g. configs/tokenizer/codec.yaml")
    p.add_argument("--index", required=True, help="tracked-motion corpus index (tracked.jsonl)")
    p.add_argument("--stats", required=True, help="feature statistics (.npz with its sidecar)")
    p.add_argument("--robot-xml", required=True, help="the robot MJCF the motion was tracked with")
    p.add_argument("--output", required=True, help="training-statistics.json to write")
    a = p.parse_args()
    spec = load_spec(a.spec)
    config = resolve_config(spec, index=a.index, stats=a.stats, robot_xml=a.robot_xml)
    inputs = statistics_input_hashes(artifact_hashes(config))
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    build_training_statistics(corpus(config), G1ForwardKinematics.from_xml(config.paths["robot_xml"]), inputs, a.output,
                              seed=int(spec["training"]["seed"]))
    print(a.output)


if __name__ == "__main__":
    main()
