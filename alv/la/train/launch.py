"""torchrun wrapper: resume from the newest complete checkpoint when present; retry only CUDA OOM with smaller
micro-batches."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from alv.la.contract import read_json, write_json


def launch(config_path, *, world=None):
    import torch

    from alv.la.checkpoint import latest

    # The step plan fixes each step's global examples, so only the accumulation depends on world.
    world = world or torch.cuda.device_count()
    settings = yaml.safe_load(Path(config_path).read_text())
    out = Path(settings["run"]["output"])
    out.mkdir(parents=True, exist_ok=True)
    working = dict(settings)
    for attempt in range(5):
        started = time.time()
        path = out / f"attempt-{attempt:02d}.yaml"
        path.write_text(yaml.safe_dump(working))
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}",
               "-m", "alv.la.train.trainer", "--config", str(path)]
        if latest(out) is not None:
            cmd.append("--resume")
        with (out / f"attempt-{attempt:02d}.log").open("ab", buffering=0) as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                                         "TOKENIZERS_PARALLELISM": "false"})
        if result.returncode == 0:
            write_json(out / "launcher-status.json", {"stage": "COMPLETE", "attempt": attempt})
            return
        failures = [read_json(p) for p in out.glob("failure-rank-*.json")]
        failures = [f for f in failures if f.get("time", 0) >= started]
        windows = working["data"].setdefault("windows", {})
        long_micro = windows.get("micro_long", 8)
        if not any(f.get("oom") for f in failures) or long_micro == 1:
            write_json(out / "launcher-status.json", {"stage": "FAILED", "attempt": attempt,
                                                       "returncode": result.returncode, "failures": failures})
            raise RuntimeError(f"training failed; inspect {out}/attempt-{attempt:02d}.log")
        # Long windows are the memory peak; shrink them first (accumulation grows).
        windows["micro_long"] = long_micro // 2
        write_json(out / "launcher-status.json", {"stage": "RETRY_OOM", "attempt": attempt,
                                                   "next_micro_long": windows["micro_long"]})
    raise RuntimeError("exhausted bounded OOM retries")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--world", type=int, help="default: all visible GPUs")
    a = p.parse_args()
    launch(a.config, world=a.world)
