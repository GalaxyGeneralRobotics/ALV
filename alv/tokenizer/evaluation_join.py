"""File-based join of evaluation ranks that finish their (uneven) shards at different times.

A collective would start a timed NCCL operation on the first rank to finish; polling a shared directory does not.
The directory must be unique per evaluation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from alv.tokenizer.artifacts import atomic_write_json


class EvaluationJoin:
    def __init__(self, directory: Path, rank: int, world: int, *, poll_seconds: float = 1.0):
        if world < 1 or not 0 <= rank < world or poll_seconds <= 0:
            raise ValueError("invalid evaluation join topology")
        self.directory = Path(directory)
        self.rank, self.world, self.poll_seconds = rank, world, poll_seconds
        self.directory.mkdir(parents=True, exist_ok=True)

    def wait(self, *, timeout_seconds: float = 86400.0) -> None:
        ready = self.directory / f"rank-{self.rank}.json"
        if ready.exists():
            raise FileExistsError(f"{ready} exists; the join directory was reused")
        atomic_write_json(ready, dict(rank=self.rank, world=self.world))
        began = time.monotonic()
        paths = [self.directory / f"rank-{rank}.json" for rank in range(self.world)]
        while not all(path.exists() for path in paths):
            if time.monotonic() - began >= timeout_seconds:
                raise TimeoutError("evaluation ranks did not all finish")
            time.sleep(self.poll_seconds)
        if any(json.loads(path.read_text())["world"] != self.world for path in paths):
            raise ValueError("evaluation join directory holds another topology")
