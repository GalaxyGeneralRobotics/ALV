import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

from alv.la.models.action_head.config import ActionHeadConfig

# Locations of the frozen inputs; they may differ between machines and are not part of the policy's semantics.
PATH_FIELDS = ("backbone_path", "codebooks_path", "stats_path", "attention_implementation")


@dataclass
class PolicyConfig(ActionHeadConfig):
    chunk_size: int = 40
    """Longest window the head is trained on (whole caption segments)."""
    max_action_dim: int = 304
    codebooks_path: str = ""
    stats_path: str = ""

    def __post_init__(self):
        super().__post_init__()
        if self.max_action_dim != 304 or self.max_state_dim != 132 or self.n_obs_states != 4:
            raise ValueError("latent contract requires action=304, state padding=132, history=4")
        if not 1 <= self.chunk_size <= self.max_seq_len:
            raise ValueError("chunk_size must fit the action position table")

    @classmethod
    def from_pretrained(cls, folder):
        """Parse a policy directory's ``config.json``; unknown keys are errors."""
        return cls(**json.loads((Path(folder) / "config.json").read_text()))

    def save(self, path):
        Path(path).write_text(json.dumps(dataclasses.asdict(self), indent=2, sort_keys=True) + "\n")
