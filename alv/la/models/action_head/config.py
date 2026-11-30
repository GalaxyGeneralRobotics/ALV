"""Action-head configuration.

The defaults are the released architecture. State and actions are zero-padded to a width of 132 before the
slot-selected encoders; ``slot`` selects the weight set the policy uses. Flow-matching time runs from 0 (noise)
to 1 (clean data).
"""

from dataclasses import dataclass


@dataclass
class ActionHeadConfig:
    chunk_size: int = 20
    """Action rows per predicted chunk."""
    n_obs_states: int = 4
    """State history length, current frame included."""
    max_action_dim: int = 132
    max_state_dim: int = 132
    hidden_size: int = 1024
    backbone_embedding_dim: int = 2048
    num_slots: int = 32
    slot: int = 10

    backbone_path: str = ""
    """Standard Hugging Face directory of the extracted 16-layer Qwen3-VL (``alv.la.prepare_backbone``)."""
    attention_implementation: str = "eager"

    # DiT: self-attention at odd blocks, cross-attention to the vision-language tokens at even blocks
    dit_num_attention_heads: int = 32
    dit_attention_head_dim: int = 48  # 32 × 48 = 1536
    dit_num_layers: int = 32
    dit_output_dim: int = 1024
    dit_dropout: float = 0.2
    max_seq_len: int = 1024

    # vision-language refiner: LayerNorm and self-attention over the backbone tokens
    vlsa_num_attention_heads: int = 32
    vlsa_attention_head_dim: int = 64  # 32 × 64 = 2048
    vlsa_num_layers: int = 4
    vlsa_dropout: float = 0.2

    noise_beta_alpha: float = 1.5
    noise_beta_beta: float = 1.0
    noise_s: float = 0.999
    num_timestep_buckets: int = 1000
    num_inference_timesteps: int = 32
    """Euler steps of the flow-matching sampler at inference."""

    def __post_init__(self):
        if not 0 <= self.slot < self.num_slots:
            raise ValueError(f"slot ({self.slot}) must be in [0, {self.num_slots}).")
        if self.dit_num_layers % 2:
            raise ValueError("dit_num_layers must be even for alternating self/cross attention")

    @property
    def dit_inner_dim(self) -> int:
        return self.dit_num_attention_heads * self.dit_attention_head_dim
