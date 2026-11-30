"""The action head: state and action encoders, the DiT, the action decoder and the vision-language refiner.

Flow-matching time runs from noise to data:

    t=0 is noise and t=1 is clean; sample_time = (1 - Beta(1.5,1)) * 0.999
    t_pos = t * suffix_mask + (1 - suffix_mask)
    x_t   = (1 - t_pos) * noise + t_pos * actions
    v     = (actions - noise) * suffix_mask

Time follows two distinct paths. DiT AdaLN consumes unmasked scalar ``t`` while the action encoder consumes the
per-position ``t_pos`` to distinguish committed and denoised rows. State tokens precede action tokens in the DiT
and only the final action rows are decoded. The forward pass is ``alv.la.models.policy.model``.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.distributions import Beta

from alv.la.models.action_head.config import ActionHeadConfig
from alv.la.models.action_head.dit import AlternateVLDiT, SelfAttentionTransformer
from alv.la.models.action_head.layers import ActionEncoder, SlotMLP


class ActionHead(nn.Module):
    def __init__(self, config: ActionHeadConfig):
        super().__init__()
        self.config = config
        inner = config.dit_inner_dim
        C = config.num_slots

        self.state_encoder = SlotMLP(C, config.max_state_dim, config.hidden_size, inner)
        self.action_encoder = ActionEncoder(config.max_action_dim, inner, C)
        self.action_decoder = SlotMLP(
            C, config.dit_output_dim, config.hidden_size, config.max_action_dim
        )
        self.model = AlternateVLDiT(
            num_attention_heads=config.dit_num_attention_heads,
            attention_head_dim=config.dit_attention_head_dim,
            output_dim=config.dit_output_dim,
            num_layers=config.dit_num_layers,
            dropout=config.dit_dropout,
            cross_attention_dim=config.backbone_embedding_dim,
        )
        self.vlln = nn.LayerNorm(config.backbone_embedding_dim)
        self.vl_self_attention = SelfAttentionTransformer(
            num_attention_heads=config.vlsa_num_attention_heads,
            attention_head_dim=config.vlsa_attention_head_dim,
            num_layers=config.vlsa_num_layers,
            dropout=config.vlsa_dropout,
        )
        self.position_embedding = nn.Embedding(config.max_seq_len, inner)
        self.state_position_embedding = nn.Embedding(config.n_obs_states, inner)
        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)

    def sample_time(self, bsize: int, device, dtype) -> Tensor:
        s = self.beta_dist.sample([bsize]).to(device, dtype=dtype)
        return (1 - s) * self.config.noise_s

    @property
    def dtype(self) -> torch.dtype:
        """Working dtype of the action head; inputs from the (bf16) backbone are cast to it."""
        return self.position_embedding.weight.dtype

    def embed_state(self, state: Tensor, slots: Tensor) -> Tensor:
        feats = self.state_encoder(state, slots)
        ids = torch.arange(feats.shape[1], dtype=torch.long, device=feats.device)
        return feats + self.state_position_embedding(ids).unsqueeze(0)
