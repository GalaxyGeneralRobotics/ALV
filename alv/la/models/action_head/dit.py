"""DiT of the action head and the vision-language refinement layers.

Attention and feed-forward modules use the upstream diffusers classes so state
keys keep the diffusers layout. DiT blocks use adaptive normalization while
vision-language refinement uses affine LayerNorm. Their parameter structures
and opposite scale/shift chunk ordering are checkpoint semantics.
"""

from __future__ import annotations

from typing import Optional

import torch
from diffusers.models.attention import FeedForward
from diffusers.models.attention_processor import Attention
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from torch import nn


class TimestepEncoder(nn.Module):
    """Embed discrete time buckets (``downscale_freq_shift=1``)."""

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        dtype = next(self.parameters()).dtype
        return self.timestep_embedder(self.time_proj(timesteps).to(dtype))


class AdaLayerNorm(nn.Module):
    def __init__(
        self, embedding_dim: int, norm_elementwise_affine: bool = False, norm_eps: float = 1e-5
    ):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, embedding_dim * 2)
        self.norm = nn.LayerNorm(embedding_dim, norm_eps, norm_elementwise_affine)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.linear(self.silu(temb)).chunk(2, dim=1)
        return self.norm(x) * (1 + scale[:, None]) + shift[:, None]


class BasicTransformerBlock(nn.Module):
    """Apply normalization, attention, residual, FFN, and residual.

    ``encoder_hidden_states`` switches attention from self to cross mode;
    alternating layers differ through ``cross_attention_dim``.
    """

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        dropout: float = 0.0,
        cross_attention_dim: Optional[int] = None,
        activation_fn: str = "gelu-approximate",
        attention_bias: bool = True,
        norm_elementwise_affine: bool = False,
        norm_type: str = "ada_norm",
        norm_eps: float = 1e-5,
        final_dropout: bool = True,
    ):
        super().__init__()
        self.norm_type = norm_type
        if norm_type == "ada_norm":
            self.norm1 = AdaLayerNorm(dim)
        else:
            self.norm1 = nn.LayerNorm(dim, eps=norm_eps, elementwise_affine=norm_elementwise_affine)

        self.attn1 = Attention(
            query_dim=dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            dropout=dropout,
            bias=attention_bias,
            cross_attention_dim=cross_attention_dim,
            out_bias=True,
        )
        self.norm3 = nn.LayerNorm(dim, norm_eps, norm_elementwise_affine)
        self.ff = FeedForward(
            dim, dropout=dropout, activation_fn=activation_fn, final_dropout=final_dropout
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.norm_type == "ada_norm":
            norm_hidden = self.norm1(hidden_states, temb)
        else:
            norm_hidden = self.norm1(hidden_states)

        attn_out = self.attn1(
            norm_hidden,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=(
                encoder_attention_mask if encoder_hidden_states is not None else attention_mask
            ),
        )
        hidden_states = attn_out + hidden_states
        return self.ff(self.norm3(hidden_states)) + hidden_states


class AlternateVLDiT(nn.Module):
    """Alternating vision-language DiT.

    Odd blocks use self-attention and even blocks cross-attend vision-language features. Cross blocks
    alternate between text tokens (0 mod 4) and image tokens (2 mod 4); this schedule is part of the
    model semantics rather than shape alone.
    """

    def __init__(
        self,
        num_attention_heads: int = 32,
        attention_head_dim: int = 48,
        output_dim: int = 1024,
        num_layers: int = 32,
        dropout: float = 0.2,
        cross_attention_dim: int = 2048,
    ):
        super().__init__()
        self.inner_dim = num_attention_heads * attention_head_dim
        self.output_dim = output_dim

        self.timestep_encoder = TimestepEncoder(self.inner_dim)
        self.transformer_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    self.inner_dim,
                    num_attention_heads,
                    attention_head_dim,
                    dropout=dropout,
                    cross_attention_dim=None if idx % 2 == 1 else cross_attention_dim,
                    norm_type="ada_norm",
                )
                for idx in range(num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(self.inner_dim, 2 * self.inner_dim)
        self.proj_out_2 = nn.Linear(self.inner_dim, output_dim)


class SelfAttentionTransformer(nn.Module):
    """Refine VL features with four 2048-wide self-attention layers.

    Unlike DiT blocks, both LayerNorm modules are affine and consume no time
    embedding.
    """

    def __init__(
        self,
        num_attention_heads: int = 32,
        attention_head_dim: int = 64,
        num_layers: int = 4,
        dropout: float = 0.2,
        activation_fn: str = "gelu-approximate",
        attention_bias: bool = True,
        norm_elementwise_affine: bool = True,
        norm_eps: float = 1e-5,
        final_dropout: bool = True,
    ):
        super().__init__()
        self.inner_dim = num_attention_heads * attention_head_dim
        self.transformer_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    self.inner_dim,
                    num_attention_heads,
                    attention_head_dim,
                    dropout=dropout,
                    cross_attention_dim=None,
                    activation_fn=activation_fn,
                    attention_bias=attention_bias,
                    norm_elementwise_affine=norm_elementwise_affine,
                    norm_type="layer_norm",
                    norm_eps=norm_eps,
                    final_dropout=final_dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, hidden_states: torch.Tensor, attention_mask=None) -> torch.Tensor:
        for block in self.transformer_blocks:
            hidden_states = block(hidden_states, attention_mask=attention_mask)
        return hidden_states
