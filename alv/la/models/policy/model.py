"""The latent policy: the flow-matching action head over codec latents, conditioned on text through the frozen
Qwen3-VL backbone.

The language stage is text-only: the DiT's image cross-attention blocks (2 mod 4) are bypassed (only their
feed-forward runs) and stay frozen, and the vision-language refiner always runs without dropout.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from alv.la.contract import LAYOUT, STREAMS
from alv.la.models.action_head.model import ActionHead
from alv.la.models.backbone import encode_vl, load_backbone
from alv.la.models.policy.config import PolicyConfig


def attention_bias(valid, dtype):
    """Additive key mask; avoid backend-dependent boolean-mask conventions."""
    return (~valid.bool()).to(dtype)[:, None, :] * torch.finfo(dtype).min


def image_blocks(head):
    return [block for i, block in enumerate(head.model.transformer_blocks) if i % 4 == 2]


class LatentActionHead(ActionHead):
    def __init__(self, config):
        super().__init__(config)
        for block in image_blocks(self):
            block.attn1.requires_grad_(False)
            block.norm1.requires_grad_(False)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        self.vlln.eval()
        self.vl_self_attention.eval()
        for block in image_blocks(self):
            block.attn1.eval()
            block.norm1.eval()
        return self

    def encode_conditions(self, vl, valid):
        if valid.dtype != torch.bool or valid.shape != vl.shape[:2] or not valid.any(-1).all():
            raise ValueError("each example needs at least one valid language token")
        value = self.vlln(vl.to(self.dtype).masked_fill(~valid[..., None], 0))
        return self.vl_self_attention(value, attention_mask=attention_bias(valid, value.dtype))

    @staticmethod
    def _cross(block, hidden, condition, mask, temb):
        # Do not evaluate an all-masked attention row: even a zero multiplier can
        # propagate NaNs. Preserve the block FFN for every example.
        present = mask.any(-1)
        if present.any():
            ids = torch.where(present)[0]
            selected = hidden.index_select(0, ids)
            norm = block.norm1(selected, temb.index_select(0, ids))
            delta = block.attn1(norm, encoder_hidden_states=condition.index_select(0, ids),
                                attention_mask=attention_bias(mask[ids], norm.dtype))
            hidden = hidden.index_add(0, ids, delta.to(hidden.dtype))
        return hidden + block.ff(block.norm3(hidden))

    def denoise(self, x, t, per_time, state, state_valid, action_valid, vl, vl_valid):
        cfg, dit = self.config, self.model
        if not action_valid.any(-1).all():
            raise ValueError("empty action sequences are unsupported")
        batch, horizon, _ = x.shape
        slots = torch.full((batch,), cfg.slot, dtype=torch.long, device=x.device)
        state = F.pad(state.to(self.dtype), (0, cfg.max_state_dim - state.shape[-1]))
        state = state.masked_fill(~state_valid[..., None], 0)
        states = self.embed_state(state, slots)
        actions = self.action_encoder(x.to(self.dtype).masked_fill(~action_valid[..., None], 0),
                                      (per_time * cfg.num_timestep_buckets).long(), slots)
        actions = actions + self.position_embedding(torch.arange(horizon, device=x.device))[None]
        hidden = torch.cat((states, actions), 1)
        valid = torch.cat((state_valid, action_valid), 1)
        temb = dit.timestep_encoder((t * cfg.num_timestep_buckets).long())
        for index, block in enumerate(dit.transformer_blocks):
            if index % 2:
                hidden = block(hidden, attention_mask=attention_bias(valid, hidden.dtype), temb=temb)
            elif index % 4 == 0:
                hidden = self._cross(block, hidden, vl, vl_valid, temb)
            else:  # bypassed image cross-attention
                hidden = hidden + block.ff(block.norm3(hidden))
        shift, scale = dit.proj_out_1(F.silu(temb)).chunk(2, 1)
        hidden = dit.norm_out(hidden) * (1 + scale[:, None]) + shift[:, None]
        return self.action_decoder(dit.proj_out_2(hidden), slots)[:, -horizon:]

    def forward(self, batch):
        actions, valid = batch["actions"].float(), batch["action_valid"].bool()
        noise, t, prefix = batch["flow_noise"], batch["flow_time"], batch["prefix_length"]
        horizon = actions.shape[1]
        if ((prefix < 0) | (prefix >= valid.sum(1))).any():
            raise ValueError("prefix must leave at least one valid target")
        suffix = (torch.arange(horizon, device=actions.device)[None] >= prefix[:, None]) & valid
        per_time = torch.where(suffix, t[:, None], 1.0)
        x = torch.where(suffix[..., None], (1 - t[:, None, None]) * noise + t[:, None, None] * actions, actions)
        vl = self.encode_conditions(batch["vl_embeds"], batch["vl_valid"])
        prediction = self.denoise(x, t, per_time, batch["state"], batch["state_valid"], valid, vl, batch["vl_valid"])
        error = (prediction.float() - (actions - noise)).masked_fill(~suffix[..., None], 0).square()
        denominator = suffix.sum().clamp_min(1)
        # Every example weighs the same regardless of its valid length.
        per_example = error.sum((1, 2)) / (suffix.sum(1).clamp_min(1) * 304)
        weight = batch.get("example_weight")
        loss = per_example.mean() if weight is None else (per_example * weight).mean()
        metrics = {"loss_sum": error.detach().sum(), "loss_count": denominator.detach() * 304,
                   "example_loss_sum": error.detach().sum((1, 2)), "example_loss_count": suffix.sum(1).detach() * 304}
        offset = 0
        for stream in STREAMS:
            width = LAYOUT[stream][3]
            metrics[stream + "_loss_sum"] = error[..., offset:offset + width].detach().sum()
            offset += width
        if batch.get("return_estimate"):  # the one-forward clean estimate (switch chains build the next prefix from it)
            metrics["estimate"] = (x + (1 - t[:, None, None]) * prediction.float()).detach()
        return loss, metrics

    @torch.no_grad()
    def sample(self, batch, *, prefix=None, seed=0, guidance_scale=1.0, unconditional=None):
        """Euler-integrate one window, pinning an optional normalized committed prefix.

        With ``guidance_scale != 1`` the velocity is ``v_u + w (v_c - v_u)``, where ``v_u`` uses
        ``unconditional`` (``vl_embeds``/``vl_valid`` of the null prompt). State, prefix and noise are shared by
        both branches; ``w == 1`` evaluates only the conditional branch.
        """
        valid = batch["action_valid"].bool()
        generator = torch.Generator(device=valid.device).manual_seed(seed)
        x = torch.randn((*valid.shape, 304), device=valid.device, generator=generator)
        d = 0 if prefix is None else prefix.shape[1]
        if d >= valid.shape[1] or (valid.sum(1) <= d).any():
            raise ValueError("prefix must leave a valid generation suffix")
        if d:
            x[:, :d] = prefix
        vl = self.encode_conditions(batch["vl_embeds"], batch["vl_valid"])
        guided = guidance_scale != 1
        if guided:
            if unconditional is None:
                raise ValueError("guidance requires unconditional (null-prompt) conditioning")
            null = self.encode_conditions(unconditional["vl_embeds"], unconditional["vl_valid"])
        for step in range(self.config.num_inference_timesteps):
            t = torch.full((len(x),), step / self.config.num_inference_timesteps, device=x.device)
            times = t[:, None].expand_as(valid).clone()
            times[:, :d] = 1
            velocity = self.denoise(x, t, times, batch["state"], batch["state_valid"], valid, vl, batch["vl_valid"])
            if guided:
                base = self.denoise(x, t, times, batch["state"], batch["state_valid"], valid, null,
                                    unconditional["vl_valid"])
                velocity = base.float() + guidance_scale * (velocity.float() - base.float())
            x = x + velocity.float() / self.config.num_inference_timesteps
            if d:
                x[:, :d] = prefix
            x = x.masked_fill(~valid[..., None], 0)
        return x


class LatentPolicy(nn.Module):
    """``backbone``: None loads the frozen backbone from ``config.backbone_path``; False leaves it out (text
    conditioning then arrives as precomputed ``vl_embeds``, e.g. from the text cache); a module is used as is."""

    def __init__(self, config: PolicyConfig, *, backbone=None):
        super().__init__()
        self.config = config
        self.action_head = LatentActionHead(config)
        if backbone is False:
            self.backbone = None
        elif backbone is not None:
            self.backbone = backbone
        elif config.backbone_path:
            self.backbone = load_backbone(config.backbone_path, config.attention_implementation)
        else:
            raise ValueError("prepared Qwen3-VL backbone required")
        if self.backbone is not None:
            self.backbone.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        if self.backbone is not None:
            self.backbone.eval()
        return self

    def conditions(self, batch):
        if "vl_embeds" in batch:
            return batch
        if self.backbone is None:
            raise ValueError("a policy without a backbone needs precomputed conditioning embeddings")
        inputs = {k[3:]: v for k, v in batch.items() if k.startswith("vl.")}
        ids, mask = inputs.pop("input_ids"), inputs.pop("attention_mask")
        return {**batch, "vl_embeds": encode_vl(self.backbone, ids, mask, **inputs), "vl_valid": mask.bool()}

    def forward(self, batch):
        return self.action_head(self.conditions(batch))

    @torch.no_grad()
    def sample_chunk(self, batch, *, prefix=None, seed=0, guidance_scale=1.0, unconditional=None):
        if unconditional is not None:
            unconditional = self.conditions(unconditional)
        return self.action_head.sample(self.conditions(batch), prefix=prefix, seed=seed,
                                       guidance_scale=guidance_scale, unconditional=unconditional)
