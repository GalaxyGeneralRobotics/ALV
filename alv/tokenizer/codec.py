from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as F

from alv.tokenizer.constants import STREAMS
from alv.tokenizer.context import decoder_dependency_radius, heading_local_state
from alv.tokenizer.features import CONTACT_DIM, LOWER_DIM, ROOT_DIM, ROOT_SCHEMA, UPPER_DIM
from alv.tokenizer.physical import G1ForwardKinematics
from alv.tokenizer.quantizer import ResidualVectorQuantizer, RVQOutput

STREAM_DIMS = {"root": ROOT_DIM, "lower": LOWER_DIM, "upper": UPPER_DIM, "contact": CONTACT_DIM}
DEFAULT_WIDTHS = {"root": 256, "lower": 384, "upper": 384, "contact": 128}
DEFAULT_LATENT_DIMS = {"root": 64, "lower": 96, "upper": 128, "contact": 16}
DEFAULT_RVQ = {
    "root": {"levels": 2, "heads": 4, "size": 512},
    "lower": {"levels": 4, "heads": 6, "size": 1024},
    "upper": {"levels": 4, "heads": 8, "size": 1024},
    "contact": {"levels": 1, "heads": 1, "size": 64},
}
# Real-motion context encoded on each side of a window; its latents are never tokenized.
ENCODER_HALO = 72


@dataclass(frozen=True)
class TokenBatch:
    """Discrete codec output with everything needed to decode it safely."""

    codes: dict[str, torch.Tensor]
    lengths: torch.Tensor
    frame_lengths: torch.Tensor
    schema_version: str
    codec_hash: str
    valid_mask: torch.Tensor
    target_length: int

    @property
    def batch_size(self) -> int:
        return int(self.lengths.shape[0])


class ConvNeXt1DBlock(nn.Module):
    """Bounded-receptive-field ConvNeXt block for channels-first sequences."""

    def __init__(self, channels: int, *, kernel_size: int = 7, expansion: int = 4, layer_scale: float = 1e-6) -> None:
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("ConvNeXt kernel size must be odd")
        hidden = channels * expansion
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=kernel_size // 2,
            groups=channels,
        )
        self.norm = nn.LayerNorm(channels)
        self.expand = nn.Linear(channels, hidden)
        self.contract = nn.Linear(hidden, channels)
        self.layer_scale = nn.Parameter(torch.full((channels,), float(layer_scale)))

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        residual = x
        x = self.depthwise(x).transpose(1, 2)
        x = self.norm(x)
        x = self.expand(x)
        x = F.gelu(x)
        x = self.contract(x)
        x = residual + (x * self.layer_scale).transpose(1, 2)
        if valid_mask is not None:
            x = x * valid_mask[:, None]
        return x


def _downsample_mask(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim != 2 or mask.dtype != torch.bool:
        raise ValueError("mask must be bool [B, T]")
    # Preserve globally aligned centers, including a masked left halo.
    return mask[:, ::2]


class StreamEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        width: int,
        latent_dim: int,
        *,
        depths: Sequence[int] = (2, 2, 4),
        kernel_size: int = 7,
    ) -> None:
        super().__init__()
        if len(depths) != 3:
            raise ValueError("encoder depths must contain exactly three stages")
        self.stem = nn.Conv1d(input_dim, width, kernel_size, padding=kernel_size // 2)
        self.stages = nn.ModuleList(
            [nn.ModuleList([ConvNeXt1DBlock(width, kernel_size=kernel_size) for _ in range(depth)]) for depth in depths]
        )
        self.downsamples = nn.ModuleList(
            [
                nn.Conv1d(width, width, kernel_size=3, stride=2, padding=1),
                nn.Conv1d(width, width, kernel_size=3, stride=2, padding=1),
            ]
        )
        self.norm = nn.LayerNorm(width)
        self.projection = nn.Linear(width, latent_dim)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.stem((x * valid_mask[..., None]).transpose(1, 2))
        x = x * valid_mask[:, None]
        mask = valid_mask
        for stage_idx, stage_module in enumerate(self.stages):
            stage = cast(nn.ModuleList, stage_module)
            for block in stage:
                x = cast(ConvNeXt1DBlock, block)(x, mask)
            if stage_idx < len(self.downsamples):
                x = self.downsamples[stage_idx](x)
                mask = _downsample_mask(mask)
                x = x * mask[:, None]
        x = self.projection(self.norm(x.transpose(1, 2)))
        return x * mask[..., None], mask


class RotaryMixerBlock(nn.Module):
    """Transformer block with local attention over the ``radius`` neighbouring tokens on each side.

    Keys are rotated by their relative offset (RoPE), so every token sees the same neighbourhood regardless of
    its position in the window.
    """

    def __init__(self, width: int, heads: int, ffn_dim: int, radius: int) -> None:
        super().__init__()
        if width % heads or (width // heads) % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        if radius <= 0:
            raise ValueError("attention radius must be positive")
        self.heads = heads
        self.radius = radius
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, width))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(batch, length, 3, self.heads, width // self.heads).unbind(2)
        q, k, v = (value.transpose(1, 2) for value in (q, k, v))
        offset = torch.arange(-self.radius, self.radius + 1, device=x.device)
        index = torch.arange(length, device=x.device)[:, None] + offset
        inside = (index >= 0) & (index < length)
        safe = index.clamp(0, length - 1)
        neighbors_k, neighbors_v = k[:, :, safe], v[:, :, safe]
        dimension = q.shape[-1]
        with torch.autocast(device_type=x.device.type, enabled=False):
            frequencies = torch.exp(
                torch.arange(0, dimension, 2, device=x.device).float() * (-math.log(10000.0) / dimension)
            )
            phase = offset.float()[:, None] * frequencies
            a, b = neighbors_k.float()[..., 0::2], neighbors_k.float()[..., 1::2]
            rotated = torch.stack((a * phase.cos() - b * phase.sin(), a * phase.sin() + b * phase.cos()), -1).flatten(-2)
            score = (q.float().unsqueeze(-2) * rotated).sum(-1) / math.sqrt(dimension)
            keys = mask[:, None, safe] & inside[None, None]
            score = score.masked_fill(~keys, -torch.inf)
            score = torch.where(keys.any(-1, keepdim=True), score, torch.zeros_like(score))
            probability = score.softmax(-1) * keys
            attended = (probability[..., None] * neighbors_v.float()).sum(-2)
        attended = attended.transpose(1, 2).reshape(batch, length, width).to(x.dtype)
        x = x + self.projection(attended)
        x = x + self.ffn(self.norm2(x))
        return x * mask[..., None]


class LatentMixer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        width: int,
        *,
        layers: int,
        heads: int,
        ffn_dim: int,
        attention_radius: int,
    ) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"mixer width {width} must be divisible by {heads} heads")
        self.input_projection = nn.Linear(input_dim, width)
        self.layers = nn.ModuleList(
            [RotaryMixerBlock(width, heads, ffn_dim, attention_radius) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, latents: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(latents)
        for layer in self.layers:
            x = layer(x, valid_mask)
        x = self.norm(x)
        return x * valid_mask[..., None]


def linear_upsample_twice(x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Exact factor-two, align_corners=False stencil without CUDA atomic backward."""
    value = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    previous = torch.cat((value[..., :1], value[..., :-1]), dim=-1)
    following = torch.cat((value[..., 1:], value[..., -1:]), dim=-1)
    if valid_mask is not None:
        if valid_mask.shape != (x.shape[0], x.shape[-1]) or valid_mask.dtype != torch.bool:
            raise ValueError("upsampling mask must be bool [B, T]")
        previous_valid = torch.cat((valid_mask[..., :1], valid_mask[..., :-1]), dim=-1)
        following_valid = torch.cat((valid_mask[..., 1:], valid_mask[..., -1:]), dim=-1)
        previous = torch.where(previous_valid[:, None], previous, value)
        following = torch.where(following_valid[:, None], following, value)
    even = 0.75 * value + 0.25 * previous
    odd = 0.75 * value + 0.25 * following
    output = torch.stack((even, odd), dim=-1).flatten(-2).to(x.dtype)
    if valid_mask is not None:
        # Interpolation creates an overhang outside the real prefix. Remove
        # it before the next convolution can mix it back into real frames.
        output = output * valid_mask.repeat_interleave(2, dim=-1)[:, None]
    return output


class SharedTemporalDecoder(nn.Module):
    """Upsamples mixed latents to frames, predicts every stream, then refines the physical state.

    The refiner sees the coarse prediction's heading-local state, velocity and acceleration
    (``context.heading_local_state``) and adds residuals to the joint, root and contact features.
    """

    state_mean: torch.Tensor
    state_scale: torch.Tensor
    velocity_scale: torch.Tensor
    acceleration_scale: torch.Tensor

    def __init__(
        self,
        width: int,
        stream_dims: Mapping[str, int],
        *,
        depths: Sequence[int] = (4, 4, 2),
        kernel_size: int = 7,
        refiner_blocks: int = 4,
    ) -> None:
        super().__init__()
        if len(depths) != 3:
            raise ValueError("decoder depths must contain exactly three stages")
        if refiner_blocks <= 0:
            raise ValueError("refiner_blocks must be positive")
        self.stages = nn.ModuleList(
            [nn.ModuleList([ConvNeXt1DBlock(width, kernel_size=kernel_size) for _ in range(depth)]) for depth in depths]
        )
        self.upsample_convs = nn.ModuleList([nn.Conv1d(width, width, kernel_size=3, padding=1) for _ in range(2)])
        self.head_norm = nn.LayerNorm(width)
        self.heads = nn.ModuleDict({stream: nn.Linear(width, int(stream_dims[stream])) for stream in STREAMS})
        # Refined features: root, the 12 lower and 17 upper joint angles, and contact.
        self.refined_dims = {"root": 11, "lower": 12, "upper": 17, "contact": 2}
        # Refiner input normalization (set from the training statistics) and the stream normalization.
        self.register_buffer("state_mean", torch.zeros(40))
        self.register_buffer("state_scale", torch.ones(40))
        self.register_buffer("velocity_scale", torch.ones(35))
        self.register_buffer("acceleration_scale", torch.ones(35))
        for name in STREAMS:
            self.register_buffer(f"{name}_mean", torch.zeros(int(stream_dims[name])))
            self.register_buffer(f"{name}_std", torch.ones(int(stream_dims[name])))
        self.refiner_input = nn.Conv1d(width + 40 + 2 * 35, width, kernel_size=1)
        self.refiner = nn.ModuleList(
            [ConvNeXt1DBlock(width, kernel_size=kernel_size) for _ in range(int(refiner_blocks))]
        )
        self.refiner_norm = nn.LayerNorm(width)
        self.residual_heads = nn.ModuleDict(
            {name: nn.Linear(width, dimension) for name, dimension in self.refined_dims.items()}
        )
        for head in self.residual_heads.values():
            linear = cast(nn.Linear, head)
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)

    def _refine(
        self,
        trunk: torch.Tensor,
        coarse: dict[str, torch.Tensor],
        frame_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        with torch.autocast(device_type=trunk.device.type, enabled=False):
            native = {
                name: coarse[name].float() * getattr(self, f"{name}_std").float()
                + getattr(self, f"{name}_mean").float()
                for name in STREAMS
            }
            native["contact"] = coarse["contact"].float()
            state, velocity, acceleration = heading_local_state(native, frame_mask)
            state = (state - self.state_mean) / self.state_scale
            velocity = velocity / self.velocity_scale
            acceleration = acceleration / self.acceleration_scale
            state, velocity, acceleration = (value * frame_mask[..., None] for value in (state, velocity, acceleration))
            x = self.refiner_input(torch.cat((trunk.float(), state, velocity, acceleration), dim=-1).transpose(1, 2))
            x = x * frame_mask[:, None]
            for block in self.refiner:
                x = block(x, frame_mask)
            x = self.refiner_norm(x.transpose(1, 2))
            output = {name: value.float().clone() for name, value in coarse.items()}
            for name in STREAMS:
                width = self.refined_dims[name]
                output[name][..., :width] = output[name][..., :width] + self.residual_heads[name](x)
                output[name] = output[name] * frame_mask[..., None]
            return output

    def forward(
        self,
        x: torch.Tensor,
        latent_mask: torch.Tensor,
        target_length: int,
        frame_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if frame_mask.dtype != torch.bool or frame_mask.shape != (x.shape[0], target_length):
            raise ValueError("decoder frame mask must be bool [B, target_length]")
        x = x.transpose(1, 2)
        mask = latent_mask
        for stage_idx, stage_module in enumerate(self.stages):
            stage = cast(nn.ModuleList, stage_module)
            if stage_idx == 2:
                # The full-rate stage, heads and refiner run in FP32.
                with torch.autocast(device_type=x.device.type, enabled=False):
                    x = x.float()
                    for block in stage:
                        x = cast(ConvNeXt1DBlock, block)(x, mask)
            else:
                for block in stage:
                    x = cast(ConvNeXt1DBlock, block)(x, mask)
            if stage_idx < len(self.upsample_convs):
                x = linear_upsample_twice(x, mask)
                # A valid final token need not contain four real frames.
                # Intersect its expanded mask with the true frame extent at
                # this resolution, before any convolution can use its overhang.
                stride = 2 ** (len(self.upsample_convs) - stage_idx - 1)
                extent = x.shape[-1] * stride
                if frame_mask.shape[1] > extent and bool(frame_mask[:, extent:].any()):
                    raise ValueError("decoder latent extent cannot cover the valid frames")
                padded_mask = F.pad(frame_mask[:, :extent], (0, max(0, extent - frame_mask.shape[1])))
                actual_mask = F.max_pool1d(padded_mask[:, None].float(), stride, stride)[:, 0].bool()
                mask = mask.repeat_interleave(2, dim=-1) & actual_mask
                x = x * mask[:, None]
                x = self.upsample_convs[stage_idx](x) * mask[:, None]
        if x.shape[-1] < target_length:
            x = F.pad(x, (0, target_length - x.shape[-1]))
        x = x[..., :target_length].transpose(1, 2)
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = self.head_norm(x.float())
            coarse = {stream: head(x) * frame_mask[..., None] for stream, head in self.heads.items()}
            return self._refine(x, coarse, frame_mask)


def _plain_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if hasattr(value, "model_dump"):
        return dict(value.model_dump(mode="python"))
    return dict(value)


def _merge(base: Mapping[str, Any], override: Mapping[str, Any] | None) -> dict[str, Any]:
    output = dict(base)
    if override is not None:
        output.update({key: value for key, value in override.items()})
    return output


class MotionCodec(nn.Module):
    """Four-stream residual-VQ motion codec.

    Built from a resolved codec configuration (``model``, ``quantizer``, ``feature_schema`` and
    ``paths.robot_xml``). Input and reconstructed stream tensors are ``[batch, frames, features]``, normalized
    with the bound statistics. Training and evaluation windows carry real-motion context: a 72-frame encoder
    halo on each side, and for training additionally the decoder halo (``decoder_context_frames``).
    """

    temporal_stride = 4
    _normalization_initialized: torch.Tensor
    _normalization_root_mean: torch.Tensor
    _normalization_root_std: torch.Tensor
    _normalization_lower_mean: torch.Tensor
    _normalization_lower_std: torch.Tensor
    _normalization_upper_mean: torch.Tensor
    _normalization_upper_std: torch.Tensor

    def __init__(self, cfg: Mapping[str, Any] | Any) -> None:
        super().__init__()
        raw = _plain_mapping(cfg)
        model_cfg = _plain_mapping(raw.get("model"))
        quant_cfg = _plain_mapping(raw.get("quantizer"))
        encoder_depths = tuple(model_cfg.get("encoder_depths", (2, 2, 4)))
        decoder_depths = tuple(model_cfg.get("decoder_depths", (4, 4, 2)))
        mixer_width = int(model_cfg.get("mixer_width", 512))
        mixer_layers = int(model_cfg.get("mixer_layers", 4))
        mixer_heads = int(model_cfg.get("mixer_heads", 8))
        mixer_ffn_dim = int(model_cfg.get("mixer_ffn_dim", 4 * mixer_width))
        kernel_size = int(model_cfg.get("kernel_size", 7))
        refiner_blocks = int(model_cfg.get("decoder_refiner_blocks", 4))
        attention_radius = int(model_cfg.get("mixer_attention_radius", 4))
        self.decoder_context_frames = int(model_cfg.get("decoder_context_frames", 176))
        required = decoder_dependency_radius(
            decoder_depths,
            kernel=kernel_size,
            mixer_layers=mixer_layers,
            attention_radius=attention_radius,
            refiner_blocks=refiner_blocks,
        )
        if self.decoder_context_frames % 4 or self.decoder_context_frames < required:
            raise ValueError(f"decoder_context_frames must be a multiple of four and at least {required}")
        feature_schema = raw.get("feature_schema") or ROOT_SCHEMA
        schema_version = str(feature_schema if isinstance(feature_schema, str) else feature_schema["name"])
        if schema_version != ROOT_SCHEMA:
            raise ValueError(f"unsupported feature schema: {schema_version}")
        robot_xml = _plain_mapping(raw.get("paths")).get("robot_xml")
        if robot_xml is None:
            raise ValueError("the codec requires paths.robot_xml (the robot model the motion was tracked with)")

        self.stream_dims = dict(STREAM_DIMS)
        self.widths = _merge(DEFAULT_WIDTHS, model_cfg.get("stream_widths"))
        self.latent_dims = _merge(DEFAULT_LATENT_DIMS, model_cfg.get("latent_dims"))
        rvq = quant_cfg.get("streams") or {}
        rvq_config = {stream: _merge(DEFAULT_RVQ[stream], rvq.get(stream)) for stream in STREAMS}
        if any(int(value) <= 0 for mapping in (self.widths, self.latent_dims) for value in mapping.values()):
            raise ValueError("all stream widths and latent dimensions must be positive")
        for stream in STREAMS:
            self.register_buffer(
                f"_normalization_{stream}_mean",
                torch.zeros(int(self.stream_dims[stream]), dtype=torch.float32),
            )
            self.register_buffer(
                f"_normalization_{stream}_std",
                torch.ones(int(self.stream_dims[stream]), dtype=torch.float32),
            )
        self.register_buffer("_normalization_initialized", torch.tensor(False, dtype=torch.bool))
        self.kinematics = G1ForwardKinematics.from_xml(robot_xml)

        self.schema_version = schema_version
        self.encoders = nn.ModuleDict(
            {
                stream: StreamEncoder(
                    int(self.stream_dims[stream]),
                    int(self.widths[stream]),
                    int(self.latent_dims[stream]),
                    depths=encoder_depths,
                    kernel_size=kernel_size,
                )
                for stream in STREAMS
            }
        )
        self.quantizers = nn.ModuleDict()
        for stream in STREAMS:
            qcfg = rvq_config[stream]
            self.quantizers[stream] = ResidualVectorQuantizer(
                int(self.latent_dims[stream]),
                int(qcfg["levels"]),
                int(qcfg["size"]),
                int(qcfg["heads"]),
                decay=float(quant_cfg.get("decay", 0.99)),
                dead_code_threshold=float(quant_cfg.get("dead_code_threshold", 1.0)),
                reservoir_size=int(quant_cfg.get("reservoir_size", 256)),
                revival_candidates=int(quant_cfg.get("revival_candidates", 32)),
                revival_jitter=float(quant_cfg.get("revival_jitter", 1e-3)),
            )
        fused_dim = sum(int(self.latent_dims[stream]) for stream in STREAMS)
        self.mixer = LatentMixer(
            fused_dim,
            mixer_width,
            layers=mixer_layers,
            heads=mixer_heads,
            ffn_dim=mixer_ffn_dim,
            attention_radius=attention_radius,
        )
        self.decoder = SharedTemporalDecoder(
            mixer_width,
            self.stream_dims,
            depths=decoder_depths,
            kernel_size=kernel_size,
            refiner_blocks=refiner_blocks,
        )
        self.codebook_updates_enabled = True
        # Replaced by the checkpoint's payload hash once the codec is loaded (see ``set_codec_hash``).
        self.codec_hash = "unsaved"

    def set_codec_hash(self, codec_hash: str) -> None:
        if not codec_hash:
            raise ValueError("codec_hash must be non-empty")
        self.codec_hash = str(codec_hash)

    @torch.no_grad()
    def set_normalization(self, stats: Mapping[str, Any]) -> None:
        """Bind the stream normalization statistics (the refiner's statistics are bound separately)."""
        for stream in STREAMS:
            mean = torch.as_tensor(stats[f"{stream}_mean"], dtype=torch.float32).reshape(-1)
            std = torch.as_tensor(stats[f"{stream}_std"], dtype=torch.float32).reshape(-1)
            if mean.numel() != int(self.stream_dims[stream]) or std.numel() != int(self.stream_dims[stream]):
                raise ValueError(f"{stream}: normalization width is incorrect")
            if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
                raise ValueError(f"{stream}: normalization must be finite with positive std")
            getattr(self, f"_normalization_{stream}_mean").copy_(mean)
            getattr(self, f"_normalization_{stream}_std").copy_(std)
            getattr(self.decoder, f"{stream}_mean").copy_(mean)
            getattr(self.decoder, f"{stream}_std").copy_(std)
        self._normalization_initialized.fill_(True)

    def denormalize_features(self, streams: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if not bool(self._normalization_initialized):
            raise RuntimeError("codec normalization statistics have not been bound")
        output = {}
        for stream in STREAMS:
            if stream == "contact":
                output[stream] = streams[stream].float()
            else:
                output[stream] = (
                    streams[stream].float() * getattr(self, f"_normalization_{stream}_std").float()
                    + getattr(self, f"_normalization_{stream}_mean").float()
                )
        return output

    def freeze_codebooks(self) -> None:
        self.codebook_updates_enabled = False

    def _quantizer(self, stream: str) -> ResidualVectorQuantizer:
        return cast(ResidualVectorQuantizer, self.quantizers[stream])

    def _prepare_inputs(
        self,
        streams: Mapping[str, torch.Tensor],
        valid_mask: torch.Tensor | None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        if set(streams) != set(STREAMS):
            raise ValueError(f"streams must contain exactly {STREAMS}, got {sorted(streams)}")
        first = streams[STREAMS[0]]
        if first.ndim != 3:
            raise ValueError("stream tensors must have shape [B, T, D]")
        batch, frames = first.shape[:2]
        if frames > 160:
            raise ValueError("MotionCodec windows have at most 160 frames; encode recordings window by window")
        prepared: dict[str, torch.Tensor] = {}
        for stream in STREAMS:
            value = streams[stream]
            expected = (batch, frames, int(self.stream_dims[stream]))
            if tuple(value.shape) != expected:
                raise ValueError(f"{stream} must have shape {expected}, got {tuple(value.shape)}")
            if value.device != first.device:
                raise ValueError("all streams must be on the same device")
            prepared[stream] = value
        if valid_mask is None:
            valid_mask = torch.ones(batch, frames, dtype=torch.bool, device=first.device)
        if valid_mask.shape != (batch, frames) or valid_mask.dtype != torch.bool:
            raise ValueError(f"valid_mask must be bool [{batch}, {frames}]")
        if not bool(valid_mask.any(dim=1).all()):
            raise ValueError("every sequence must contain at least one valid frame")
        if frames > 1 and bool((valid_mask[:, 1:] & ~valid_mask[:, :-1]).any()):
            raise ValueError("valid_mask must be a left-aligned contiguous prefix")
        return prepared, valid_mask

    def quantize_latents(
        self,
        latents: Mapping[str, torch.Tensor],
        valid_mask: torch.Tensor,
        *,
        update_codebook: bool,
        statistics_mask: torch.Tensor | None = None,
    ) -> dict[str, RVQOutput]:
        output: dict[str, RVQOutput] = {}
        for stream in STREAMS:
            # Training uses the progressively enabled levels; evaluation always uses full depth.
            enabled = None if self.training else self._quantizer(stream).levels
            output[stream] = self._quantizer(stream)(
                latents[stream],
                valid_mask,
                active_levels=enabled,
                update_codebook=update_codebook and self.codebook_updates_enabled,
                statistics_mask=statistics_mask,
                commitment_per_sequence=self.training,
            )
        return output

    def encode_context_latents(
        self,
        streams: Mapping[str, torch.Tensor],
        valid_mask: torch.Tensor,
        *,
        core_frames: int,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Latents of the core frames, encoded with ``ENCODER_HALO`` frames of real context on each side."""
        halo = ENCODER_HALO
        allowed = {160, 240 + 2 * self.decoder_context_frames}
        if core_frames not in allowed or valid_mask.shape[1] != core_frames + 2 * halo:
            raise ValueError(f"context encoding requires a core of {sorted(allowed)} frames and {halo}-frame halos")
        if valid_mask.dtype != torch.bool or set(streams) != set(STREAMS):
            raise ValueError("invalid context streams or mask")
        latents = {}
        core_mask = valid_mask[:, halo : halo + core_frames : 4]
        for stream in STREAMS:
            value = streams[stream]
            if value.shape != (*valid_mask.shape, self.stream_dims[stream]):
                raise ValueError(f"invalid {stream} context shape")
            encoded, _ = self.encoders[stream](value, valid_mask)
            latents[stream] = encoded[:, halo // 4 : (halo + core_frames) // 4]
        return latents, core_mask

    @torch.no_grad()
    def encode_context(
        self,
        streams: Mapping[str, torch.Tensor],
        mask: torch.Tensor,
    ) -> TokenBatch:
        """Codes of 160-frame windows given with their encoder halos (``[B, 304, D]`` streams)."""
        was_training = self.training
        self.eval()
        try:
            latents, latent_mask = self.encode_context_latents(streams, mask, core_frames=160)
            quantized = self.quantize_latents(latents, latent_mask, update_codebook=False)
            frame_mask = mask[:, ENCODER_HALO : ENCODER_HALO + 160]
            return TokenBatch(
                codes={stream: quantized[stream].indices for stream in STREAMS},
                lengths=latent_mask.sum(-1),
                frame_lengths=frame_mask.sum(-1),
                schema_version=self.schema_version,
                codec_hash=self.codec_hash,
                valid_mask=latent_mask,
                target_length=160,
            )
        finally:
            self.train(was_training)

    def _decode_latents(
        self,
        latents: Mapping[str, torch.Tensor],
        target_length: int,
        latent_mask: torch.Tensor,
        frame_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        fused = torch.cat([latents[stream] for stream in STREAMS], dim=-1)
        mixed = self.mixer(fused, latent_mask)
        return self.decoder(mixed, latent_mask, target_length, frame_mask)

    def forward(
        self,
        streams: Mapping[str, torch.Tensor],
        valid_mask: torch.Tensor | None = None,
        *,
        context_streams: Mapping[str, torch.Tensor],
        context_valid_mask: torch.Tensor,
        view_offsets: torch.Tensor,
        quantize: bool = True,
        update_codebook: bool | None = None,
        comparison_mode: str | None = None,
    ) -> dict[str, Any]:
        """Encode, quantize and decode 160-frame views of context windows.

        ``context_streams``/``context_valid_mask`` hold one context window per recording; ``view_offsets``
        ``[B, V]`` gives the frame offsets of its views (``streams`` are the ``B * V`` views themselves).
        A 304-frame context (one view plus encoder halos) decodes the view alone; a training context also
        carries the decoder halos, and each view is decoded together with them. ``comparison_mode="all"``
        additionally decodes the continuous latents and the quantized latents with continuous contact.
        """
        if comparison_mode not in (None, "all"):
            raise ValueError("comparison_mode must be None or 'all'")
        if comparison_mode is not None and not quantize:
            raise ValueError("comparison decoding requires a quantized forward")
        prepared, frame_mask = self._prepare_inputs(streams, valid_mask)
        latents, latent_mask = self.encode_context_latents(
            context_streams, context_valid_mask, core_frames=context_valid_mask.shape[1] - 2 * ENCODER_HALO
        )
        # Codebook statistics count each token once, even where the views overlap.
        positions = torch.arange(latent_mask.shape[1], device=latent_mask.device)[None, None]
        starts = view_offsets[:, :, None] // 4
        statistics_mask = latent_mask & ((positions >= starts) & (positions < starts + 40)).any(1)
        update = (self.training if update_codebook is None else bool(update_codebook)) and self.codebook_updates_enabled
        if quantize:
            qout = self.quantize_latents(latents, latent_mask, statistics_mask=statistics_mask, update_codebook=update)
            decoded_latents = {stream: qout[stream].quantized for stream in STREAMS}
            codes: dict[str, torch.Tensor] | None = {stream: qout[stream].indices for stream in STREAMS}
            commitment = torch.stack([qout[stream].commitment_loss for stream in STREAMS]).mean()
        else:
            qout = {}
            decoded_latents = latents
            codes = None
            commitment = latents[STREAMS[0]].new_zeros((), dtype=torch.float32)
        recon = None
        comparison_recon = None
        contact_comparison_recon = None
        if context_valid_mask.shape[1] >= 304 + 2 * self.decoder_context_frames:
            halo = self.decoder_context_frames
            tile_frames = 160 + 2 * halo
            tile_index = (view_offsets[:, :, None] - halo) // 4 + torch.arange(
                tile_frames // 4, device=frame_mask.device
            )
            bi = torch.arange(len(view_offsets), device=frame_mask.device)[:, None, None]
            tile_mask = latent_mask[bi, tile_index].flatten(0, 1)
            frame_index = (
                view_offsets[:, :, None] - halo + ENCODER_HALO + torch.arange(tile_frames, device=frame_mask.device)
            )
            tile_frame_mask = context_valid_mask[bi, frame_index].flatten(0, 1)

            def decode_views(values: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
                tile_latents = {name: value[bi, tile_index].flatten(0, 1) for name, value in values.items()}
                tile = self._decode_latents(tile_latents, tile_frames, tile_mask, tile_frame_mask)
                return {name: value[:, halo : halo + 160] for name, value in tile.items()}

            recon = decode_views(decoded_latents)
            if comparison_mode is not None:
                comparison_recon = decode_views(latents)
                contact_comparison_recon = decode_views({**decoded_latents, "contact": latents["contact"]})
        elif comparison_mode is not None:
            raise ValueError("comparison decoding requires a context with decoder halos")
        index = view_offsets[:, :, None] // 4 + torch.arange(40, device=frame_mask.device)[None, None, :]
        batch_index = torch.arange(len(view_offsets), device=frame_mask.device)[:, None, None]

        def views(value: torch.Tensor) -> torch.Tensor:
            return value[batch_index, index].flatten(0, 1)

        latents = {stream: views(value) for stream, value in latents.items()}
        decoded_latents = {stream: views(value) for stream, value in decoded_latents.items()}
        if codes is not None:
            codes = {stream: views(value) for stream, value in codes.items()}
        latent_mask = views(latent_mask)
        if recon is None:
            recon = self._decode_latents(decoded_latents, prepared[STREAMS[0]].shape[1], latent_mask, frame_mask)
        return {
            "recon": recon,
            "codes": codes,
            "latents": latents,
            "quantized_latents": decoded_latents,
            "valid_mask": latent_mask,
            "commitment_loss": commitment,
            "quantizer_outputs": qout,
            **({"comparison_recon": comparison_recon} if comparison_recon is not None else {}),
            **({"contact_comparison_recon": contact_comparison_recon} if contact_comparison_recon is not None else {}),
        }

    def codes_to_latents(
        self,
        codes: Mapping[str, torch.Tensor],
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if set(codes) != set(STREAMS):
            raise ValueError(f"codes must contain exactly {STREAMS}")
        first = codes[STREAMS[0]]
        if first.ndim != 4:
            raise ValueError("code tensors must have shape [B, T, levels, heads]")
        if valid_mask is None:
            valid_mask = torch.ones(first.shape[:2], device=first.device, dtype=torch.bool)
        output: dict[str, torch.Tensor] = {}
        for stream in STREAMS:
            if codes[stream].shape[:2] != first.shape[:2]:
                raise ValueError("all code streams must share batch and time dimensions")
            output[stream] = self._quantizer(stream).decode(codes[stream], valid_mask)
        return output

    def decode_latents(
        self,
        latents: Mapping[str, torch.Tensor],
        *,
        target_length: int,
        valid_mask: torch.Tensor | None = None,
        frame_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        first = latents[STREAMS[0]]
        if valid_mask is None:
            valid_mask = torch.ones(first.shape[:2], device=first.device, dtype=torch.bool)
        if frame_mask is None:
            frame_mask = torch.ones(first.shape[0], target_length, device=first.device, dtype=torch.bool)
        return self._decode_latents(latents, target_length, valid_mask, frame_mask)
