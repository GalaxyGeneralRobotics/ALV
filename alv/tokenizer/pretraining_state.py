"""Training-statistics binding, the frozen representation of decoder adaptation and its decoder EMA."""

from __future__ import annotations

import copy

import torch

from alv.tokenizer.artifacts import sha256_tensor_tree


def representation_state(model) -> dict[str, torch.Tensor]:
    """Encoder and RVQ state plus all buffers: what decoder adaptation keeps fixed."""
    parameters = dict(model.named_parameters())
    return {
        name: value
        for name, value in model.state_dict().items()
        if name.startswith(("encoders.", "quantizers.")) or name not in parameters
    }


@torch.no_grad()
def bind_training_statistics(model, statistics):
    for name, width in (("state_mean", 40), ("state_scale", 40), ("velocity_scale", 35), ("acceleration_scale", 35)):
        value = torch.as_tensor(statistics["refiner_" + name], dtype=torch.float32).reshape(-1)
        if (
            value.numel() != width
            or not bool(torch.isfinite(value).all())
            or name != "state_mean"
            and bool((value <= 0).any())
        ):
            raise ValueError("invalid refiner training statistics: " + name)
        getattr(model.decoder, name).copy_(value)


def freeze_representation(model):
    model.encoders.requires_grad_(False)
    model.freeze_codebooks()
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(("mixer.", "decoder.")))
    if any(q.active_levels != q.levels for q in model.quantizers.values()):
        raise ValueError("decoder adaptation requires full-depth RVQ")
    if any(not bool(book.initialized) for q in model.quantizers.values() for book in q.codebooks):
        raise ValueError("decoder adaptation requires initialized RVQ")


class DecoderEMA:
    """EMA (decay 0.99) of the mixer and decoder during decoder adaptation, over a frozen representation."""

    def __init__(self, model):
        if any(p.requires_grad for p in model.encoders.parameters()) or model.codebook_updates_enabled:
            raise ValueError("EMA cannot average a changing representation")
        self.module = copy.deepcopy(model).float().eval().requires_grad_(False)
        self.module.freeze_codebooks()
        self.decay = 0.99
        self.age = 0
        self.identity = sha256_tensor_tree(representation_state(model))
        self.names = tuple(n for n, p in model.named_parameters() if p.requires_grad)
        if not self.names or any(not n.startswith(("mixer.", "decoder.")) for n in self.names):
            raise ValueError("EMA requires the complete decoder/mixer scope")
        expected = tuple(n for n, _ in model.named_parameters() if n.startswith(("mixer.", "decoder.")))
        if self.names != expected:
            raise ValueError("EMA requires the complete decoder/mixer scope")
        self._versions = {k: v._version for k, v in representation_state(model).items()}

    @torch.no_grad()
    def update(self, model):
        versions = {k: v._version for k, v in representation_state(model).items()}
        if versions != self._versions:
            raise ValueError("the frozen representation changed during decoder adaptation")
        source, target = dict(model.named_parameters()), dict(self.module.named_parameters())
        for name in self.names:
            target[name].lerp_(source[name].detach().float(), 1 - self.decay)
        self.age += 1

    def verify(self, model):
        if (
            sha256_tensor_tree(representation_state(model)) != self.identity
            or sha256_tensor_tree(representation_state(self.module)) != self.identity
        ):
            raise ValueError("coherent EMA identity mismatch")

    def state_dict(self):
        return dict(
            model=self.module.state_dict(),
            decay=self.decay,
            age=self.age,
            representation_identity=self.identity,
            names=self.names,
        )

    def load_state_dict(self, state, model):
        if (
            state["decay"] != 0.99
            or state["representation_identity"] != self.identity
            or tuple(state["names"]) != self.names
            or state["age"] < 0
        ):
            raise ValueError("EMA state belongs to another representation or decay")
        self.module.load_state_dict(state["model"], strict=True)
        self.age = int(state["age"])
        self.verify(model)
        self._versions = {k: v._version for k, v in representation_state(model).items()}
