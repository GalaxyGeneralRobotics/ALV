#!/usr/bin/env python
"""Write the frozen Qwen3-VL backbone as a standalone Hugging Face directory.

    python -m alv.la.prepare_backbone --base BASE_DIR [--checkpoint VLA_DIR] --out assets/backbone \\
        [--expect CHECKPOINT]

``BASE_DIR`` is a download of Qwen3-VL-2B-Instruct: its configuration and tokenizer files (``BASE_FILES``) and its
weights. With ``--checkpoint``, the weights are the backbone of a VLA checkpoint (``model*.safetensors`` with the
backbone under ``backbone.model.``); without it, they are the base model's own, truncated to its first
``--layers`` language layers (16, as the language stage uses). The backbone configuration records the retained
layer count; otherwise the missing layers would be silently initialized at load time.

Policy checkpoints record the SHA-256 of every backbone file and refuse a different backbone (see
``alv.la.checkpoint.check_backbone``). ``--expect`` compares the written files with the ones a checkpoint (step or
policy directory) recorded and names any that differ, e.g. when the base download is another revision.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import tyro
from safetensors import safe_open
from safetensors.torch import save_file

BACKBONE_PREFIX = "backbone.model."
BASE_FILES = (
    "config.json",
    "chat_template.json",
    "generation_config.json",
    "merges.txt",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
)


LAYER = re.compile(r"language_model\.layers\.(\d+)\.")


@dataclass(frozen=True)
class Args:
    base: Path
    """Directory of Qwen3-VL-2B-Instruct: configuration, tokenizer files and (without ``--checkpoint``) weights."""
    checkpoint: Path | None = None
    """Directory of a VLA checkpoint (``model*.safetensors``) to take the backbone weights from."""
    out: Path = Path("assets/backbone")
    """Output directory of the standalone backbone."""
    layers: int = 16
    """Language layers kept from the base model's weights (without ``--checkpoint``)."""
    expect: Path | None = None
    """A policy checkpoint (step or policy directory) whose recorded backbone files the output must match."""


def vla_tensors(source: Path) -> dict:
    tensors = {}
    for shard in sorted(source.glob("model*.safetensors")):
        with safe_open(shard, framework="pt") as stream:
            for key in stream.keys():
                if key.startswith(BACKBONE_PREFIX):
                    tensors[key[len(BACKBONE_PREFIX):]] = stream.get_tensor(key)
    if not tensors:
        raise RuntimeError(f"no tensor starts with {BACKBONE_PREFIX!r} in {source}")
    return tensors


def base_tensors(base: Path, layers: int) -> dict:
    """The base model's weights without its language layers from ``layers`` on."""
    tensors, found = {}, set()
    for shard in sorted(base.glob("model*.safetensors")):
        with safe_open(shard, framework="pt") as stream:
            for key in stream.keys():
                match = LAYER.search(key)
                if match:
                    found.add(int(match.group(1)))
                    if int(match.group(1)) >= layers:
                        continue
                tensors[key] = stream.get_tensor(key)
    if not tensors:
        raise RuntimeError(f"no model*.safetensors in {base}")
    if not 1 <= layers <= len(found):
        raise ValueError(f"--layers must be in [1, {len(found)}] for {base}")
    return tensors


def compare(expect: Path, backbone: Path) -> list:
    """Backbone files that differ from the ones a policy checkpoint recorded."""
    from alv.la.checkpoint import backbone_digests, policy_directory
    recorded = json.loads((policy_directory(expect) / "latent_contract.json").read_text())["backbone_sha256"]
    written = backbone_digests(backbone)
    return sorted(name for name, digest in recorded.items() if written.get(name) != digest)


def main(args: Args) -> None:
    base, backbone = args.base.expanduser(), args.out.expanduser()
    written = {*BASE_FILES, "model.safetensors"}
    if backbone.exists() and any(p.suffix in (".json", ".safetensors", ".txt") and p.name not in written
                                 for p in backbone.iterdir()):
        raise FileExistsError(f"{backbone} holds other model files; write the backbone to an empty directory")
    backbone.mkdir(parents=True, exist_ok=True)
    tensors = vla_tensors(args.checkpoint.expanduser()) if args.checkpoint else base_tensors(base, args.layers)
    layers = 1 + max(int(match.group(1)) for key in tensors if (match := LAYER.search(key)))
    for name in BASE_FILES:
        shutil.copy2(base / name, backbone / name)
    config = json.loads((base / "config.json").read_text())
    config["text_config"]["num_hidden_layers"] = layers
    (backbone / "config.json").write_text(json.dumps(config, indent=2))
    save_file(tensors, str(backbone / "model.safetensors"), metadata={"format": "pt"})
    print(f"{backbone}: {len(tensors)} tensors, {layers} language layers")
    if args.expect:
        differ = compare(args.expect.expanduser(), backbone)
        if differ:
            raise SystemExit(f"{backbone} differs from the backbone {args.expect} was trained with in {differ}")
        print(f"{backbone} matches the backbone {args.expect} was trained with")


if __name__ == "__main__":
    main(tyro.cli(Args))
