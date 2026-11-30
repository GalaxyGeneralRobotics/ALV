"""Frozen-backbone text embeddings, computed once per distinct prompt.

LA keeps the Qwen3-VL backbone frozen and feeds it text only, so a prompt's
``last_hidden_state`` never changes. Caching it removes the backbone forward
from training. Entries are computed one prompt at a time through the exact
path inference uses (``chat_text``, the processor and ``encode_vl``), so online
batch-one encoding reproduces them.

Layout: ``embeddings.u16`` holds bf16 bit patterns ``[tokens, width]``;
``offsets.npy`` holds row offsets per prompt; ``prompts.json`` lists prompts.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from alv.la.contract import read_json, sha256, write_json


def chat_text(processor, prompt: str) -> str:
    content = [{"type": "text", "text": prompt}]
    return processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True)


def encode_prompt(backbone, processor, prompt: str, device):
    """Return ``[L, width]`` bf16 hidden states for one text-only prompt."""
    import torch
    from alv.la.models.backbone import encode_vl
    inputs = processor(text=[chat_text(processor, prompt)], return_tensors="pt", padding=True, truncation=False)
    ids, mask = inputs["input_ids"].to(device), inputs["attention_mask"].to(device)
    with torch.no_grad():
        hidden = encode_vl(backbone, ids, mask)
    return hidden[0].to(torch.bfloat16)


class TextCache:
    def __init__(self, root):
        self.root = Path(root)
        self.receipt = read_json(self.root / "COMPLETE.json")
        self.prompts = read_json(self.root / "prompts.json")
        self.offsets = np.load(self.root / "offsets.npy")
        self.lookup = {p: i for i, p in enumerate(self.prompts)}
        self.width = int(self.receipt["width"])
        self._data = None

    @property
    def data(self):
        if self._data is None:  # opened lazily so DataLoader workers each map it
            self._data = np.memmap(self.root / "embeddings.u16", dtype=np.uint16, mode="r",
                                   shape=(int(self.offsets[-1]), self.width))
        return self._data

    def __contains__(self, prompt):
        return prompt in self.lookup

    def index(self, prompt: str) -> int:
        try:
            return self.lookup[prompt]
        except KeyError as error:
            raise KeyError(f"prompt is not in the text cache: {prompt!r}") from error

    def get(self, index: int):
        """bf16 ``[L, width]`` tensor for one cached prompt."""
        import torch
        a, b = int(self.offsets[index]), int(self.offsets[index + 1])
        return torch.from_numpy(np.array(self.data[a:b])).view(torch.bfloat16)


def build(backbone_path, prompts, out, *, rank=0, world=1):
    """Shard-parallel build; rank r encodes prompts r::world, then rank 0 merges."""
    import torch
    from transformers import AutoProcessor
    from alv.la.models.backbone import load_backbone
    out = Path(out)
    shard = out / f"shard-{rank:02d}"
    shard.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    processor = AutoProcessor.from_pretrained(backbone_path, local_files_only=True)
    backbone = load_backbone(backbone_path, "sdpa").to(device)
    mine = list(range(rank, len(prompts), world))
    lengths, chunks = [], []
    for i in mine:
        hidden = encode_prompt(backbone, processor, prompts[i], device)
        chunks.append(hidden.view(torch.uint16).cpu().numpy())
        lengths.append(len(hidden))
    width = chunks[0].shape[1] if chunks else 0
    np.save(shard / "lengths.npy", np.asarray(lengths, np.int64))
    np.save(shard / "embeddings.npy", np.concatenate(chunks) if chunks else np.zeros((0, width), np.uint16))
    write_json(shard / "COMPLETE.json", {"rank": rank, "world": world, "count": len(mine), "width": width})


def merge(backbone_path, prompts, out, world):
    out = Path(out)
    shards = [out / f"shard-{r:02d}" for r in range(world)]
    widths = {read_json(s / "COMPLETE.json")["width"] for s in shards} - {0}
    if len(widths) != 1:
        raise ValueError("inconsistent shard widths")
    width = widths.pop()
    lengths = {r: np.load(s / "lengths.npy") for r, s in enumerate(shards)}
    data = {r: np.load(s / "embeddings.npy", mmap_mode="r") for r, s in enumerate(shards)}
    starts = {r: np.concatenate([[0], np.cumsum(v)]) for r, v in lengths.items()}
    sizes = np.zeros(len(prompts), np.int64)
    for i in range(len(prompts)):
        sizes[i] = lengths[i % world][i // world]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    target = np.memmap(out / "embeddings.u16", dtype=np.uint16, mode="w+", shape=(int(offsets[-1]), width))
    for i in range(len(prompts)):
        r, j = i % world, i // world
        target[offsets[i]:offsets[i + 1]] = data[r][starts[r][j]:starts[r][j + 1]]
    target.flush()
    del target
    np.save(out / "offsets.npy", offsets)
    write_json(out / "prompts.json", prompts)
    files = {name: sha256(out / name) for name in ("offsets.npy", "prompts.json")}
    write_json(out / "COMPLETE.json", {"width": width, "prompts": len(prompts), "tokens": int(offsets[-1]),
                                       "backbone_path": str(backbone_path),
                                       "backbone_config_sha256": sha256(Path(backbone_path) / "config.json"),
                                       "template": "user text-only chat template, add_generation_prompt",
                                       "files": files})


def prompts_for(index_dir):
    """The null prompt, every train/val/test caption and their mirrored forms."""
    from alv.la.data.captions import NULL_PROMPT, mirror_caption
    captions = read_json(Path(index_dir) / "captions.json")["captions"]
    return list(dict.fromkeys([NULL_PROMPT, *captions, *map(mirror_caption, captions)]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["shard", "merge"])
    p.add_argument("--backbone", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rank", type=int, default=int(os.getenv("RANK", "0")))
    p.add_argument("--world", type=int, default=int(os.getenv("WORLD_SIZE", "1")))
    a = p.parse_args()
    prompts = prompts_for(a.index)
    if a.command == "shard":
        build(a.backbone, prompts, a.out, rank=a.rank, world=a.world)
    else:
        merge(a.backbone, prompts, a.out, a.world)


if __name__ == "__main__":
    main()
