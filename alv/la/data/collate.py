"""Batch assembly: stack fixed-shape tensors and attach text conditioning.

Conditioning comes from the text cache when one is given (training), else from the Qwen3-VL processor (``vl.*``
keys, encoded by the policy's backbone).
"""
from __future__ import annotations

import torch

TENSOR_KEYS = ("codes", "action_valid", "state", "state_valid")


def pad_embeddings(items):
    """Right-pad ``[L_i, W]`` tensors into ``[B, L, W]`` plus a validity mask."""
    length = max(len(x) for x in items)
    out = torch.zeros(len(items), length, items[0].shape[1], dtype=items[0].dtype)
    valid = torch.zeros(len(items), length, dtype=torch.bool)
    for i, x in enumerate(items):
        out[i, :len(x)] = x
        valid[i, :len(x)] = True
    return out, valid


class Collate:
    def __init__(self, *, text_cache=None, backbone_path=None):
        self.text_cache, self.backbone_path = text_cache, backbone_path
        self.processor = None

    def conditioning(self, prompts, prefix=""):
        """Text conditioning for a batch of prompts."""
        if self.text_cache is not None:
            embeds, valid = pad_embeddings([self.text_cache.get(self.text_cache.index(p)) for p in prompts])
            return {prefix + "vl_embeds": embeds, prefix + "vl_valid": valid}
        if self.processor is None:
            from transformers import AutoProcessor
            self.processor = AutoProcessor.from_pretrained(self.backbone_path, local_files_only=True)
        from alv.la.data.text_cache import chat_text
        texts = [chat_text(self.processor, p) for p in prompts]
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=False)
        return {prefix + "vl." + k: v for k, v in inputs.items()}

    def __call__(self, rows):
        horizon = max(len(r["codes"]) for r in rows)
        if any(len(r["codes"]) != horizon for r in rows):  # validation mixes length buckets
            rows = [{**r, "codes": torch.nn.functional.pad(r["codes"], (0, 0, 0, horizon - len(r["codes"]))),
                     "action_valid": torch.nn.functional.pad(r["action_valid"], (0, horizon - len(r["action_valid"])))}
                    for r in rows]
        batch = {k: torch.stack([r[k] for r in rows]) for k in TENSOR_KEYS}
        batch["prefix_length"] = torch.tensor([r["prefix_length"] for r in rows], dtype=torch.long)
        batch["draw"] = torch.tensor([r["draw"] for r in rows], dtype=torch.long)
        batch["frames"] = torch.tensor([r["frames"] for r in rows], dtype=torch.long)
        for key in ("prompt", "kind", "mirrored", "segment_id"):
            batch[key] = [r[key] for r in rows]
        if "chain_codes" in rows[0]:  # instruction-switch chains (LADataset.switch_example)
            for key in ("chain_codes", "chain_count", "chain_weight", "chain_state", "chain_state_valid", "warm_codes",
                        "warm_count", "warm_state", "warm_state_valid"):
                batch[key] = torch.stack([r[key] for r in rows])
            batch["chain_boundary"] = torch.tensor([r["chain_boundary"] for r in rows], dtype=torch.long)
            batch["warm_depth"] = torch.tensor([r["warm_depth"] for r in rows], dtype=torch.long)
            batch.update(self.conditioning([r["previous_prompt"] for r in rows], prefix="previous_"))
        batch.update(self.conditioning(batch["prompt"]))
        if "shuffled_prompt" in rows[0]:
            batch["shuffled_prompt"] = [r["shuffled_prompt"] for r in rows]
            batch.update(self.conditioning(batch["shuffled_prompt"], prefix="shuffled_"))
        return batch
