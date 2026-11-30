"""Caption handling: the null prompt and left/right mirroring of caption text.

Mirroring reflects the motion across the body's sagittal plane, so every
anatomical or spatial side flips and rotation senses reverse. Captions without
lateral words describe the mirrored motion unchanged ("walks forward").
"""
from __future__ import annotations

import re

NULL_PROMPT = ""
"""Unconditional text for classifier-free guidance (encoded with the chat template)."""

_SWAPS = {
    "left": "right", "right": "left",
    "leftward": "rightward", "rightward": "leftward",
    "leftwards": "rightwards", "rightwards": "leftwards",
    "clockwise": "counterclockwise", "counterclockwise": "clockwise",
    "counter-clockwise": "clockwise", "anticlockwise": "clockwise", "anti-clockwise": "clockwise",
}
# Longest alternatives first so "counter-clockwise" is not read as "clockwise".
_PATTERN = re.compile(r"\b(" + "|".join(sorted(map(re.escape, _SWAPS), key=len, reverse=True)) + r")\b",
                      re.IGNORECASE)


def _match_case(source: str, word: str) -> str:
    if source.isupper():
        return word.upper()
    if source[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


def mirror_caption(caption: str) -> str:
    """Swap every lateral word; e.g. 'turns to their left' -> 'turns to their right'."""
    return _PATTERN.sub(lambda m: _match_case(m.group(0), _SWAPS[m.group(0).lower()]), caption)
