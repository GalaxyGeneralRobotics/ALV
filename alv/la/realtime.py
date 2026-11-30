"""Real-time chunk execution (RTC) of latent motion, on the 80 ms latent clock.

The policy is trained with a pinned committed prefix (training-time RTC).
Deployment adds inference delay: a chunk is
requested when step ``start`` is about to execute, conditioned on the current
plan's codes ``[start, start + prefix_rows)``, and installed ``skip`` steps
later, once inference is done; until then the replaced chunk keeps executing.
The chunk message fields (``used_at_obs``, ``planned_skip``, ``prefix_rows``)
are in latent steps.

The robot executes decoded motion, and the decoder looks ahead: a frame of token
``t`` is final once tokens through ``t + lookahead`` exist. At a swap the last
frame the replaced chunk executes belongs to token ``start + skip - 1`` and the
two plans share tokens through ``start + prefix_rows - 1``, so the swap is
seamless only if ``skip <= prefix_rows - lookahead``.

With the trained schedule (40-step windows, 12 committed) and no state after
the first window, a real-time chunk sees exactly the offline generator's
inputs, so the executed codes equal ``alv.la.generate``'s for any ``skip`` up to
the committed prefix; only which chunk's decode is executed near each switch
differs. ``sync_chunks`` recovers the chunks of offline codes and ``stitch``
assembles the executed motion from per-chunk decodes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from alv.la.contract import HORIZON, PREFIX

STEP_FRAMES = 4
LOOKAHEAD = 7
"""Measured look-ahead of the frozen noncausal decoder: a token's frames are final, to 0.01 rad / 5 mm, once 7 more
tokens exist. A causal student's look-ahead is exact (``alv.la.codec.causal``)."""


@dataclass(frozen=True)
class Chunk:
    start: int
    """``used_at_obs``: the first step of the chunk's window."""
    stop: int
    """One past the window's last step."""
    prefix_rows: int
    """Leading rows pinned to the chunk it replaces."""
    skip: int
    """``planned_skip``: steps the replaced chunk still executes after ``start``."""


def sync_chunks(steps, window=HORIZON, committed=PREFIX, skip=0):
    """The windows of an offline ``alv.la.generate`` sequence of ``steps`` latent steps, executed ``skip`` late."""
    if not 0 <= skip <= committed:
        raise ValueError("the delay must stay within the committed prefix, or the replaced chunk runs out")
    chunks, start = [], 0
    while True:
        stop = min(start + window, steps)
        chunks.append(Chunk(start, stop, committed if start else 0, skip if start else 0))
        if stop == steps:
            return chunks
        start = stop - committed


def executed_steps(chunks):
    """The latent steps each chunk executes: from its install to its successor's."""
    installs = [c.start + c.skip for c in chunks]
    return list(zip(installs, installs[1:] + [chunks[-1].stop]))


def switch_frames(chunks):
    return [STEP_FRAMES * (c.start + c.skip) for c in chunks[1:]]


def seamless(chunks, lookahead=LOOKAHEAD):
    return all(c.skip <= c.prefix_rows - lookahead for c in chunks[1:])


class Streamer:
    """Online chunks for the latent policy: what a real-time executor calls.

    ``request(step)`` is called when ``step`` is about to execute and returns the codes of the window
    ``[step, step + window)``; its first ``prefix_rows`` repeat the current plan, so the executor may keep
    running the replaced chunk until the new one arrives. ``instruct`` switches the prompt from the next
    request on; the committed prefix then still comes from the previous instruction's plan. With one
    instruction and requests every ``window - committed`` steps from step 0, the codes equal
    ``alv.la.generate.generate_codes`` with the same seed.
    """

    def __init__(self, policy, *, codebooks, normalizer, guidance_scale=1.0, window=HORIZON, committed=PREFIX, seed=0):
        if not 0 <= committed < window <= policy.config.chunk_size:
            raise ValueError("the committed prefix must leave room in a window of at most the trained horizon")
        self.policy, self.books, self.norm = policy, codebooks, normalizer
        self.guidance = float(guidance_scale)
        self.window, self.committed, self.seed = window, committed, seed
        self.conditions, self.unconditional = {}, None
        self.plan, self.start, self.requests = None, 0, 0
        self.instruction = None

    def _condition(self, text):
        from alv.la.data.captions import NULL_PROMPT
        from alv.la.generate import text_conditions
        if text not in self.conditions:
            self.conditions[text] = text_conditions(self.policy, text)
        if self.guidance != 1 and self.unconditional is None:
            self.unconditional = text_conditions(self.policy, NULL_PROMPT)
        return self.conditions[text]

    def instruct(self, instruction):
        if not instruction.strip():
            raise ValueError("a nonempty instruction is required")
        self.instruction = instruction

    def request(self, step, *, count=None, state=None, state_valid=None):
        """Codes ``[count, 65]`` (native IDs) of the window starting at ``step``, and its pinned prefix rows.

        ``count`` (default: the full window) shortens a final window. ``state`` (unnormalized ``[4, 71]``, in
        the last observation's frame) with ``state_valid`` ``[4]`` conditions the window when given.
        """
        import torch
        from alv.la.generate import sample_window
        if self.instruction is None:
            raise ValueError("instruct before the first request")
        device = next(self.policy.parameters()).device
        if self.plan is None:
            prefix = torch.empty((0, 65), dtype=torch.long, device=device)
        else:
            offset = step - self.start
            prefix = self.plan[offset:offset + self.committed]
            if offset < 0 or len(prefix) < self.committed:
                raise ValueError("a request must fall inside the current plan, with a full committed prefix left")
        count = count or self.window
        if not len(prefix) < count <= self.window:
            raise ValueError("a window must add steps after its prefix and fit the trained horizon")
        if state is not None:
            state = torch.as_tensor(state, dtype=torch.float32, device=device)
            state_valid = torch.as_tensor(state_valid, dtype=torch.bool, device=device)
        new, _, _, _ = sample_window(self.policy, self._condition(self.instruction), self.unconditional, prefix, count,
                                     codebooks=self.books, normalizer=self.norm, seed=self.seed + self.requests,
                                     guidance_scale=self.guidance, width=self.window, state=state,
                                     state_valid=state_valid)
        self.plan, self.start, self.requests = torch.cat((prefix, new)), int(step), self.requests + 1
        return self.plan, len(prefix)


def stitch(decodes, chunks, frames):
    """Executed motion: each chunk's own decode over the steps it executes.

    ``decodes[c]`` is the decoded motion of the plan chunk ``c`` installed, codes ``[0, stop)``.
    Arrays that are not per-frame (no leading frame axis) are taken from the last decode.
    """
    out = {}
    for key, last in decodes[-1].items():
        if np.ndim(last) == 0 or len(last) != frames:
            out[key] = last
            continue
        out[key] = np.concatenate([d[key][STEP_FRAMES * a:min(STEP_FRAMES * b, frames)]
                                   for d, (a, b) in zip(decodes, executed_steps(chunks))])
    return out
