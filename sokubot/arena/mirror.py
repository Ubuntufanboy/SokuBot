"""A game tick seen from P2's chair.

Every consumer of a `Tick` (the observation window, the segment builder, the reward, the round
outcome) was written for "the agent is P1". The corpus's state channels are per-player and
self-relative (data/state._channels: dx is mine-to-theirs, `proj[q]` is what q owns, relative to
whom it flies at), so swapping the player axis IS the ego transform. Self-play trains both chairs
by feeding P1's code the mirrored tick for P2, instead of threading a `side` through all of it.
tests/test_arena.py checks both halves of that claim against the code's own side=1 paths.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from sokubot.env.vscom import Tick


def mirror_tick(t: Tick) -> Tick:
    """The same instant with the players exchanged: P2 becomes "P1"."""
    return dataclasses.replace(
        t,
        score=(t.score[1], t.score[0]),
        words=np.ascontiguousarray(t.words[::-1]),
        state=np.ascontiguousarray(t.state[::-1]),
        proj=np.ascontiguousarray(t.proj[::-1]),
        hp=(t.hp[1], t.hp[0]),
        chars=(t.chars[1], t.chars[0]),
        hand=None if t.hand is None else np.ascontiguousarray(t.hand[::-1]),
        actions=(t.actions[1], t.actions[0]),
    )
