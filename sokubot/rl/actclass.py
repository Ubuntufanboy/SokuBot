"""The game's own actionability class of a player, from its SokuLib action id.

Ids (sokubot/env/rules.py, checked 2026-10-13): 0-49 free (stand, crouch, walk, jump, fall, land);
50-199 stunned (50-149 hitstun/knockdown/grab, 150-166 blockstun, 180-199 techs): no input does
anything until the stun ends; 200+ committed (dashes, flight, normals, skills, spells): an attack
or dash in progress, where only cancels respond.

The observation does not carry the id (the policy is blind to it), so this is a measurement
and masking class, logged per decision by the actors (SegmentBuilder.aid).
"""
from __future__ import annotations

import numpy as np

CLASSES = ("free", "stunned", "committed")
FREE_MAX, STUN_MAX = 50, 200


def action_class(aid) -> np.ndarray:
    """int8 class per action id: 0 free, 1 stunned, 2 committed; -1 where the id was not logged."""
    a = np.asarray(aid)
    out = np.where(a < FREE_MAX, 0, np.where(a < STUN_MAX, 1, 2)).astype(np.int8)
    return np.where(a < 0, -1, out).astype(np.int8)


def parse_classes(spec: str) -> tuple[int, ...]:
    """'free,committed' -> (0, 2); '' -> () (no restriction)."""
    names = [x.strip() for x in spec.split(",") if x.strip()]
    bad = [x for x in names if x not in CLASSES]
    if bad:
        raise ValueError(f"unknown action class {bad}; want some of {CLASSES}")
    return tuple(CLASSES.index(x) for x in names)
