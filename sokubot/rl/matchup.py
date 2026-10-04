"""Who is playing whom, and what is in each hand: the vs-COM policy's extra inputs.

Added 2026-10-01 after a recorded diagnostic of every trained policy against eight COMs: one
bullet-heavy style against every opponent, and the card button pressed 165-420 times a minute
against a human's ~16. The policy had no way to know who it was fighting (no character input,
0.67 s of history) and no way to see its cards, so the user made both inputs a requirement.

These are NOT state channels. `STATE_CHANNELS` is the simulator's contract (bank, fingerprints,
normalisation), and none of it knows about cards. They are a separate block appended to every
history step of the observation (`StateObs(..., n_extra=N_EXTRA)`), with fixed scaling rather than
corpus statistics, so the encoding is the same in every run and needs nothing fitted.

Per step, ego-ordered (me, then them), each player:
    gauge, count, slots              card gauge / GAUGE_FULL, count / 5, slots / 5
    5 hand slots x (present, cost / 5, system, skill, spell)
    castable                         the card the button uses is a spell and count >= its cost
    the card the button uses         one-hot over CARD_BINS (all zero with an empty hand)
then my character and theirs, one-hot over the 20.
"""
from __future__ import annotations

import numpy as np

from sokubot.data.state import HAND, MAX_HAND

SPEC = "matchup-v1"
N_CHARS = 20
# One card's progress, in the game's own units -- measured in play (hand_probe, 2026-10-01).
GAUGE_FULL = 500.0
# Card ids: system 0-20, skill 100-119, spell 200-239; anything else shares one bin.
CARD_BINS = 21 + 20 + 40 + 1
PLAYER_DIM = 3 + MAX_HAND * 5 + 1 + CARD_BINS
N_EXTRA = 2 * PLAYER_DIM + 2 * N_CHARS


def card_bin(ids: np.ndarray) -> np.ndarray:
    ids = np.asarray(ids, dtype=np.int64)
    out = np.full(ids.shape, CARD_BINS - 1, dtype=np.int64)
    out = np.where(ids <= 20, ids, out)
    out = np.where((ids >= 100) & (ids < 120), 21 + ids - 100, out)
    out = np.where((ids >= 200) & (ids < 240), 41 + ids - 200, out)
    return out


def _player(h: np.ndarray) -> np.ndarray:
    """h [T, len(HAND_COLUMNS)] raw -> [T, PLAYER_DIM]."""
    T = h.shape[0]
    n = h[:, HAND["hand_n"]]
    count = h[:, HAND["card_count"]]
    ids = np.stack([h[:, HAND[f"hand{k}_id"]] for k in range(MAX_HAND)], 1)        # [T, 5]
    cost = np.stack([h[:, HAND[f"hand{k}_cost"]] for k in range(MAX_HAND)], 1)
    present = np.arange(MAX_HAND)[None, :] < n[:, None]
    system = present & (ids <= 20)
    skill = present & (ids >= 100) & (ids < 200)
    spell = present & (ids >= 200)
    slots = np.stack([present, np.where(present, cost / 5.0, 0.0), system, skill, spell], -1)
    castable = spell[:, 0] & (count >= cost[:, 0])
    active = np.zeros((T, CARD_BINS), np.float32)
    rows = np.flatnonzero(present[:, 0])
    active[rows, card_bin(ids[rows, 0])] = 1.0
    head = np.stack([np.clip(h[:, HAND["card_gauge"]] / GAUGE_FULL, 0.0, 2.0),
                     count / 5.0, h[:, HAND["card_slots"]] / 5.0], 1)
    return np.concatenate([head, slots.reshape(T, -1), castable[:, None], active],
                          1).astype(np.float32)


def matchup_features(hand: np.ndarray | None, chars, side: int = 0) -> np.ndarray:
    """hand [T, 2, len(HAND_COLUMNS)] raw (P1 first) or None, chars (P1, P2) -> [T, N_EXTRA].

    `hand=None` (a DLL older than the hand columns) raises: a policy trained to read its cards
    would otherwise be fed an empty hand forever, and nothing downstream would notice.
    """
    if hand is None:
        raise ValueError("no hand columns: this game's DLL predates them")
    hand = np.asarray(hand, dtype=np.float32)
    T = hand.shape[0]
    me, them = _player(hand[:, side]), _player(hand[:, 1 - side])
    who = np.zeros((T, 2 * N_CHARS), np.float32)
    for j, c in enumerate((chars[side], chars[1 - side])):
        if 0 <= int(c) < N_CHARS:
            who[:, j * N_CHARS + int(c)] = 1.0
    return np.concatenate([me, them, who], 1)


def _player_torch(h: "torch.Tensor") -> "torch.Tensor":
    """`_player` for a batch on any device: h [N, len(HAND_COLUMNS)] -> [N, PLAYER_DIM]."""
    import torch
    h = h.float()
    N = h.shape[0]
    n = h[:, HAND["hand_n"]]
    count = h[:, HAND["card_count"]]
    ids = torch.stack([h[:, HAND[f"hand{k}_id"]] for k in range(MAX_HAND)], 1)
    cost = torch.stack([h[:, HAND[f"hand{k}_cost"]] for k in range(MAX_HAND)], 1)
    present = torch.arange(MAX_HAND, device=h.device)[None, :] < n[:, None]
    system = present & (ids <= 20)
    skill = present & (ids >= 100) & (ids < 200)
    spell = present & (ids >= 200)
    slots = torch.stack([present.float(), torch.where(present, cost / 5.0, torch.zeros_like(cost)),
                         system.float(), skill.float(), spell.float()], -1)
    castable = (spell[:, 0] & (count >= cost[:, 0])).float()
    i0 = ids[:, 0].long()
    b = torch.full_like(i0, CARD_BINS - 1)
    b = torch.where(i0 <= 20, i0, b)
    b = torch.where((i0 >= 100) & (i0 < 120), 21 + i0 - 100, b)
    b = torch.where((i0 >= 200) & (i0 < 240), 41 + i0 - 200, b)
    active = torch.zeros(N, CARD_BINS, device=h.device)
    active[present[:, 0], b[present[:, 0]]] = 1.0
    head = torch.stack([torch.clamp(h[:, HAND["card_gauge"]] / GAUGE_FULL, 0.0, 2.0),
                        count / 5.0, h[:, HAND["card_slots"]] / 5.0], 1)
    return torch.cat([head, slots.reshape(N, -1), castable[:, None], active], 1)


def matchup_features_torch(hand, chars, side) -> "torch.Tensor":
    """Batched `matchup_features`, for training: hand [N, 2, len(HAND_COLUMNS)] raw (P1 first),
    chars [N, 2] (P1, P2), side [N] -> [N, N_EXTRA]. Each row is ego-ordered by its own side --
    the same numbers `matchup_features` gives one window at a time (tests/test_matchup.py)."""
    import torch
    N = hand.shape[0]
    rows = torch.arange(N, device=hand.device)
    side = side.long()
    me, them = _player_torch(hand[rows, side]), _player_torch(hand[rows, 1 - side])
    who = torch.zeros(N, 2 * N_CHARS, device=hand.device)
    for j, c in enumerate((chars[rows, side].long(), chars[rows, 1 - side].long())):
        ok = (c >= 0) & (c < N_CHARS)
        who[rows[ok], j * N_CHARS + c[ok]] = 1.0
    return torch.cat([me, them, who], 1)
