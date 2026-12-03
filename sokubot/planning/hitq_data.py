"""Hit-race corpus: rounds, opening-hit events, and next-hit labels, at decision rate.

WHAT THE VALUE NET PREDICTS
---------------------------
"Who lands the next hit, within a cap of `CAP` decisions?"  Three outcomes from the point of view of a
seat: ME first, OPPONENT first, NEITHER before the cap.  A hit is an OPENING hit:

* the defender's hp fell between two consecutive decision rows,
* the defender is not guarding (`guarding` / `wrongblock` both 0 on the row after) -- a blocked
  special that chips hp is a block, not a hit,
* and the defender took no unblocked damage in the previous `REFRACTORY` rows -- hits 2..n of a combo
  are the same event as hit 1.  Measured on the 2026-10-21 netplay captures, hp fell on 623 ticks of a
  15 451-tick capture while the opponent's combos numbered ~56: raw hp drops are NOT hit events.

`untech`, `hit_count` and `combo_hits` are deliberately NOT used to find openings: they are stale
counters (untech > 0 on 62% of ticks, combo_hits > 0 on 81%), they do not reset when a combo ends.

ROUNDS
------
A segment (round) starts when an hp bar rises (a new round), a replay changes, or an invalid row
intervenes; it ENDS at the first row where either hp is 0 (that row is kept: it carries the KO hit).
The ~300 ticks of KO animation after it are dropped (seg = -1) -- labelling them "neither" would teach
the net that a won round is followed by peace.

PAIRING (the trap this module exists to get right)
--------------------------------------------------
State row i is the game tick f = 5i.  The decision made on it is the inputs of ticks f+1..f+5 (the BC
bank's pairing, `docs/CODEMAP.md`: "state row f -> inputs rows f+1..f+5").  The simulator bank
(`state_bank.build`) pairs f..f+4 -- one row EARLY: the first tick of that chunk is already reflected
in the state row.  Feeding that to a value net lets it read a tick of the action off the state and
makes every action look more informative than it is.  `chunks_from_bank` shifts it.

Event e (hp fell between rows e-1 and e) is therefore the consequence of chunks <= e-1, and for a
decision at row t the first step it can influence is k = e - t = 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data.state import CH, read_state
from ..data.state_bank import read_actions

CAP = 100             # decisions: the label horizon (8.3 s at 12 Hz)
REFRACTORY = 8        # decisions (0.67 s) without unblocked damage before a hit opens a new event
SKIP = 5              # game ticks per decision
HP_EPS = 1e-4         # fraction of a bar; one hit is >= ~0.01
N_SLOTS = 4           # projectile slots per owner the value net sees (danger-first, so the first 4)
BUT = 10              # buttons per player


@dataclass
class Game:
    """The corpus at decision rate, both seats, ready to be labelled from either side."""
    S: np.ndarray         # float32 [N, 2, C]            per-player state (data/state.py channels)
    P: np.ndarray         # float32 [N, 2, N_SLOTS, F]   objects each player OWNS, relative to its target
    B: np.ndarray         # uint8   [N, 2, SKIP, BUT]    chunk i = ticks 5i+1..5i+5, BC pairing
    E: np.ndarray         # int32   [N]                  replay / capture id (the split unit)
    seg: np.ndarray       # int32   [N]                  round id, -1 = not a fighting row
    names: list[str]
    ACT: np.ndarray | None = None   # int16 [N, 2] action ids (nominal), when the source has them
    G: np.ndarray | None = None     # int64 [N] split group (the PLAYER, when known); None = split by replay E
    H: np.ndarray | None = None     # int16 [N, 2, 14] raw card hand per player (data/state.HAND_COLUMNS), zeros if unknown
    PA: np.ndarray | None = None    # int16 [N, 2, N_SLOTS] projectile TYPE ids per owner, slot-aligned with P
    CHR: np.ndarray | None = None   # int16 [N, 2] character id per seat (site metadata; constant per replay)
    HAS_HAND: np.ndarray | None = None   # bool [N] this replay's captures carried the hand (older ones did not)
    SPLIT: np.ndarray | None = None      # int8 [N] 0 train / 1 val / 2 test, assigned by PLAYER

    def groups(self) -> np.ndarray:
        """The unit a train/validation split must not cross: the player if known, else the replay."""
        return self.E if self.G is None else self.G

    def __len__(self) -> int:
        return len(self.S)


# --------------------------------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------------------------------

def _chunks_from_ticks(btn: np.ndarray, n: int) -> np.ndarray:
    """btn [T, 20] per tick -> [n, 2, 5, 10] where chunk i = ticks 5i+1..5i+5 (BC pairing)."""
    idx = np.arange(n)[:, None] * SKIP + 1 + np.arange(SKIP)[None, :]          # [n, 5]
    idx = np.minimum(idx, len(btn) - 1)
    c = btn[idx]                                                              # [n, 5, 20]
    return np.stack([c[:, :, :BUT], c[:, :, BUT:]], axis=1).astype(np.uint8)   # [n, 2, 5, 10]


def chunks_from_bank(A: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sim-bank chunks A [N, 5, 20] (ticks f..f+4) -> BC-paired chunks [N, 2, 5, 10] + ok mask.

    chunk_i(BC) = A[i, 1:5] ++ A[i+1, 0].  The last row of a replay has no successor: not ok.
    """
    n = len(A)
    nxt = np.empty_like(A)
    nxt[:-1] = A[1:]
    nxt[-1] = A[-1]
    bc = np.concatenate([A[:, 1:], nxt[:, :1]], axis=1)                        # [N, 5, 20]
    ok = np.ones(n, bool)
    ok[-1] = False
    ok[:-1] = E[:-1] == E[1:]
    return np.stack([bc[:, :, :BUT], bc[:, :, BUT:]], axis=1).astype(np.uint8), ok


def load_capture(path: Path, eid: int = 0) -> Game | None:
    """One per-tick sidecar (`inputs.csv.gz`-style, state columns inside) -> a one-replay Game."""
    S, P, act, valid = read_state(path)
    btn = read_actions(path)
    n = (min(len(S), len(btn)) - 1) // SKIP
    if n < 2 * CAP:
        return None
    rows = np.arange(n) * SKIP
    ok = valid[rows]
    g = Game(S=S[rows], P=P[rows][:, :, :N_SLOTS].astype(np.float32),
             B=_chunks_from_ticks(btn, n), E=np.full(n, eid, np.int32),
             seg=np.zeros(n, np.int32), names=[path.name], ACT=act[rows].astype(np.int16))
    g.seg = segment(g.S, g.E, ok)
    return g


def from_bank(S, P, A, E, V, names) -> Game:
    """The `state_bank.load` arrays (decision-rate, sim pairing) -> Game with BC pairing."""
    B, ok = chunks_from_bank(A, E)
    g = Game(S=S, P=P[:, :, :N_SLOTS], B=B, E=E.astype(np.int32),
             seg=np.zeros(len(S), np.int32), names=list(names))
    g.seg = segment(S, E, V & ok)
    return g


def concat(games: list[Game]) -> Game:
    """Stack Games, offsetting replay ids and round ids so neither collides."""
    off_e = np.cumsum([0] + [int(g.E.max()) + 1 for g in games[:-1]])
    segs, off = [], 0
    for g, oe in zip(games, off_e):
        s = g.seg.copy()
        s[s >= 0] += off
        off = max(off, int(s.max()) + 1) if (s >= 0).any() else off
        segs.append(s)
    return Game(S=np.concatenate([g.S for g in games]), P=np.concatenate([g.P for g in games]),
                B=np.concatenate([g.B for g in games]),
                E=np.concatenate([g.E + oe for g, oe in zip(games, off_e)]).astype(np.int32),
                seg=np.concatenate(segs), names=sum((g.names for g in games), []),
                ACT=(np.concatenate([g.ACT for g in games]) if all(g.ACT is not None for g in games)
                     else None))


# --------------------------------------------------------------------------------------------------
# rounds and events
# --------------------------------------------------------------------------------------------------

def segment(S: np.ndarray, E: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Round ids per decision row, -1 where nobody is fighting (see module docstring)."""
    n = len(S)
    hp = S[:, :, CH["hp"]]
    start = np.zeros(n, bool)
    start[0] = True
    start[1:] |= (hp[1:] - hp[:-1] > 0.05).any(1)                # a bar refilled: a new round
    start[1:] |= E[1:] != E[:-1]
    start[1:] |= ~ok[:-1]                                        # first row after a bad one
    dead = (hp <= HP_EPS).any(1)                                 # a KO (or the KO animation)
    sid = np.cumsum(start) - 1
    out = np.full(n, -1, np.int32)
    # within each round keep rows up to and including the first KO row
    first_dead = np.full(sid.max() + 1, n, np.int64)
    idx = np.arange(n)
    np.minimum.at(first_dead, sid[dead], idx[dead])
    keep = (idx <= first_dead[sid]) & ok
    out[keep] = sid[keep]
    return out


def events(S: np.ndarray, seg: np.ndarray, refractory: int = REFRACTORY) -> np.ndarray:
    """bool [N, 2]: an OPENING, UNBLOCKED hit landed ON player p, registered at row i.

    Registered at row i means hp fell between rows i-1 and i, so it is the result of chunks <= i-1.
    """
    n = len(S)
    hp = S[:, :, CH["hp"]]
    drop = np.zeros((n, 2), bool)
    drop[1:] = (hp[:-1] - hp[1:]) > HP_EPS
    drop &= seg[:, None] >= 0
    drop[1:] &= (seg[1:] == seg[:-1])[:, None]                   # never across a round boundary
    guard = (S[:, :, CH["guarding"]] > 0.5) | (S[:, :, CH["wrongblock"]] > 0.5)
    hit = drop & ~guard                                          # unblocked damage
    ev = np.zeros_like(hit)
    for p in range(2):
        h = hit[:, p]
        pos = np.where(h)[0]
        if not len(pos):
            continue
        last = np.empty(len(pos), np.int64)
        last[0] = -10 ** 9
        last[1:] = pos[:-1]
        newseg = np.ones(len(pos), bool)
        newseg[1:] = seg[pos[1:]] != seg[pos[:-1]]
        gap_ok = (pos - last) > refractory
        ev[pos[gap_ok | newseg], p] = True
    return ev


def neutral_mask(S: np.ndarray, seg: np.ndarray, back: int = REFRACTORY) -> np.ndarray:
    """bool [N]: neither player has been hit recently, is in hitstop, or is down.

    The gate that matters: a decision made mid-combo has a near-certain outcome, so pooled metrics
    over all decisions are trivially high.  Neutral decisions are the ones a planner has to choose in.
    """
    n = len(S)
    hp = S[:, :, CH["hp"]]
    drop = np.zeros((n, 2), bool)
    drop[1:] = (hp[:-1] - hp[1:]) > HP_EPS
    anyd = drop.any(1).astype(np.int32)
    cs = np.concatenate([[0], np.cumsum(anyd)])
    lo = np.maximum(np.arange(n) - back + 1, 0)
    recent = (cs[np.arange(n) + 1] - cs[lo]) > 0
    busy = (S[:, :, CH["hitstop"]] > 0).any(1) | (S[:, :, CH["knockdown"]] > 0.5).any(1)
    return (seg >= 0) & ~recent & ~busy


# --------------------------------------------------------------------------------------------------
# labels
# --------------------------------------------------------------------------------------------------

BIG = 2 ** 30         # "no event": larger than any segment-local index (a sentinel that a real index can exceed is a bug; see next_event_steps)


def next_event_steps(ev: np.ndarray, seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per decision row and per player p: steps k >= 1 to the next event ON p, and rows remaining.

    Returns (k [N, 2] int32 with BIG where none in the round, rem [N] int32 rows left in the round).
    """
    n = len(ev)
    k = np.full((n, 2), BIG, np.int32)
    rem = np.zeros(n, np.int32)
    valid = np.where(seg >= 0)[0]
    if not len(valid):
        return k, rem
    cuts = np.where(np.diff(seg[valid]) != 0)[0] + 1
    for run in np.split(valid, cuts):
        a, b = run[0], run[-1] + 1
        # SEGMENT-LOCAL indices. With global row indices the sentinel BIG (10**6) was smaller than the index of
        # any event past row one million, so on a corpus longer than that every later event read as "none":
        # on the 2.3M-row merge the "neither" share climbed from 6% to 88% with the replay index while the
        # event rate stayed at 2/100. (Found 2026-11-11 before the first full-corpus run.)
        loc = np.arange(b - a)
        rem[a:b] = (b - a - 1) - loc
        for p in range(2):
            e = np.where(ev[a:b, p], loc, BIG)
            nxt = np.minimum.accumulate(e[::-1])[::-1]                # first event row >= j
            after = np.append(nxt[1:], BIG)                            # first event row > j
            kk = after - loc
            k[a:b, p] = np.where(after >= BIG, BIG, kk).astype(np.int32)
    return k, rem


def seat_labels(k: np.ndarray, rem: np.ndarray, me: int) -> dict[str, np.ndarray]:
    """From the viewpoint of seat `me`: the first-event outcome at the cap, with censoring.

    outcome 0 = I land first, 1 = the opponent lands first, 2 = neither within CAP (rem >= CAP),
    -1 = unknown (the round ended first, or the two landed on the same row).
    t_ev = step of the event (or CAP for 'neither'), used by the in-chunk hazard loss.
    """
    k_me = k[:, 1 - me]                       # events ON the opponent are mine
    k_op = k[:, me]
    first = np.minimum(k_me, k_op)
    tie = (k_me == k_op) & (k_me < BIG)
    has = (first < BIG) & (first <= CAP) & ~tie
    out = np.full(len(k), -1, np.int8)
    t = np.zeros(len(k), np.int32)
    out[has & (k_me < k_op)] = 0
    out[has & (k_op < k_me)] = 1
    t[has] = first[has]
    none = (first >= BIG) | (first > CAP)
    full = none & (rem >= CAP)
    out[full] = 2
    t[full] = CAP
    # steps known to hold NO event (the hazard loss's "survived" count)
    surv = np.where(has, first - 1, np.where(tie, first - 1, np.minimum(rem, CAP))).astype(np.int32)
    surv = np.where(first > CAP, np.minimum(rem, CAP), surv)
    return {"outcome": out, "t_ev": t, "survived": surv}


def describe(g: Game) -> dict:
    """Counts a human can sanity-check against the game."""
    ev = events(g.S, g.seg)
    k, rem = next_event_steps(ev, g.seg)
    inseg = g.seg >= 0
    nseg = len(np.unique(g.seg[inseg]))
    lab = seat_labels(k, rem, 0)
    o = lab["outcome"]
    return {
        "decisions": len(g), "fighting_decisions": int(inseg.sum()), "rounds": nseg,
        "events_on_p1": int(ev[:, 0].sum()), "events_on_p2": int(ev[:, 1].sum()),
        "events_per_100_decisions": float(100 * ev.sum() / max(inseg.sum(), 1)),
        "outcome_share_seat0": {n: float((o == v).mean()) for n, v in
                                (("me_first", 0), ("opp_first", 1), ("neither", 2), ("unknown", -1))},
        "neutral_share": float(neutral_mask(g.S, g.seg).mean()),
    }


# --------------------------------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------------------------------

def save(g: Game, path: Path) -> None:
    extra = {"ACT": g.ACT} if g.ACT is not None else {}
    np.savez(path, S=g.S, P=g.P, B=g.B, E=g.E, seg=g.seg, names=np.array(g.names), **extra)


def load(path: Path) -> Game:
    d = np.load(path, allow_pickle=False)
    return Game(S=d["S"], P=d["P"], B=d["B"], E=d["E"], seg=d["seg"], names=[str(x) for x in d["names"]],
                ACT=d["ACT"] if "ACT" in d.files else None)


def load_captures(paths: list[Path]) -> Game:
    gs = []
    for i, p in enumerate(paths):
        g = load_capture(Path(p), eid=0)
        if g is not None:
            gs.append(g)
    return concat(gs)


def load_shards(path: Path) -> Game:
    """Shards written by `scripts/hitq_merge.py` -> one Game (P stays float16 in memory; `build_x` upcasts).

    E is the replay's index in replays.json (unique across shards), G its player, SPLIT its train/val/test
    assignment (by player, so one person's habits never straddle a split), CHR the two seats' characters from
    the SITE metadata (seat 0 = server = P1; verified: the KO check, and the `side` seat holds char 16), and
    HAS_HAND whether that replay's capture carried the card hand (the first ~1,000 converted did not).
    """
    import json
    d = Path(path).expanduser()
    table = json.loads((d / "replays.json").read_text())
    ok = lambda k, default: np.array([t.get(k, default) for t in table])
    player = ok("player", -1).astype(np.int64)
    split = np.array([{"train": 0, "val": 1, "test": 2}.get(t.get("split", "train"), 0) for t in table], np.int8)
    chars = np.array([t.get("chars", [-1, -1]) for t in table], np.int16)
    has_hand = ok("has_hand", False).astype(bool)
    keys = ("S", "P", "B", "ACT", "R", "H", "PA")
    cols = {k: [] for k in keys}
    for f in sorted(d.glob("shard_*.npz")):
        z = np.load(f, allow_pickle=False)
        for k in keys:
            if k in z.files:
                cols[k].append(z[k])
    cat = {k: np.concatenate(v) for k, v in cols.items() if v}
    n = len(cat["S"])
    R = cat["R"]
    g = Game(S=cat["S"], P=cat["P"], B=cat["B"], E=R.astype(np.int32), seg=np.zeros(n, np.int32),
             names=[str(t["id"]) for t in table], ACT=cat["ACT"], G=player[R], H=cat.get("H"), PA=cat.get("PA"),
             CHR=chars[R], HAS_HAND=has_hand[R], SPLIT=split[R])
    g.seg = segment(g.S, g.E, np.ones(n, bool))
    return g


def load_any(games: str | None = None, bank: str | None = None, shards: str | None = None) -> Game:
    """A `save()` npz, or the simulator bank cache (S, P, A, E[, V][, names]) -- read, never rebuilt.

    The 25.9M-step cache `sim_corpus_full.npz` keeps A as float32 and has no V (ppo reads it as "all
    valid"); both are handled here.  A is narrowed to uint8 BEFORE `chunks_from_bank` makes its copies,
    which would otherwise be float32 x3 (30 GB).
    """
    if shards:
        return load_shards(Path(shards))
    if games:
        return load(Path(games).expanduser())
    d = np.load(Path(bank).expanduser(), allow_pickle=True)
    A = d["A"]
    if A.dtype != np.uint8:
        A = A.astype(np.uint8)
    V = d["V"] if "V" in d.files else np.ones(len(A), bool)
    names = [str(x) for x in d["names"]] if "names" in d.files else []
    return from_bank(d["S"], d["P"], A, d["E"], V, names)
