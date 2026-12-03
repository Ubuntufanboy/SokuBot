"""HitQ: an action-conditioned next-hit predictor, small enough to plan with on one core.

    Q(context, a_1..a_K) -> who lands the next hit, as a discrete-time competing-risks model.

WHY THIS SHAPE
--------------
A planner needs something to roll candidate actions through.  The learned state simulator
(`sim_hold.pt`) failed its fidelity gate on exactly what a planner uses -- it barely responds to buttons
(docs/experiments/2026-10-20-sim-fidelity-on-bot-states.md) -- and the real game cannot be branched
at planning time.  A plain V(context) cannot rank candidate actions at all.  So the value net takes the
candidate chunk as an INPUT and predicts the outcome directly: no state is rolled out, which is what makes
the cost per candidate small.

  trunk   GRU over the decision history (a 100-decision context; stateful at inference, so the
          context costs ONE cell step per real decision, not a re-read of 100)
  head    a small GRU over the K candidate chunks, initialised from the trunk state, emitting for each step
          k = 1..K a 3-way hazard (nothing / I hit / the opponent hits) -- the in-chunk part where the
          candidate actions matter -- and, after step K, a 3-way TAIL over the rest of the cap
          (I'm first / the opponent is first / neither).

The opponent's future actions are never an input: the net learns the outcome averaged over how opponents
answered in the data.  Actions after step K are likewise marginalised over the data's behaviour.

THE RISK THIS DESIGN DOES NOT REMOVE
------------------------------------
Q is trained on observational data.  Choosing a button is correlated with what the chooser was about to see,
so Q can be action-INSENSITIVE (the sim was) or confounded (it learns "players who jump in get hit", not
"jumping in gets you hit").  A planner is an optimiser of Q's errors: it will find the chunks where Q is
wrong in its favour.  So `gates()` comes before any live use: does the true action chunk help held-out
log-loss over the same net with the action removed, and does Q reproduce the direction and rough size of
blocking?  Candidates should come from the policy (rerank / local search), not from raw buttons.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.state import CH
from . import hitq_data as hd

K_DEFAULT = 6             # candidate chunk length in decisions (0.5 s): what the planner can afford (docs/experiments/2026-11-10-hit-race-q-mpc.md)
ACT_VOCAB = 1024          # action ids are nominal; the corpus' ids are < 1024
A_DIM = hd.SKIP * hd.BUT  # 50 binary inputs per decision
XCLIP = 5.0
N_CHAR, CARD_VOCAB, PROJ_VOCAB = 20, 224, 1024     # characters 0-19; card ids 0-219 (+1, 0 = none); projectile type ids < 1024
HAND_SLOTS = 5
HAND_NUM = 28             # per player: gauge, count, hand_n + 5 slots x (present, cost, class one-hot x3)


@dataclass(frozen=True)
class Feat:
    """Which inputs the value net sees. Each flag is an ablation arm; everything is observable at decision time.

    own_prev   my previous button chunk (50)                               -- the decision I just made
    opp_prev   the OPPONENT's previous chunk (50). Strictly past (rows <= t), so no leakage; but a live agent
               must carry the opponent's TRUE inputs: rollback netplay shows predicted ones. Check the row.
    chars      both characters, from the site metadata (seat-flipped like everything else)
    act        both players' current action ids (embedded; ids are character-specific, hence `chars`)
    hand       both card hands: gauge/count/hand_n + per slot present, cost, card class, plus a "hand known"
               flag (replays converted before 2026-11-11 02:23 local have none), and the card ids (embedded)
    proj       the type ids of the 4 projectile slots per owner (embedded)
    """
    own_prev: bool = True
    opp_prev: bool = False
    chars: bool = False
    act: bool = False
    hand: bool = False
    proj: bool = False

    def asdict(self) -> dict:
        return dict(self.__dict__)

    @staticmethod
    def parse(text: str) -> "Feat":
        """'chars,act,hand' -> Feat(chars=True, act=True, hand=True); 'all' = every optional input; '' = base."""
        names = {t for t in text.replace("+", ",").split(",") if t}
        if "all" in names:
            names = {"opp_prev", "chars", "act", "hand", "proj"}
        bad = names - {"opp_prev", "chars", "act", "hand", "proj", "own_prev"}
        if bad:
            raise ValueError(f"unknown feature flags {sorted(bad)}")
        return Feat(**{k: True for k in names})


def as_feat(f) -> Feat:
    """Accept a Feat, a dict, or the legacy bool `with_act`."""
    if isinstance(f, Feat):
        return f
    if isinstance(f, dict):
        return Feat(**f)
    return Feat(act=bool(f))


def int_spec(feat: Feat) -> list[tuple[str, int, int, int]]:
    """The integer columns appended after the continuous block, in order: (table, vocab, dim, columns)."""
    spec = []
    if feat.chars:
        spec.append(("char", N_CHAR, 8, 2))
    if feat.act:
        spec.append(("act", ACT_VOCAB, 8, 2))
    if feat.hand:
        spec.append(("card", CARD_VOCAB, 8, 2 * HAND_SLOTS))
    if feat.proj:
        spec.append(("proj", PROJ_VOCAB, 4, 2 * hd.N_SLOTS))
    return spec


def n_int_cols(feat: Feat) -> int:
    return sum(c for _, _, _, c in int_spec(feat))


def n_cont(g: hd.Game, feat: Feat) -> int:
    return (2 * g.S.shape[2] + 2 * g.P.shape[2] * g.P.shape[3] + A_DIM * (int(feat.own_prev) + int(feat.opp_prev))
            + (2 * HAND_NUM + 1 if feat.hand else 0))


def feature_dim(g: hd.Game, feat=False) -> int:
    f = as_feat(feat)
    return n_cont(g, f) + n_int_cols(f)


def seg_starts(seg: np.ndarray) -> np.ndarray:
    """Per row, the first row of its round (-1 for non-fighting rows)."""
    n = len(seg)
    st = np.full(n, -1, np.int64)
    valid = np.where(seg >= 0)[0]
    if not len(valid):
        return st
    cuts = np.where(np.diff(seg[valid]) != 0)[0] + 1
    for run in np.split(valid, cuts):
        st[run] = run[0]
    return st


def _hand_numeric(H: np.ndarray, known: np.ndarray) -> np.ndarray:
    """H int16 [B, L, 14] (one player), known bool [B, L] -> float32 [B, L, HAND_NUM]. Zeros where unknown."""
    hn = np.clip(H[..., 3], 0, HAND_SLOTS)
    out = [H[..., 0:1] / 500.0, H[..., 1:2] / 5.0, hn[..., None] / 5.0]
    for k in range(HAND_SLOTS):
        present = (k < hn)
        cid = H[..., 4 + 2 * k]
        cls = np.clip(cid // 100, 0, 2)
        out += [present[..., None], (H[..., 5 + 2 * k] / 5.0 * present)[..., None],
                *[((cls == c) & present)[..., None] for c in range(3)]]
    x = np.concatenate([np.asarray(o, np.float32) for o in out], axis=-1)
    return x * known[..., None]


def build_x(g: hd.Game, rows: np.ndarray, me: np.ndarray, sstart: np.ndarray, feat=False) -> np.ndarray:
    """rows int [B, L], me int [B] -> float32 [B, L, D].  `me` is first in every pair.

    Layout: [S (2x33) | P (2x4x7) | own prev chunk | opp prev chunk | hand numerics + known flag | integer
    columns: chars, action ids, card ids, projectile type ids]. Every block but S and P is optional (`Feat`),
    and the integer columns are the LAST `n_int_cols` columns (the model embeds them).
    """
    f = as_feat(feat)
    me1 = (me == 1)
    flip = me1[:, None, None, None]
    S = g.S[rows]
    S = np.where(flip, S[:, :, ::-1], S)
    P = g.P[rows]
    P = np.where(flip[..., None], P[:, :, ::-1], P)
    b, l = rows.shape
    blocks = [S.reshape(b, l, -1), P.reshape(b, l, -1)]
    started = ((rows - 1) >= sstart[rows])[:, :, None, None]          # nothing from the previous round
    prev = g.B[np.maximum(rows - 1, 0)]                               # [B, L, 2, 5, 10]
    if f.own_prev:
        own = np.where(me1[:, None, None, None], prev[:, :, 1], prev[:, :, 0]) * started
        blocks.append(own.reshape(b, l, -1).astype(np.float32))
    if f.opp_prev:
        opp = np.where(me1[:, None, None, None], prev[:, :, 0], prev[:, :, 1]) * started
        blocks.append(opp.reshape(b, l, -1).astype(np.float32))
    known = None
    if f.hand:
        if g.H is None or g.HAS_HAND is None:
            raise ValueError("feat.hand but this Game carries no hand")
        known = g.HAS_HAND[rows]                                      # [B, L]
        H = g.H[rows].astype(np.float32)                              # [B, L, 2, 14]
        H = np.where(flip, H[:, :, ::-1], H)
        blocks += [_hand_numeric(H[:, :, 0], known), _hand_numeric(H[:, :, 1], known), known[..., None].astype(np.float32)]
    x = np.concatenate(blocks, axis=2)
    np.nan_to_num(x, copy=False)
    x = np.clip(x, -XCLIP, XCLIP).astype(np.float32)
    ints = []
    sw = lambda a: np.where(me1[:, None, None], a[:, :, ::-1], a)     # swap the 2 seats' columns when me == 1
    if f.chars:
        if g.CHR is None:
            raise ValueError("feat.chars but this Game carries no characters")
        ints.append(np.clip(sw(g.CHR[rows]), 0, N_CHAR - 1))
    if f.act:
        if g.ACT is None:
            raise ValueError("feat.act but this Game carries no action ids")
        ints.append(np.clip(sw(g.ACT[rows]), 0, ACT_VOCAB - 1))
    if f.hand:
        Hh = np.where(flip, g.H[rows][:, :, ::-1], g.H[rows])         # [B, L, 2, 14] int16
        cols = []
        for pl in (0, 1):
            hn = np.clip(Hh[:, :, pl, 3], 0, HAND_SLOTS)
            for k in range(HAND_SLOTS):
                ok = (k < hn) & known
                cols.append(np.where(ok, np.clip(Hh[:, :, pl, 4 + 2 * k] + 1, 1, CARD_VOCAB - 1), 0))
        ints.append(np.stack(cols, axis=2))
    if f.proj:
        if g.PA is None:
            raise ValueError("feat.proj but this Game carries no projectile type ids")
        pa = np.where(flip, g.PA[rows][:, :, ::-1], g.PA[rows])       # [B, L, 2, 4]
        ints.append(np.clip(pa.reshape(b, l, -1), 0, PROJ_VOCAB - 1))
    if ints:
        x = np.concatenate([x] + [i.astype(np.float32) for i in ints], axis=2)
    return x


def build_actions(g: hd.Game, rows: np.ndarray, me: np.ndarray, seg_end: np.ndarray,
                  K: int) -> np.ndarray:
    """The chunks of decisions t..t+K-1 for rows t [M], seat `me` -> float32 [M, K, 50].

    Steps past the end of the round are zero: no input exists for them and the labels do not cover them.
    """
    idx = rows[:, None] + np.arange(K)[None, :]
    inside = idx <= seg_end[rows][:, None]
    c = g.B[np.minimum(idx, len(g) - 1)]                           # [M, K, 2, 5, 10]
    c = np.where((me == 1)[:, None, None, None], c[:, :, 1], c[:, :, 0])
    return (c.reshape(len(rows), K, -1) * inside[:, :, None]).astype(np.float32)


def seg_ends(seg: np.ndarray) -> np.ndarray:
    n = len(seg)
    en = np.full(n, -1, np.int64)
    valid = np.where(seg >= 0)[0]
    if not len(valid):
        return en
    cuts = np.where(np.diff(seg[valid]) != 0)[0] + 1
    for run in np.split(valid, cuts):
        en[run] = run[-1]
    return en


# --------------------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------------------

class HitQ(nn.Module):
    def __init__(self, d_in: int, d: int = 128, dd: int = 96, K: int = K_DEFAULT,
                 use_actions: bool = True, dropout: float = 0.1, act_ids: bool = False,
                 ints: list | None = None):
        """`d_in` counts EVERY input column. The last `sum(columns)` of them are integer ids described by
        `ints` = [(table, vocab, dim, columns), ...] (see `int_spec`); each is embedded and concatenated onto the
        continuous block. `act_ids=True` is the legacy shorthand for the action-id table."""
        super().__init__()
        self.d_in, self.d, self.dd, self.K, self.use_actions = d_in, d, dd, K, use_actions
        if ints is None:
            ints = [("act", ACT_VOCAB, 8, 2)] if act_ids else []
        self.ints = [tuple(t) for t in ints]
        self.n_int = sum(t[3] for t in self.ints)
        self.emb = nn.ModuleDict({name: nn.Embedding(vocab, dim, padding_idx=0 if name in ("card", "proj") else None)
                                  for name, vocab, dim, _ in self.ints})
        emb_out = sum(t[2] * t[3] for t in self.ints)
        self.inp = nn.Sequential(nn.Linear(d_in - self.n_int + emb_out, d), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(d, d))
        self.trunk = nn.GRU(d, d, batch_first=True)
        self.h2d = nn.Linear(d, dd)
        self.ctx = nn.Linear(d, dd)
        self.a_emb = nn.Sequential(nn.Linear(A_DIM + 1, dd), nn.GELU())   # + a "this chunk is given" bit
        self.dec = nn.GRUCell(2 * dd, dd)
        self.haz = nn.Linear(dd, 3)       # nothing / I hit / the opponent hits
        self.tail = nn.Linear(dd, 3)      # I'm first / the opponent is first / neither (by the cap)

    # ---- trunk ----
    def encode(self, x: torch.Tensor, h0: torch.Tensor | None = None):
        """x [B, L, d_in] -> (H [B, L, d], hN [1, B, d])."""
        if self.n_int:
            ids = x[..., self.d_in - self.n_int:].long()
            parts, o = [x[..., :self.d_in - self.n_int]], 0
            for name, _vocab, _dim, cols in self.ints:
                parts.append(self.emb[name](ids[..., o:o + cols]).flatten(-2))
                o += cols
            x = torch.cat(parts, -1)
        return self.trunk(self.inp(x), h0)

    # ---- head ----
    def head(self, H: torch.Tensor, acts: torch.Tensor, j: torch.Tensor | int | None = None):
        """H [M, d] context states, acts [M, K, 50] -> (hazard logits [M, K, 3], tail logits [M, 3]).

        `j` is how many of the K chunks are GIVEN (None: all).  Chunks after the first j are zeroed and
        flagged absent, so the net marginalises over them.  Why this exists: in the data, chunk i (i >= 2)
        was pressed after the player saw the next rows, so it reveals what the opponent did in between;
        a net that reads it scores well without any causal signal, and at planning time the later chunks
        are open-loop guesses it would misread.  Trained at every j, gated at j = 1.
        """
        m, k, _ = acts.shape
        if j is None:
            j = k
        if not torch.is_tensor(j):
            j = torch.full((m,), int(j), dtype=torch.long, device=H.device)
        given = (torch.arange(k, device=H.device)[None, :] < j[:, None]).float()      # [M, K]
        if not self.use_actions:
            given = torch.zeros_like(given)
        acts = torch.cat([acts * given[:, :, None], given[:, :, None]], 2)
        c = self.ctx(H)
        h = torch.tanh(self.h2d(H))
        ae = self.a_emb(acts)                                        # [M, K, dd]
        hz = []
        for i in range(k):
            h = self.dec(torch.cat([ae[:, i], c], 1), h)
            hz.append(self.haz(h))
        return torch.stack(hz, 1), self.tail(h)


def outcome_probs(hz: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
    """-> [M, 3] = P(I'm first by the cap, the opponent is first, neither)."""
    p = F.softmax(hz, -1)                                           # [M, K, 3]
    surv = torch.cumprod(1 - p[..., 1] - p[..., 2], 1)              # survived through step k
    prev = torch.cat([torch.ones_like(surv[:, :1]), surv[:, :-1]], 1)
    me_in = (prev * p[..., 1]).sum(1)
    op_in = (prev * p[..., 2]).sum(1)
    s_end = surv[:, -1]
    t = F.softmax(tail, -1)
    return torch.stack([me_in + s_end * t[:, 0], op_in + s_end * t[:, 1], s_end * t[:, 2]], 1)


def value(hz: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
    """The planner's scalar: P(I'm first) - P(the opponent is first)."""
    p = outcome_probs(hz, tail)
    return p[:, 0] - p[:, 1]


def nll_terms(hz, tail, outcome, t_ev, survived):
    """Per-sample NLL of the in-chunk hazards and of the tail, with censoring (see hitq_data.seat_labels).

    Returns (haz_nll [M], tail_nll [M], tail_mask [M]); the hazard term is masked internally.
    """
    m, k, _ = hz.shape
    step = torch.arange(1, k + 1, device=hz.device)[None, :]
    none_m = step <= survived[:, None]
    ev_m = ((outcome[:, None] == 0) | (outcome[:, None] == 1)) & (step == t_ev[:, None])
    tgt = torch.zeros(m, k, dtype=torch.long, device=hz.device)
    tgt = torch.where(ev_m & (outcome[:, None] == 0), torch.ones_like(tgt), tgt)
    tgt = torch.where(ev_m & (outcome[:, None] == 1), torch.full_like(tgt, 2), tgt)
    ce = F.cross_entropy(hz.reshape(-1, 3), tgt.reshape(-1), reduction="none").reshape(m, k)
    haz = (ce * (none_m | ev_m)).sum(1)
    # tail: only when every in-chunk step is known to be uneventful and the cap outcome is known
    tmask = (survived >= k) & (outcome >= 0) & ~(((outcome == 0) | (outcome == 1)) & (t_ev <= k))
    ttgt = torch.where(outcome == 2, torch.full_like(outcome, 2), outcome).clamp(min=0).long()
    tl = F.cross_entropy(tail, ttgt, reduction="none")
    return haz, tl * tmask, tmask


# --------------------------------------------------------------------------------------------------
# sampling windows for training
# --------------------------------------------------------------------------------------------------

class Corpus:
    """A Game plus everything derived once: events, labels per seat, round bounds."""

    def __init__(self, g: hd.Game, K: int = K_DEFAULT, with_act: bool = False, feat=None):
        self.feat = as_feat(feat if feat is not None else with_act)
        self.g, self.K, self.with_act = g, K, self.feat.act
        self.ev = hd.events(g.S, g.seg)
        k, rem = hd.next_event_steps(self.ev, g.seg)
        self.k, self.rem = k, rem
        self.lab = [hd.seat_labels(k, rem, m) for m in (0, 1)]
        self.sstart = seg_starts(g.seg)
        self.send = seg_ends(g.seg)
        self.neutral = hd.neutral_mask(g.S, g.seg)
        self.d_in = feature_dim(g, self.feat)
        # the Cirno seat, per decision row: the deployment seat. Gates report it separately.
        self.cirno = (g.CHR == 16) if g.CHR is not None else None

    def segments(self, rows_ok: np.ndarray | None = None, min_len: int = 0):
        """[(a, b)] half-open row ranges of rounds, optionally only those whose replay passes rows_ok."""
        seg, out = self.g.seg, []
        valid = np.where(seg >= 0)[0]
        cuts = np.where(np.diff(seg[valid]) != 0)[0] + 1
        for run in np.split(valid, cuts):
            a, b = int(run[0]), int(run[-1]) + 1
            if b - a < min_len:
                continue
            if rows_ok is not None and not rows_ok[a]:
                continue
            out.append((a, b))
        return out


class Sampler:
    """Random windows of W decisions inside one round, both seats, positions >= burn supervised."""

    def __init__(self, corp: Corpus, rows_ok: np.ndarray, W: int, burn: int, npos: int, seed: int):
        self.c, self.W, self.burn, self.npos = corp, W, burn, npos
        self.rng = np.random.default_rng(seed)
        self.segs = corp.segments(rows_ok, min_len=W + 1)
        if not self.segs:
            raise SystemExit("no training round is long enough for the window")
        w = np.array([b - a - W + 1 for a, b in self.segs], float)
        self.p = w / w.sum()

    def batch(self, B: int):
        c, W, K = self.c, self.W, self.c.K
        si = self.rng.choice(len(self.segs), size=B, p=self.p)
        starts = np.array([self.rng.integers(self.segs[i][0], self.segs[i][1] - W + 1) for i in si])
        me = self.rng.integers(0, 2, size=B)
        rows = starts[:, None] + np.arange(W)[None, :]
        x = build_x(c.g, rows, me, c.sstart, c.feat)
        pos = np.stack([self.rng.choice(np.arange(self.burn, W), size=self.npos, replace=False)
                        for _ in range(B)])                                  # [B, npos]
        prow = (starts[:, None] + pos).reshape(-1)
        pme = np.repeat(me, self.npos)
        acts = build_actions(c.g, prow, pme, c.send, K)
        lab = {key: np.where(pme == 0, c.lab[0][key][prow], c.lab[1][key][prow])
               for key in ("outcome", "t_ev", "survived")}
        j = self.rng.integers(1, K + 1, size=len(prow))            # chunks given, per sample
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        return (t(x), t(pos), t(acts), t(lab["outcome"].astype(np.int64)),
                t(lab["t_ev"].astype(np.int64)), t(lab["survived"].astype(np.int64)), t(j.astype(np.int64)))


def train_loss(model: HitQ, batch) -> tuple[torch.Tensor, dict]:
    dev = next(model.parameters()).device
    x, pos, acts, outcome, t_ev, surv, j = (t.to(dev) for t in batch)
    H, _ = model.encode(x)
    B = x.shape[0]
    Hsel = H[torch.arange(B, device=dev)[:, None], pos].reshape(-1, model.d)
    hz, tail = model.head(Hsel, acts, j)
    haz, tl, tm = nll_terms(hz, tail, outcome, t_ev, surv)
    loss = haz.mean() + tl.sum() / max(int(tm.sum()), 1)
    return loss, {"haz": float(haz.detach().mean()), "tail": float(tl.detach().sum() / max(int(tm.sum()), 1))}


# --------------------------------------------------------------------------------------------------
# evaluation: whole rounds, stateful, exactly as inference runs the trunk
# --------------------------------------------------------------------------------------------------

@torch.no_grad()
def predict_rounds(model: HitQ, corp: Corpus, segs, mode: str = "real", j: int | None = None,
                   min_ctx: int = 30, chunk: int = 4096, seed: int = 0):
    """Run each round once through the trunk, score every decision with row >= min_ctx.

    j: how many of the K candidate chunks the net is GIVEN (None = all K).  The causal gate is j = 1.
    mode:
      "real"        the actual chunks t..t+K-1
      "other_round" chunks from the SAME seat in a different round of `segs` -- right statistics, no
                    information about this decision's future.  THE control to use.
    NOT a valid control: chunks from LATER in the same round.  What a player presses 3 s ahead reflects
    what happened in between (a hit-confirm string, a knockdown setup), so it carries the outcome: in the
    first pilot that "shuffled" control scored BETTER than the real chunks (AUC .67 vs .59).
    """
    model.eval()
    dev = next(model.parameters()).device
    g, K = corp.g, corp.K
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("row", "seat", "p", "outcome", "neutral", "value", "cirno")}
    for si, (a, b) in enumerate(segs):
        n = b - a
        if n <= min_ctx:
            continue
        rows = np.arange(a, b)
        for m in (0, 1):
            x = build_x(g, rows[None, :], np.array([m]), corp.sstart, corp.feat)
            H, _ = model.encode(torch.from_numpy(x).to(dev))
            H = H[0, min_ctx:]
            rr = rows[min_ctx:]
            if mode == "other_round" and len(segs) > 1:
                o = (si + 1 + int(rng.integers(0, len(segs) - 1))) % len(segs)
                a2, b2 = segs[o]
                src = a2 + ((rr - a) % (b2 - a2))
                acts = build_actions(g, src, np.full(len(rr), m), corp.send, K)
            else:
                acts = build_actions(g, rr, np.full(len(rr), m), corp.send, K)
            ps = []
            for i in range(0, len(rr), chunk):
                hz, tail = model.head(H[i:i + chunk], torch.from_numpy(acts[i:i + chunk]).to(dev), j)
                ps.append(outcome_probs(hz, tail))
            p = torch.cat(ps).cpu().numpy()
            out["row"].append(rr); out["seat"].append(np.full(len(rr), m)); out["p"].append(p)
            out["cirno"].append(corp.cirno[rr, m] if corp.cirno is not None else np.zeros(len(rr), bool))
            out["outcome"].append(corp.lab[m]["outcome"][rr]); out["neutral"].append(corp.neutral[rr])
            out["value"].append(p[:, 0] - p[:, 1])
    return {k: np.concatenate(v) for k, v in out.items()}


def score(pred: dict, subset: np.ndarray | None = None) -> dict:
    """Cap-outcome log-loss (3 classes), plus AUC of 'I land first' and 'they land first'."""
    ok = pred["outcome"] >= 0
    if subset is not None:
        ok &= subset
    y, p = pred["outcome"][ok].astype(int), np.clip(pred["p"][ok], 1e-6, 1)
    if not len(y):
        return {"n": 0}
    return {"n": int(len(y)), "nll": float(-np.log(p[np.arange(len(y)), y]).mean()),
            "auc_me": auc(p[:, 0], y == 0), "auc_opp": auc(p[:, 1], y == 1),
            "base_me": float((y == 0).mean())}


def auc(s: np.ndarray, pos: np.ndarray) -> float:
    pos = pos.astype(bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    # average ranks over ties
    ss = s[order]; i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def marginal_nll(pred_ref: dict, pred_tr_outcomes: np.ndarray, subset: np.ndarray | None = None) -> float:
    """NLL of a constant 3-class prior fitted on training outcomes (the floor any model must beat)."""
    y = pred_tr_outcomes[pred_tr_outcomes >= 0].astype(int)
    pri = np.bincount(y, minlength=3) / len(y)
    ok = pred_ref["outcome"] >= 0
    if subset is not None:
        ok &= subset
    yy = pred_ref["outcome"][ok].astype(int)
    return float(-np.log(np.clip(pri[yy], 1e-6, 1)).mean())


# --------------------------------------------------------------------------------------------------
# planner pieces: scoring candidates, and a mutation refinement that stays near the proposals
# --------------------------------------------------------------------------------------------------

@torch.no_grad()
def score_candidates(model: HitQ, H: torch.Tensor, acts: torch.Tensor, j: int | None = None) -> torch.Tensor:
    """H [d] one context state (the trunk's last output), acts [N, K, 50] -> value [N].

    `j` = how many leading chunks of each candidate are real; the rest are marginalised (plan with j = 1-2).
    """
    hz, tail = model.head(H[None].expand(len(acts), -1), acts, j)
    return value(hz, tail)


@torch.no_grad()
def refine(model: HitQ, H: torch.Tensor, cand: torch.Tensor, rounds: int = 2, keep: int = 8,
           flip_p: float = 0.04, gen: torch.Generator | None = None, j: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """CEM-flavoured local search over BINARY chunks: keep the best `keep`, mutate them, re-score.

    The proposals come from the policy (so Q is only asked about plausible chunks); mutation is a small
    bit-flip rate, so the search cannot wander to input patterns the net never saw.  This is a (mu+lambda)
    evolutionary step rather than a Gaussian CEM: a Gaussian over 50*K binary inputs has no meaning, and
    refitting Bernoulli marginals over elites would discard the within-chunk timing the policy produced.
    Returns (best chunk [K, 50], its value).
    """
    n = len(cand)
    v = score_candidates(model, H, cand, j)
    for _ in range(rounds):
        top = v.topk(min(keep, n)).indices
        parents = cand[top]
        reps = max(n // len(top), 1)
        kids = parents.repeat_interleave(reps, 0)
        flip = (torch.rand(kids.shape, generator=gen) < flip_p).float()
        kids = (kids + flip) % 2
        kv = score_candidates(model, H, kids, j)
        cand = torch.cat([cand, kids]); v = torch.cat([v, kv])
        top = v.topk(n).indices
        cand, v = cand[top], v[top]
    best = int(v.argmax())
    return cand[best], v[best]
