"""Offline re-measurement of gradient signal and noise on SUBSETS ("views") of saved batches.

`diagnostics.Collector(save_dir=...)` writes every collected batch whole. This module re-scores a
batch under the frozen policy and, for each VIEW (a subset of its rows) and each loss term, takes
the gradient of that subset's contribution. Everything is kept as inner products (Gram matrices),
exactly as in diagnostics.py, so a view costs one backward pass per term and chunk, not a re-run
of the games.

NORMALISATION. A view's gradient is the SUM of its rows' per-row gradients divided by the FULL
batch size N (not by the view's row count). Contributions then add: for views that partition the
rows (stunned + committed + free, or top 2.5% + the rest) the view gradients sum to the full
gradient, so shares of signal and of gradient energy are exact decompositions. The per-row mean
of a view is its contribution times N / n_view.

SIGNAL AND NOISE. Per batch b the view's gradient is g_b = G + e_b. Two estimators of |G|^2:
  * across batches:  E<g_a, g_b> over a != b            (needs independent batches; pairs from
                     DIFFERENT collection runs share no game slot, actor or pool draw)
  * within a batch:  C^2 * E<s_c, s_c'> over distinct chunks of whole games (s_c = chunk sums)
and noise = E|g_b|^2 - |G|^2, SNR = |G|^2 / noise. They differ when games are not exchangeable
across batches (slot persistence) or across chunks; reporting both is the point.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from sokubot.data.state import CH, PF, STATE_CHANNELS
from sokubot.rl.actclass import action_class
from sokubot.rl.diagnostics import TERMS, chunk_rows
from sokubot.rl.grpo import _anchored_kl

TOP_FRAC = 0.025


# ---------------------------------------------------------------------------------------------
# views: name -> boolean mask over a batch's rows
# ---------------------------------------------------------------------------------------------
def _hash_keep(gid: np.ndarray, frac: float) -> np.ndarray:
    """A stable per-game coin: keeps a fraction of whole games."""
    h = (gid.astype(np.int64) * 2654435761 % 2 ** 32) / 2 ** 32
    return h < frac


def _tag_is(sh: dict, tags: dict[str, int], pred) -> np.ndarray:
    codes = [c for name, c in tags.items() if pred(name)]
    return np.isin(sh["tag"], codes) if codes else np.zeros(len(sh["adv"]), bool)


THREAT_VIEWS = ("thr_opp", "thr_proj", "threat", "nothreat", "near", "near_threat", "near_nothreat",
                "far_nothreat")


def threat_masks(sh: dict, st: dict) -> dict[str, np.ndarray]:
    """PRE-ACTION threat features from the last observed frame (nothing that depends on the action
    just taken, unlike the transition views): the opponent has a live hitbox, a projectile aimed at
    me carries one, and the separation. `st` = the checkpoint's StateObs buffers + `slots`."""
    last = sh["obs"][:, -1].astype(np.float32)
    n, N = len(last), len(STATE_CHANNELS)
    s_mu, s_sd, p_mu, p_sd = (np.asarray(st[k], np.float32) for k in ("s_mu", "s_sd", "p_mu", "p_sd"))
    raw = lambda ch, off: last[:, off + ch] * s_sd[ch] + s_mu[ch]                           # noqa: E731
    opp_hit = raw(CH["hitboxes"], N) > 0.05
    slots = int(st["slots"])
    p_in = last[:, 2 * N:2 * N + slots * len(PF)].reshape(n, slots, len(PF)) * p_sd + p_mu    # aimed at me
    proj = ((p_in[..., PF["present"]] > 0.5) & (p_in[..., PF["hb"]] > 0.5) & (p_in[..., PF["closing"]] > 0)).any(1)
    near = np.abs(raw(CH["dx"], 0)) < 0.15
    thr = opp_hit | proj
    return {"thr_opp": opp_hit, "thr_proj": proj, "threat": thr, "nothreat": ~thr, "near": near,
            "near_threat": near & thr, "near_nothreat": near & ~thr, "far_nothreat": ~near & ~thr}


def make_views(names: list[str], sh: dict, seg_len: int, tags: dict[str, int] | None,
               obs_stats: dict | None = None) -> dict[str, np.ndarray]:
    """`sh` is one saved batch (npz arrays); `tags` the run's opponent-tag codes (meta.json). A view
    is a per-row weight in [0, 1] (a boolean subset, or a winsorising weight). Unknown names raise:
    a typo must not become a silent empty view."""
    n = len(sh["adv"])
    tags = tags or {}
    cls = action_class(sh["aid"][:, 0])
    me = sh["aid"][:, 0]
    pos = np.arange(n) % seg_len
    is_com = _tag_is(sh, tags, lambda t: t == "com")
    absadv = np.abs(sh["adv"])
    # the NEXT decision's class, within the segment (the last row of a segment has none: it is in no
    # transition view). A stun that ends inside the decision, or one that begins in it, is where
    # the player's input can matter.
    nxt = np.full(n, -2, np.int8)
    c2 = cls.reshape(-1, seg_len)
    nxt.reshape(-1, seg_len)[:, :-1] = c2[:, 1:]
    has_next = nxt != -2
    wins = lambda q: np.minimum(1.0, np.quantile(absadv, q) / np.maximum(absadv, 1e-12))   # noqa: E731
    top = absadv >= np.quantile(absadv, 1 - TOP_FRAC)
    top1 = absadv >= np.quantile(absadv, 0.99)
    top10 = absadv >= np.quantile(absadv, 0.90)
    base = {
        "all": np.ones(n, bool),
        # my own action class at the decision (actclass.py)
        "free": cls == 0, "stunned": cls == 1, "committed": cls == 2,
        "nonstunned": cls != 1, "canact": cls == 0,
        # action-id bands (rules.py): what the player is doing
        "hit": (me >= 50) & (me < 150), "block": (me >= 150) & (me < 167), "tech": (me >= 167) & (me < 200),
        "dash": (me >= 200) & (me < 300), "normal": (me >= 300) & (me < 400), "skill": (me >= 400) & (me < 600),
        "spell": me >= 600,
        # transitions of the stun state across the decision
        "stun_enter": has_next & (cls != 1) & (nxt == 1), "stun_exit": has_next & (cls == 1) & (nxt != 1),
        "stun_stay": has_next & (cls == 1) & (nxt == 1), "move_end": has_next & (cls == 2) & (nxt != 2),
        "move_stay": has_next & (cls == 2) & (nxt == 2),
        # who the opponent is
        "self": _tag_is(sh, tags, lambda t: t.startswith("self_")),
        "ppos0": _tag_is(sh, tags, lambda t: t.startswith("policy_v")),
        "bc": _tag_is(sh, tags, lambda t: t.startswith("bc-")),
        # advantage clipping: weight min(1, p-th percentile of |A| / |A|) instead of dropping the rows
        "wins99": wins(0.99), "wins97.5": wins(0.975), "wins90": wins(0.90),
        # which games
        "com": is_com, "no_com": ~is_com, "com25": is_com & _hash_keep(sh["gid"], 0.25),
        # decisions within a segment (neighbours are 0.94 autocorrelated)
        "stride2": pos % 2 == 0, "stride4": pos % 4 == 0, "stride8": pos % 8 == 0, "stride16": pos % 16 == 0,
        # where the advantage energy sits
        "top2.5": top, "rest97.5": ~top, "top1": top1, "rest99": ~top1, "top10": top10, "rest90": ~top10,
    }
    if obs_stats is not None and any(nm in THREAT_VIEWS for nm in names):
        base.update(threat_masks(sh, obs_stats))
    # the cheaper fixes, applied cumulatively
    base["fix1"] = base["no_com"]
    base["fix2"] = base["no_com"] & base["nonstunned"]
    base["fix3"] = base["fix2"] & base["stride4"]
    base["fix2b"] = base["com25"] | base["no_com"]
    out = {}
    for nm in names:
        if nm not in base:
            raise KeyError(f"unknown view {nm!r}; known: {sorted(base)}")
        out[nm] = base[nm].astype(np.float32)
    return out


# ---------------------------------------------------------------------------------------------
# gradients
# ---------------------------------------------------------------------------------------------
def gram_blocked(vecs: torch.Tensor, block: int = 1 << 18) -> np.ndarray:
    """vecs [n, P] float32 -> [n, n] float64, accumulated in double over column blocks (a float32
    dot of millions of terms is good to ~1e-4, double is cheap enough here)."""
    n, P = vecs.shape
    g = torch.zeros(n, n, dtype=torch.float64)
    for s in range(0, P, block):
        b = vecs[:, s:s + block].double()
        g += b @ b.T
    return g.numpy()


def cross_gram(a: torch.Tensor, b: torch.Tensor, block: int = 1 << 18) -> np.ndarray:
    g = torch.zeros(len(a), len(b), dtype=torch.float64)
    for s in range(0, a.shape[1], block):
        g += a[:, s:s + block].double() @ b[:, s:s + block].double().T
    return g.numpy()


def batch_cross_gram(batch_vecs: list[torch.Tensor], block: int = 1 << 17) -> np.ndarray:
    """Gram of all (view-term, batch) vectors, [VT*K, VT*K] with index vt * K + b, built over column
    blocks so the K stacked copies never exist at once."""
    K, VT, P = len(batch_vecs), *batch_vecs[0].shape
    g = torch.zeros(VT * K, VT * K, dtype=torch.float64)
    for s in range(0, P, block):
        x = torch.stack([bv[:, s:s + block] for bv in batch_vecs], 1).reshape(VT * K, -1).double()
        g += x @ x.T
    return g.numpy()


def chunk_view_grads(policy, reference, sh: dict, idx: np.ndarray, masks: dict[str, np.ndarray],
                     cfg, ent_alpha: float, n_norm: int) -> tuple[dict, dict]:
    """Gradients of every (view, term) over the rows `idx` (one chunk), each the SUM over the
    view's rows in the chunk divided by `n_norm`. Returns ({(view, term): flat float32}, scalars)."""
    obs = torch.from_numpy(sh["obs"][idx].astype(np.float32))
    act = torch.from_numpy(sh["act"][idx].astype(np.float32))
    side = torch.zeros(len(idx), dtype=torch.long)
    adv = torch.from_numpy(sh["adv"][idx].astype(np.float32))
    old = torch.from_numpy(sh["logp_old"][idx].astype(np.float32))
    tempered = "temp" in sh
    if tempered:
        t = torch.from_numpy(sh["temp"][idx])[:, None, None]
        tb = torch.from_numpy(sh["temp_btn"][idx])[:, None, None]
        policy.temperature = reference.temperature = t
        policy.temperature_btn = reference.temperature_btn = tb
    try:
        logp, ent = policy.log_prob_of(obs, side, act)
        with torch.no_grad():
            ref_logp, _ = reference.log_prob_of(obs, side, act)
    finally:
        policy.temperature = reference.temperature = 1.0
        policy.temperature_btn = reference.temperature_btn = None
    log_ratio = (logp - old).clamp(-cfg.max_log_ratio, cfg.max_log_ratio)
    per_row = {"pg": -(torch.exp(log_ratio) * adv),
               "anchor": cfg.kl_ref_coef * _anchored_kl(ref_logp - logp, cfg.max_log_ratio),
               "ent": -(cfg.entropy_coef + ent_alpha) * ent}
    params = [p for p in policy.parameters() if p.requires_grad]
    out = {}
    for v, m in masks.items():
        w = torch.from_numpy(m[idx])
        if not w.any():
            for term in TERMS:
                out[(v, term)] = torch.zeros(sum(p.numel() for p in params))
            continue
        for term in TERMS:
            loss = (w * per_row[term]).sum() / n_norm
            gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            out[(v, term)] = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                                        for g, p in zip(gs, params)]).detach()
    sc = {"abs_log_ratio": float(log_ratio.detach().abs().mean()), "entropy": float(ent.detach().mean())}
    return out, sc


def load_shard(path: Path) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def measure(shard_paths: list[tuple[int, Path]], policy, reference, cfg, ent_alpha: float,
            views: list[str], seg_len: int, chunks: int, tags: dict[int, dict[str, int]],
            log=print, obs_stats: dict | None = None) -> dict:
    """Run every shard (run index, path) through `chunk_view_grads`. Returns the arrays that
    scripts/diag_views_report.py reads."""
    V, T = len(views), len(TERMS)
    within, counts, runs, scal = [], [], [], []
    batch_vecs: list[torch.Tensor] = []                 # per batch [V*T, P] float32 (view-major, term-minor)
    row_stats = []
    for bi, (run, path) in enumerate(shard_paths):
        sh = load_shard(path)
        n = len(sh["adv"])
        masks = make_views(views, sh, seg_len, tags.get(run), obs_stats)
        gids = list(sh["gid"][::seg_len])
        idxs = chunk_rows(n, seg_len, gids, chunks)
        units, sums = [], None
        scs = []
        for c, ix in enumerate(idxs):
            g, sc = chunk_view_grads(policy, reference, sh, ix, masks, cfg, ent_alpha, n)
            scs.append(sc)
            # unit order: view-major, term, chunk-minor -> ((v * T + t) * C + c)
            units.append(torch.stack([g[(v, t)] for v in views for t in TERMS]))      # [V*T, P]
            sums = units[-1].clone() if sums is None else sums + units[-1]
        U = torch.stack(units, 1)                                                      # [V*T, C, P]
        within.append(gram_blocked(U.reshape(V * T * chunks, -1)))
        batch_vecs.append(sums)
        counts.append([[float(m[ix].sum()) for ix in idxs] for m in masks.values()])
        runs.append(run)
        scal.append({k: float(np.mean([s[k] for s in scs])) for k in scs[0]})
        row_stats.append({"n": n, "view_rows": [float(m.sum()) for m in masks.values()],
                          "adv_sq": [float(((sh["adv_raw"].astype(np.float64) * m) ** 2).sum()) for m in masks.values()]})
        log(f"batch {bi + 1}/{len(shard_paths)} ({path.parent.name}/{path.name}): |log ratio| "
            f"{scal[-1]['abs_log_ratio']:.2e}, view rows {row_stats[-1]['view_rows']}")
    K = len(batch_vecs)
    cross = batch_cross_gram(batch_vecs)                                               # index (vt * K + b)
    return {"views": np.asarray(views), "terms": np.asarray(TERMS), "within": np.stack(within),
            "cross": cross, "counts": np.asarray(counts), "runs": np.asarray(runs),
            "chunks": chunks, "batches": K, "n_rows": np.asarray([r["n"] for r in row_stats]),
            "view_rows": np.asarray([r["view_rows"] for r in row_stats]),
            "adv_sq": np.asarray([r["adv_sq"] for r in row_stats]),
            "abs_log_ratio": np.asarray([s["abs_log_ratio"] for s in scal])}
