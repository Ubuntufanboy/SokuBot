"""TrueSkill (via the `trueskill` package, Microsoft's model) over a list of games, plus a
Bradley-Terry fit as an order-free cross-check.

TrueSkill updates online, so the answer depends on the order the games arrive in. We shuffle the
games, rate them, and repeat: the reported mu/sigma are the mean over orders, and the spread of mu
across orders is reported as its own column (it is an error the sigma does not contain).
Settings that differ from the package defaults, and why:
  tau = 0           frozen checkpoints do not drift; the default tau keeps re-inflating sigma
  draw_probability  0: a round has a winner (double KOs are dropped by records.py)
Anchors are pinned: after every game they are reset to (mu, sigma_anchor), so the scale is
"the anchor is mu_anchor" and its uncertainty is the value we chose, not what it would have shrunk
to. The free fit (no anchors) is returned too: a pinned fit that disagrees with it is distorting.
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

import numpy as np
import trueskill

from .records import Game

BETA = 25.0 / 6.0


def _env(mu=25.0, sigma=25.0 / 3.0):
    return trueskill.TrueSkill(mu=mu, sigma=sigma, beta=BETA, tau=0.0, draw_probability=0.0)


def rate_once(games: list[Game], anchors: dict[str, tuple[float, float]] | None = None,
              seed: int = 0, mu0: float = 25.0, sigma0: float = 25.0 / 3.0) -> dict[str, tuple[float, float]]:
    anchors = anchors or {}
    env = _env(mu0, sigma0)
    order = list(games)
    random.Random(seed).shuffle(order)
    r = {}
    for p in {g.p1 for g in games} | {g.p2 for g in games}:
        r[p] = env.create_rating(*anchors[p]) if p in anchors else env.create_rating()
    for g in order:
        a, b = (g.p1, g.p2) if g.p1_won else (g.p2, g.p1)
        r[a], r[b] = trueskill.rate_1vs1(r[a], r[b], env=env)
        for p in (a, b):
            if p in anchors:
                r[p] = env.create_rating(*anchors[p])
    return {p: (x.mu, x.sigma) for p, x in r.items()}


def rate(games: list[Game], anchors=None, orders: int = 20, seed: int = 0,
         ref: str | None = None) -> dict[str, dict]:
    """Per player: mu, sigma (mean over `orders` shuffles), mu_sd (spread of mu over shuffles), n.
    Without anchors the scale floats from one order to the next; `ref` (default: the first anchor)
    is put back at its first run's mu in every order, so mu_sd measures the spread of the DIFFERENCES."""
    runs = [rate_once(games, anchors, seed + i) for i in range(orders)]
    ref = ref or (next(iter(anchors)) if anchors else None)
    if ref and all(ref in r for r in runs):
        base = runs[0][ref][0]
        runs = [{p: (m - r[ref][0] + base, sg) for p, (m, sg) in r.items()} for r in runs]
    n = Counter()
    for g in games:
        n[g.p1] += 1
        n[g.p2] += 1
    out = {}
    for p in runs[0]:
        mus = np.array([r[p][0] for r in runs])
        sg = np.array([r[p][1] for r in runs])
        out[p] = {"mu": float(mus.mean()), "sigma": float(sg.mean()), "mu_sd": float(mus.std()), "n": n[p]}
    return out


def shift_to(ratings: dict[str, dict], player: str, mu: float = 25.0) -> dict[str, dict]:
    """A free fit is defined up to a constant: put `player` at `mu`."""
    d = mu - ratings[player]["mu"]
    return {p: {**v, "mu": v["mu"] + d} for p, v in ratings.items()}


def ts_elo(dmu: float) -> float:
    """Elo-scale reading of a TrueSkill gap (Phi(x) ~ logistic(1.702 x)): about 50 Elo per mu point."""
    return dmu * 400 / math.log(10) * 1.702 / (math.sqrt(2) * BETA)


def pair_table(games: list[Game]) -> list[dict]:
    """Per unordered pair of rated players: wins of the first (sorted) name, games, and the split by
    chair: `w1`/`n1` = the first player's record when it sat on P1, `w2`/`n2` when it sat on P2."""
    t: dict[tuple[str, str], dict] = {}
    for g in games:
        a, b = sorted((g.p1, g.p2))
        r = t.setdefault((a, b), {"a": a, "b": b, "w": 0, "n": 0, "w1": 0, "n1": 0, "w2": 0, "n2": 0})
        a_won = g.p1_won if g.p1 == a else not g.p1_won
        r["w"] += a_won
        r["n"] += 1
        k = "1" if g.p1 == a else "2"
        r["w" + k] += a_won
        r["n" + k] += 1
    return list(t.values())


def win_prob(a: dict, b: dict) -> float:
    """TrueSkill's P(a beats b) in one game, including both players' uncertainty."""
    denom = math.sqrt(2 * BETA ** 2 + a["sigma"] ** 2 + b["sigma"] ** 2)
    return 0.5 * (1 + math.erf((a["mu"] - b["mu"]) / denom / math.sqrt(2)))


def elo_equivalent(dmu: float) -> float:
    """The Elo difference that gives the same win probability as `dmu` TrueSkill points."""
    p = 0.5 * (1 + math.erf(dmu / (math.sqrt(2) * BETA) / math.sqrt(2)))
    p = min(max(p, 1e-6), 1 - 1e-6)
    return 400 * math.log10(p / (1 - p))


def bradley_terry(games: list[Game], chair: bool = True, ridge: float = 0.05,
                  iters: int = 100) -> tuple[dict[str, float], float]:
    """Order-free MLE: P(P1 beats P2) = sigmoid(th1 - th2 + h), h only on games between two
    checkpoints (the CPU always sits on P2, so a chair term there would just be its strength).
    A small ridge on th keeps unbeaten players finite. Returns ({player: Elo}, h in Elo);
    h is 0 unless some pairing was played with the chairs swapped (else it is not identified)."""
    players = sorted({g.p1 for g in games} | {g.p2 for g in games})
    ix = {p: i for i, p in enumerate(players)}
    n = len(players)
    agg: dict[tuple[int, int], list[int]] = defaultdict(lambda: [0, 0])
    for g in games:
        k = (ix[g.p1], ix[g.p2])
        agg[k][0] += g.p1_won
        agg[k][1] += 1
    keys = list(agg)
    swapped = any((j, i) in agg for (i, j) in keys if i != j)
    use_h = chair and swapped
    F = np.zeros((len(keys), n + 1))
    for r, (i, j) in enumerate(keys):
        F[r, i], F[r, j] = 1.0, -1.0
        if use_h and not players[j].startswith("CPU-"):
            F[r, n] = 1.0
    w = np.array([agg[k][0] for k in keys], float)
    m = np.array([agg[k][1] for k in keys], float)
    pen = np.r_[np.full(n, ridge), 1.0 if not use_h else 1e-9]
    th = np.zeros(n + 1)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(F @ th)))
        grad = F.T @ (w - m * p) - pen * th
        H = F.T @ (F * (m * p * (1 - p))[:, None]) + np.diag(pen)
        step = np.linalg.solve(H, grad)
        th += step
        if np.abs(step).max() < 1e-9:
            break
    k = 400 / math.log(10)
    return {p: float(th[i] * k) for p, i in ix.items()}, float(th[n] * k)


def residuals(games: list[Game], ratings: dict[str, dict], min_games: int = 20) -> list[dict]:
    """Per pairing (chairs pooled): observed P(first beats second) against TrueSkill's prediction.
    Large |z| = the pair is not explained by one scalar skill (an exploiter, or a counter)."""
    pairs: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for g in games:
        a, b = sorted((g.p1, g.p2))
        pairs[(a, b)][0] += (g.p1_won if g.p1 == a else not g.p1_won)
        pairs[(a, b)][1] += 1
    out = []
    for (a, b), (w, n) in pairs.items():
        if n < min_games:
            continue
        p = win_prob(ratings[a], ratings[b])
        z = (w - n * p) / math.sqrt(max(n * p * (1 - p), 1e-9))
        out.append({"a": a, "b": b, "n": n, "obs": w / n, "pred": p, "z": z})
    return sorted(out, key=lambda r: -abs(r["z"]))
