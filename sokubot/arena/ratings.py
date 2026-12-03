"""TrueSkill for the arena, twice over.

`Online`: the 20 CURRENT policies, updated match by match with TrueSkill's default dynamics (tau),
because they keep training. A live standing, not a measurement.

`ladder_fit`: the Cirno ladder. Every player in it is FROZEN (Cirno snapshots, the fixed Cirno
anchors, the start-of-self-play cast), so it is refit from all eval matches with tau = 0, averaged
over shuffled orders (sokubot.rating.skill.rate), then shifted so the BC Cirno clone sits at mu 25
(a free fit first: pinning an anchor during the fit distorted every rating, 2026-10-22). Elo is
relative to that clone.
"""
from __future__ import annotations

import trueskill

from sokubot.rating import skill
from sokubot.rating.records import Game

ANCHOR = "bc-cirno"
START = "cirno@g000000"       # the Cirno self-play started from (sp1-3M's weights)


class Online:
    def __init__(self, labels: list[str]):
        self.env = trueskill.TrueSkill(draw_probability=0.0)
        self.r = {x: self.env.create_rating() for x in labels}

    def update(self, a: str, b: str, a_won: bool) -> None:
        w, l = (a, b) if a_won else (b, a)
        self.r[w], self.r[l] = trueskill.rate_1vs1(self.r[w], self.r[l], env=self.env)

    def table(self) -> dict[str, tuple[float, float]]:
        return {k: (v.mu, v.sigma) for k, v in self.r.items()}


def ladder_fit(games: list[tuple[str, str, bool]], orders: int = 3, seed: int = 0) -> dict[str, dict]:
    """games: (player on chair 0, player on chair 1, chair 0 won) -> {label: {mu, sigma, elo,
    elo_sd, n}}. `elo` is relative to the anchor (0), or to mu 25 before the anchor has played."""
    if not games:
        return {}
    fit = skill.rate([Game(a, b, w) for a, b, w in games], orders=orders, seed=seed)
    if ANCHOR in fit:
        fit = skill.shift_to(fit, ANCHOR, 25.0)
    for v in fit.values():
        v["elo"] = skill.ts_elo(v["mu"] - 25.0)
        v["elo_sd"] = skill.ts_elo(v["sigma"])
    return fit


def smooth(values: list[float], weights: list[float], half: int = 4) -> list[float]:
    """Weighted moving average over +-`half` neighbours: single snapshots carry ~24 matches, so the
    trend is the signal and the raw maximum is mostly the luckiest draw."""
    out = []
    for i in range(len(values)):
        lo, hi = max(0, i - half), min(len(values), i + half + 1)
        w = sum(weights[lo:hi])
        out.append(sum(v * q for v, q in zip(values[lo:hi], weights[lo:hi])) / w if w else values[i])
    return out


def pick_finalists(snapshots: list[str], fit: dict[str, dict], final: str | None, n_smooth: int = 4,
                   n_raw: int = 2, min_games: int = 12) -> list[str]:
    """The playoff field: the last snapshot, the `n_smooth` best by smoothed rating (no two of them
    adjacent), the `n_raw` best raw ones, and ALWAYS the starting Cirno: if self-play made her worse,
    the playoff can still hand back where she started."""
    rated = [s for s in snapshots if s in fit and fit[s]["n"] >= min_games]
    sm = smooth([fit[s]["mu"] for s in rated], [fit[s]["n"] for s in rated])
    chosen: list[str] = [final] if final else []
    taken: list[int] = []
    for i in sorted(range(len(rated)), key=lambda i: -sm[i]):
        if len(taken) >= n_smooth:
            break
        if all(abs(i - j) > 4 for j in taken) and rated[i] not in chosen:
            taken.append(i)
            chosen.append(rated[i])
    raw = sorted(rated, key=lambda s: -fit[s]["mu"])
    chosen += [s for s in raw if s not in chosen][:n_raw]
    if START in snapshots and START not in chosen:
        chosen.append(START)
    return chosen
