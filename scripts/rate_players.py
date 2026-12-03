"""TrueSkill ladder over every result file under the given directories.

    python -m scripts.rate_players DIR [DIR ...] --plans PLAN.txt [...] --anchor bc0@plain=25:0.5

Reads `<tag>.json` + `<tag>.rounds.jsonl` (vscom_play), labels checkpoints through
ratings/players.json, and prints the ladder: TrueSkill mu/sigma (anchors pinned), an unanchored
fit shifted to the same anchor (a pinned fit that disagrees with it is distorting), a Bradley-Terry
Elo, each player's departure from the BC anchor and from the Lunatic CPU, and the pairings that one
scalar skill explains worst (an exploiter shows up there). `--unit matches` rates best-of-3 matches.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sokubot.rating import records, skill  # noqa: E402


def parse_anchor(s: str) -> tuple[str, tuple[float, float]]:
    name, _, v = s.partition("=")
    mu, _, sg = v.partition(":")
    return name, (float(mu), float(sg))


def ladder(games, anchors, orders, ref_bc, ref_cpu, min_games, pin=False):
    """Default: fit freely, then put the BC anchor at its nominal mu (a reference point, not a
    constraint). `pin` instead holds the anchors at (mu, sigma) during the fit; a tiny sigma pinned at
    a mu the rest of the data disagrees with (10-22: bc0 vs the CPU, z=+17.7) distorts every rating."""
    players = {g.p1 for g in games} | {g.p2 for g in games}
    shift = ref_bc if ref_bc in players else ref_cpu          # no BC games yet: scale on the CPU
    mu_ref = anchors[shift][0] if shift in anchors else 25.0
    free = skill.shift_to(skill.rate(games, None, orders, ref=shift), shift, mu_ref)
    pinned = skill.rate(games, anchors, orders, ref=shift) if pin else free
    bt, chair = skill.bradley_terry(games)
    bt0 = bt.get(ref_bc, bt.get(ref_cpu, 0.0))
    rows = []
    for p, v in pinned.items():
        row = {"player": p, "n": v["n"], "mu": v["mu"], "sigma": v["sigma"], "cons": v["mu"] - 3 * v["sigma"],
               "order_sd": v["mu_sd"], "elo": skill.ts_elo(v["mu"] - pinned[shift]["mu"]), "bt_elo": bt[p] - bt0}
        for tag, ref in (("bc", ref_bc), ("cpu", ref_cpu)):
            if ref in pinned and ref != p:
                row[f"p_beat_{tag}"] = skill.win_prob(v, pinned[ref])
                row[f"d_{tag}"] = v["mu"] - pinned[ref]["mu"]
        rows.append(row)
    rows.sort(key=lambda r: -r["mu"])
    return rows, skill.residuals(games, pinned, min_games), chair


def render_pairs(games, rows, min_games):
    order = {r["player"]: i for i, r in enumerate(rows)}
    out = ["", "head-to-head, checkpoint vs checkpoint (first player's wins / games; as P1 chair | as P2 chair):"]
    for r in sorted(skill.pair_table(games), key=lambda r: (order[r["a"]], order[r["b"]])):
        if r["n"] < min_games or r["a"].startswith("CPU") or r["b"].startswith("CPU"):
            continue
        f = lambda w, n: f"{w}/{n}" if n else "-"
        out.append(f"  {r['a']:22s} vs {r['b']:22s} {r['w']:3d}/{r['n']:<3d} = {r['w'] / r['n']:.2f}   "
                   f"P1 {f(r['w1'], r['n1']):>7s} | P2 {f(r['w2'], r['n2']):>7s}")
    return "\n".join(out)


def render(rows, resid, chair, unit, ref_bc, ref_cpu, n_games):
    out = [f"TrueSkill ladder ({n_games} {unit}; anchor {ref_bc}; chair advantage {chair:+.0f} Elo, "
           f"Bradley-Terry, checkpoint-vs-checkpoint games only)", "",
           f"{'player':22s} {'n':>6s} {'mu':>6s} {'sig':>5s} {'mu-3s':>6s} {'ordSD':>5s} {'TS-Elo':>7s} {'BT-Elo':>7s} "
           f"{'vsBC':>5s} {'vsCPU':>5s}"]
    for r in rows:
        out.append(f"{r['player']:22s} {r['n']:6d} {r['mu']:6.2f} {r['sigma']:5.2f} {r['cons']:6.2f} {r['order_sd']:5.2f} "
                   f"{r['elo']:+7.0f} {r['bt_elo']:+7.0f} "
                   f"{r.get('p_beat_bc', float('nan')):5.2f} {r.get('p_beat_cpu', float('nan')):5.2f}")
    out += ["", "worst-explained pairings (obs = P(first beats second)):"]
    for r in resid[:8]:
        out.append(f"  {r['a']:22s} vs {r['b']:22s} n={r['n']:4d} obs={r['obs']:.2f} pred={r['pred']:.2f} z={r['z']:+.1f}")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--plans", nargs="*", default=[], type=Path)
    ap.add_argument("--registry", type=Path, default=Path(__file__).resolve().parents[1] / "ratings/players.json")
    ap.add_argument("--unit", choices=("rounds", "matches"), default="rounds")
    ap.add_argument("--anchor", action="append", default=["bc0@plain=25:0.5"],
                    help="PLAYER=MU:SIGMA, pinned (repeatable)")
    ap.add_argument("--cpu", default="CPU-L3")
    ap.add_argument("--orders", type=int, default=20)
    ap.add_argument("--min-games", type=int, default=20)
    ap.add_argument("--include-asym", action="store_true", help="keep versus games with unequal decks")
    ap.add_argument("--exclude", action="append", default=[], help="drop every game involving this player (substring)")
    ap.add_argument("--only-cirno", action="store_true", help="drop the Yuyuko-clone opponents")
    ap.add_argument("--human-log", action="append", default=[], type=Path,
                    help="a play_vs_bot --log file: the person joins the ladder as human@<character>")
    ap.add_argument("--pin", action="store_true", help="hold the anchors at their (mu, sigma) during the fit (see ladder)")
    ap.add_argument("--pairs", action="store_true", help="also print the head-to-head table")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    reg = records.Registry(a.registry)
    plans = records.load_plans(a.plans) if a.plans else {}
    games = records.load_games(a.dirs, reg, plans, a.unit, a.include_asym)
    for hl in a.human_log:
        games += records.games_from_play_log(hl, reg, a.unit)
    drop = list(a.exclude) + (["bcY"] if a.only_cirno else [])
    games = [g for g in games if not any(d in g.p1 or d in g.p2 for d in drop)]
    if not games:
        print("no games")
        return 1
    anchors = dict(parse_anchor(x) for x in a.anchor[::-1][:len(a.anchor)])
    anchors = {k: v for k, v in anchors.items() if any(k in (g.p1, g.p2) for g in games)}
    ref_bc = next(iter(anchors), "bc0@plain")
    rows, resid, chair = ladder(games, anchors, a.orders, ref_bc, a.cpu, a.min_games, a.pin)
    print(render(rows, resid, chair, a.unit, ref_bc, a.cpu, len(games)))
    if a.pairs:
        print(render_pairs(games, rows, a.min_games))
    if a.json:
        a.json.write_text(json.dumps({"rows": rows, "residuals": resid, "chair_elo": chair, "unit": a.unit}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
