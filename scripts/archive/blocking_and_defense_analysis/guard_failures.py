"""POST-HOC (2026-10-09, after the matched-threat result; not pre-registered): when Cirno is free
under a visible threat and holds away on every tick before contact ("guard" in
threat_conversion), why is the bot still hit 8-54% of the time against humans' 1%?

    python -m scripts.archive.blocking_and_defense_analysis.guard_failures --human human.json-inputs... (same capture sources as threat_conversion)

For those ticks it reports the hit hazard split by:
* airborne at r;
* up held on any of the guard ticks (away + up is a back-jump, not a guard);
* down held (a crouching guard);
* Cirno's spirit fraction at r;
plus, for the hits, the share with the `crushed` flag (a guard break) at or after the hit onset.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import contact_decomp as cd
from scripts import threat_conversion as tc
from scripts.matchup_profile import capture_files
from sokubot.data.state import FLOOR_EPS


def round_rows(d: dict, idx: np.ndarray) -> dict:
    n = len(idx)
    alive = (d["hp"][idx] > 0) & (d["hp2"][idx] > 0)
    cls = cd.action_class(d["a"][idx])
    stun = (cls == cd.HIT) | (cls == cd.BLK)
    onset = np.zeros(n, bool)
    onset[1:] = stun[1:] & ~stun[:-1] & alive[:-1]
    hit_on = onset & (cls == cd.HIT)
    vis, _ = tc.strata(d, idx)
    vis &= alive
    r = np.flatnonzero(vis[:n - tc.W] & (cls[:n - tc.W] == cd.FREE)) if n > tc.W else np.array([], int)
    if not len(r):
        return {}
    win = r[:, None] + 1 + np.arange(tc.W)[None, :]
    wc = cls[win]
    valid = np.cumprod(~((wc == cd.HIT) | (wc == cd.BLK)), axis=1).astype(bool)
    left = d["x2"][idx[win]] > d["x"][idx[win]]
    away = np.where(left, d["left"][idx[win]], d["right"][idx[win]]) > 0
    commit = (valid & cd.ATTACK[wc]).any(1)
    graze = (valid & (wc == tc.DASH)).any(1)
    guard = valid.any(1) & (away | ~valid).all(1) & ~commit & ~graze
    hit = hit_on[win].any(1)
    up = (valid & (d["up"][idx[win]] > 0)).any(1)
    down = (valid & (d["down"][idx[win]] > 0)).any(1)
    air = d["y"][idx[r]] > FLOOR_EPS
    msp = d["max_spirit"][idx[r]]
    sp = np.where(msp > 0, d["spirit"][idx[r]] / np.maximum(msp, 1), 0)
    crushed = (d["crushed"][idx[win]] > 0).any(1)
    g = guard
    return {"hit": hit[g], "up": up[g], "down": down[g], "air": air[g], "sp": sp[g], "crushed": crushed[g],
            "two": valid.sum(1)[g] >= 2}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--group", nargs=2, action="append", metavar=("NAME", "DIRS_OR_HUMAN"), required=True,
                    help="name and an eval-capture glob, or 'human' for the 300-replay human sample")
    ap.add_argument("--bank", type=Path, default=Path("data/bc-bank"))
    ap.add_argument("--captures", type=Path, default=Path("data/statecap-soku"))
    ap.add_argument("--json", type=Path, required=True)
    a = ap.parse_args(argv)
    out = {}
    for name, src in a.group:
        rng = np.random.default_rng(0)
        files = (capture_files([], a.bank, a.captures, 7, 300, False, rng) if src == "human"
                 else capture_files([src], None, None, 7, 0, False, rng))
        acc = {k: [] for k in ("hit", "up", "down", "air", "sp", "crushed", "two")}
        for f, me in files:
            d = cd.read(f, me)
            if len(d["bf"]) < 100:
                continue
            rid = cd.rounds(d)
            for q in np.unique(rid):
                idx = np.flatnonzero(rid == q)
                if len(idx) > tc.W + 1:
                    for k, v in round_rows(d, idx).items():
                        acc[k].append(v)
        v = {k: np.concatenate(x) if x else np.zeros(0) for k, x in acc.items()}
        hz = lambda m: (int(m.sum()), float(v["hit"][m].mean()) if m.sum() else float("nan"))
        n = len(v["hit"])
        res = {"n": n, "hazard": float(v["hit"].mean()) if n else float("nan")}
        for lab, m in ((">= 2 ticks held", v["two"].astype(bool)), ("ground, no up", ~v["air"] & ~v["up"]), ("ground, up held", ~v["air"] & v["up"]),
                       ("air, no up", v["air"] & ~v["up"]), ("air, up held", v["air"] & v["up"]),
                       ("air, >= 2 ticks", v["air"] & v["two"]), ("ground, >= 2 ticks", ~v["air"] & v["two"]),
                       ("down held", v["down"]), ("spirit<0.25", v["sp"] < 0.25),
                       ("spirit 0.25-0.5", (v["sp"] >= 0.25) & (v["sp"] < 0.5)), ("spirit>=0.5", v["sp"] >= 0.5)):
            res[lab] = hz(m)
        hits = v["hit"].astype(bool)
        res["share of hits with crushed"] = float(v["crushed"][hits].mean()) if hits.sum() else float("nan")
        out[name] = res
        print(f"{name:10s} guard ticks {n:6d} hazard {res['hazard']:.3f} | " + " | ".join(
            f"{k} {res[k][0]}/{res[k][1]:.3f}" for k in res if isinstance(res[k], tuple))
              + f" | hits crushed {res['share of hits with crushed']:.2f}", flush=True)
    a.json.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
