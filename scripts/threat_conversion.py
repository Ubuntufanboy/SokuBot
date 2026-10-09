"""Matched-threat conversion: harsher threats, or worse play against the same threats?

    python -m scripts.threat_conversion profile --name human --bank /scratch/$USER/bc-bank \
        --captures /scratch/$USER/statecap-soku --opponent 7 --n 300 --json human.json
    python -m scripts.threat_conversion profile --name ppo-com --dirs '/scratch/$USER/vscom-eval/ppo-ind*_c7' --json ppo-com.json
    python -m scripts.threat_conversion report --human human.json --bots bc-com.json ppo-com.json ...

Pre-registration: docs/experiments/2026-10-09-matched-threat-prereg.md.

A THREATENED tick r is a fight tick, with r + 5 in the round, where the contact decomposition's
visible test holds:
* a top-8 opponent object is on Cirno or on course within 30 ticks; or
* the opponent has a live melee hitbox.

Its OUTCOME is a hit (hitstun entry) in (r, r + 5]. Its SEVERITY STRATUM is a property of the
threat only, 19 strata:
* projectile only: time to impact x number of threatening objects (12);
* melee only: separation (3);
* both: time to impact (4).

`report` splits the bot/human hazard ratio exactly:
* "within" is the bot's hazards at the human mix;
* "composition" is the rest.
It also reports what Cirno did over each threat.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import contact_decomp as cd
from scripts.flicker_eval import CLASSES
from scripts.matchup_profile import capture_files
from sokubot.data.state import STAGE_SPAN

W = 5
N_STRATA = 19
TTI_EDGES = (5.0, 10.0, 20.0)                # buckets [0,5] (5,10] (10,20] (20,30]
DIST_EDGES = (0.1, 0.2)                      # stage widths
STATES = ("free", "committed", "other")
# "contact next" (2026-10-09 fix): the window's first tick is already stun, so nothing could be
# done in it; before the fix these ticks fell into "other" with their outcome already decided.
BEHAVIOURS = ("commit", "graze", "guard", "partial", "other", "contact next")
NB = len(BEHAVIOURS)
COMMIT_CLASSES = ("dash", "attack", "skill", "spell")
DASH = CLASSES.index("dash")
KIND_OF = np.array([0] * 12 + [1] * 3 + [2] * 4)          # projectile / melee / both


def stratum_names() -> list[str]:
    tti = ["tti<=5", "tti5-10", "tti10-20", "tti20-30"]
    out = [f"proj {t} n{c}" for t in tti for c in ("1", "2-3", "4+")]
    out += [f"melee sep{d}" for d in ("<0.1", "0.1-0.2", ">=0.2")]
    return out + [f"both {t}" for t in tti]


def strata(d: dict, ticks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> (visible [n], stratum [n], -1 where not visible) at rows `ticks`."""
    hit, tt = cd.threat_objects(d, ticks, cd.POLICY_SLOTS)
    proj = hit.any(1)
    melee = d["hb2"][ticks] > 0
    tti = np.where(hit, tt, np.inf).min(1)
    tb = np.searchsorted(TTI_EDGES, tti, side="left")         # 0..3 (<=5 -> 0)
    cnt = hit.sum(1)
    cb = np.where(cnt <= 1, 0, np.where(cnt <= 3, 1, 2))
    sep = np.hypot(d["x2"][ticks] - d["x"][ticks], d["y2"][ticks] - d["y"][ticks]) / STAGE_SPAN
    db = np.searchsorted(DIST_EDGES, sep, side="right")       # 0..2
    s = np.where(proj & melee, 15 + tb, np.where(proj, tb * 3 + cb, np.where(melee, 12 + db, -1)))
    return proj | melee, s


def tally_round(d: dict, idx: np.ndarray) -> dict:
    """Counts for one round (`idx`: its rows, in order)."""
    n = len(idx)
    hp, hp2 = d["hp"][idx], d["hp2"][idx]
    alive = (hp > 0) & (hp2 > 0)
    cls = cd.action_class(d["a"][idx])
    stun = (cls == cd.HIT) | (cls == cd.BLK)
    onset = np.zeros(n, bool)
    onset[1:] = stun[1:] & ~stun[:-1] & alive[:-1]
    hit_on, blk_on = onset & (cls == cd.HIT), onset & (cls == cd.BLK)
    vis, st = strata(d, idx)
    vis &= alive
    out = {"ticks": int(alive.sum()),
           "st_ticks": np.zeros((N_STRATA, 3), int), "st_hits": np.zeros((N_STRATA, 3), int),
           "st_blocks": np.zeros((N_STRATA, 3), int),
           "beh_ticks": np.zeros((NB, 2), int), "beh_hits": np.zeros((NB, 2), int),
           "beh_blocks": np.zeros((NB, 2), int),
           "com_ticks": np.zeros((4, 2), int), "com_hits": np.zeros((4, 2), int)}
    r = np.flatnonzero(vis[:n - W]) if n > W else np.array([], int)
    if len(r):
        win = r[:, None] + 1 + np.arange(W)[None, :]                  # [m, 5]
        hit = hit_on[win].any(1)
        blk = blk_on[win].any(1)
        state = np.where(cls[r] == cd.FREE, 0, np.where(cd.COMMIT[cls[r]], 1, 2))
        np.add.at(out["st_ticks"], (st[r], state), 1)
        np.add.at(out["st_hits"], (st[r], state), hit.astype(int))
        np.add.at(out["st_blocks"], (st[r], state), blk.astype(int))
        # free at r: what she did on the window's ticks before any stun
        f = state == 0
        wf, wc = win[f], cls[win[f]]
        valid = np.cumprod(~((wc == cd.HIT) | (wc == cd.BLK)), axis=1).astype(bool)
        left = d["x2"][idx[wf]] > d["x"][idx[wf]]
        away = np.where(left, d["left"][idx[wf]], d["right"][idx[wf]]) > 0
        commit = (valid & cd.ATTACK[wc]).any(1)
        graze = (valid & (wc == DASH)).any(1)
        guard = valid.any(1) & (away | ~valid).all(1)
        partial = (valid & away).any(1)
        nvalid = valid.sum(1)
        beh = np.where(nvalid == 0, 5, np.where(commit, 0, np.where(graze, 1, np.where(
            guard, 2, np.where(partial, 3, 4)))))
        two = (nvalid >= 2).astype(int)                               # sensitivity: >= 2 ticks to act
        np.add.at(out["beh_ticks"], (beh, two), 1)
        np.add.at(out["beh_hits"], (beh, two), hit[f].astype(int))
        np.add.at(out["beh_blocks"], (beh, two), blk[f].astype(int))
        # committed at r: its class, and whether the commitment began with a threat already visible
        c = state == 1
        com = cd.COMMIT[cls]
        start = np.maximum.accumulate(np.where(com & ~np.r_[False, com[:-1]], np.arange(n), 0))
        into = vis[start[r[c]]].astype(int)
        k = cls[r[c]] - DASH                                          # dash 0 .. spell 3
        np.add.at(out["com_ticks"], (k, into), 1)
        np.add.at(out["com_hits"], (k, into), hit[c].astype(int))
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in out.items()}


def profile(a) -> int:
    rng = np.random.default_rng(a.seed)
    files = capture_files(a.dirs, a.bank, a.captures, a.opponent, a.n, False, rng)
    recs = []
    for k, (f, me) in enumerate(files):
        d = cd.read(f, me)
        if len(d["bf"]) < 100:
            continue
        rid = cd.rounds(d)
        for q in np.unique(rid):
            idx = np.flatnonzero(rid == q)
            if len(idx) > W + 1:
                recs.append({"file": k, **tally_round(d, idx)})
    a.json.write_text(json.dumps({"name": a.name, "files": len(files), "rounds": recs}))
    p = pack(recs)
    print(f"{a.name}: {len(files)} files, {len(recs)} rounds, threatened share "
          f"{p['st_ticks'].sum() / p['ticks'].sum():.3f}, hit hazard "
          f"{p['st_hits'].sum() / max(p['st_ticks'].sum(), 1):.4f}", flush=True)
    return 0


KEYS = ("ticks", "st_ticks", "st_hits", "st_blocks", "beh_ticks", "beh_hits", "beh_blocks",
        "com_ticks", "com_hits")


def pack(recs: list[dict]) -> dict:
    return {k: np.array([r[k] for r in recs]) for k in KEYS}


def total(p: dict, ix=None) -> dict:
    return {k: (v if ix is None else v[ix]).sum(0) for k, v in p.items()}


def decompose(h: dict, b: dict, states=(0, 1, 2)) -> np.ndarray:
    """[total, within, composition, human weight filled by fallback] over Cirno's `states`."""
    sl = list(states)
    th, hh = h["st_ticks"][:, sl].sum(1), h["st_hits"][:, sl].sum(1)
    tb, hb = b["st_ticks"][:, sl].sum(1), b["st_hits"][:, sl].sum(1)
    if th.sum() == 0 or tb.sum() == 0 or hh.sum() == 0 or hb.sum() == 0:
        return np.full(4, np.nan)
    wh = th / th.sum()
    cb = np.zeros(N_STRATA)
    filled = 0.0
    for s in range(N_STRATA):
        if tb[s] > 0:
            cb[s] = hb[s] / tb[s]
        else:                                    # the bot's pooled hazard for this kind
            m = KIND_OF == KIND_OF[s]
            cb[s] = hb[m].sum() / max(tb[m].sum(), 1)
            filled += wh[s]
    C_h, C_b = hh.sum() / th.sum(), hb.sum() / tb.sum()
    C_bh = (wh * cb).sum()
    return np.array([np.log(C_b / C_h), np.log(C_bh / C_h), np.log(C_b / C_bh), filled])


def mix_split(th, hh, tb, hb) -> np.ndarray:
    """[total, efficacy, choice]: the same algebra over behaviours or classes instead of strata."""
    wh = th / th.sum()
    cb = hb / np.maximum(tb, 1)
    C_h, C_b, C_bh = hh.sum() / th.sum(), hb.sum() / tb.sum(), (wh * cb).sum()
    return np.array([np.log(C_b / C_h), np.log(C_bh / C_h), np.log(C_b / C_bh)])


def boot(hp: dict, bp: dict, fn, B: int, rng) -> tuple[np.ndarray, np.ndarray]:
    nh, nb = len(hp["ticks"]), len(bp["ticks"])
    v = np.array([fn(total(hp, rng.integers(0, nh, nh)), total(bp, rng.integers(0, nb, nb)))
                  for _ in range(B)])
    return np.nanpercentile(v, 2.5, 0), np.nanpercentile(v, 97.5, 0)


def call(sp: np.ndarray, lo: np.ndarray) -> str:
    T, Wn, C = sp[:3]
    if not T > 0:
        return "MIXED (the bot is not worse)"
    if Wn >= 2 / 3 * T and lo[1] > 0:
        return "WITHIN"
    if C >= 2 / 3 * T and lo[2] > 0:
        return "COMPOSITION"
    return "MIXED"


def report(a) -> int:
    rng = np.random.default_rng(0)
    H = json.loads(a.human.read_text())
    hp = pack(H["rounds"])
    groups = [(g["name"], pack(g["rounds"])) for g in (json.loads(p.read_text()) for p in a.bots)]
    names = stratum_names()
    ht = total(hp)

    print("CHECK threatened share of fight ticks (contact decomposition exposure: human 0.145)")
    for name, p in [("human", hp)] + groups:
        t = total(p)
        print(f"  {name:20s} {t['st_ticks'].sum() / t['ticks'].sum():.3f}  hit hazard per threatened tick "
              f"{t['st_hits'].sum() / t['st_ticks'].sum():.4f}  block {t['st_blocks'].sum() / t['st_ticks'].sum():.4f}")

    # A/A control: two random halves of the human replays (by file), seed 1
    files = np.array([r["file"] for r in H["rounds"]])
    half = np.random.default_rng(1).permutation(np.unique(files))[: len(np.unique(files)) // 2]
    ia, ib = np.isin(files, half), ~np.isin(files, half)
    pa = {k: v[ia] for k, v in hp.items()}
    pb = {k: v[ib] for k, v in hp.items()}
    sp = decompose(total(pa), total(pb))
    lo, hi = boot(pa, pb, decompose, a.boot, rng)
    ok = all(abs(sp[i]) < 0.15 and lo[i] <= 0 <= hi[i] for i in range(3))
    print(f"\nCONTROL A/A (human halves): total {sp[0]:+.3f} [{lo[0]:+.3f},{hi[0]:+.3f}] within "
          f"{sp[1]:+.3f} [{lo[1]:+.3f},{hi[1]:+.3f}] composition {sp[2]:+.3f} [{lo[2]:+.3f},{hi[2]:+.3f}]"
          f" -> {'PASS' if ok else 'FAIL: the method is not trusted'}")

    print("\nPRIMARY: log(bot / human hit hazard per threatened tick) = within + composition "
          "(round-cluster 95% CI)")
    calls = []
    for name, p in groups:
        sp = decompose(ht, total(p))
        lo, hi = boot(hp, p, decompose, a.boot, rng)
        c = call(sp, lo)
        calls.append(c)
        print(f"  {name:20s} total {sp[0]:+.3f} [{lo[0]:+.3f},{hi[0]:+.3f}] = within {sp[1]:+.3f} "
              f"[{lo[1]:+.3f},{hi[1]:+.3f}] + composition {sp[2]:+.3f} [{lo[2]:+.3f},{hi[2]:+.3f}]"
              f" | filled {sp[3]:.3f} -> {c}")
    verdict = next((c for c in ("WITHIN", "COMPOSITION") if calls.count(c) >= 3), "MIXED")
    print(f"  VERDICT (>= 3 of 4): {verdict}  {calls}")

    for label, sts in (("free at r", (0,)), ("committed at r", (1,))):
        print(f"\nBy state, {label}: total = within + composition")
        for name, p in groups:
            sp = decompose(ht, total(p), sts)
            print(f"  {name:20s} {sp[0]:+.3f} = {sp[1]:+.3f} + {sp[2]:+.3f}")

    print("\nSTRATA (human weight >= 2%): human weight / hazard | each bot's weight / hazard")
    wh = ht["st_ticks"].sum(1) / ht["st_ticks"].sum()
    for s in np.argsort(-wh):
        if wh[s] < 0.02:
            continue
        line = f"  {names[s]:20s} {wh[s]:.3f} / {ht['st_hits'][s].sum() / max(ht['st_ticks'][s].sum(), 1):.3f}"
        for name, p in groups:
            t = total(p)
            ws = t["st_ticks"][s].sum() / t["st_ticks"].sum()
            line += f" | {ws:.3f} / {t['st_hits'][s].sum() / max(t['st_ticks'][s].sum(), 1):.3f}"
        print(line)

    for label, cols in (("all", [0, 1]), (">= 2 ticks to act (sensitivity)", [1])):
        print(f"\nFREE at r, {label}: behaviour share / hit hazard / block hazard")
        ref = ht["beh_ticks"][:, cols].sum(1), ht["beh_hits"][:, cols].sum(1)
        hz_h = ref[1] / np.maximum(ref[0], 1)
        for name, p in [("human", hp)] + groups:
            t = total(p)
            tk, hh, bb = (t[k][:, cols].sum(1) for k in ("beh_ticks", "beh_hits", "beh_blocks"))
            print(f"  {name:20s} n {tk.sum():6d} " + " ".join(
                f"{b} {s_:.3f}/{z:.3f}/{q:.3f}" for b, s_, z, q in
                zip(BEHAVIOURS, tk / tk.sum(), hh / np.maximum(tk, 1), bb / np.maximum(tk, 1))))
        print("  where each bot's excess free hits sit (its ticks at the HUMAN hazard per behaviour):")
        for name, p in groups:
            t = total(p)
            tk, hh = t["beh_ticks"][:, cols].sum(1), t["beh_hits"][:, cols].sum(1)
            ex = hh - tk * hz_h
            print(f"  {name:20s} excess {ex.sum():7.1f} | " + " ".join(
                f"{b} {e / ex.sum():+.2f}" for b, e in zip(BEHAVIOURS, ex)))
    print("  CHECK blocks in 'other' (no away held: should be ~0): " + ", ".join(
        f"{name} {int(total(p)['beh_blocks'][4].sum())}" for name, p in [("human", hp)] + groups))

    print("\nCOMMITTED at r: class share / hit hazard [" + ", ".join(COMMIT_CLASSES) + "], and the "
          "share of committed threatened ticks whose commitment BEGAN with a threat visible")
    for name, p in [("human", hp)] + groups:
        t = total(p)
        ct, ch = t["com_ticks"], t["com_hits"]
        sh = ct.sum(1) / ct.sum()
        hz = ch.sum(1) / np.maximum(ct.sum(1), 1)
        into = ct[:, 1].sum() / ct.sum()
        hz_in = ch[:, 1].sum() / max(ct[:, 1].sum(), 1)
        hz_out = ch[:, 0].sum() / max(ct[:, 0].sum(), 1)
        print(f"  {name:20s} " + " ".join(f"{c} {s:.3f}/{z:.3f}" for c, s, z in zip(COMMIT_CLASSES, sh, hz))
              + f" | into {into:.3f} (hazard {hz_in:.3f} vs {hz_out:.3f} otherwise)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile")
    p.add_argument("--name", required=True)
    p.add_argument("--dirs", nargs="*", default=[])
    p.add_argument("--bank", type=Path, default=None)
    p.add_argument("--captures", type=Path, default=None)
    p.add_argument("--opponent", type=int, default=7)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", type=Path, required=True)
    r = sub.add_parser("report")
    r.add_argument("--human", type=Path, required=True)
    r.add_argument("--bots", type=Path, nargs="+", required=True)
    r.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    return profile(a) if a.cmd == "profile" else report(a)


if __name__ == "__main__":
    raise SystemExit(main())
