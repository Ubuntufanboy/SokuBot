"""Analysis for the timed-block oracle test (docs/experiments/2026-10-08-guard-oracle-prereg.md).

    python -m scripts.archive.blocking_and_defense_analysis.guard_eval --out ~/sokubot-runs/guard-test --work /scratch/$USER/vscom-eval

Same file layout as the flicker test (`<arm>-t<k>_L3_c<char>`), and the same outcome and capture
measures (scripts.flicker_eval), plus:
  task-cluster bootstrap CIs (the primary CI here), the oracle's per-round trigger counts
  (`agent_stats` in rounds.jsonl), and MC-b: the oracle's own trigger functions replayed on the
  BASELINE captures before every hit, to measure how many hits a threat-timed guard could even see.
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.flicker_eval import (CLASSES, COMMITTED, GAP, MELEE, TAG, ZON, action_class,
                                  boot_ratio, cap_metrics, load_captures, load_matches, pooled,
                                  rates)
from sokubot.data.state import RowParser
from sokubot.env.vscom import Tick, com_attacking_close, com_spell, imminent_bullet

PRIMARY = ("ppo-g-all30", ("ppo-ind-a", "ppo-ind-b"))
LOOKBACK, LEAD = 30, 5          # MC-b: frames before impact searched; the last 5 are too late


def task_sums(out_dir: Path, arms, chars) -> np.ndarray:
    """One row per task file: (taken, dealt, seconds) summed over its rounds."""
    rows = []
    for arm in arms:
        for f in sorted(out_dir.glob(f"{arm}-t*_L3_c*.rounds.jsonl")):
            m = TAG.match(f.name[:-len(".rounds.jsonl")])
            if not m or m.group(1) != arm or int(m.group(4)) not in chars:
                continue
            rs = [json.loads(ln) for ln in f.read_text().splitlines()]
            if rs:
                rows.append([sum(1 - r["p1_hp"] for r in rs), sum(1 - r["p2_hp"] for r in rs),
                             sum(r["decisions"] / 12.0 for r in rs)])
    return np.array(rows).reshape(-1, 3)


def task_boot(t: np.ndarray, b: np.ndarray, col: int, B: int, rng) -> tuple:
    def ratio(x, y):
        return (x[..., col].sum(-1) / x[..., 2].sum(-1)) / (y[..., col].sum(-1) / y[..., 2].sum(-1))
    point = float(ratio(t, b))
    draws = ratio(t[rng.integers(0, len(t), (B, len(t)))], b[rng.integers(0, len(b), (B, len(b)))])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def agent_stats(out_dir: Path, arm: str, chars) -> dict:
    tot: dict = defaultdict(int)
    for f in out_dir.glob(f"{arm}-t*_L3_c*.rounds.jsonl"):
        m = TAG.match(f.name[:-len(".rounds.jsonl")])
        if not m or m.group(1) != arm or int(m.group(4)) not in chars:
            continue
        for ln in f.read_text().splitlines():
            for k, v in json.loads(ln).get("agent_stats", {}).items():
                tot[k] += v
    return dict(tot)


def oracle_recall(work: Path, arms, chars, horizon: float = 30.0) -> dict:
    """MC-b: for every hit-sequence opener in the arms' captures, does the oracle's trigger fire at
    some 5th frame in [impact - LOOKBACK, impact - LEAD]? Split by what the bot was doing."""
    acc: dict = defaultdict(int)
    for arm in arms:
        for tagdir in sorted(work.glob(f"{arm}-t*_L3_c*")):
            m = TAG.match(tagdir.name)
            if not m or m.group(1) != arm or int(m.group(4)) not in chars:
                continue
            for f in glob.glob(str(tagdir / "out*" / "*" / "inputs.csv")):
                lines = Path(f).read_text().splitlines()
                header, rows = lines[0], lines[1:]
                cols = header.split(",")
                c_bf, c_hp, c_hp2 = (cols.index(c) for c in ("battle_frame", "p1_hp", "p2_hp"))
                c_a1, c_a2 = cols.index("p1_action"), cols.index("p2_action")
                parser = RowParser(header, f)
                cells = [r.split(",", max(c_bf, c_hp, c_hp2, c_a1, c_a2) + 1) for r in rows]
                bf = np.array([float(c[c_bf]) for c in cells])
                keep = np.nonzero(np.r_[True, bf[1:] != bf[:-1]])[0]       # one row a game frame
                bf = bf[keep]
                hp = np.array([float(cells[i][c_hp]) for i in keep])
                hp2 = np.array([float(cells[i][c_hp2]) for i in keep])
                a1 = np.array([float(cells[i][c_a1]) for i in keep])
                rid = np.r_[0, np.cumsum(bf[1:] < bf[:-1])]
                same = np.r_[False, rid[1:] == rid[:-1]]
                drop = np.where(same & (hp2 > 0), np.clip(np.r_[0, hp[:-1] - hp[1:]], 0, None), 0)
                hits = np.nonzero(drop > 0)[0]
                i = 0
                while i < len(hits):
                    s = hits[i]
                    j, e = i, s
                    while j < len(hits) and hits[j] - e < GAP and rid[hits[j]] == rid[s]:
                        e = hits[j]
                        j += 1
                    i = j
                    if s < LOOKBACK or rid[s - LOOKBACK] != rid[s]:
                        continue
                    seen = {"bullet": False, "close": False, "spell": False}
                    for fr in range(s - LOOKBACK, s - LEAD + 1, 5):
                        raw = rows[keep[fr]]
                        st, pr, _ = parser.parse_full(raw)
                        cc = raw.split(",")
                        t = Tick(2, 1, (0, 0), np.zeros((2, 5), np.uint16), st, pr, (0, 0),
                                 (-1, -1), None, (int(float(cc[c_a1])), int(float(cc[c_a2]))))
                        seen["bullet"] |= imminent_bullet(st, pr, horizon)
                        seen["close"] |= com_attacking_close(t)
                        seen["spell"] |= com_spell(t)
                    cls = CLASSES[action_class(a1[s - 1:s])[0]]
                    kind = "committed" if cls in COMMITTED else ("free" if cls == "free" else "other")
                    acc["hits"] += 1
                    acc[f"hits_{kind}"] += 1
                    any_t = any(seen.values())
                    acc["seen"] += any_t
                    acc[f"seen_{kind}"] += any_t
                    for k, v in seen.items():
                        acc[f"seen_by_{k}"] += v
    return dict(acc)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    treat, base = PRIMARY
    M = load_matches(a.out)
    for pool, parts in (("ppo-ind", base),):
        if all(p in M for p in parts):
            M[pool] = {c: sum((M[p].get(c, []) for p in parts), [])
                       for c in set().union(*(M[p] for p in parts))}
    res: dict = {"outcomes": {}, "ratios": {}, "agent": {}, "captures": {}}
    grp = lambda arm, chars: [m for c in chars for m in M.get(arm, {}).get(c, [])]  # noqa: E731

    print("=== outcomes: per second of play")
    print(f"{'arm':13s} {'grp':5s} {'taken/s':>8s} {'dealt/s':>8s} {'won':>5s} {'rounds':>6s} {'matches':>7s}")
    for arm in sorted(M):
        for g, chars in (("zon", ZON), ("melee", MELEE)):
            ms = grp(arm, chars)
            if ms:
                r = rates(pooled(ms))
                res["outcomes"][f"{arm}/{g}"] = {**r, "matches": len(ms)}
                print(f"{arm:13s} {g:5s} {r['taken']:8.4f} {r['dealt']:8.4f} {r['won']:5.2f}"
                      f" {r['rounds']:6d} {len(ms):7d}")

    print("\n=== ratios: task-cluster CI (primary) | match-cluster CI")
    pairs = [("ppo-g-all30", "ppo-ind"), ("ppo-ind-a", "ppo-ind-b"), ("ppo-g-bul30", "ppo-ind"),
             ("ppo-g-all15", "ppo-ind"), ("ppo-g-all30", "ppo-g-all15"),
             ("ppo-g-all30", "ppo-g-bul30"), ("bc-g-all30", "bc-ind")]
    parts = {"ppo-ind": list(base)}
    for t, b in pairs:
        for g, chars in (("zon", ZON), ("melee", MELEE)):
            tt = task_sums(a.out, parts.get(t, [t]), chars)
            bb = task_sums(a.out, parts.get(b, [b]), chars)
            if len(tt) < 2 or len(bb) < 2:
                continue
            row = {}
            for name, col in (("taken", 0), ("dealt", 1)):
                row[name] = {"task": task_boot(tt, bb, col, a.boot, rng),
                             "match": boot_ratio(grp(t, chars), grp(b, chars), col, a.boot, rng)}
            res["ratios"][f"{t}/{b}/{g}"] = row
            tk, mt = row["taken"]["task"], row["taken"]["match"]
            dk = row["dealt"]["task"]
            print(f"{t:12s} / {b:12s} {g:5s} taken {tk[0]:.3f} [{tk[1]:.3f}, {tk[2]:.3f}]"
                  f" | [{mt[1]:.3f}, {mt[2]:.3f}]   dealt {dk[0]:.3f} [{dk[1]:.3f}, {dk[2]:.3f}]"
                  f"   ({len(tt)} vs {len(bb)} tasks)")

    print("\n=== oracle triggers (agent_stats), zoners")
    for arm in sorted(M):
        st = agent_stats(a.out, arm, ZON)
        if st.get("decisions"):
            d = st["decisions"]
            res["agent"][arm] = st
            print(f"  {arm:13s} overridden {st['overridden'] / d:.3f} of {d} decisions (free when"
                  f" fired {st['overridden_free'] / max(st['overridden'], 1):.2f}); bullet"
                  f" {st['bullet'] / d:.3f} close {st['close'] / d:.3f} spell {st['spell'] / d:.3f}")

    C = load_captures(a.work, set(M) | set(base))
    C["ppo-ind"] = {g: defaultdict(float) for g in ("zon", "melee")}
    for p in base:
        for g in ("zon", "melee"):
            for k, v in C.get(p, {}).get(g, {}).items():
                C["ppo-ind"][g][k] += v
    keys = ("fight_min", "blockstun", "free", "committed", "far", "near", "hits_per_min",
            "hits_committed_per_min", "dmg_per_seq", "hits_per_com_free_min", "onsets_per_min")
    print("\n=== captures")
    print(f"{'arm':13s} {'grp':5s} " + " ".join(f"{k[:9]:>9s}" for k in keys))
    for arm in sorted(C):
        for g in ("zon", "melee"):
            cm = cap_metrics(C[arm][g])
            if cm:
                res["captures"][f"{arm}/{g}"] = cm
                print(f"{arm:13s} {g:5s} " + " ".join(
                    f"{cm[k]:9.4f}" if cm[k] < 100 else f"{cm[k]:9.1f}" for k in keys))

    print("\n=== MC-b: the oracle's triggers replayed on the BASELINE captures (zoners)")
    rec = oracle_recall(a.work, base, ZON)
    res["recall"] = rec
    h = max(rec.get("hits", 0), 1)
    print(f"  {rec.get('hits', 0)} hit sequences; trigger fired before {rec.get('seen', 0) / h:.2f}"
          f" (bullet {rec.get('seen_by_bullet', 0) / h:.2f}, close {rec.get('seen_by_close', 0) / h:.2f},"
          f" spell {rec.get('seen_by_spell', 0) / h:.2f})")
    for kind in ("committed", "free", "other"):
        n = rec.get(f"hits_{kind}", 0)
        if n:
            print(f"  bot {kind:9s} at impact: {n} hits, seen {rec.get(f'seen_{kind}', 0) / n:.2f}")

    print("\n=== verdict (primary: PPO, zoners, ppo-g-all30 vs ppo-ind)")
    try:
        st = res["agent"][treat]
        mc_a = st["overridden"] / st["decisions"] >= 0.05
        mc_b = rec["seen"] / rec["hits"] >= 0.60
        mc_c = (res["captures"][f"{treat}/zon"]["blockstun"]
                >= 2 * res["captures"]["ppo-ind/zon"]["blockstun"])
        p, lo, hi = res["ratios"][f"{treat}/ppo-ind/zon"]["taken"]["task"]
        print(f"MC-a {'PASS' if mc_a else 'FAIL'}  MC-b {'PASS' if mc_b else 'FAIL'}"
              f"  MC-c {'PASS' if mc_c else 'FAIL'};  taken ratio {p:.3f} [{lo:.3f}, {hi:.3f}]")
        mc = mc_a and mc_b and mc_c
        if mc and p <= 0.75 and hi < 0.90:
            verdict = "CONFIRM (timed defence is a major lever)"
        elif mc and lo > 0.85:
            verdict = "REFUTE (timed defence is not a major lever)"
        elif mc and hi < 1.0:
            verdict = "PARTIAL"
        else:
            verdict = "INCONCLUSIVE"
        print("VERDICT:", verdict)
        res["verdict"] = verdict
    except (KeyError, ZeroDivisionError) as e:
        print("verdict not computable yet:", repr(e))
    if a.json:
        a.json.write_text(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
