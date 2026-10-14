#!/usr/bin/env python3
"""Per-arm table from eval.sh output dirs (*.rounds.jsonl). Light: pure stdlib.

usage: arms.py DIR [DIR...] [--chars 4,7,8,10] [--per-char] [--stats]
Columns: rounds won (Wilson 95%), wins with >=20% HP, mean HP differential (p1_hp - p2_hp at round end,
-1..1, positive = dominance), mean HP left in wins, mean ticks per round, cells. Pools cells uniformly
(every cell has the same planned matches) and also reports the mean of per-character win rates.
"""
import glob, json, math, os, re, sys
from collections import defaultdict

NAMES = ["Reimu", "Marisa", "Sakuya", "Alice", "Patchouli", "Youmu", "Remilia", "Yuyuko", "Yukari", "Suika",
         "Reisen", "Aya", "Komachi", "Iku", "Tenshi", "Sanae", "Cirno", "Meiling", "Utsuho", "Suwako"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = {a.split("=")[0]: (a.split("=")[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
chars = set(int(c) for c in opts["--chars"].split(",")) if "--chars" in opts else None
arms = defaultdict(lambda: defaultdict(list))   # arm -> char -> [round recs]
for d in args:
    for f in glob.glob(os.path.join(d, "*.rounds.jsonl")):
        m = re.match(r"(.+)_L(\d)_c(\d+)\.rounds\.jsonl$", os.path.basename(f))
        if not m:
            continue
        arm, ch = m.group(1), int(m.group(3))
        if chars is not None and ch not in chars:
            continue
        for line in open(f):
            try:
                arms[arm][ch].append(json.loads(line))
            except Exception:
                pass

print(f"{'arm':<10} {'rounds':>9} {'win%':>6} {'95%CI':>13} {'charavg':>7} {'hp20':>9} {'hp20%':>6} {'HPdiff':>7} {'hpWin':>6} {'ticks':>6} {'cells':>5}")
rows = []
for arm, bych in arms.items():
    R = [r for rs in bych.values() for r in rs]
    n = len(R); w = sum(r["won"] for r in R)
    wins = [r for r in R if r["won"]]
    h20 = sum(r["p1_hp"] >= 0.2 for r in wins)
    diff = sum(r["p1_hp"] - r["p2_hp"] for r in R) / max(n, 1)
    hpw = sum(r["p1_hp"] for r in wins) / max(len(wins), 1)
    ticks = sum(r.get("ticks", 0) for r in R) / max(n, 1)
    ca = [sum(r["won"] for r in rs) / len(rs) for rs in bych.values() if rs]
    lo, hi = wilson(w, n)
    rows.append((sum(ca) / max(len(ca), 1), arm, n, w, lo, hi, h20, len(wins), diff, hpw, ticks, len(bych)))
for ca, arm, n, w, lo, hi, h20, nw, diff, hpw, ticks, nc in sorted(rows, reverse=True):
    print(f"{arm:<10} {w:>4}/{n:<4} {100*w/max(n,1):>6.1f} [{100*lo:4.1f},{100*hi:5.1f}] {100*ca:>7.1f} {h20:>4}/{nw:<4} {100*h20/max(nw,1):>6.1f} {diff:>+7.3f} {hpw:>6.2f} {ticks:>6.0f} {nc:>5}")

if "--per-char" in opts:
    allc = sorted({c for bych in arms.values() for c in bych})
    print("\nper-char rounds won% (n rounds):")
    print(f"{'arm':<10} " + " ".join(f"{NAMES[c][:6]:>7}" for c in allc))
    for _, arm, *_ in sorted(rows, reverse=True):
        cells = []
        for c in allc:
            rs = arms[arm].get(c, [])
            cells.append(f"{100*sum(r['won'] for r in rs)/len(rs):4.0f}({len(rs):>2})" if rs else "      -")
        print(f"{arm:<10} " + " ".join(f"{x:>7}" for x in cells))

if "--stats" in opts:
    print("\nagent_stats means per round:")
    for _, arm, *_ in sorted(rows, reverse=True):
        acc = defaultdict(float); n = 0
        for rs in arms[arm].values():
            for r in rs:
                s = r.get("agent_stats") or {}
                n += 1
                for k, v in s.items():
                    if isinstance(v, (int, float)):
                        acc[k] += v
        if acc:
            print(f"{arm:<10} " + "  ".join(f"{k}={v/n:.1f}" for k, v in sorted(acc.items())))
