"""Win rates from a clone-grid run (ops/amarel/tools/mkclone_grid.sh plan, grid_eval_rs.slurm results).

    python -m scripts.clone_grid_report DIR [DIR ...] [--vs LABEL]

Reads every `<tag>.rounds.jsonl` under the directories. Tags look like
`clg-<policy><decoder>-v-bc<clone>plain-c<char>-<k>_L3_c<char>` (decoder: plain | T0.3_0.6 | T0.001_0.001).
Prints, per policy x decoder, the round win rate against each clone with a Wilson 95% interval and the
mean HP margin per round (P1 minus P2), and with --vs LABEL the difference to that policy (same decoder
and clone; two-sample SE, no pairing: games are not paired).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
from pathlib import Path

TAG = re.compile(r"clg-(?P<pol>.+?)(?P<dec>plain|T[\d.]+_[\d.]+)-v-bc(?P<clone>[a-z0-9]+?)plain-c(?P<char>\d+)-(?P<k>\d+)_L\d+_c\d+\.rounds\.jsonl$")
DEC_NAME = {"plain": "T=1", "T0.3_0.6": "rated", "T0.001_0.001": "greedy"}


def wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(dirs: list[Path]) -> dict:
    cells: dict = collections.defaultdict(lambda: {"w": 0, "n": 0, "hp": 0.0, "matches": 0, "tasks": 0})
    for d in dirs:
        for f in sorted(d.rglob("*.rounds.jsonl")):
            m = TAG.search(f.name)
            if not m:
                continue
            key = (m["pol"], m["dec"], m["clone"])
            c = cells[key]
            c["tasks"] += 1
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                c["n"] += 1
                c["w"] += bool(r["won"])
                c["hp"] += r["p1_hp"] - r["p2_hp"]
    return cells


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--vs", default=None, help="policy label to subtract (same decoder and clone)")
    a = ap.parse_args(argv)
    cells = load(a.dirs)
    pols = sorted({k[0] for k in cells})
    clones = sorted({k[2] for k in cells})
    decs = [d for d in DEC_NAME if any(k[1] == d for k in cells)]
    print(f"{'policy':14s} {'decoder':7s} " + " ".join(f"{c:>26s}" for c in clones) + f" {'pooled':>14s}")
    for p in pols:
        for d in decs:
            row, W, N = [], 0, 0
            for c in clones:
                x = cells.get((p, d, c))
                if not x or not x["n"]:
                    row.append(f"{'-':>26s}")
                    continue
                lo, hi = wilson(x["w"], x["n"])
                row.append(f"{x['w']:3d}/{x['n']:3d} {100 * x['w'] / x['n']:4.0f}% [{100 * lo:2.0f},{100 * hi:3.0f}] {x['hp'] / x['n']:+.2f}")
                W, N = W + x["w"], N + x["n"]
            if N:
                lo, hi = wilson(W, N)
                print(f"{p:14s} {DEC_NAME[d]:7s} " + " ".join(row) + f" {100 * W / N:5.1f}% [{100 * lo:2.0f},{100 * hi:3.0f}]")
    if a.vs:
        print(f"\nround win rate minus {a.vs}'s (points; two-sample SE)")
        for p in pols:
            if p == a.vs:
                continue
            for d in decs:
                row = []
                for c in clones:
                    x, y = cells.get((p, d, c)), cells.get((a.vs, d, c))
                    if not x or not y or not x["n"] or not y["n"]:
                        row.append(f"{'-':>20s}")
                        continue
                    p1, p2 = x["w"] / x["n"], y["w"] / y["n"]
                    se = math.sqrt(p1 * (1 - p1) / x["n"] + p2 * (1 - p2) / y["n"])
                    row.append(f"{100 * (p1 - p2):+6.1f} ±{100 * se:4.1f}      ")
                print(f"{p:14s} {DEC_NAME[d]:7s} " + " ".join(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
