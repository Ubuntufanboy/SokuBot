"""How many candidates can HitQ score per decision on ONE core?  (The budget: 1 core of 4.)

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 python -m scripts.hitq_bench --cpu 3

Random weights: latency does not depend on them.  The decision period is 83 ms (5 ticks at 60 Hz) and the
agent link is LOCKSTEP -- every millisecond the planner takes is a millisecond the game waits -- so the
number that matters is p95, not the median, and it must be re-measured with a game running on the other
cores before any candidate count is trusted (this tool measures the model, not the machine's load).
"""

from __future__ import annotations

import argparse
import os
import statistics
import time

import torch

from sokubot.planning import hitq as hq


def timeit(fn, n: int = 40):
    fn(); fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1e3)
    ts.sort()
    return statistics.median(ts), ts[int(0.95 * (len(ts) - 1))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu", type=int, default=-1, help="pin to this logical CPU (-1: don't)")
    ap.add_argument("--d-in", type=int, default=172)
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.cpu >= 0:
        os.sched_setaffinity(0, {args.cpu})
    print(f"loadavg {os.getloadavg()}  affinity {sorted(os.sched_getaffinity(0))}")
    print(f"{'d/dd':>9} {'K':>3} {'N':>4} {'trunk':>12} {'score':>14} {'refine(2r,N)':>16}   (ms: median / p95)")
    for d, dd in ((128, 96), (96, 64), (64, 48)):
        for K in (6, 12):
            m = hq.HitQ(args.d_in, d, dd, K).eval()
            x = torch.randn(1, 1, args.d_in)
            h0 = torch.zeros(1, 1, d)
            with torch.no_grad():
                tr = timeit(lambda: m.encode(x, h0))
            H = torch.randn(d)
            for N in (16, 64, 128, 256):
                acts = (torch.rand(N, K, hq.A_DIM) < 0.1).float()
                sc = timeit(lambda: hq.score_candidates(m, H, acts))
                rf = timeit(lambda: hq.refine(m, H, acts, rounds=2, keep=8), n=15) if N <= 128 else (float("nan"),) * 2
                print(f"{d:>4}/{dd:<4} {K:>3} {N:>4} {tr[0]:>6.2f}/{tr[1]:<5.2f} {sc[0]:>7.2f}/{sc[1]:<6.2f} {rf[0]:>8.2f}/{rf[1]:<7.2f}")


if __name__ == "__main__":
    main()
