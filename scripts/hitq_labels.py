"""Label-share guard: run BEFORE any training on a new corpus.

    python -m scripts.hitq_labels --shards DIR [--tol 0.05]

Exit 1 if the outcome shares drift across the corpus's own row order.  Why: a `no event` sentinel smaller than a
real index once turned the `neither` share from 6% into 88% for every row past 1M, and nothing crashed (see the
memory note sentinel-smaller-than-an-index-is-a-bug).  The corpus is in weighted-random replay order, so every
tenth of it is a sample of the same distribution: a share that moves between tenths is a bug, not data.
Also fails on an implausible overall share (neither or unknown > 25%).  Prints per-split counts and has-hand shares.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

CLASSES = (0, 1, 2, -1)        # me first, opponent first, neither within the cap, unknown (censored / tie)


def shares_by_bin(outcome: np.ndarray, valid: np.ndarray, bins: int = 10) -> dict:
    """Outcome-class shares over `bins` contiguous slices of the valid rows (row order = corpus order)."""
    idx = np.flatnonzero(valid)
    o = outcome[idx]
    overall = np.array([(o == c).mean() for c in CLASSES])
    per = np.array([[(ch == c).mean() for c in CLASSES] for ch in np.array_split(o, bins)])
    return {"n": int(len(idx)), "overall": overall.tolist(), "per_bin": per.tolist(),
            "max_abs_dev": float(np.abs(per - overall).max())}


def verdict(rep: dict, tol: float = 0.05, max_odd: float = 0.25) -> list[str]:
    """Human-readable failures (empty = pass) for one seat's `shares_by_bin` report."""
    bad = []
    if rep["max_abs_dev"] > tol:
        bad.append(f"share drifts {rep['max_abs_dev']:.3f} across the corpus's row order (tol {tol})")
    neither, unknown = rep["overall"][2], rep["overall"][3]
    if neither > max_odd:
        bad.append(f"'neither' share {neither:.3f} > {max_odd}")
    if unknown > max_odd:
        bad.append(f"'unknown' share {unknown:.3f} > {max_odd}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--bins", type=int, default=10)
    a = ap.parse_args()
    try:
        from fgv.planning import hitq as hq, hitq_data as hd          # the Kaggle bundle's package name
    except ImportError:
        from sokubot.planning import hitq as hq, hitq_data as hd
    g = hd.load_any(None, None, a.shards)
    corp = hq.Corpus(g, K=hq.K_DEFAULT)
    valid = g.seg >= 0
    fails = []
    print(f"rows {len(g)} | valid {int(valid.sum())} | hits (both seats) per 100 decisions "
          f"{100 * corp.ev[valid].sum() / max(valid.sum(), 1):.2f}")
    for m in (0, 1):
        rep = shares_by_bin(corp.lab[m]["outcome"], valid, a.bins)
        shares = {int(c): round(float(x), 4) for c, x in zip(CLASSES, rep["overall"])}
        print(f"seat {m}: shares {shares} (0 me first, 1 opp first, 2 neither, -1 unknown) | max drift across "
              f"{a.bins} tenths {rep['max_abs_dev']:.4f}")
        fails += [f"seat {m}: {b}" for b in verdict(rep, a.tol)]
    if g.SPLIT is not None:
        for s, name in enumerate(("train", "val", "test")):
            r = valid & (g.SPLIT == s)
            hand = float(g.HAS_HAND[r].mean()) if g.HAS_HAND is not None and r.any() else float("nan")
            print(f"split {name}: {int(r.sum())} valid decisions, has-hand share {hand:.3f}")
    if fails:
        print("LABEL CHECK FAILED:\n  " + "\n  ".join(fails), flush=True)
        sys.exit(1)
    print("label check ok", flush=True)


if __name__ == "__main__":
    main()
