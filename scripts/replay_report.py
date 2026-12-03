"""Read the batch-size ablation: replay logs + held-out scores -> progress per decision and per update.

    python -m scripts.replay_report --replay ~/sokubot-runs/replay [--tags a b] [--b-noise 282000]

For every (stream tag, k, lr) run it joins replay/<tag>/<run>/log.jsonl with replay/heldout/<tag>-<run>.json
(scripts/heldout_surrogate.py, labels "<tag>/<run>@<micro-batches>") and prints

  1. every run: held-out gain dL at each scored snapshot, the held-out KL / ESS, the replay's own off-policy
     drift (stream_kl) and the grad norm;
  2. per k, the best learning rate (chosen on the FINAL snapshot, per stream, by dL; runs whose ESS fell below
     --min-ess or whose KL passed --max-kl are excluded as outside the surrogate's validity) and its dL
     relative to k = 1, next to the McCandlish prediction (1 + B1/Bn) / (1 + Bk/Bn) for the same decisions;
  3. updates to reach the 1x run's final dL (interpolated between scored snapshots) and the ratio of updates.

All gains are first-order, in units of normalised advantage x1e3, with the standard error over held-out batches.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

BATCH = 16384


def parse_run(name: str) -> tuple[int, float]:
    m = re.match(r"k(\d+)-lr(.+)$", name)
    return int(m.group(1)), float(m.group(2))


def load_runs(replay: Path, tags: list[str]) -> list[dict]:
    runs = []
    for tag in tags:
        for d in sorted((replay / tag).glob("k*-lr*")):
            k, lr = parse_run(d.name)
            ho = replay / "heldout" / f"{tag}-{d.name}.json"
            scores = {}
            if ho.exists():
                for lab, v in json.loads(ho.read_text()).items():
                    scores[int(lab.rsplit("@", 1)[1])] = v
            log = [json.loads(line) for line in (d / "log.jsonl").read_text().splitlines()] if (d / "log.jsonl").exists() else []
            runs.append({"tag": tag, "k": k, "lr": lr, "dir": d, "scores": scores, "log": log})
    return runs


def predicted_relative(k: int, b_noise: float) -> float:
    """Progress per decision of a k-times batch relative to 1x, at the same number of decisions."""
    return (1 + BATCH / b_noise) / (1 + k * BATCH / b_noise)


def usable(v: dict, min_ess: float, max_kl: float) -> bool:
    return v["ess"]["mean"] >= min_ess and v["kl"]["mean"] <= max_kl


def updates_to_reach(curve: list[tuple[float, float]], target: float) -> float | None:
    """curve: (updates, dL) sorted by updates, starting from (0, 0). First crossing of `target`, linearly interpolated."""
    for (u0, g0), (u1, g1) in zip(curve[:-1], curve[1:]):
        if g1 >= target > g0:
            return u0 + (u1 - u0) * (target - g0) / (g1 - g0)
    return None


def pre_series(run: dict) -> np.ndarray | None:
    """Per-micro-batch pre-update dL (raw advantage units) in micro-batch order, or None if not logged."""
    if not run["log"] or "pre_dL_mb" not in run["log"][0]:
        return None
    return np.concatenate([np.asarray(r["pre_dL_mb"]) for r in run["log"]])


def block_se(x: np.ndarray, block: int = 8) -> float:
    """Standard error of the mean of an autocorrelated series, from non-overlapping block means."""
    m = len(x) // block
    if m < 2:
        return float("nan")
    b = x[:m * block].reshape(m, block).mean(1)
    return float(b.std(ddof=1) / np.sqrt(m))


def progressive(runs: list[dict], tags: list[str], min_ess: float, max_kl: float, b_noise: float) -> None:
    """Progressive validation: every update first scores the policy on rows it has not trained on. The k1-lr0 run
    never moves, so (arm - control) per micro-batch is the arm's first-order gain over the START policy on fresh
    rows, paired on identical data. Prints the gain at the end, and the best valid lr per k vs the 1x run."""
    print("\nPROGRESSIVE VALIDATION (gain over the start policy, raw advantage units x1e3, paired with the frozen control)")
    print(f"{'tag':3s} {'k':>2s} {'lr':>9s} | {'gain all':>13s} {'gain late half':>15s} {'last quarter':>13s} | "
          f"{'preKL max':>9s} {'ESS min':>7s}  note")
    table: dict[tuple[str, int], list[tuple[float, float, float, bool, dict]]] = {}
    for tag in tags:
        ctl = next((r for r in runs if r["tag"] == tag and r["k"] == 1 and r["lr"] == 0.0), None)
        cs = pre_series(ctl) if ctl else None
        if cs is None:
            print(f"  stream {tag}: no frozen control (k1-lr0) with pre-update scores yet")
            continue
        for r in sorted((r for r in runs if r["tag"] == tag), key=lambda r: (r["k"], r["lr"])):
            ps = pre_series(r)
            if ps is None or len(ps) != len(cs) or r is ctl:
                continue
            g = ps - cs
            n = len(g)
            kl = max(x["pre_kl"] for x in r["log"])
            ess = min(x["pre_ess"] for x in r["log"])
            ok = ess >= min_ess and kl <= max_kl
            row = (float(g.mean()), block_se(g), float(g[n // 2:].mean()), float(g[n // 2:].mean()))
            print(f"{tag:3s} {r['k']:2d} {r['lr']:9.3g} | {1e3 * g.mean():6.2f}±{1e3 * block_se(g):4.2f} "
                  f"{1e3 * g[n // 2:].mean():8.2f}±{1e3 * block_se(g[n // 2:]):4.2f} {1e3 * g[3 * n // 4:].mean():7.2f}±{1e3 * block_se(g[3 * n // 4:]):4.2f}"
                  f" | {kl:9.3f} {ess:7.2f}  {'' if ok else 'OUTSIDE VALIDITY'}")
            table.setdefault((tag, r["k"]), []).append((float(g[n // 2:].mean()), block_se(g[n // 2:]), r["lr"], ok, r))
    ks = sorted({k for _, k in table})
    if not ks:
        return
    print("\nBEST VALID lr PER (stream, k) on the late-half gain; relative to the best 1x; McCandlish prediction in the last column")
    for t in tags:
        base = max((x for x in table.get((t, 1), []) if x[3]), key=lambda x: x[0], default=None)
        for k in ks:
            c = [x for x in table.get((t, k), []) if x[3]]
            if not c or base is None:
                continue
            b = max(c, key=lambda x: x[0])
            print(f"  stream {t} k={k:2d}: lr {b[2]:9.3g} gain {1e3 * b[0]:6.2f}±{1e3 * b[1]:4.2f}  = {b[0] / base[0] if base[0] else float('nan'):5.2f}x of 1x"
                  f"  (predicted {predicted_relative(k, b_noise):.2f})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replay", type=Path, required=True)
    ap.add_argument("--tags", nargs="+", default=["a", "b"])
    ap.add_argument("--b-noise", type=float, default=282_000.0)
    ap.add_argument("--min-ess", type=float, default=0.5)
    ap.add_argument("--max-kl", type=float, default=0.15)
    a = ap.parse_args(argv)
    runs = load_runs(a.replay, a.tags)
    snaps = sorted({s for r in runs for s in r["scores"]})
    print(f"{len(runs)} runs; scored snapshots at micro-batches {snaps}; dL x1e3 +- SE over held-out batches\n")
    print(f"{'tag':3s} {'k':>2s} {'lr':>9s} " + " ".join(f"{'dL@' + str(s):>15s}" for s in snaps)
          + f" {'KL@last':>8s} {'ESS':>5s} {'stream_kl':>9s} {'grad':>6s}  note")
    for r in sorted(runs, key=lambda r: (r["tag"], r["k"], r["lr"])):
        cells = []
        for s in snaps:
            v = r["scores"].get(s)
            cells.append(f"{1e3 * v['dL']['mean']:8.2f}±{1e3 * v['dL']['se']:4.2f}" if v else " " * 13)
        last = r["scores"].get(max(r["scores"])) if r["scores"] else None
        lg = r["log"][len(r["log"]) // 2:] if r["log"] else []
        sk = np.mean([x["stream_kl"] for x in lg]) if lg else float("nan")
        gn = np.mean([x.get("grad_norm", np.nan) for x in lg]) if lg else float("nan")
        bad = [] if last is None or usable(last, a.min_ess, a.max_kl) else ["OUTSIDE VALIDITY"]
        if r["log"] and any(not np.isfinite(x.get("kl", 0.0)) for x in r["log"]):
            bad.append("NaN")
        print(f"{r['tag']:3s} {r['k']:2d} {r['lr']:9.3g} " + " ".join(f"{c:>15s}" for c in cells)
              + f" {last['kl']['mean'] if last else float('nan'):8.4f} {last['ess']['mean'] if last else float('nan'):5.2f}"
              + f" {sk:9.4f} {gn:6.2f}  {' '.join(bad)}")
    # per k: best usable lr per stream on the final snapshot
    final = max(snaps) if snaps else 0
    best: dict[tuple[str, int], dict] = {}
    for r in runs:
        v = r["scores"].get(final)
        if v is None or not usable(v, a.min_ess, a.max_kl):
            continue
        key = (r["tag"], r["k"])
        if key not in best or v["dL"]["mean"] > best[key]["scores"][final]["dL"]["mean"]:
            best[key] = r
    ks = sorted({r["k"] for r in runs})
    print(f"\nBEST USABLE LEARNING RATE PER (stream, k) at {final} micro-batches ({final * BATCH / 1e6:.2f}M decisions)")
    print(f"{'k':>3s} {'rows':>8s} | " + " | ".join(f"stream {t}: lr, dL x1e3 (rel. to 1x)" for t in a.tags)
          + " | mean rel. | McCandlish pred. | updates")
    ref = {t: best[(t, ks[0])]["scores"][final]["dL"]["mean"] for t in a.tags if (t, ks[0]) in best}
    for k in ks:
        cols, rels = [], []
        for t in a.tags:
            r = best.get((t, k))
            if r is None or t not in ref:
                cols.append(f"{'-':>34s}")
                continue
            g = r["scores"][final]["dL"]["mean"]
            rels.append(g / ref[t])
            cols.append(f"{r['lr']:9.3g} {1e3 * g:7.2f} ({g / ref[t]:5.2f}){' ' * 8}")
        print(f"{k:3d} {k * BATCH:8d} | " + " | ".join(cols)
              + f" | {np.mean(rels) if rels else float('nan'):9.2f} | {predicted_relative(k, a.b_noise):16.2f} | {final // k:7d}")
    # updates to reach the 1x run's final gain
    print(f"\nUPDATES TO REACH THE 1x RUN'S FINAL GAIN (best usable lr per k; interpolated between scored snapshots)")
    for t in a.tags:
        if (t, ks[0]) not in best:
            continue
        target = ref[t]
        base_updates = final // ks[0]
        line = []
        for k in ks:
            r = best.get((t, k))
            if r is None:
                continue
            curve = [(0.0, 0.0)] + sorted((s / k, v["dL"]["mean"]) for s, v in r["scores"].items())
            u = updates_to_reach(curve, target) if k != ks[0] else float(base_updates)
            line.append(f"k={k}: {'not reached' if u is None else f'{u:6.1f} updates ({base_updates / u:4.1f}x fewer)'}")
        print(f"  stream {t} (target dL {1e3 * target:.2f}e-3): " + " | ".join(line))
    progressive(runs, a.tags, a.min_ess, a.max_kl, a.b_noise)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
