"""Training/validation curves + a data-scaling panel for the hit-race value-net input ablation.

    python -m scripts.hitq_plot_curves --final DIR/arms [--prelim DIR/arms] --out curves.png

Reads `<arm>_s<seed>/real.log.jsonl` (per-step training loss; validation every 1,000 steps) and `report.json` from a sweep
output directory.  Writes the PNG and `<out>.csv` (the plotted numbers: the table view for the low-contrast colours).
Light by design: ~20 small files, no GPU, one thread.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARMS = [("base", "base"), ("chars", "+ chars"), ("ids", "+ chars, act, proj"), ("opp", "+ opp_prev"), ("all", "all (+ hand)")]
COLORS = {"base": "#2a78d6", "chars": "#eb6834", "ids": "#1baf7a", "opp": "#eda100", "all": "#e87ba4"}   # fixed slot order
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"


def load(root: Path, arm: str, seeds=(0, 1)):
    runs = []
    for s in seeds:
        d = root / f"{arm}_s{s}"
        if not (d / "real.log.jsonl").exists():
            continue
        rows = [json.loads(line) for line in (d / "real.log.jsonl").read_text().splitlines()]
        ev = [(r["step"] + 1, r["val_j1_neutral"]["nll"]) for r in rows if "val_j1_neutral" in r]
        loss = np.array([r["loss"] for r in rows])
        runs.append({"step": np.array([e[0] for e in ev]), "val": np.array([e[1] for e in ev]), "loss": loss,
                     "rep": json.loads((d / "report.json").read_text())})
    return runs


def ema(x: np.ndarray, span: int) -> np.ndarray:
    a, out, m = 2 / (span + 1), np.empty(len(x)), x[0]
    for i, v in enumerate(x):
        m = a * v + (1 - a) * m
        out[i] = m
    return out


def prior_of(root: Path) -> float:
    return float(json.loads((root / "summary.json").read_text())["base_s0"]["prior_neutral"])


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True)
    ap.add_argument("--prelim")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prelim-decisions", type=float, default=2.4e6)
    ap.add_argument("--final-decisions", type=float, default=9.79e6)
    a = ap.parse_args()
    fin = Path(a.final).expanduser()
    prior = prior_of(fin)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
    table, handles = [], []
    for arm, label in ARMS:
        runs = load(fin, arm)
        if not runs:
            continue
        c = COLORS[arm]
        step = runs[0]["step"]
        val = np.mean([r["val"] for r in runs], 0)
        best = float(np.mean([min(r["val"]) for r in runs]))
        spread = float(abs(runs[0]["val"].min() - runs[-1]["val"].min())) if len(runs) > 1 else 0.0
        h, = ax[0].plot(step, val, color=c, lw=2, marker="o", ms=4.5, mfc=c, mec=SURFACE, mew=1, label=f"{label}   {best:.4f}")
        handles.append(h)
        ib = int(np.argmin(val))
        ax[0].plot(step[ib], val[ib], marker="o", ms=11, mfc="none", mec=c, mew=1.6)
        tl = np.mean([ema(r["loss"], 400) for r in runs], 0)
        ax[1].plot(np.arange(1, len(tl) + 1)[1000:], tl[1000:], color=c, lw=2)
        table.append({"arm": arm, "best_val_nll_mean": round(best, 4), "seed_spread": round(spread, 4),
                      "best_step_mean": int(np.mean([r["step"][int(np.argmin(r["val"]))] for r in runs])),
                      "val_nll_last": round(float(val[-1]), 4), "val_nll_at_6000": round(float(val[5]), 4),
                      "train_loss_ema_last": round(float(tl[-1]), 3), "params": runs[0]["rep"]["variants"]["real"]["params"]})
    ax[0].axhline(prior, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax[0].text(10000, prior + 0.0006, "constant prior (ignores the game state)", ha="right", va="bottom", color=INK2, fontsize=9)
    ax[0].set(xlabel="training step", ylabel="validation nll, neutral rows  (lower is better)", ylim=(0.812, 0.869),
              xlim=(500, 10300))
    ax[0].set_title("Validation loss: ids/opp still edging down at 10k;\nthe hand arm overfits after step 4,000", loc="left", fontsize=11)
    ax[0].annotate("ring = checkpoint kept (best val)", xy=(0.02, 0.03), xycoords="axes fraction", color=INK2, fontsize=9)
    ax[1].set(xlabel="training step", ylabel="training loss (400-step moving average)",
              xlim=(1000, 10000))
    ax[1].set_title("Training loss keeps falling for every arm,\nfastest for the arm that overfits", loc="left", fontsize=11)
    if a.prelim:
        ends = []
        pre = Path(a.prelim).expanduser()
        pp = prior_of(pre)
        for arm, label in ARMS[:4]:
            r0, r1 = load(pre, arm), load(fin, arm)
            if not (r0 and r1):
                continue
            g0 = pp - float(np.mean([r["rep"]["variants"]["real"]["val"]["j1"]["neutral"]["nll"] for r in r0]))
            g1 = prior - float(np.mean([r["rep"]["variants"]["real"]["val"]["j1"]["neutral"]["nll"] for r in r1]))
            ax[2].plot([a.prelim_decisions, a.final_decisions], [g0, g1], color=COLORS[arm], lw=2, marker="o", ms=6,
                       mec=SURFACE, mew=1)
            ends.append((g0, g1, arm))
            for t in table:
                if t["arm"] == arm:
                    t["gain_over_prior_prelim"], t["gain_over_prior_final"] = round(g0, 4), round(g1, 4)
        for k, side in ((1, "final"), (0, "prelim")):
            ys = sorted(((e[k], e[2]) for e in ends))
            pos = [y for y, _ in ys]
            for i in range(1, len(pos)):
                pos[i] = max(pos[i], pos[i - 1] + 0.0028)
            for (y, arm), yp in zip(ys, pos):
                if side == "final":
                    ax[2].text(a.final_decisions * 1.07, yp, f"{y:.3f}", color=INK, va="center", fontsize=9)
                else:
                    ax[2].text(a.prelim_decisions / 1.07, yp, f"{y:.3f}", color=INK, va="center", ha="right", fontsize=9)
        ax[2].set(xscale="log", xlim=(1.4e6, 17e6), ylim=(0.0, 0.06), xlabel="training decisions in the corpus (log scale)",
                  ylabel="gain over the constant prior (nats)")
        ax[2].set_title("More replays: the gain over the prior\nroughly doubled (4x the data)", loc="left", fontsize=11)
        ax[2].set_xticks([2.4e6, 9.8e6]); ax[2].set_xticklabels(["2.4M\n(1,159 replays)", "9.8M\n(4,549 replays)"])
        ax[2].annotate("different held-out players and 6k vs 10k steps:\nindicative, not a controlled comparison",
                       xy=(0.03, 0.04), xycoords="axes fraction", color=INK2, fontsize=9, va="bottom")
    for x in ax:
        x.grid(True, color=GRID, lw=0.8); x.set_axisbelow(True)
        for s in ("top", "right"):
            x.spines[s].set_visible(False)
        pass
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=10, title="arm, best validation nll (mean of 2 seeds)",
               title_fontsize=9, bbox_to_anchor=(0.5, -0.005))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.2, wspace=0.27)
    out = Path(a.out).expanduser()
    fig.savefig(out, dpi=140, facecolor=SURFACE)
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        keys = sorted({k for t in table for k in t}, key=lambda k: (k != "arm", k))
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(table)
    print(out, out.with_suffix(".csv"))


if __name__ == "__main__":
    main()
