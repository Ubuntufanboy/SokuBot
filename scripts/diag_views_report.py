"""Tables and figures for scripts/diag_views.py output (gradient signal/noise per row subset).

    python -m scripts.diag_views_report --npz views-act.npz [more.npz] [--out DIR] [--gap 1]

Per view (a subset of rows; contributions are normalised by the FULL batch size, see
sokubot/rl/diag_views.py):
  SNR            |G|^2 / noise of the view's own gradient over one batch, pg term. Reported three ways
                 from batch pairs (pooled; same collection run only; DIFFERENT runs only: no shared
                 game slots) and once from chunks inside a batch (no batch independence needed).
  full-batch SNR the same view if the WHOLE batch were drawn from it: SNR * N / n_view.
  shares         the view's part of the full gradient: exact for views that partition the rows.
                 energy = E<g_view, g_all> / E|g_all|^2 (mostly noise); signal = <G_view, G_all>/|G_all|^2.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from sokubot.rl.diagnostics import TERMS

T = len(TERMS)
PARTS = {"act": ("free", "stunned", "committed"), "top": ("top2.5", "rest97.5"),
         "top1": ("top1", "rest99"), "top10": ("top10", "rest90"), "games": ("com", "no_com")}


def pair_mask(runs: np.ndarray, mode: str, gap: int) -> np.ndarray:
    a = np.arange(len(runs))
    same = runs[:, None] == runs[None, :]
    dist = np.abs(a[:, None] - a[None, :])
    off = a[:, None] != a[None, :]
    if mode == "pooled":
        return off & (~same | (dist >= gap))
    if mode == "within":
        return off & same & (dist >= gap)
    if mode == "cross":
        return off & ~same
    raise ValueError(mode)


class Views:
    def __init__(self, z):
        self.views = [str(v) for v in z["views"]]
        self.V, self.K, self.C = len(self.views), int(z["batches"]), int(z["chunks"])
        self.runs = np.asarray(z["runs"])
        K, VT = self.K, self.V * T
        self.X = np.asarray(z["cross"]).reshape(VT, K, VT, K)             # [vt, a, vt2, b]
        self.W = np.asarray(z["within"])                                  # [K, VT*C, VT*C]
        self.n_rows = np.asarray(z["n_rows"], float)
        self.view_rows = np.asarray(z["view_rows"], float)                # [K, V]
        self.adv_sq = np.asarray(z["adv_sq"], float)
        self.N = float(self.n_rows.mean())

    def i(self, view: str) -> int:
        return self.views.index(view)

    def vt(self, view: str, term: str) -> int:
        return self.i(view) * T + TERMS.index(term)

    # --- estimators; `keep` drops batches (jackknife) ---------------------------------------
    def _mask(self, mode, gap, keep):
        return pair_mask(self.runs, mode, gap) & keep[:, None] & keep[None, :]

    def g2(self, vt, mode="pooled", gap=1, keep=None, vt2=None):
        keep = np.ones(self.K, bool) if keep is None else keep
        M = self._mask(mode, gap, keep)
        blk = self.X[vt, :, vt if vt2 is None else vt2, :]
        return float(blk[M].mean()) if M.any() else float("nan")

    def energy(self, vt, keep=None, vt2=None):
        keep = np.ones(self.K, bool) if keep is None else keep
        d = np.diagonal(self.X[vt, :, vt if vt2 is None else vt2, :])
        return float(d[keep].mean())

    def snr(self, vt, mode="pooled", gap=1, keep=None):
        g2 = self.g2(vt, mode, gap, keep)
        noise = self.energy(vt, keep) - g2
        return g2 / noise if noise > 0 else float("nan")

    def snr_within(self, vt, keep=None):
        keep = np.ones(self.K, bool) if keep is None else keep
        C = self.C
        idx = vt * C + np.arange(C)
        sub = self.W[keep][:, idx][:, :, idx]                              # [k, C, C]
        off = ~np.eye(C, dtype=bool)
        g2 = float(C ** 2 * sub[:, off].mean())
        tot = float(sub.sum((1, 2)).mean())
        return g2 / (tot - g2) if tot > g2 else float("nan"), g2

    def jack(self, fn) -> tuple[float, float]:
        full = fn(np.ones(self.K, bool))
        vals = []
        for j in range(self.K):
            keep = np.ones(self.K, bool)
            keep[j] = False
            vals.append(fn(keep))
        vals = np.asarray(vals, float)
        se = float(np.sqrt((self.K - 1) / self.K * np.nansum((vals - np.nanmean(vals)) ** 2)))
        return full, se


def sdiv(a: float, b: float) -> float:
    return float(a / b) if b not in (0.0, 0) and np.isfinite(b) and np.isfinite(a) else float("nan")


def fmt(x, se=None, w=7, d=3):
    if x is None or not np.isfinite(x):
        return f"{'n/a':>{w}s}"
    s = f"{x:.{d}f}"
    return f"{s:>{w}s}" + (f" ±{se:.{d}f}" if se is not None and np.isfinite(se) else "")


def report(V: Views, gap: int, out: Path | None) -> dict:
    N = V.N
    res: dict = {"views": {}}
    pg = "pg"
    print(f"\n{V.K} batches ({', '.join(f'run {r}: {int((V.runs == r).sum())}' for r in sorted(set(V.runs)))}) of "
          f"{N:,.0f} rows; pairs at least {gap} apart within a run")
    print("\nPOLICY-GRADIENT SNR per view (one batch's gradient of the view's rows; 95% ~ 2 SE)")
    print(f"{'view':12s} {'rows':>6s} | {'|G|^2 pooled':>16s} {'SNR pooled':>16s} {'SNR in-run':>16s} {'SNR cross-run':>16s} "
          f"{'SNR chunks':>12s} | {'full-batch SNR':>14s}")
    for v in V.views:
        vt = V.vt(v, pg)
        n_v = V.view_rows[:, V.i(v)].mean()
        g2, g2se = V.jack(lambda k: V.g2(vt, "pooled", gap, k))
        s_p, s_pse = V.jack(lambda k: V.snr(vt, "pooled", gap, k))
        s_w, s_wse = V.jack(lambda k: V.snr(vt, "within", gap, k)) if (V.runs == V.runs[0]).sum() > 1 else (np.nan, np.nan)
        s_x, s_xse = V.jack(lambda k: V.snr(vt, "cross", gap, k)) if len(set(V.runs)) > 1 else (np.nan, np.nan)
        s_c, _ = V.snr_within(vt)
        full = s_p * N / n_v if np.isfinite(s_p) else np.nan
        res["views"][v] = {"rows": float(n_v), "rows_frac": float(n_v / N), "G2_pg": g2, "G2_pg_se": g2se,
                           "snr_pooled": s_p, "snr_pooled_se": s_pse, "snr_inrun": s_w, "snr_crossrun": s_x,
                           "snr_chunks": s_c, "snr_fullbatch": full}
        print(f"{v:12s} {100 * n_v / N:5.1f}% | {fmt(g2, g2se, 7, 3)} {fmt(s_p, s_pse, 6, 3)} {fmt(s_w, s_wse, 6, 3)} "
              f"{fmt(s_x, s_xse, 6, 3)} {fmt(s_c, None, 12, 3)} | {fmt(full, None, 14, 3)}")
    ia = V.i("all")
    print("\nSHARES of the full batch (rows / advantage energy / gradient energy E<g_v,g_all>/E|g_all|^2 / "
          "signal <G_v,G_all>/|G_all|^2), per term")
    print(f"{'view':12s} {'rows':>6s} {'adv^2':>6s} | " + " | ".join(f"{t + ' energy':>11s} {t + ' signal':>15s}" for t in TERMS)
          + f" | {'cos(G_pg_v, G_pg_all)':>22s}")
    for v in V.views:
        if v == "all":
            continue
        iv = V.i(v)
        cols = []
        rec = {}
        for t in TERMS:
            vt_v, vt_a = V.vt(v, t), V.vt("all", t)
            e = sdiv(V.energy(vt_v, vt2=vt_a), V.energy(vt_a))
            sg, sgse = V.jack(lambda k, vt_v=vt_v, vt_a=vt_a: sdiv(V.g2(vt_v, "pooled", gap, k, vt2=vt_a),
                                                                    V.g2(vt_a, "pooled", gap, k)))
            rec[t] = {"energy_share": e, "signal_share": sg, "signal_share_se": sgse}
            cols.append(f"{e:11.3f} {sg:7.3f} ±{sgse:5.3f}")
        res["views"][v]["shares"] = rec
        vt_v, vt_a = V.vt(v, "pg"), V.vt("all", "pg")
        cs, csse = V.jack(lambda k: sdiv(V.g2(vt_v, "pooled", gap, k, vt2=vt_a),
                                         float(np.sqrt(max(V.g2(vt_v, "pooled", gap, k), 0) * max(V.g2(vt_a, "pooled", gap, k), 0)))))
        res["views"][v]["cos_pg_all"] = cs
        print(f"{v:12s} {100 * V.view_rows[:, iv].mean() / N:5.1f}% {100 * V.adv_sq[:, iv].sum() / V.adv_sq[:, ia].sum():5.1f}% | "
              + " | ".join(cols) + f" | {fmt(cs, csse, 22, 2)}")
    print("\nTERM BALANCE per view (contribution norms; per-row-mean in brackets = x N/n_view)")
    print(f"{'view':12s} {'|G_pg|':>16s} {'|G_anchor|':>16s} {'|G_ent|':>16s} {'|G_total|':>9s} {'cos(pg,reg)':>11s}")
    for v in V.views:
        n_v = V.view_rows[:, V.i(v)].mean()
        scale = N / n_v
        cells, rec = [], {}
        for t in TERMS:
            g, gse = V.jack(lambda k, vt=V.vt(v, t): np.sqrt(max(V.g2(vt, "pooled", gap, k), 0.0)))
            cells.append(f"{g:6.3f}[{g * scale:6.3f}]")
            rec[t] = float(g)
        T3 = np.zeros((T, T))
        keep = np.ones(V.K, bool)
        M = V._mask("pooled", gap, keep)
        for i, ti in enumerate(TERMS):
            for j, tj in enumerate(TERMS):
                T3[i, j] = V.X[V.vt(v, ti), :, V.vt(v, tj), :][M].mean()
        T3 = (T3 + T3.T) / 2
        tot = float(np.sqrt(max(T3.sum(), 0)))
        reg = T3[1, 1] + T3[2, 2] + 2 * T3[1, 2]
        cos = (T3[0, 1] + T3[0, 2]) / np.sqrt(max(T3[0, 0], 1e-30) * max(reg, 1e-30)) if T3[0, 0] > 0 and reg > 0 else float("nan")
        rec.update(total=tot, cos_pg_reg=float(cos))
        res["views"][v]["terms"] = rec
        print(f"{v:12s} {cells[0]:>16s} {cells[1]:>16s} {cells[2]:>16s} {tot:9.3f} {fmt(cos, None, 11, 2)}")
    return res


def figures(V: Views, res: dict, out: Path, stem: str = "views"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.diag_report import GRID, INK, INK2, SERIES, SURFACE, _style
    plt.rcParams.update({"font.size": 10, "figure.facecolor": SURFACE, "axes.edgecolor": GRID})
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * V.V + 1.6))
    ys = np.arange(V.V)[::-1]
    for y, v in zip(ys, V.views):
        r = res["views"][v]
        if np.isfinite(r["snr_pooled"]):
            ax.barh(y, r["snr_pooled"], xerr=2 * r["snr_pooled_se"] if np.isfinite(r["snr_pooled_se"]) else None,
                    color=SERIES[0], height=0.6, ecolor=INK2, capsize=3)
        if np.isfinite(r["snr_chunks"]):
            ax.plot([r["snr_chunks"]], [y], "D", color=SERIES[1], ms=6, mec=SURFACE)
        ax.text(max(r["snr_pooled"], 0) if np.isfinite(r["snr_pooled"]) else 0, y,
                f"  {100 * r['rows_frac']:.0f}% of rows", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels(V.views, color=INK2)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel("policy-gradient SNR of one batch's gradient on the view's rows (bars: batch pairs, 2 SE; diamonds: chunks)")
    ax.set_title("Where the signal-to-noise is", loc="left", fontsize=11, color=INK)
    _style(ax, "x")
    fig.tight_layout()
    fig.savefig(out / f"{stem}_snr.png", dpi=150)
    plt.close(fig)
    for name, members in PARTS.items():
        if not all(m in V.views for m in members):
            continue
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        labels = ["rows", "advantage energy", "pg gradient energy", "pg signal"]
        w = 0.8 / len(members)
        ia = V.i("all")
        for k, m in enumerate(members):
            iv = V.i(m)
            r = res["views"][m]
            vals = [r["rows_frac"], V.adv_sq[:, iv].sum() / V.adv_sq[:, ia].sum(),
                    r["shares"]["pg"]["energy_share"], r["shares"]["pg"]["signal_share"]]
            ses = [0, 0, 0, r["shares"]["pg"]["signal_share_se"]]
            ax.bar(np.arange(4) + k * w, vals, w * 0.92, color=SERIES[k % 4], label=m, yerr=[2 * s for s in ses],
                   ecolor=INK2, capsize=2)
        ax.set_xticks(np.arange(4) + w * (len(members) - 1) / 2)
        ax.set_xticklabels(labels, color=INK2)
        ax.set_ylabel("share of the full batch")
        ax.legend(frameon=False)
        ax.set_title(f"How the {name} split divides rows, energy and signal", loc="left", fontsize=11, color=INK)
        _style(ax, "y")
        fig.tight_layout()
        fig.savefig(out / f"{stem}_{name}.png", dpi=150)
        plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--npz", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--gap", type=int, default=1)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    import json
    for f in a.npz:
        z = np.load(f)
        V = Views(z)
        print(f"\n===== {f}")
        res = report(V, a.gap, a.out)
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / (f.stem + ".json")).write_text(json.dumps(res, indent=1, default=float))
            if not a.no_figures:
                figures(V, res, a.out, f.stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
