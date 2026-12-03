"""Report on a frozen-policy diagnostic run (sokubot/rl/diagnostics.py, learner --diag-out).

    python -m scripts.diag_report --dir DIR [--out OUT] [--boot 2000] [--min-gap 2]

Prints tables, writes OUT/diag.json and the figures OUT/{advantages,noise,balance}.png.

WHAT EACH NUMBER MEANS
  * noise scale: E|g_n|^2 = |G|^2 + S/n over mini-batches of n rows. B_noise = S/|G|^2 is the batch
    size at which the batch gradient's noise equals its signal; the learner's batch is 16384 rows,
    so its SNR is 16384/B_noise. Fitted over chunk sizes 1, 2, 4, C chunks, CI by resampling batches.
  * term balance: |G_pg|, |G_anchor|, |G_ent| are unbiased (U-statistic over PAIRS of different
    batches at least `min-gap` apart, so a game that spans two batches does not inflate them). If the
    three terms nearly cancel (|G_total| << |G_pg|, cosines near -1) the policy is at a fixed point of
    the REGULARISED objective, whatever the advantages say.
  * advantages: the raw GAE advantage ret - v, before the learner's mean/std normalisation, with the
    critic's explained variance measured out of sample (the critic never trained on these batches).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sokubot.rl.diagnostics import TERMS, fit_noise, group_sq

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # reference palette, slots 1-4


# ---------------------------------------------------------------------------------------------
# gradient noise
# ---------------------------------------------------------------------------------------------
def sizes_for(C: int) -> list[int]:
    return [m for m in (1, 2, 4, 8, 16) if m <= C and C % m == 0]


def noise_table(within: np.ndarray, C: int, term: int, rows_per_chunk: int):
    """Mean |g|^2 per chunk-group size, per batch -> {m: [K]}."""
    K = within.shape[0]
    sl = slice(term * C, (term + 1) * C)
    out = {}
    for m in sizes_for(C):
        groups = [list(range(i, i + m)) for i in range(0, C, m)]
        out[m] = np.asarray([group_sq(within[b][sl, sl], groups).mean() for b in range(K)])
    return out


def fit_from(tab: dict, C: int, rows_per_chunk: int, batches=None) -> dict:
    ms = sorted(tab)
    sel = np.arange(len(next(iter(tab.values())))) if batches is None else batches
    sq = [tab[m][sel].mean() for m in ms]
    cnt = [len(sel) * C // m for m in ms]
    return fit_noise([m * rows_per_chunk for m in ms], sq, cnt)


def noise_report(gram: dict, C: int, rows_per_chunk: int, n_batch: int, boot: int, rng) -> dict:
    within = gram["within"]
    K = within.shape[0]
    out = {}
    for ti, term in enumerate(TERMS):
        tab = noise_table(within, C, ti, rows_per_chunk)
        fit = fit_from(tab, C, rows_per_chunk)
        bs = []
        for _ in range(boot):
            f = fit_from(tab, C, rows_per_chunk, rng.integers(0, K, K))
            bs.append((f["G2"], f["S"], f["B_noise"]))
        bs = np.asarray(bs)
        lo_hi = lambda x: [float(np.percentile(x, 2.5, method="nearest")),                  # noqa: E731
                         float(np.percentile(x, 97.5, method="nearest"))]
        snr = np.where(bs[:, 0] > 0, bs[:, 0] * n_batch / np.maximum(bs[:, 1], 1e-30), 0.0)
        out[term] = {"G2": fit["G2"], "S": fit["S"], "B_noise": fit["B_noise"],
                     "G2_ci": lo_hi(bs[:, 0]), "B_noise_ci": lo_hi(bs[:, 2]),
                     "snr_batch": fit["G2"] * n_batch / fit["S"] if fit["S"] > 0 else float("inf"),
                     "snr_batch_ci": lo_hi(snr), "sizes": {int(m) * rows_per_chunk: float(v.mean())
                                                           for m, v in tab.items()},
                     "frac_boot_G2_nonpositive": float((bs[:, 0] <= 0).mean())}
    return out


def cosines(gram: dict, C: int, K: int, term: int = 0) -> dict:
    within, cross = gram["within"], gram["cross"]
    sl = slice(term * C, (term + 1) * C)
    chunk, half = [], []
    for b in range(K):
        G = within[b][sl, sl]
        n = np.sqrt(np.diag(G))
        for i in range(C):
            for j in range(i + 1, C):
                chunk.append(G[i, j] / (n[i] * n[j]))
        A, B = list(range(C // 2)), list(range(C // 2, C))
        a, b2 = G[np.ix_(A, A)].sum(), G[np.ix_(B, B)].sum()
        half.append(G[np.ix_(A, B)].sum() / np.sqrt(a * b2))
    sub = cross[term * K:(term + 1) * K, term * K:(term + 1) * K]
    d = np.sqrt(np.diag(sub))
    batch = [sub[i, j] / (d[i] * d[j]) for i in range(K) for j in range(i + 1, K)]
    return {"chunk": np.asarray(chunk), "half": np.asarray(half), "batch": np.asarray(batch)}


def total_norm(within: np.ndarray, C: int, m: int) -> float:
    """RMS norm of the SUM of the three terms' gradients over groups of m adjacent chunks."""
    sq = []
    for b in range(within.shape[0]):
        G = within[b]
        for i in range(0, C, m):
            idx = [t * C + c for t in range(len(TERMS)) for c in range(i, i + m)]
            sq.append(G[np.ix_(idx, idx)].sum() / m ** 2)
    return float(np.sqrt(np.mean(sq)))


def balance(cross: np.ndarray, K: int, min_gap: int, drop: int | None = None) -> dict:
    keep = [b for b in range(K) if b != drop]
    T = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            vals = [cross[i * K + b, j * K + b2] for b in keep for b2 in keep if abs(b - b2) >= min_gap]
            T[i, j] = np.mean(vals)
    T = (T + T.T) / 2
    tot = T.sum()
    out = {"norm": {t: float(np.sqrt(max(T[i, i], 0))) for i, t in enumerate(TERMS)},
           "total_norm": float(np.sqrt(max(tot, 0))), "T": T}
    out["cos"] = {f"{TERMS[i]}~{TERMS[j]}": float(T[i, j] / np.sqrt(max(T[i, i], 1e-30) * max(T[j, j], 1e-30)))
                  for i in range(3) for j in range(i + 1, 3)}
    out["cos_pg_vs_regulariser"] = float((T[0, 1] + T[0, 2]) / np.sqrt(
        max(T[0, 0], 1e-30) * max(T[1, 1] + T[2, 2] + 2 * T[1, 2], 1e-30)))
    return out


# ---------------------------------------------------------------------------------------------
# advantages
# ---------------------------------------------------------------------------------------------
def describe(x: np.ndarray) -> dict:
    x = np.asarray(x, np.float64)
    s = x.std()
    z = (x - x.mean()) / max(s, 1e-12)
    e = np.sort(x ** 2)[::-1]
    c = np.cumsum(e) / max(e.sum(), 1e-30)
    top = lambda f: float(c[max(int(len(x) * f) - 1, 0)])                                 # noqa: E731
    return {"n": int(len(x)), "mean": float(x.mean()), "std": float(s),
            "skew": float((z ** 3).mean()), "excess_kurtosis": float((z ** 4).mean() - 3),
            "q": {str(q): float(np.percentile(x, q)) for q in (0.1, 1, 5, 25, 50, 75, 95, 99, 99.9)},
            "energy_top1pct": top(0.01), "energy_top5pct": top(0.05), "energy_top10pct": top(0.10),
            "rows_for_half_energy": float((np.searchsorted(c, 0.5) + 1) / len(x)),
            "frac_abs_lt_0.1std": float((np.abs(x - x.mean()) < 0.1 * s).mean())}


def autocorr(adv: np.ndarray, seg_len: int, lags=(1, 2, 5, 10, 20, 40)) -> dict:
    a = adv[: len(adv) // seg_len * seg_len].reshape(-1, seg_len).astype(np.float64)
    a = a - a.mean()
    v = (a ** 2).mean()
    rho = {k: float((a[:, :-k] * a[:, k:]).mean() / v) for k in lags if k < seg_len}
    taus = 1.0
    for k in range(1, seg_len):
        r = float((a[:, :-k] * a[:, k:]).mean() / v)
        if r <= 0:
            break
        taus += 2 * r
    return {"rho": rho, "tau": taus, "ess": float(len(adv) / taus)}


def advantage_report(rows, tags: dict, seg_len: int) -> dict:
    adv, ret, val, term, tag = (rows[k] for k in ("adv_raw", "ret", "value", "terminal", "tag"))
    names = {v: k for k, v in tags.items()}
    ev = lambda m: float(1 - np.var(ret[m] - val[m]) / np.var(ret[m]))                  # noqa: E731
    all_m = np.ones(len(adv), bool)
    out = {"all": {**describe(adv), "critic_ev_out_of_sample": ev(all_m),
                   "corr_adv_ret": float(np.corrcoef(adv, ret)[0, 1]),
                   "terminal_row_frac": float(term.mean()),
                   "terminal_energy_share": float((adv[term > 0] ** 2).sum() / (adv ** 2).sum()),
                   "autocorr": autocorr(adv, seg_len)}, "by_tag": {}}
    tot_e = (adv ** 2).sum()
    for code in sorted(set(tag.tolist())):
        m = tag == code
        if m.sum() < 200:
            continue
        d = describe(adv[m])
        d.update(row_share=float(m.mean()), energy_share=float((adv[m] ** 2).sum() / tot_e),
                 critic_ev_out_of_sample=ev(m), mean_ret=float(ret[m].mean()))
        out["by_tag"][names.get(code, str(code))] = d
    return out


# ---------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------
def _style(ax, grid="y"):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis=grid, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def figures(out: Path, rows, tags: dict, nz: dict, cos: dict, bal: dict, adv_rep: dict, n_batch: int,
            C: int, rows_per_chunk: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from math import erfc, sqrt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
                         "figure.facecolor": SURFACE})
    names = {v: k for k, v in tags.items()}
    adv = rows["adv_raw"].astype(np.float64)
    z = (adv - adv.mean()) / adv.std()
    tag = rows["tag"]
    big = [c for c in sorted(set(tag.tolist())) if (tag == c).mean() > 0.05][:4]

    # --- advantages -------------------------------------------------------------------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    edges = np.linspace(-8, 8, 161)
    mid = (edges[1:] + edges[:-1]) / 2
    h, _ = np.histogram(np.clip(z, -8, 8), edges, density=True)
    gauss = np.exp(-mid ** 2 / 2) / np.sqrt(2 * np.pi)
    a1.plot(mid, gauss, color=GRID, lw=2.5, label="normal, same std")
    a1.plot(mid, np.where(h > 0, h, np.nan), color=INK, lw=2, label="all rows")
    for i, c in enumerate(big):
        hc, _ = np.histogram(np.clip(z[tag == c], -8, 8), edges, density=True)
        a1.plot(mid, np.where(hc > 0, hc, np.nan), color=SERIES[i], lw=1.3, alpha=0.95,
                label=f"{names.get(c, c)} ({(tag == c).mean():.0%} of rows)")
    a1.set_yscale("log")
    a1.set_ylim(1e-6, 3)
    a1.set_xlabel("raw advantage, in standard deviations (clipped at +-8)")
    a1.set_ylabel("density (log)")
    k = adv_rep["all"]["excess_kurtosis"]
    a1.set_title(f"Advantages are heavy-tailed: excess kurtosis {k:.1f}", loc="left", fontsize=11,
                 color=INK)
    a1.legend(frameon=False, fontsize=8, labelcolor=INK2)
    _style(a1)
    e = np.sort(z ** 2)[::-1]
    cum = np.concatenate([[0], np.cumsum(e) / e.sum()])
    x = np.linspace(0, 1, len(cum))
    step = max(1, len(x) // 800)
    t = np.linspace(0, 6, 400)
    frac = np.array([erfc(v / sqrt(2)) for v in t])                    # P(|z| > t)
    share = frac + 2 * t * np.exp(-t * t / 2) / np.sqrt(2 * np.pi)       # their share of E[z^2]
    a2.plot(frac, share, color=GRID, lw=2.5, label="normal, same std")
    a2.plot(x[::step], cum[::step], color=INK, lw=2, label="all rows")
    for i, c in enumerate(big):
        ec = np.sort(z[tag == c] ** 2)[::-1]
        cc = np.concatenate([[0], np.cumsum(ec) / (z ** 2).sum()])
        xc = np.linspace(0, (tag == c).mean(), len(cc))
        a2.plot(xc[::max(1, len(cc) // 800)], cc[::max(1, len(cc) // 800)], color=SERIES[i], lw=1.3,
                label=f"{names.get(c, c)} alone")
    for f in (0.01, 0.1):
        v = cum[int(f * (len(cum) - 1))]
        a2.plot([f], [v], "o", color=INK, ms=5)
        a2.annotate(f"top {f:.0%} of rows carry {v:.0%}", (f, v), xytext=(f + 0.04, v - 0.07), fontsize=9,
                    color=INK2)
    a2.set_xlim(0, 1)
    a2.set_ylim(0, 1.02)
    a2.set_xlabel("fraction of rows, largest |advantage| first")
    a2.set_ylabel("share of total advantage energy (sum of squares)")
    a2.set_title("A few rows set the direction of every update", loc="left", fontsize=11, color=INK)
    a2.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")
    _style(a2, "both")
    fig.tight_layout()
    fig.savefig(out / "advantages.png", dpi=150)
    plt.close(fig)

    # --- gradient noise ---------------------------------------------------------------------
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    p = nz["pg"]
    ns = np.array(sorted(p["sizes"]))
    sq = np.array([p["sizes"][n] for n in ns])
    b1.plot(1 / ns, sq, "o", color=SERIES[0], ms=7, label="measured, policy-gradient term")
    xs = np.linspace(0, 1 / ns.min() * 1.05, 50)
    b1.plot(xs, p["G2"] + p["S"] * xs, color=SERIES[0], lw=1.6)
    b1.axhline(max(p["G2"], 0), color=INK2, lw=1, ls="--")
    b1.text(xs[-1], max(p["G2"], 0), "  signal |G|$^2$ (batch size -> infinity)", fontsize=8.5, color=INK2,
            va="bottom", ha="right")
    b1.axvline(1 / n_batch, color=SERIES[1], lw=1.2)
    b1.text(1 / n_batch, sq.max() * 0.55, f" learner batch\n {n_batch} rows", fontsize=8.5, color=INK2)
    b1.set_xlabel("1 / rows in the mini-batch")
    b1.set_ylabel("mean squared gradient norm")
    g2x = bal["norm"]["pg"] ** 2                      # cross-batch estimate: the same one the balance chart uses
    snr_x = n_batch * g2x / p["S"]
    b1.axhline(g2x, color=SERIES[2], lw=1.4, ls=":")
    if p["G2"] > 0:
        title = (f"Within-batch fit: noise scale {p['B_noise']:,.0f} rows (95% CI {p['B_noise_ci'][0]:,.0f} to "
                 f"{p['B_noise_ci'][1]:,.0f}), batch SNR {p['snr_batch']:.2f}")
    else:
        title = f"Within-batch fit: signal not distinguishable from zero (batch SNR below {p['snr_batch_ci'][1]:.2f}, 95%)"
    b1.set_title(title + f"\ncross-batch pairs (dotted green): |G|$^2$ {g2x:.3f}, batch SNR {snr_x:.2f}",
                 loc="left", fontsize=10)
    _style(b1, "both")
    pos = {"chunks of one game group": cos["chunk"], f"halves of a batch ({rows_per_chunk * C // 2:,} rows)": cos["half"],
           f"two batches ({n_batch:,} rows)": cos["batch"]}
    rng = np.random.default_rng(0)
    for i, (lab, v) in enumerate(pos.items()):
        b2.plot(v, i + rng.uniform(-0.12, 0.12, len(v)), "o", ms=3.5, alpha=0.45, color=SERIES[0], mec="none")
        b2.plot([v.mean()], [i], "|", ms=22, mew=2.5, color=INK)
        b2.text(v.mean(), i + 0.28, f"mean {v.mean():.3f}", ha="center", fontsize=9, color=INK2)
    b2.set_yticks(range(len(pos)))
    b2.set_yticklabels([k.replace("chunks of one game group", f"chunks ({rows_per_chunk:,} rows)") for k in pos],
                       fontsize=9, color=INK2)
    b2.axvline(0, color=INK2, lw=1)
    b2.set_ylim(-0.6, len(pos) - 0.3)
    b2.set_xlabel("cosine between the policy-gradient vectors of two independent samples")
    b2.set_title("How well do independent batches agree on the direction?", loc="left", fontsize=11)
    _style(b2, "x")
    fig.tight_layout()
    fig.savefig(out / "noise.png", dpi=150)
    plt.close(fig)

    # --- term balance -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    labs = ["advantage\n(policy gradient)", "BC anchor\n(kl_ref 0.05)", "entropy bonus\n(0.0183)", "sum of all\nthree"]
    vals = [bal["norm"]["pg"], bal["norm"]["anchor"], bal["norm"]["ent"], bal["total_norm"]]
    errs = [bal["se"].get(k, 0) for k in ("pg", "anchor", "ent", "total")]
    cols = [SERIES[0], SERIES[1], SERIES[2], INK]
    ax.bar(range(4), vals, color=cols, width=0.55, yerr=errs, error_kw={"ecolor": INK2, "lw": 1.2, "capsize": 3})
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.03, f"{v:.3f}", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labs, fontsize=9, color=INK2)
    ax.set_ylabel("norm of the true (noise-free) mean gradient")
    ax.set_title(f"Signal vs regularisers; cos(advantage, regularisers) = {bal['cos_pg_vs_regulariser']:+.2f}",
                 loc="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "balance.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--min-gap", type=int, default=2)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    out = a.out or a.dir / "report"
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((a.dir / "meta.json").read_text())
    z = np.load(a.dir / "gram.npz")
    gram = {"within": z["within"], "cross": z["cross"]}
    rows = dict(np.load(a.dir / "rows.npz"))
    C, K, seg_len = int(z["chunks"]), int(z["batches"]), int(meta["seg_len"])
    n_batch = len(rows["adv_raw"]) // K
    rows_per_chunk = (n_batch // seg_len // C) * seg_len
    rng = np.random.default_rng(0)

    nz = noise_report(gram, C, rows_per_chunk, n_batch, a.boot, rng)
    cos = cosines(gram, C, K)
    bal = balance(gram["cross"], K, a.min_gap)
    jk = [balance(gram["cross"], K, a.min_gap, drop=b) for b in range(K)]
    se = {}
    for key in ("pg", "anchor", "ent"):
        v = np.array([j["norm"][key] for j in jk])
        se[key] = float(np.sqrt((K - 1) / K * ((v - v.mean()) ** 2).sum()))
    v = np.array([j["total_norm"] for j in jk])
    se["total"] = float(np.sqrt((K - 1) / K * ((v - v.mean()) ** 2).sum()))
    bal["se"] = se
    adv_rep = advantage_report(rows, meta["tags"], seg_len)

    print(f"\n{K} batches x {n_batch:,} rows; {C} chunks of {rows_per_chunk:,} rows; "
          f"{len(meta.get('rounds', []))} rounds")
    print("\nGRADIENT NOISE (E|g_n|^2 = |G|^2 + S/n)")
    for t, r in nz.items():
        print(f"  {t:6s} |G|^2 {r['G2']:.3e} [{r['G2_ci'][0]:.2e}, {r['G2_ci'][1]:.2e}]  S {r['S']:.3e}  "
              f"B_noise {r['B_noise']:,.0f} [{r['B_noise_ci'][0]:,.0f}, {r['B_noise_ci'][1]:,.0f}]  "
              f"batch SNR {r['snr_batch']:.3f} [{r['snr_batch_ci'][0]:.3f}, {r['snr_batch_ci'][1]:.3f}]  "
              f"(G2<=0 in {r['frac_boot_G2_nonpositive']:.0%} of resamples)")
    for k, v in cos.items():
        print(f"  cos (pg) between {k:5s} samples: mean {v.mean():+.4f}  sd {v.std():.4f}  n {len(v)}")
    n4 = 2 * rows_per_chunk
    print(f"  RMS norm of the sum of the three terms at {n4:,} rows (logged grad_norm was 2.1-2.6 at 4,096): "
          f"{total_norm(gram['within'], C, 2):.3f}; at {rows_per_chunk:,}: {total_norm(gram['within'], C, 1):.3f}")
    print("\nTERM BALANCE (U-statistic over batch pairs >= %d apart; +- is the jackknife SE)" % a.min_gap)
    for t in TERMS:
        print(f"  |G_{t}| {bal['norm'][t]:.4f} +- {se[t]:.4f}")
    print(f"  |G_total| {bal['total_norm']:.4f} +- {se['total']:.4f}")
    for k, v in bal["cos"].items():
        print(f"  cos {k}: {v:+.3f}")
    print(f"  cos(pg, anchor+ent): {bal['cos_pg_vs_regulariser']:+.3f}")
    d = adv_rep["all"]
    print(f"\nADVANTAGES (raw, before normalisation): n {d['n']:,} mean {d['mean']:+.4f} std {d['std']:.4f} "
          f"skew {d['skew']:+.2f} excess kurtosis {d['excess_kurtosis']:.1f}")
    print("  quantiles: " + "  ".join(f"p{q}={v:+.3f}" for q, v in d["q"].items()))
    print(f"  energy (sum of squares) carried by the top 1% / 5% / 10% of rows: {d['energy_top1pct']:.0%} / "
          f"{d['energy_top5pct']:.0%} / {d['energy_top10pct']:.0%}; half the energy sits in "
          f"{d['rows_for_half_energy']:.2%} of rows; {d['frac_abs_lt_0.1std']:.0%} of rows have |A| < 0.1 sd")
    print(f"  critic explained variance (out of sample) {d['critic_ev_out_of_sample']:.3f}; "
          f"corr(adv, return) {d['corr_adv_ret']:.3f}; terminal rows {d['terminal_row_frac']:.2%} of rows "
          f"carry {d['terminal_energy_share']:.0%} of energy")
    ac = d["autocorr"]
    print("  autocorrelation within a segment: " + "  ".join(f"lag{k}={v:+.2f}" for k, v in ac["rho"].items())
          + f"  -> integrated time {ac['tau']:.1f} rows, effective sample size {ac['ess']:,.0f} of {d['n']:,}")
    print("  by opponent:")
    for name, r in adv_rep["by_tag"].items():
        print(f"    {name:18s} rows {r['row_share']:5.1%} energy {r['energy_share']:5.1%} std {r['std']:.3f} "
              f"kurt {r['excess_kurtosis']:6.1f} critic EV {r['critic_ev_out_of_sample']:+.2f} "
              f"mean return {r['mean_ret']:+.3f}")
    res = {"noise": nz, "cos": {k: {"mean": float(v.mean()), "sd": float(v.std()), "n": len(v)}
                                for k, v in cos.items()},
           "balance": {k: v for k, v in bal.items() if k != "T"}, "advantages": adv_rep,
           "geometry": {"batches": K, "rows_per_batch": n_batch, "chunks": C, "rows_per_chunk": rows_per_chunk},
           "scalars": meta.get("scalars")}
    (out / "diag.json").write_text(json.dumps(res, indent=1, default=float))
    if not a.no_figures:
        figures(out, rows, meta["tags"], nz, cos, bal, adv_rep, n_batch, C, rows_per_chunk)
        print(f"\nwrote {out}/diag.json and advantages.png, noise.png, balance.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
