"""Upstream of the threat: where do the bot's trajectories split from humans'?

    python -m scripts.upstream profile --name H --heldout ~/sokubot-runs/bc/bc-cirno-s0.pt \
        --bank /scratch/$USER/bc-bank --captures /scratch/$USER/statecap-soku --opponent 7 \
        --ckpt ~/sokubot-runs/bc/bc-cirno-s0.pt --out H.npz
    python -m scripts.upstream profile --name B1 --dirs '/scratch/$USER/vscom-eval/bc-ind*_c7' --ckpt ... --out B1.npz
    python -m scripts.upstream report --human H.npz --bots B1.npz B2.npz

Pre-registration: docs/experiments/2026-10-09-upstream-prereg.md.

For each threat onset t0, a pre-threat window of 30 ticks. The visible flag rises at t0 and holds
for 3 ticks; nothing is visible on t0-10..t0-1. For each onset, a calm window as well (30 ticks
with no threat until 10 after). Per window it records:
* Cirno's postures and starts (jump, dash, attack);
* her inputs (up, D, toward, away);
* on decision-grid rows, the policy's per-tick P(up), P(D), P(toward), P(away), with the empirical
  inputs on the same ticks.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from scripts import contact_decomp as cd
from scripts import threat_conversion as tc
from scripts.flicker_eval import CLASSES
from scripts.guard_shift import window_rows
from scripts.matchup_profile import capture_files
from sokubot.data.state import FLOOR_EPS, HAND_COLUMNS, STAGE_SPAN, _channels
from sokubot.rl.extra import extra_torch
from sokubot.rl.policy_io import load_agent

L, CALM_AFTER, W, SLOTS = 30, 10, 5, 8
CIRNO, YUYUKO = 16, 7
POSTURES = ("walk-back", "walk-forward", "idle/crouch", "air-free", "landing", "dash/flight",
            "attack", "skill/spell", "stun", "other")
STARTS = ("jump", "dash", "attack")
INPUTS = ("up", "D", "toward", "away")


def posture(a: np.ndarray) -> np.ndarray:
    a = a.astype(int)
    return np.select([a == 5, a == 4, a <= 3, a == 10, a < 50, (a >= 50) & (a < 167),
                      (a >= 200) & (a < 300), (a >= 300) & (a < 400), (a >= 400) & (a < 700)],
                     [0, 1, 2, 4, 3, 8, 5, 6, 7], 9)


def round_arrays(d: dict, idx: np.ndarray) -> dict:
    """Per-tick arrays for one round."""
    a = d["a"][idx]
    cls = cd.action_class(a)
    y = d["y"][idx]
    ground = y <= FLOOR_EPS
    pos = posture(a)
    jump = np.r_[False, ground[:-1] & ~ground[1:] & (cls[1:] == cd.FREE)]
    dash = np.r_[False, (cls[1:] == CLASSES.index("dash")) & (cls[:-1] != CLASSES.index("dash"))]
    att = np.r_[False, cd.ATTACK[cls[1:]] & ~cd.ATTACK[cls[:-1]]]
    left = d["x2"][idx] > d["x"][idx]                                      # away is left
    toward = np.where(left, d["right"][idx], d["left"][idx]) > 0
    away = np.where(left, d["left"][idx], d["right"][idx]) > 0
    vis, _ = tc.strata(d, idx)
    alive = (d["hp"][idx] > 0) & (d["hp2"][idx] > 0)
    sep = np.hypot(d["x2"][idx] - d["x"][idx], d["y2"][idx] - d["y"][idx]) / STAGE_SPAN
    return {"pos": pos, "starts": np.stack([jump, dash, att], 1),
            "inp": np.stack([d["up"][idx] > 0, d["dbtn"][idx] > 0, toward, away], 1),
            "vis": vis & alive, "alive": alive, "sep": sep, "left": left}


def windows(ra: dict, rng) -> tuple[np.ndarray, np.ndarray]:
    """-> (threat onsets t0, calm window ends t1), round-local."""
    vis, alive = ra["vis"], ra["alive"]
    n = len(vis)
    cs = np.r_[0, np.cumsum(vis)]
    ca = np.r_[0, np.cumsum(~alive)]
    nvis = lambda lo, hi: cs[np.clip(hi, 0, n)] - cs[np.clip(lo, 0, n)]      # visible ticks in [lo, hi)
    dead = lambda lo, hi: ca[np.clip(hi, 0, n)] - ca[np.clip(lo, 0, n)]
    t = np.arange(L, n - 3)
    on = (vis[t] & ~vis[t - 1] & vis[t + 1] & vis[t + 2] & (nvis(t - 10, t) == 0)
          & (dead(t - L, t + 1) == 0))
    t0 = t[on]
    t1c = np.arange(L, n - CALM_AFTER)
    calm = (nvis(t1c - L, t1c + CALM_AFTER) == 0) & (dead(t1c - L, t1c + 1) == 0)
    cand = t1c[calm]
    t1 = rng.choice(cand, size=min(len(cand), len(t0)), replace=False) if len(cand) else cand
    return t0, np.sort(t1)


def bc_window(model, ra, state, proj, hand, chars, side, idx, w0: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Policy P and empirical inputs, summed over the window's decision-grid chunks (chunk ticks
    inside the round): (P sums [4], empirical sums [4], ticks)."""
    pol, obs, H = model
    g = np.arange(w0, w0 + L)
    g = g[(g % W == 0) & (g + W < len(ra["pos"]))]
    if not len(g):
        return np.zeros(4), np.zeros(4), 0
    rows = window_rows(idx, g, H)
    B = len(g)
    S = torch.from_numpy(state[rows].astype(np.float32))
    P = torch.from_numpy(proj[rows].astype(np.float32))
    hd = torch.from_numpy(hand[rows].reshape(B * H, 2, -1).astype(np.float32))
    sd = torch.full((B,), side, dtype=torch.long)
    ch = torch.tensor([chars] * (B * H))
    extra = extra_torch(obs.spec, hd, ch, sd.repeat_interleave(H, 0),
                        S.reshape(B * H, *S.shape[2:]), P.reshape(B * H, *P.shape[2:]))
    with torch.no_grad():
        z = obs(S, P, sd, extra.reshape(B, H, -1))
        lr, ud, btn = pol.logits(z, sd)
        plr, pud, pb = torch.softmax(lr, -1).numpy(), torch.softmax(ud, -1).numpy(), torch.sigmoid(btn).numpy()
    u = g[:, None] + 1 + np.arange(W)[None, :]
    left = ra["left"][u]
    p = np.stack([pud[..., 1], pb[..., 3], np.where(left, plr[..., 2], plr[..., 1]),
                  np.where(left, plr[..., 1], plr[..., 2])], -1)             # up, D, toward, away
    e = ra["inp"][u].astype(float)
    return p.sum((0, 1)), e.sum((0, 1)), int(u.size)


def profile(a) -> int:
    torch.set_num_threads(2)
    rng = np.random.default_rng(0)
    model = None
    if a.ckpt:
        pol, obs, H, _, _, _ = load_agent(Path(a.ckpt).expanduser(), "cpu")
        model = (pol, obs, H)
    jobs = []
    if a.heldout:
        held = set(torch.load(Path(a.heldout).expanduser(), map_location="cpu",
                              weights_only=False)["bc"]["val_replays"])
        reps = json.loads((a.bank / "replays.json").read_text())
        where = {p.split("/")[-2]: p for p in glob.glob(str(a.captures / "w*" / "*" / "inputs.csv.gz"))}
        for r in reps:
            if r["id"] in held and r["dir"] in where and (a.opponent < 0 or r["chars"][1 - r["side"]] == a.opponent):
                jobs.append((where[r["dir"]], r["side"], tuple(r["chars"]), False, f"rep{r['id']}"))
        if a.limit:
            jobs = jobs[:a.limit]
    for f, me in capture_files(a.dirs, None, None, 7, 0, False, np.random.default_rng(0)):
        jobs.append((f, 0, (CIRNO, YUYUKO), True, f))
    rec = {k: [] for k in ("kind", "cluster", "pos", "starts", "inp", "pbc", "ebc", "nbc", "lagpos", "lagsep")}
    for f, me, chars, dedup, lab in jobs:
        col, arr = cd.parse(f, dedup)
        d = cd.columns(col, arr, me)
        c = lambda name: arr[:, col[name]]
        state, proj, _ = _channels(c, len(arr), SLOTS, f)
        hand = np.stack([np.stack([c(f"p{i}_{h}") for h in HAND_COLUMNS], 1) for i in (1, 2)], 1)
        rid = cd.rounds(d)
        for q in np.unique(rid):
            idx = np.flatnonzero(rid == q)
            if len(idx) < 2 * L:
                continue
            ra = round_arrays(d, idx)
            t0, t1 = windows(ra, rng)
            for kind, ends in ((0, t0), (1, t1)):
                for t in ends:
                    w = np.arange(t - L, t)
                    rec["kind"].append(kind)
                    rec["cluster"].append(f"{lab}#{q}" if dedup else lab)
                    rec["pos"].append(np.bincount(ra["pos"][w], minlength=len(POSTURES)))
                    rec["starts"].append(ra["starts"][w].sum(0))
                    rec["inp"].append(ra["inp"][w].sum(0))
                    lp = np.zeros((L // W, len(POSTURES)), int)
                    np.add.at(lp, (np.arange(L) // W, ra["pos"][w]), 1)
                    rec["lagpos"].append(lp)
                    rec["lagsep"].append(ra["sep"][w].reshape(L // W, W).mean(1))
                    if model is not None:
                        ps, es, nt = bc_window(model, ra, state, proj, hand, chars, me, idx, t - L)
                    else:
                        ps, es, nt = np.zeros(4), np.zeros(4), 0
                    rec["pbc"].append(ps)
                    rec["ebc"].append(es)
                    rec["nbc"].append(nt)
    out = {k: np.array(v) for k, v in rec.items()}
    np.savez(a.out, **out)
    k = out["kind"]
    print(f"{a.name}: {len(jobs)} captures | {int((k == 0).sum())} pre-threat windows, "
          f"{int((k == 1).sum())} calm windows", flush=True)
    return 0


def load(p: Path) -> dict:
    z = np.load(p)
    return {k: z[k] for k in z.files}


def sub(x: dict, m: np.ndarray) -> dict:
    return {k: v[m] for k, v in x.items()}


def stats(x: dict) -> dict:
    """Shares and rates from a set of windows."""
    nwin = max(len(x["kind"]), 1)
    pos = x["pos"].sum(0) / max(x["pos"].sum(), 1)
    nb = max(x["nbc"].sum(), 1)
    return {"pos": pos, "starts": x["starts"].sum(0) / nwin, "inp": x["inp"].sum(0) / (nwin * L),
            "pbc": x["pbc"].sum(0) / nb, "ebc": x["ebc"].sum(0) / nb,
            "back": pos[0], "airdash": pos[3] + pos[5]}


def boot(x: dict, y: dict, fn, B: int, rng) -> np.ndarray:
    def groups(z):
        _, inv = np.unique(z["cluster"].astype(str), return_inverse=True)
        return [np.flatnonzero(inv == g) for g in range(inv.max() + 1)] if len(inv) else []
    gx, gy = groups(x), groups(y)
    out = []
    for _ in range(B):
        ix = np.concatenate([gx[i] for i in rng.integers(0, len(gx), len(gx))])
        iy = np.concatenate([gy[i] for i in rng.integers(0, len(gy), len(gy))])
        out.append(fn(sub(x, ix), sub(y, iy)))
    return np.array(out)


def ci(v: np.ndarray) -> str:
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return f"[{lo:+.3f},{hi:+.3f}]"


def report(a) -> int:
    rng = np.random.default_rng(0)
    h = load(a.human)
    bots = [(Path(p).stem, load(p)) for p in a.bots]
    allg = [("H", h)] + bots
    pre = lambda x: sub(x, x["kind"] == 0)
    calm = lambda x: sub(x, x["kind"] == 1)

    print("GATE (bots' own pre-threat grid chunks): BC P vs empirical per-tick rate [up, D, toward, away]")
    for name, x in allg:
        s = stats(pre(x))
        print(f"  {name:8s} chunks-ticks {int(pre(x)['nbc'].sum()):6d} | " + " | ".join(
            f"{i} P {p:.3f} emp {e:.3f}" for i, p, e in zip(INPUTS, s["pbc"], s["ebc"])))

    print("\nA. POSTURE share of the 30 ticks [pre-threat / calm]")
    print("  " + " ".join(f"{p:>12s}" for p in POSTURES))
    for name, x in allg:
        sp, sc = stats(pre(x)), stats(calm(x))
        print(f"  {name:8s} n {len(pre(x)['kind']):5d}/{len(calm(x)['kind']):5d} " + " ".join(
            f"{p:.3f}/{c:.3f}" for p, c in zip(sp["pos"], sc["pos"])))
    print("\n  STARTS per 30-tick window [jump, dash, attack] pre / calm; INPUT rate per tick [up, D, toward, away] pre / calm")
    for name, x in allg:
        sp, sc = stats(pre(x)), stats(calm(x))
        print(f"  {name:8s} starts " + " ".join(f"{s}:{p:.2f}/{c:.2f}" for s, p, c in zip(STARTS, sp["starts"], sc["starts"]))
              + " | inputs " + " ".join(f"{i}:{p:.3f}/{c:.3f}" for i, p, c in zip(INPUTS, sp["inp"], sc["inp"])))

    print("\nA1. S0 (general style) vs S1 (humans anticipate): change calm -> pre-threat (round/replay-cluster 95% CI)")
    def change(x, key):
        return stats(pre(x))[key] - stats(calm(x))[key]
    hb = boot(h, h, lambda x, _: np.array([change(x, "back"), change(x, "airdash")]), a.boot, rng)
    print(f"  H       walk-back {change(h, 'back'):+.3f} {ci(hb[:, 0])} | air+dash {change(h, 'airdash'):+.3f} {ci(hb[:, 1])}")
    a1 = []
    for name, x in bots:
        bb = boot(x, x, lambda y, _: np.array([change(y, "back"), change(y, "airdash")]), a.boot, rng)
        dif_pre = stats(pre(x))["airdash"] - stats(pre(h))["airdash"]
        dif_calm = stats(calm(x))["airdash"] - stats(calm(h))["airdash"]
        dif_back_pre = stats(pre(h))["back"] - stats(pre(x))["back"]
        dif_back_calm = stats(calm(h))["back"] - stats(calm(x))["back"]
        print(f"  {name:8s} walk-back {change(x, 'back'):+.3f} {ci(bb[:, 0])} | air+dash {change(x, 'airdash'):+.3f} {ci(bb[:, 1])}"
              f" | bot - human air+dash: pre {dif_pre:+.3f}, calm {dif_calm:+.3f}; human - bot walk-back: pre "
              f"{dif_back_pre:+.3f}, calm {dif_back_calm:+.3f}")
        hc, bc_ = change(h, "back"), change(x, "back")
        if hc >= 0.05 and bc_ < hc / 2:
            a1.append("S1")
        elif (max(abs(change(h, k)) for k in ("back", "airdash")) < 0.05
              and max(abs(change(x, k)) for k in ("back", "airdash")) < 0.05
              and min(dif_pre, dif_calm, dif_back_pre, dif_back_calm) >= 0.10):
            a1.append("S0")
        else:
            a1.append("mixed")
    print(f"  A1 reading per bot group: {a1}")

    print("\nB1. M1 choice shift: BC P on the bot's pre-threat grid rows / on human pre-threat grid rows [up, D, toward, away]")
    m1 = []
    for name, x in bots:
        r = stats(pre(x))["pbc"] / stats(pre(h))["pbc"]
        bb = boot(pre(h), pre(x), lambda u, v: stats(v)["pbc"] / stats(u)["pbc"], a.boot, rng)
        print(f"  {name:8s} " + " | ".join(f"{i} {v:.2f} {ci(bb[:, k])}" for k, (i, v) in enumerate(zip(INPUTS, r))))
        m1.append(bool(r[0] >= 1.5 or r[1] >= 1.5))
    print(f"  M1 (P(up) or P(D) >= 1.5x, both groups): {'YES' if all(m1) else 'no'} {m1}")

    print("\nB2. M2 sampling: realized starts per window and per-tick input rate, bot / human (pre-threat)")
    m2 = []
    for name, x in bots:
        sx, sh = stats(pre(x)), stats(pre(h))
        rs = sx["starts"] / np.maximum(sh["starts"], 1e-9)
        ri = sx["inp"] / np.maximum(sh["inp"], 1e-9)
        bb = boot(pre(h), pre(x), lambda u, v: np.r_[stats(v)["starts"][:2] / stats(u)["starts"][:2],
                                                     stats(v)["inp"][:2] / stats(u)["inp"][:2]], a.boot, rng)
        print(f"  {name:8s} jump starts {rs[0]:.2f} {ci(bb[:, 0])} vs up input {ri[0]:.2f} {ci(bb[:, 2])} | "
              f"dash starts {rs[1]:.2f} {ci(bb[:, 1])} vs D input {ri[1]:.2f} {ci(bb[:, 3])}")
        m2.append(bool((rs[0] >= 1.5 and ri[0] < 1.25) or (rs[1] >= 1.5 and ri[1] < 1.25)))
    print(f"  M2 (starts >= 1.5x with input < 1.25x, both groups): {'YES' if all(m2) else 'no'} {m2}")

    print("\nLAG PROFILE (pre-threat), 5-tick bins from -30 to -1: walk-back share / air+dash share / separation")
    for name, x in allg:
        p = pre(x)
        lp = p["lagpos"].sum(0) / np.maximum(p["lagpos"].sum((0, 2))[:, None], 1)
        sep = p["lagsep"].mean(0)
        print(f"  {name:8s} " + " ".join(f"{lp[i, 0]:.2f}/{lp[i, 3] + lp[i, 5]:.2f}/{sep[i]:.2f}" for i in range(L // W)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    s = ap.add_subparsers(dest="cmd", required=True)
    p = s.add_parser("profile")
    p.add_argument("--name", required=True)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--dirs", nargs="*", default=[])
    p.add_argument("--heldout", default=None)
    p.add_argument("--bank", type=Path, default=None)
    p.add_argument("--captures", type=Path, default=None)
    p.add_argument("--opponent", type=int, default=7)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    r = s.add_parser("report")
    r.add_argument("--human", type=Path, required=True)
    r.add_argument("--bots", type=Path, nargs="+", required=True)
    r.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    return profile(a) if a.cmd == "profile" else report(a)


if __name__ == "__main__":
    raise SystemExit(main())
