"""Why is the BC's guard probability low in its OWN threatened states? Score the policy on them.

    python -m scripts.guard_shift profile --name H --heldout ~/sokubot-runs/bc/bc-cirno-s0.pt \
        --bank /scratch/$USER/bc-bank --captures /scratch/$USER/statecap-soku --opponent 7 \
        --ckpt ~/sokubot-runs/bc/bc-cirno-s0.pt --out H.npz
    python -m scripts.guard_shift profile --name B1 --dirs '/scratch/$USER/vscom-eval/bc-ind*_c7' \
        --ckpt ~/sokubot-runs/bc/bc-cirno-s0.pt --out B1.npz
    python -m scripts.guard_shift report --human H.npz --bots B1.npz B2.npz

Pre-registration: docs/experiments/2026-10-09-guard-shift-prereg.md.

THE UNIT is a threatened free tick r (`threat_conversion`): Cirno is free, a visible threat exists,
and r + 5 is in the round.

THE OBSERVATION is rebuilt from the capture as the live `Window` builds it:
* `_channels` with 8 slots, the hands and the matchup block;
* history rows r - 5k for k = 7..0, padded with the round's first row.

The script records the policy's P(away) averaged over the chunk's 5 ticks, the empirical away
(share of r+1..r+5 before any stun with away held), and the pre-registered features.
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
from scripts.matchup_profile import capture_files
from sokubot.data.state import FLOOR_EPS, HAND_COLUMNS, STAGE_SPAN, _channels
from sokubot.rl.extra import extra_torch
from sokubot.rl.policy_io import load_agent

SLOTS = 8
W = 5
CIRNO, YUYUKO = 16, 7

# feature -> (bin labels); values are computed in `features`
FEATURES = {
    "F1 airborne": ("ground", "air"),
    "F2 height": ("ground", "0-100", ">100"),
    "F3 free action id": ("0", "1-3", "4", "5", "6-8", "9", "10", "11-49"),
    "F4 recent (r-10..r-1)": ("stun", "attack/skill/spell", "dash", "none"),
    "F5 separation": ("<0.1", "0.1-0.2", "0.2-0.4", ">=0.4"),
    "F6 crossed": ("no", "yes"),
    "F7 velocity vs opponent": ("toward", "away", "still"),
    "F8 spirit": ("<0.25", "0.25-0.5", "0.5-0.75", ">=0.75"),
    "F9 threat": ("proj tti<=5", "proj 5-10", "proj 10-20", "proj 20-30", "melee", "both"),
    "F10 opponent class": CLASSES,
    "F11 hp": ("<0.33", "0.33-0.67", ">=0.67"),
}


def features(d: dict, idx: np.ndarray, r: np.ndarray, st: np.ndarray) -> dict:
    """Pre-registered feature bins at round-local ticks r (`st`: threat_conversion strata)."""
    rr = idx[r]
    y = d["y"][rr]
    a = d["a"][rr].astype(int)
    cls = cd.action_class(d["a"][idx])
    rec = np.full(len(r), 3)
    for j, k in ((2, (CLASSES.index("dash"),)),
                 (1, tuple(CLASSES.index(c) for c in ("attack", "skill", "spell"))),
                 (0, (cd.HIT, cd.BLK))):                                  # first match wins: stun
        past = np.stack([np.isin(cls[np.maximum(r - q, 0)], k) & (r - q >= 0)
                         for q in range(1, 11)], 1).any(1)
        rec = np.where(past, j, rec)
    sep = np.hypot(d["x2"][rr] - d["x"][rr], d["y2"][rr] - d["y"][rr]) / STAGE_SPAN
    side_opp = np.sign(d["x2"][rr] - d["x"][rr])
    facing = np.sign(d["dir"][rr])
    vrel = d["vx"][rr] * facing * side_opp                                # world vx toward the opponent
    msp = d["max_spirit"][rr]
    sp = np.where(msp > 0, d["spirit"][rr] / np.maximum(msp, 1), 0)
    kind = tc.KIND_OF[st[r]]
    tti_b = np.where(st[r] < 12, st[r] // 3, np.where(st[r] >= 15, st[r] - 15, 0))
    thr = np.where(kind == 1, 4, np.where(kind == 2, 5, tti_b))
    hp = d["hp"][rr] / 10000.0
    return {
        "F1 airborne": (y > FLOOR_EPS).astype(int),
        "F2 height": np.where(y <= FLOOR_EPS, 0, np.where(y <= 100, 1, 2)),
        "F3 free action id": np.select([a == 0, a <= 3, a == 4, a == 5, a <= 8, a == 9, a == 10],
                                       [0, 1, 2, 3, 4, 5, 6], 7),
        "F4 recent (r-10..r-1)": rec,
        "F5 separation": np.searchsorted((0.1, 0.2, 0.4), sep, side="right"),
        "F6 crossed": ((facing != side_opp) & (side_opp != 0)).astype(int),
        "F7 velocity vs opponent": np.where(vrel > 1, 0, np.where(vrel < -1, 1, 2)),
        "F8 spirit": np.searchsorted((0.25, 0.5, 0.75), sp, side="right"),
        "F9 threat": thr,
        "F10 opponent class": cd.action_class(d["a2"][rr]),
        "F11 hp": np.searchsorted((0.33, 0.67), hp, side="right"),
    }


def capture_ticks(f: str, me: int, dedup: bool):
    """-> (d, state [n,2,C], proj [n,2,8,F], hand [n,2,14], per-round threatened free ticks: list of
    (idx, r, strata))."""
    col, arr = cd.parse(f, dedup)
    d = cd.columns(col, arr, me)
    c = lambda name: arr[:, col[name]]
    state, proj, _ = _channels(c, len(arr), SLOTS, f)
    hand = np.stack([np.stack([c(f"p{i}_{h}") for h in HAND_COLUMNS], 1) for i in (1, 2)], 1)
    out = []
    rid = cd.rounds(d)
    for q in np.unique(rid):
        idx = np.flatnonzero(rid == q)
        n = len(idx)
        if n <= W + 1:
            continue
        alive = (d["hp"][idx] > 0) & (d["hp2"][idx] > 0)
        cls = cd.action_class(d["a"][idx])
        vis, st = tc.strata(d, idx)
        r = np.flatnonzero((vis & alive & (cls == cd.FREE))[:n - W])
        if len(r):
            out.append((idx, r, st))
    return d, state, proj, hand, out


def empirical_away(d: dict, idx: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Share of r+1..r+5 before any stun with away held; nan if a stun comes first."""
    win = r[:, None] + 1 + np.arange(W)[None, :]
    wc = cd.action_class(d["a"][idx[win]])
    valid = np.cumprod(~((wc == cd.HIT) | (wc == cd.BLK)), axis=1).astype(bool)
    left = d["x2"][idx[win]] > d["x"][idx[win]]
    away = np.where(left, d["left"][idx[win]], d["right"][idx[win]]) > 0
    nv = valid.sum(1)
    return np.where(nv > 0, (away & valid).sum(1) / np.maximum(nv, 1), np.nan)


def lr_probs(model, state, proj, hand, chars, side: int, rows: np.ndarray) -> np.ndarray:
    """One model's left/right probabilities [B, ticks, 3] (none, left, right) for window rows [B, H]."""
    return _lr(model, state, proj, hand, chars, side, rows)


def _lr(model, state, proj, hand, chars, side, rows):
    pol, obs, H = model
    B = len(rows)
    S = torch.from_numpy(state[rows].astype(np.float32))
    P = torch.from_numpy(proj[rows].astype(np.float32))
    hd = torch.from_numpy(hand[rows].reshape(B * H, 2, -1).astype(np.float32))
    sd = torch.full((B,), side, dtype=torch.long)
    ch = torch.tensor([chars] * (B * H))
    extra = extra_torch(obs.spec, hd, ch, sd.repeat_interleave(H, 0),
                        S.reshape(B * H, *S.shape[2:]), P.reshape(B * H, *P.shape[2:]))
    with torch.no_grad():
        z = obs(S, P, sd, extra.reshape(B, H, -1))
        lr, _, _ = pol.logits(z, sd)
        return torch.softmax(lr, -1).numpy()


def window_rows(idx: np.ndarray, local: np.ndarray, H: int) -> np.ndarray:
    """Capture rows [B, H] of the history window at round-local ticks `local`."""
    return np.maximum(idx[local][:, None] - W * np.arange(H - 1, -1, -1)[None, :], idx[0])


def lag_matched(model, d, state, proj, hand, chars, side, idx, r, H) -> np.ndarray:
    """AMENDMENT 1: the predicted away over the same valid ticks as `empirical_away`, each tick u
    taking the mean over the 5 decisions that could have set it (rows u-1..u-5, at chunk tick
    u - d - 1). The DLL decides every 5th FIGHT tick from the round's first, and the capture does
    not mark that phase, so all five are averaged."""
    n = len(idx)
    D = np.unique(np.clip(r[:, None] + np.arange(-4, 5)[None, :], 0, n - 1))
    pr = np.zeros((n, W, 3))
    pr[D] = _lr(model, state, proj, hand, chars, side, window_rows(idx, D, H))
    win = r[:, None] + 1 + np.arange(W)[None, :]                         # u, [m, 5]
    left = d["x2"][idx[win]] > d["x"][idx[win]]
    acc = np.zeros(win.shape)
    for j in range(1, W + 1):
        dd = np.maximum(win - j, 0)
        k = np.minimum(win - dd - 1, W - 1)
        acc += np.where(left, pr[dd, k, 1], pr[dd, k, 2])
    pu = acc / W
    wc = cd.action_class(d["a"][idx[win]])
    valid = np.cumprod(~((wc == cd.HIT) | (wc == cd.BLK)), axis=1).astype(bool)
    nv = valid.sum(1)
    return np.where(nv > 0, (pu * valid).sum(1) / np.maximum(nv, 1), np.nan)


def p_away(models: list, state, proj, hand, chars, side: int, rows: np.ndarray,
           left: np.ndarray) -> list[np.ndarray]:
    """Each model's P(away) averaged over the chunk, for window rows [B, H]."""
    out = []
    for pol, obs, H in models:
        B = len(rows)
        S = torch.from_numpy(state[rows].astype(np.float32))
        P = torch.from_numpy(proj[rows].astype(np.float32))
        hd = torch.from_numpy(hand[rows].reshape(B * H, 2, -1).astype(np.float32))
        sd = torch.full((B,), side, dtype=torch.long)
        ch = torch.tensor([chars] * (B * H))
        extra = extra_torch(obs.spec, hd, ch, sd.repeat_interleave(H, 0),
                            S.reshape(B * H, *S.shape[2:]), P.reshape(B * H, *P.shape[2:]))
        with torch.no_grad():
            z = obs(S, P, sd, extra.reshape(B, H, -1))
            lr, _, _ = pol.logits(z, sd)
            pr = torch.softmax(lr, -1).numpy()
        out.append(np.where(left[:, None], pr[..., 1], pr[..., 2]).mean(1))
    return out


def profile(a) -> int:
    torch.set_num_threads(2)
    models = []
    for ck in a.ckpt:
        pol, obs, H, _, _, _ = load_agent(Path(ck).expanduser(), "cpu")
        models.append((pol, obs, H))
    H = models[0][2]
    jobs = []                                  # (file, me, chars, dedup, cluster label)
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
    rec = {k: [] for k in ("cluster", "emp", "left", *FEATURES)}
    rec.update({f"p{m}": [] for m in range(len(models))})
    rec.update({f"pt{m}": [] for m in range(len(models))})
    rec.update({"emp5": [], "grid": [], "prev_away": []})
    for f, me, chars, dedup, lab in jobs:
        d, state, proj, hand, rounds_ = capture_ticks(f, me, dedup)
        for q, (idx, r, st) in enumerate(rounds_):
            rows = window_rows(idx, r, H)                                    # [B, H]
            left = d["x2"][idx[r]] > d["x"][idx[r]]
            win = r[:, None] + 1 + np.arange(W)[None, :]
            leftw = d["x2"][idx[win]] > d["x"][idx[win]]
            for m, model in enumerate(models):
                pr = _lr(model, state, proj, hand, chars, me, rows)
                rec[f"p{m}"].append(np.where(left[:, None], pr[..., 1], pr[..., 2]).mean(1))
                # AMENDMENT 2: away taken on each tick of the chunk, for the self-consistency gate
                rec[f"pt{m}"].append(np.where(leftw, pr[..., 1], pr[..., 2]).mean(1))
            rec["emp5"].append((np.where(leftw, d["left"][idx[win]], d["right"][idx[win]]) > 0).mean(1))
            rec["grid"].append((r % W == 0).astype(int))      # a decision row: round start + 5k
            # POST-HOC (review): was away already held on any of r-5..r-1? Moving away / walking
            # back at r is partly the RESULT of that, so the driver must be split on it.
            past = np.clip(r[:, None] - np.arange(1, W + 1)[None, :], 0, None)
            lp = d["x2"][idx[past]] > d["x"][idx[past]]
            held = np.where(lp, d["left"][idx[past]], d["right"][idx[past]]) > 0
            rec["prev_away"].append((held & (r[:, None] - np.arange(1, W + 1)[None, :] >= 0)).any(1).astype(int))
            rec["emp"].append(empirical_away(d, idx, r))
            rec["left"].append(left)
            rec["cluster"].append(np.full(len(r), f"{lab}#{q}" if dedup else lab))
            for k, v in features(d, idx, r, st).items():
                rec[k].append(v)
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in rec.items()}
    np.savez(a.out, names=np.array(list(FEATURES)), ckpts=np.array([str(c) for c in a.ckpt]), **{
        k.replace(" ", "_"): v for k, v in out.items()})
    e = out["emp"]
    print(f"{a.name}: {len(jobs)} captures, {len(e)} threatened free ticks | " + " | ".join(
        f"P_away[{Path(c).name}] {out[f'p{m}'].mean():.3f}" for m, c in enumerate(a.ckpt))
          + f" | empirical away {np.nanmean(e):.3f}", flush=True)
    return 0


def load(p: Path) -> dict:
    z = np.load(p)
    return {k: z[k] for k in z.files}


def decompose(h: dict, b: dict, f: str, ph="p0", pb="p0") -> np.ndarray:
    """[gap, composition, within] for feature f (key with spaces replaced)."""
    k = f.replace(" ", "_")
    nb = int(max(h[k].max(initial=0), b[k].max(initial=0))) + 1
    Ph, Pb = h[ph].mean(), b[pb].mean()
    wh = np.bincount(h[k], minlength=nb) / len(h[k])
    wb = np.bincount(b[k], minlength=nb) / len(b[k])
    cnt_h = np.bincount(h[k], minlength=nb)
    p_h = np.where(cnt_h > 0, np.bincount(h[k], h[ph], nb) / np.maximum(cnt_h, 1), Ph)
    comp = ((wh - wb) * p_h).sum()
    return np.array([Ph - Pb, comp, (Ph - Pb) - comp])


def boot(h: dict, b: dict, fn, B: int, rng) -> np.ndarray:
    """Cluster bootstrap of fn(h, b) -> [B, ...]."""
    def groups(x):
        _, inv = np.unique(x["cluster"].astype(str), return_inverse=True)
        return [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]
    gh, gb = groups(h), groups(b)
    out = []
    for _ in range(B):
        ih = np.concatenate([gh[i] for i in rng.integers(0, len(gh), len(gh))])
        ib = np.concatenate([gb[i] for i in rng.integers(0, len(gb), len(gb))])
        out.append(fn({k: v[ih] for k, v in h.items() if v.shape[:1] == h["emp"].shape},
                      {k: v[ib] for k, v in b.items() if v.shape[:1] == b["emp"].shape}))
    return np.array(out)


def report(a) -> int:
    rng = np.random.default_rng(0)
    h = load(a.human)
    bots = [(Path(p).stem, load(p)) for p in a.bots]
    print("CHECKS (pre-registered: |mean P_BC - empirical away| <= 0.05)")
    for name, x in [("H", h)] + bots:
        e = np.nanmean(x["emp"])
        line = f"  {name:12s} n {len(x['emp']):6d} empirical away {e:.3f} | " + " | ".join(
            f"P[{Path(str(c)).name}] {x[f'p{m}'].mean():.3f}" for m, c in enumerate(x["ckpts"]))
        g = x["grid"] == 1
        gate = " | ".join(f"GATE[{Path(str(c)).name}] {x[f'pt{m}'][g].mean():.3f} vs "
                          f"{x['emp5'][g].mean():.3f} ({x[f'pt{m}'][g].mean() - x['emp5'][g].mean():+.3f})"
                          for m, c in enumerate(x["ckpts"]))
        print(line + f" | P_BC - empirical {x['p0'].mean() - e:+.3f} (original check) | grid rows n "
              f"{int(g.sum())}: {gate} (amendment 2)")

    print("\nP1 PREMISE: gap = P_BC(H) - P_BC(B) (cluster 95% CI); CONFIRMED if >= 0.15 in both B1, B2")
    feats = [str(f) for f in h["names"]]
    res = {}
    for name, b in bots:
        g = decompose(h, b, feats[0])
        bs = boot(h, b, lambda x, y: decompose(x, y, feats[0]), a.boot, rng)
        lo, hi = np.percentile(bs[:, 0], [2.5, 97.5])
        res[name] = {"gap": g[0], "lo": lo, "hi": hi}
        gh, gb = h["grid"] == 1, b["grid"] == 1
        print(f"  {name:12s} P_BC H {h['p0'].mean():.3f} vs {b['p0'].mean():.3f}: gap {g[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]"
              f" | decision-grid rows only (sensitivity): {h['p0'][gh].mean():.3f} vs {b['p0'][gb].mean():.3f}"
              f" = {h['p0'][gh].mean() - b['p0'][gb].mean():+.3f}")

    print("\nP2 FEATURES: composition share of the gap (cluster 95% CI); DRIVER >= 0.5 with CI lower > 0.25 in both")
    shares = {}
    for f in feats:
        line = f"  {f:26s}"
        shares[f] = []
        for name, b in bots:
            g = decompose(h, b, f)
            bs = boot(h, b, lambda x, y, f=f: decompose(x, y, f), a.boot, rng)
            sh = bs[:, 1] / bs[:, 0]
            lo, hi = np.percentile(sh, [2.5, 97.5])
            shares[f].append((g[1] / g[0], lo))
            line += f" | {name} {g[1] / g[0]:+.2f} [{lo:+.2f},{hi:+.2f}]"
        both = [s for s, _ in shares[f]]
        tag = ("DRIVER" if all(s >= 0.5 and l > 0.25 for s, l in shares[f]) else
               "partial" if all(s >= 0.25 for s in both) else "")
        print(line + f"  {tag}")

    print("\nPER-BIN tables: share of ticks / mean P_BC(away), H then each bot group")
    for f in feats:
        k = f.replace(" ", "_")
        labels = FEATURES[f]
        print(f"  {f}")
        for i, lab in enumerate(labels):
            row = f"    {str(lab):20s}"
            for name, x in [("H", h)] + bots:
                m = x[k] == i
                row += f" | {name} {m.mean():.3f}/{(x['p0'][m].mean() if m.any() else float('nan')):.3f}"
            print(row)

    top = sorted(feats, key=lambda f: -min(s for s, _ in shares[f]))[:2]
    print(f"\nJOINT top two by the smaller share: {top}")
    for name, b in bots:
        def joint(x):
            k1, k2 = (t.replace(" ", "_") for t in top)
            return x[k1] * 100 + x[k2]
        hj, bj = dict(h), dict(b)
        hj["J"], bj["J"] = joint(h), joint(b)
        g = decompose(hj, bj, "J")
        bs = boot(hj, bj, lambda x, y: decompose(x, y, "J"), a.boot, rng)
        lo, hi = np.percentile(bs[:, 1] / bs[:, 0], [2.5, 97.5])
        print(f"  {name:12s} joint composition share {g[1] / g[0]:+.2f} [{lo:+.2f},{hi:+.2f}]")
    return 0


def posthoc(a) -> int:
    """POST-HOC (advisor review, not pre-registered). F7 ("moving away") and F3's walk-back bin are
    partly what holding away produces, so: (1) the gap within "away already held on r-5..r-1" and
    without it; (2) the share explained by the NON-circular variables alone: jump/fall/other
    (from F3), F4 recent, F5 separation, jointly."""
    rng = np.random.default_rng(0)
    h = load(a.human)
    bots = [(Path(p).stem, load(p)) for p in a.bots]

    def jumpfall(x):
        f3 = x["F3_free_action_id"]
        return np.where(f3 == 4, 0, np.where(f3 == 5, 1, 2))           # 6-8 jump, 9 fall, other

    for x in [h] + [b for _, b in bots]:
        x["JF"] = jumpfall(x)
        x["NC"] = x["JF"] * 100 + x["F4_recent_(r-10..r-1)"] * 10 + x["F5_separation"]
    print("(1) Split on away ALREADY held on r-5..r-1: share of ticks / P_BC(away), and the gap")
    for flag, lab in ((0, "not already holding away"), (1, "already holding away")):
        line = f"  {lab:26s} H {(h['prev_away'] == flag).mean():.3f}/{h['p0'][h['prev_away'] == flag].mean():.3f}"
        for name, b in bots:
            mh, mb = h["prev_away"] == flag, b["prev_away"] == flag
            hs = {k: v[mh] for k, v in h.items() if v.shape[:1] == h["emp"].shape}
            bs_ = {k: v[mb] for k, v in b.items() if v.shape[:1] == b["emp"].shape}
            g = hs["p0"].mean() - bs_["p0"].mean()
            bb = boot(hs, bs_, lambda x, y: np.array([x["p0"].mean() - y["p0"].mean()]), a.boot, rng)
            lo, hi = np.percentile(bb[:, 0], [2.5, 97.5])
            line += f" | {name} {mb.mean():.3f}/{bs_['p0'].mean():.3f} gap {g:+.3f} [{lo:+.3f},{hi:+.3f}]"
        print(line)
    print("\n(2) Composition share of the whole gap (cluster 95% CI)")
    for key, lab in (("prev_away", "already holding away (circular)"), ("JF", "jump / fall / other"),
                     ("NC", "NON-circular joint: jump/fall x F4 recent x F5 separation")):
        line = f"  {lab:58s}"
        for name, b in bots:
            g = decompose(h, b, key)
            bb = boot(h, b, lambda x, y, k=key: decompose(x, y, k), a.boot, rng)
            lo, hi = np.percentile(bb[:, 1] / bb[:, 0], [2.5, 97.5])
            line += f" | {name} {g[1] / g[0]:+.2f} [{lo:+.2f},{hi:+.2f}]"
        print(line)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile")
    p.add_argument("--name", required=True)
    p.add_argument("--ckpt", nargs="+", required=True, help="the first is the one P2 decomposes")
    p.add_argument("--dirs", nargs="*", default=[], help="eval capture dirs (Cirno = P1, vs Yuyuko)")
    p.add_argument("--heldout", default=None, help="checkpoint whose held-out human replays to use")
    p.add_argument("--bank", type=Path, default=None)
    p.add_argument("--captures", type=Path, default=None)
    p.add_argument("--opponent", type=int, default=7, help="-1 = every opponent")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("report")
    r.add_argument("--human", type=Path, required=True)
    r.add_argument("--bots", type=Path, nargs="+", required=True)
    r.add_argument("--boot", type=int, default=1000)
    q = sub.add_parser("posthoc")
    q.add_argument("--human", type=Path, required=True)
    q.add_argument("--bots", type=Path, nargs="+", required=True)
    q.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    return {"profile": profile, "report": report, "posthoc": posthoc}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
