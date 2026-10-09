"""Copycat check: on human threatened states, does the BC's P(away) come from the threat or from
Cirno's own ongoing motion? Edit the observation window's raw rows, rebuild every channel, score.

    python -m scripts.copycat_check part0 --human ~/sokubot-runs/guard-shift/v2/H.npz
    python -m scripts.copycat_check profile --name H --heldout ~/sokubot-runs/bc/bc-cirno-s0.pt \
        --bank /scratch/$USER/bc-bank --captures /scratch/$USER/statecap-soku --opponent 7 \
        --ckpt ~/sokubot-runs/bc/bc-cirno-s0.pt --out H.npz
    python -m scripts.copycat_check profile --name B1 --dirs '/scratch/$USER/vscom-eval/bc-ind*_c7' \
        --ckpt ~/sokubot-runs/bc/bc-cirno-s0.pt --out B1.npz
    python -m scripts.copycat_check report --human H.npz --bots B1.npz B2.npz

Pre-registration: docs/experiments/2026-10-09-copycat-prereg.md.

THE EDITS change the raw capture rows of the 8-row window; `_channels` and `extra_torch` then rebuild
every channel from them, so everything relative to Cirno (dx, dy, the opponent's bullets) follows:
* E0: nothing (the gate);
* Tc: the opponent's objects on course at Cirno (`threat_objects`, all capture slots) deleted and the
  rest compacted; the opponent's live hitbox set to 0;
* Ta: every opponent object and the live hitbox removed;
* M: Cirno at rest (x, y held at their values at r; vx, vy, ax, ay = 0); M2 the fallback (ax, ay
  kept); M first in a combination, so "on course" is judged against Cirno at rest;
* V: descriptive, vx, vy, ax, ay = 0 at row r only.
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts import contact_decomp as cd
from scripts import guard_shift as gs
from scripts import threat_conversion as tc
from scripts.flicker_eval import CLASSES
from scripts.matchup_profile import capture_files
from sokubot.data.state import FLOOR_EPS, HAND_COLUMNS, _channels
from sokubot.rl.extra import extra_torch
from sokubot.rl.policy_io import load_agent

W, SLOTS = gs.W, gs.SLOTS
CIRNO, YUYUKO = gs.CIRNO, gs.YUYUKO
EDITS = ("E0", "Tc", "Ta", "M", "MTc", "MTa", "M2", "M2Tc", "M2Ta", "V")
AIR_EDITS = ("E0", "Tc", "Ta")
GROUPS = ("threat-ground", "calm-ground", "threat-air")
OWN_VEL = ("vx", "vy", "ax", "ay")
CALM_EVERY = 10
STILL_PX, STILL_V = 10.0, 1.0
BUTTONS = ("a", "b", "c", "d", "change", "spell")


def parts(edit: str) -> tuple[str | None, str | None]:
    """-> (motion edit M / M2 / V / None, threat edit Tc / Ta / None)."""
    motion = "M2" if edit.startswith("M2") else "M" if edit.startswith("M") else "V" if edit == "V" else None
    threat = "Tc" if edit.endswith("Tc") else "Ta" if edit.endswith("Ta") else None
    return motion, threat


def remove_objects(A: np.ndarray, col: dict, t: str, K: int, hit: np.ndarray) -> None:
    """Delete player `t`'s flagged objects (hit [n, K]) in place, compacting the rest to the front in
    their order. proj_n becomes the number kept, proj_hb drops by the number removed; rows with nothing
    removed are untouched."""
    if K == 0:
        return
    n_live = A[:, col[t + "proj_n"]].copy()
    present = n_live[:, None] > np.arange(K)[None, :]
    gone = hit[:, :K] & present
    keep = present & ~gone
    order = np.argsort(~keep, axis=1, kind="stable")
    pre = f"{t}pr0_"
    for q in [c[len(pre):] for c in col if c.startswith(pre)]:
        ix = [col[f"{t}pr{k}_{q}"] for k in range(K)]
        A[:, ix] = np.take_along_axis(A[:, ix], order, 1)
    any_gone = gone.any(1)
    A[:, col[t + "proj_n"]] = np.where(any_gone, keep.sum(1), n_live)
    A[:, col[t + "proj_hb"]] = np.maximum(A[:, col[t + "proj_hb"]] - gone.sum(1), 0)


def edit_rows(col: dict, arr: np.ndarray, rows: np.ndarray, me: int, edit: str) -> np.ndarray:
    """The raw capture rows of the windows `rows` [B, H], edited -> [B * H, cols]."""
    B, H = rows.shape
    A = arr[rows.reshape(-1)].copy()
    m, t = f"p{me + 1}_", f"p{2 - me}_"
    motion, threat = parts(edit)
    if motion in ("M", "M2"):
        cur = arr[rows[:, -1]]
        for q in ("x", "y"):
            A[:, col[m + q]] = np.repeat(cur[:, col[m + q]], H)
        for q in OWN_VEL if motion == "M" else ("vx", "vy"):
            A[:, col[m + q]] = 0
    elif motion == "V":
        last = np.arange(B) * H + H - 1
        for q in OWN_VEL:
            A[last, col[m + q]] = 0
    if threat == "Ta":
        for q in ("proj_n", "proj_hb", "hitboxes"):
            A[:, col[t + q]] = 0
    elif threat == "Tc":
        d = cd.columns(col, A, me)
        hit, _ = cd.threat_objects(d, np.arange(len(A)), d["K"])
        remove_objects(A, col, t, d["K"], hit)
        A[:, col[t + "hitboxes"]] = 0
    return A


def violations(col: dict, A: np.ndarray, B: int, me: int, edit: str) -> int:
    """Manipulation check on edited rows: the threat edits leave nothing on course and no live
    opponent hitbox; the motion edits leave Cirno still over each window."""
    motion, threat = parts(edit)
    m = f"p{me + 1}_"
    bad = 0
    if threat:
        d = cd.columns(col, A, me)
        bad += int(cd.threat_objects(d, np.arange(len(A)), d["K"])[0].any(1).sum())
        bad += int((d["hb2"] != 0).sum())
    if motion in ("M", "M2"):
        for q in ("x", "y"):
            v = A[:, col[m + q]].reshape(B, -1)
            bad += int((v != v[:, -1:]).sum())
        for q in OWN_VEL if motion == "M" else ("vx", "vy"):
            bad += int((A[:, col[m + q]] != 0).sum())
    return bad


def heads(model, A: np.ndarray, B: int, col: dict, f: str, hand_rows: np.ndarray, chars, side: int):
    """Edited rows [B * H, cols] -> the policy's (P(lr) [B, 5, 3], P(ud) [B, 5, 3], P(btn) [B, 5, 6]),
    built as `guard_shift._lr` builds them."""
    pol, obs, H = model
    state, proj, _ = _channels(lambda n: A[:, col[n]], len(A), SLOTS, f)
    S = torch.from_numpy(state.reshape(B, H, *state.shape[1:]).astype(np.float32))
    P = torch.from_numpy(proj.reshape(B, H, *proj.shape[1:]).astype(np.float32))
    hd = torch.from_numpy(hand_rows.reshape(B * H, 2, -1).astype(np.float32))
    sd = torch.full((B,), side, dtype=torch.long)
    ch = torch.tensor([chars] * (B * H))
    extra = extra_torch(obs.spec, hd, ch, sd.repeat_interleave(H, 0),
                        S.reshape(B * H, *S.shape[2:]), P.reshape(B * H, *P.shape[2:]))
    with torch.no_grad():
        z = obs(S, P, sd, extra.reshape(B, H, -1))
        lr, ud, btn = pol.logits(z, sd)
        return (torch.softmax(lr, -1).numpy(), torch.softmax(ud, -1).numpy(),
                torch.sigmoid(btn).numpy())


def units(d: dict, idx: np.ndarray, H: int) -> dict:
    """Round-local ticks of each group in one round (`idx`: its rows, in order)."""
    n = len(idx)
    alive = (d["hp"][idx] > 0) & (d["hp2"][idx] > 0)
    cls = cd.action_class(d["a"][idx])
    vis, st = tc.strata(d, idx)
    ok = (alive & (cls == cd.FREE))[:n - W]
    ground = (d["y"][idx] <= FLOOR_EPS)[:n - W]
    thr = vis[:n - W] & ok                                   # as guard_shift.capture_ticks
    span = W * (H - 1)
    cs = np.r_[0, np.cumsum(vis)]
    r = np.arange(n - W)
    seen = cs[r + 1] - cs[np.maximum(r - span, 0)] > 0      # any visible threat on r - 35..r
    calm = ok & ground & ~seen & (r % CALM_EVERY == 0)
    return {"threat-ground": np.flatnonzero(thr & ground), "calm-ground": np.flatnonzero(calm),
            "threat-air": np.flatnonzero(thr & ~ground)}, st


def still(d: dict, rows: np.ndarray) -> np.ndarray:
    """Cirno already still over the whole window: on the ground, |x - x_r| < 10, |vx|, |vy| < 1."""
    x, y = d["x"][rows], d["y"][rows]
    return ((y <= FLOOR_EPS).all(1) & (np.abs(x - x[:, -1:]) < STILL_PX).all(1)
            & (np.abs(d["vx"][rows]) < STILL_V).all(1) & (np.abs(d["vy"][rows]) < STILL_V).all(1))


def jobs_of(a) -> list:
    """(file, me, chars, dedup, cluster label), as guard_shift.profile lists them."""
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
    for f, me in capture_files(a.dirs, None, None, YUYUKO, 0, False, np.random.default_rng(0)):
        jobs.append((f, 0, (CIRNO, YUYUKO), True, f))
    return jobs


def profile(a) -> int:
    t0 = time.time()
    torch.set_num_threads(2)
    pol, obs, H, _, _, _ = load_agent(Path(a.ckpt).expanduser(), "cpu")
    model = (pol, obs, H)
    jobs = jobs_of(a)
    rec = {g: {} for g in GROUPS}
    put = lambda g, k, v: rec[g].setdefault(k, []).append(v)
    null_max, viol, overflow = 0.0, {e: 0 for e in EDITS}, 0
    for f, me, chars, dedup, lab in jobs:
        col, arr = cd.parse(f, dedup)
        d = cd.columns(col, arr, me)
        state, proj, _ = _channels(lambda n: arr[:, col[n]], len(arr), SLOTS, f)
        hand = np.stack([np.stack([arr[:, col[f"p{i}_{h}"]] for h in HAND_COLUMNS], 1) for i in (1, 2)], 1)
        overflow += int((d["pn2"] > d["K"]).sum())
        rid = cd.rounds(d)
        for q in np.unique(rid):
            idx = np.flatnonzero(rid == q)
            if len(idx) <= W + 1:
                continue
            groups, st = units(d, idx, H)
            for g, r in groups.items():
                if not len(r):
                    continue
                rows = gs.window_rows(idx, r, H)
                B = len(r)
                left = d["x2"][idx[r]] > d["x"][idx[r]]
                feats = gs.features(d, idx, r, st)
                put(g, "cluster", np.full(B, f"{lab}#{q}" if dedup else lab))
                put(g, "F7", feats["F7 velocity vs opponent"])
                put(g, "walkback", (d["a"][idx[r]] == 5).astype(int))
                put(g, "still", still(d, rows).astype(int))
                # POST-HOC (review): what carries the residual at rest without threat inputs?
                put(g, "kind", np.where(st[r] >= 0, tc.KIND_OF[np.maximum(st[r], 0)], -1))
                put(g, "opp_cls", feats["F10 opponent class"])
                put(g, "sep", feats["F5 separation"])
                cls = cd.action_class(d["a"][idx])
                stun = (cls == cd.HIT) | (cls == cd.BLK)
                put(g, "stun_hist", stun[np.clip(r[:, None] - np.arange(W * (H - 1) + 1)[None, :], 0, None)]
                    .any(1).astype(int))
                ref = gs._lr(model, state, proj, hand, chars, me, rows)
                for e in (EDITS if g != "threat-air" else AIR_EDITS):
                    A = edit_rows(col, arr, rows, me, e)
                    viol[e] += violations(col, A, B, me, e)
                    plr, pud, pb = heads(model, A, B, col, f, hand[rows], chars, me)
                    if e == "E0":
                        null_max = max(null_max, float(np.abs(plr - ref).max()))
                    put(g, f"pa_{e}", np.where(left[:, None], plr[..., 1], plr[..., 2]).mean(1))
                    put(g, f"pu_{e}", pud[..., 1].mean(1))
                    put(g, f"pb_{e}", pb.mean(1))
    out = {f"{g}|{k}": np.concatenate(v) for g in GROUPS for k, v in rec[g].items()}
    wall = time.time() - t0
    np.savez(a.out, null_max=null_max, overflow=overflow, wall=wall, captures=len(jobs),
             **{f"viol_{e}": v for e, v in viol.items()}, **out)
    n = {g: len(out.get(f"{g}|cluster", ())) for g in GROUPS}
    print(f"{a.name}: {len(jobs)} captures | " + " | ".join(f"{g} {n[g]}" for g in GROUPS)
          + f" | null max {null_max:.2e} | violations {sum(viol.values())} | wall {wall:.0f} s", flush=True)
    return 0


# --- reading ------------------------------------------------------------------------------------

def load(p: Path) -> dict:
    z = np.load(p)
    return {k: z[k] for k in z.files}


def group(z: dict, g: str) -> dict:
    return {k.split("|", 1)[1]: v for k, v in z.items() if k.startswith(g + "|")}


def cl_sums(v: np.ndarray, cl: np.ndarray, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ix = np.searchsorted(U, cl)
    return np.bincount(ix, v, len(U)), np.bincount(ix, None, len(U))


def boot(terms: list, U: np.ndarray, B: int, rng) -> np.ndarray:
    """terms: (weight, values, clusters). The statistic sum_k w_k mean_k, its cluster bootstrap
    (resampling U jointly for every term) -> [B]."""
    sums = [(w, *cl_sums(v, c, U)) for w, v, c in terms]
    out = np.zeros(B)
    for b in range(B):
        i = rng.integers(0, len(U), len(U))
        out[b] = sum(w * s[i].sum() / max(n[i].sum(), 1) for w, s, n in sums)
    return out


def stat(terms: list) -> float:
    return float(sum(w * v.mean() for w, v, _ in terms))


def ci(terms: list, U, B, rng) -> str:
    q = np.percentile(boot(terms, U, B, rng), [2.5, 97.5])
    return f"{stat(terms):+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]"


def part0(a) -> int:
    h = gs.load(a.human)
    rng = np.random.default_rng(0)
    U = np.unique(h["cluster"])
    g = h["grid"] == 1
    print("PART 0: humans' actual away (emp5) against the BC's prediction (pt0), decision-grid rows")
    calls = {}
    for pv, name in ((0, "NOT already holding away"), (1, "already holding away")):
        m = g & (h["prev_away"] == pv)
        dv = h["emp5"][m] - h["pt0"][m]
        terms = [(1.0, dv, h["cluster"][m])]
        s, (lo, hi) = stat(terms), np.percentile(boot(terms, U, a.boot, rng), [2.5, 97.5])
        print(f"  {name:26s} n {m.sum():5d} | BC {h['pt0'][m].mean():.3f} | humans {h['emp5'][m].mean():.3f}"
              f" | deficit {s:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        calls[pv] = (s, lo)
    s, lo = calls[0]
    call = ("COPYCAT-DEFICIT SIGNATURE" if s >= 0.10 and lo > 0 else
            "BC STARTS GUARDS AS HUMANS DO" if abs(s) < 0.05 else "INCONCLUSIVE")
    print(f"  -> {call}")
    print("SENSITIVITY: every threatened free tick, p0 against emp (off-grid bias +0.025 to +0.05)")
    for pv in (0, 1):
        m = (h["prev_away"] == pv) & np.isfinite(h["emp"])
        print(f"  prev_away {pv}: n {m.sum():5d} | BC {h['p0'][m].mean():.3f} | humans {h['emp'][m].mean():.3f}")
    return 0


def readings(z: dict, B: int, rng, out: list) -> None:
    """The pre-registered gate, dose check, flag and calls, for the human group."""
    tg, cg = group(z, "threat-ground"), group(z, "calm-ground")
    U = np.unique(np.r_[tg["cluster"], cg["cluster"]])
    p = out.append
    viol = {e: int(z[f"viol_{e}"]) for e in EDITS}
    p(f"GATES: null-edit max |dP| {float(z['null_max']):.2e} (< 1e-5) | manipulation violations {viol}"
      f" | opponent rows with more objects than capture slots: {int(z['overflow'])}")
    if float(z["null_max"]) >= 1e-5 or any(viol.values()):
        p("  -> GATE FAILED: stop.")
        return
    st = tg["still"] == 1
    dose = {e: float(np.abs(tg[f"pa_{e}"][st] - tg["pa_E0"][st]).mean()) if st.any() else np.nan
            for e in ("M", "M2")}
    use = "M" if dose["M"] < 0.03 else "M2" if dose["M2"] < 0.03 else None
    p(f"DOSE CHECK (already-still ticks, n {st.sum()}): mean |P(M) - P(E0)| {dose['M']:.4f}, "
      f"M2 {dose['M2']:.4f} -> motion edit used: {use}")
    fns = {"up": lambda gr, e: gr[f"pu_{e}"]}
    for j, b in enumerate(BUTTONS[:4]):
        fns[b] = (lambda j: lambda gr, e: gr[f"pb_{e}"][:, j])(j)
    lo_hi = {}
    for k, fn in fns.items():
        base = [fn(tg, "E0").mean(), fn(cg, "E0").mean()]
        lo_hi[k] = (min(base) - 0.1, max(base) + 0.1, fn)
    flagged = set()
    for e in EDITS:
        bad = [k for k, (lo, hi, fn) in lo_hi.items() if not lo <= fn(tg, e).mean() <= hi]
        if bad:
            flagged.add(e)
            p(f"  OFF-DISTRIBUTION: {e} ({', '.join(bad)})")
    if use is None:
        p("  -> M and M2 both fail the dose check: part 1 is NOT read.")
        return
    G = [(1.0, tg["pa_E0"], tg["cluster"]), (-1.0, cg["pa_E0"], cg["cluster"])]
    Gv = stat(G)
    Ra = [(1.0, tg[f"pa_{use}"] - tg[f"pa_{use}Ta"], tg["cluster"])]
    Rc = [(1.0, tg[f"pa_{use}"] - tg[f"pa_{use}Tc"], tg["cluster"])]
    p(f"G = P(E0, threatened ground) - P(E0, calm ground) = {tg['pa_E0'].mean():.3f} - {cg['pa_E0'].mean():.3f}"
      f" = {ci(G, U, B, rng)}")
    p(f"R_a = P({use}) - P({use}+Ta) = {ci(Ra, U, B, rng)}   (0.25 G = {0.25 * Gv:.3f}, 0.5 G = {0.5 * Gv:.3f})")
    p(f"R_c = P({use}) - P({use}+Tc) = {ci(Rc, U, B, rng)}")

    def call(ra, rc):
        if Gv < 0.15:
            return "UNDECIDABLE (G < 0.15)"
        cp, tr = stat(ra) < 0.25 * Gv, stat(rc) >= 0.5 * Gv
        if cp and tr:
            return "INCONSISTENT"
        if cp:
            res, deciding = "COPYCAT", [*ra, *[(-0.25 * w, v, c) for w, v, c in G]]
        elif tr:
            res, deciding = "THREAT-READING", [*rc, *[(-0.5 * w, v, c) for w, v, c in G]]
        elif stat(ra) >= 0.5 * Gv and stat(rc) < 0.25 * Gv:
            res, deciding = "PRESENCE", [*ra, *[(-0.5 * w, v, c) for w, v, c in G]]
        else:
            return "MIXED"
        q = np.percentile(boot(deciding, U, B, rng), [2.5, 97.5])
        return res + (" (boundary)" if q[0] < 0 < q[1] else "")

    edits_used = {use, f"{use}Ta", f"{use}Tc"}
    note = f" -- edits flagged off-distribution: {sorted(edits_used & flagged)}" if edits_used & flagged else ""
    primary = call(Ra, Rc)
    p(f"PRIMARY: {primary}{note}")
    Ras = [(1.0, tg["pa_E0"][st] - tg["pa_Ta"][st], tg["cluster"][st])]
    Rcs = [(1.0, tg["pa_E0"][st] - tg["pa_Tc"][st], tg["cluster"][st])]
    if st.any():
        corr = call(Ras, Rcs)
        p(f"CORROBORATION on real still ticks (n {st.sum()}): R_a {ci(Ras, U, B, rng)}, R_c {ci(Rcs, U, B, rng)}"
          f" -> {corr}{'' if corr.split()[0] == primary.split()[0] else '  -> DISAGREES with the primary: inconsistent'}")


def cells(name: str, z: dict, out: list) -> None:
    p = out.append
    for g in GROUPS:
        gr = group(z, g)
        if "cluster" not in gr:
            continue
        es = [e for e in EDITS if f"pa_{e}" in gr]
        p(f"{name} {g} (n {len(gr['cluster'])}): " + " | ".join(f"{e} {gr[f'pa_{e}'].mean():.3f}" for e in es))
        if g == "threat-air":
            continue
        for lab, m in (("F7 moving away", gr["F7"] == 1), ("F7 still", gr["F7"] == 2),
                       ("F7 moving toward", gr["F7"] == 0), ("walking back (5)", gr["walkback"] == 1),
                       ("not walking back", gr["walkback"] == 0)):
            if m.sum():
                p(f"    {lab:18s} n {m.sum():5d} share {m.mean():.2f} | " + " | ".join(
                    f"{e} {gr[f'pa_{e}'][m].mean():.3f}" for e in ("E0", "Ta", "Tc", "M", "MTa", "MTc", "V")))
        p("    P(up) / P(D): " + " | ".join(f"{e} {gr[f'pu_{e}'].mean():.3f}/{gr[f'pb_{e}'][:, 3].mean():.3f}"
                                         for e in es))


def report(a) -> int:
    rng = np.random.default_rng(0)
    out: list[str] = []
    h = load(a.human)
    out.append(f"HUMANS: {int(h['captures'])} captures, wall {float(h['wall']):.0f} s")
    readings(h, a.boot, rng, out)
    out.append("")
    out.append("DESCRIPTIVE: mean P_BC(away) per edit")
    cells("H", h, out)
    for b in a.bots:
        z = load(b)
        out.append(f"-- {Path(b).stem}: {int(z['captures'])} captures, null max {float(z['null_max']):.1e}, "
                   f"violations {sum(int(z[f'viol_{e}']) for e in EDITS)}, wall {float(z['wall']):.0f} s")
        cells(Path(b).stem, z, out)
    print("\n".join(out))
    return 0


def posthoc(a) -> int:
    """POST-HOC (review, not pre-registered): split the residual at rest without threat inputs,
    P(M+Ta) on threatened ground ticks against calm ground ticks, by threat kind, the opponent's
    action class, blockstun/hitstun in the window and separation."""
    rng = np.random.default_rng(0)
    for path in [a.human, *a.bots]:
        z = load(path)
        tg, cg = group(z, "threat-ground"), group(z, "calm-ground")
        U = np.unique(np.r_[tg["cluster"], cg["cluster"]])
        seps = gs.FEATURES["F5 separation"]
        cal = {b: cg["sep"] == b for b in range(len(seps))}
        print(f"== {Path(path).stem}: threatened ground {len(tg['cluster'])}, calm ground {len(cg['cluster'])}"
              f" | calm at rest without threat P(M+Ta) {cg['pa_MTa'].mean():.3f}")
        print("   calm by separation: " + " | ".join(f"{seps[b]} n {cal[b].sum()} {cg['pa_MTa'][cal[b]].mean():.3f}"
                                                  for b in cal if cal[b].any()))
        opp = np.array(CLASSES)[tg["opp_cls"]]
        attacking = np.isin(opp, ("attack", "skill", "spell"))
        subsets = [
            ("all", np.ones(len(opp), bool)),
            ("projectile only", tg["kind"] == 0), ("melee only", tg["kind"] == 1), ("both", tg["kind"] == 2),
            ("opponent attack/skill/spell", attacking), ("opponent free", opp == "free"),
            ("opponent dash", opp == "dash"), ("opponent stunned", np.isin(opp, ("hitstun", "blockstun"))),
            ("stun in window", tg["stun_hist"] == 1), ("no stun in window", tg["stun_hist"] == 0),
            *((f"separation {seps[b]}", tg["sep"] == b) for b in range(len(seps))),
            ("CLEAN: projectile only, no stun, opp not attacking",
             (tg["kind"] == 0) & (tg["stun_hist"] == 0) & ~attacking),
        ]
        print(f"   {'subset':52s} {'n':>5s} {'share':>5s} | {'E0':>5s} {'Ta':>5s} {'M':>5s} {'M+Ta':>5s} | "
              "residual vs calm (all) | vs calm, same separation mix [95% CI]")
        for lab, m in subsets:
            if m.sum() < 20:
                print(f"   {lab:52s} {m.sum():5d}  (too few)")
                continue
            w = np.array([(tg["sep"][m] == b).mean() for b in range(len(seps))])
            ref = [(-w[b] , cg["pa_MTa"][cal[b]], cg["cluster"][cal[b]]) for b in range(len(seps))
                   if w[b] > 0 and cal[b].any()]
            wsum = sum(-t[0] for t in ref)
            ref = [(t[0] / wsum, t[1], t[2]) for t in ref]
            terms = [(1.0, tg["pa_MTa"][m], tg["cluster"][m]), *ref]
            v = {e: tg[f"pa_{e}"][m].mean() for e in ("E0", "Ta", "M", "MTa")}
            print(f"   {lab:52s} {m.sum():5d} {m.mean():5.2f} | {v['E0']:.3f} {v['Ta']:.3f} {v['M']:.3f} {v['MTa']:.3f} | "
                  f"{v['MTa'] - cg['pa_MTa'].mean():+.3f}                 | {ci(terms, U, a.boot, rng)}")
    return 0


def compare(a) -> int:
    """A threat-input policy against its matched control on the SAME ticks (2026-10-09
    copycat-threat-policies pre-registration): BLIND / READS / PARTIAL, from D_c = R_c(threat) -
    R_c(control), paired cluster bootstrap."""
    rng = np.random.default_rng(0)
    A, C = load(a.threat), load(a.control)
    for name, z in (("threat", A), ("control", C)):
        viol = sum(int(z[f"viol_{e}"]) for e in EDITS)
        if float(z["null_max"]) >= 1e-5 or viol:
            print(f"GATE FAILED for the {name} policy: null max {float(z['null_max']):.2e}, violations {viol}")
            return 1
    ta, tc_, ca = group(A, "threat-ground"), group(C, "threat-ground"), group(A, "calm-ground")
    cc_ = group(C, "calm-ground")
    if not (np.array_equal(ta["cluster"], tc_["cluster"]) and np.array_equal(ca["cluster"], cc_["cluster"])):
        print("the two files do not hold the same ticks: not comparable")
        return 1
    U = np.unique(np.r_[ta["cluster"], ca["cluster"]])
    cl = ta["cluster"]
    print(f"{a.label}: threat {Path(a.threat).stem} vs control {Path(a.control).stem} | "
          f"threatened ground {len(cl)}, calm ground {len(ca['cluster'])}")
    vals = {}
    for name, t, c in (("threat", ta, ca), ("control", tc_, cc_)):
        G = [(1.0, t["pa_E0"], t["cluster"]), (-1.0, c["pa_E0"], c["cluster"])]
        Ra = [(1.0, t["pa_M"] - t["pa_MTa"], cl)]
        Rc = [(1.0, t["pa_M"] - t["pa_MTc"], cl)]
        vals[name] = (stat(G), stat(Ra), stat(Rc))
        print(f"  {name:8s} E0 {t['pa_E0'].mean():.3f} calm {c['pa_E0'].mean():.3f} | G {ci(G, U, a.boot, rng)} | "
              f"R_a {ci(Ra, U, a.boot, rng)} | R_c {ci(Rc, U, a.boot, rng)} | motion intact: E0-Ta "
              f"{(t['pa_E0'] - t['pa_Ta']).mean():+.3f}, E0-Tc {(t['pa_E0'] - t['pa_Tc']).mean():+.3f}")
    Dc = [(1.0, (ta["pa_M"] - ta["pa_MTc"]) - (tc_["pa_M"] - tc_["pa_MTc"]), cl)]
    Da = [(1.0, (ta["pa_M"] - ta["pa_MTa"]) - (tc_["pa_M"] - tc_["pa_MTa"]), cl)]
    lo = float(np.percentile(boot(Dc, U, a.boot, rng), 2.5))
    print(f"  D_c = R_c(threat) - R_c(control) = {ci(Dc, U, a.boot, rng)} | D_a = {ci(Da, U, a.boot, rng)}")
    G, _, Rc = vals["threat"]
    d = stat(Dc)
    call = ("BLIND" if Rc < 0.25 * G and d < 0.05 else
            "READS" if Rc >= 0.5 * G and lo > 0 else "PARTIAL")
    print(f"  -> {a.label}: {call}   (0.25 G = {0.25 * G:.3f}, 0.5 G = {0.5 * G:.3f})")
    for bt, bc in zip(a.bots_threat, a.bots_control):
        zt, zc = load(bt), load(bc)
        for g in ("threat-ground", "threat-air"):
            gt, gc = group(zt, g), group(zc, g)
            rest = (f" | at rest: M-MTa {(gt['pa_M'] - gt['pa_MTa']).mean():+.3f} vs {(gc['pa_M'] - gc['pa_MTa']).mean():+.3f}, "
                    f"M-MTc {(gt['pa_M'] - gt['pa_MTc']).mean():+.3f} vs {(gc['pa_M'] - gc['pa_MTc']).mean():+.3f}"
                    if "pa_M" in gt else "")
            print(f"  {Path(bt).stem} {g} (n {len(gt['cluster'])}), threat vs control: E0 {gt['pa_E0'].mean():.3f} vs "
                  f"{gc['pa_E0'].mean():.3f} | E0-Ta {(gt['pa_E0'] - gt['pa_Ta']).mean():+.3f} vs "
                  f"{(gc['pa_E0'] - gc['pa_Ta']).mean():+.3f} | E0-Tc {(gt['pa_E0'] - gt['pa_Tc']).mean():+.3f} vs "
                  f"{(gc['pa_E0'] - gc['pa_Tc']).mean():+.3f}{rest}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile")
    p.add_argument("--name", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--dirs", nargs="*", default=[], help="eval capture dirs (Cirno = P1, vs Yuyuko)")
    p.add_argument("--heldout", default=None, help="checkpoint whose held-out human replays to use")
    p.add_argument("--bank", type=Path, default=None)
    p.add_argument("--captures", type=Path, default=None)
    p.add_argument("--opponent", type=int, default=YUYUKO, help="-1 = every opponent")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("part0")
    q.add_argument("--human", type=Path, required=True)
    q.add_argument("--boot", type=int, default=1000)
    r = sub.add_parser("report")
    r.add_argument("--human", type=Path, required=True)
    r.add_argument("--bots", type=Path, nargs="*", default=[])
    r.add_argument("--boot", type=int, default=1000)
    o = sub.add_parser("posthoc")
    o.add_argument("--human", type=Path, required=True)
    o.add_argument("--bots", type=Path, nargs="*", default=[])
    o.add_argument("--boot", type=int, default=1000)
    c = sub.add_parser("compare")
    c.add_argument("--label", required=True)
    c.add_argument("--threat", type=Path, required=True, help="the threat-input policy's H profile")
    c.add_argument("--control", type=Path, required=True, help="its matched control's H profile")
    c.add_argument("--bots-threat", type=Path, nargs="*", default=[])
    c.add_argument("--bots-control", type=Path, nargs="*", default=[])
    c.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    return {"profile": profile, "part0": part0, "report": report, "posthoc": posthoc,
            "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
