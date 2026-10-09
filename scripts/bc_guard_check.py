"""Does the BC Cirno guard where the humans it copies guard? On its own held-out human replays.

    python -m scripts.bc_guard_check --bank /scratch/$USER/bc-bank --captures /scratch/$USER/statecap-soku \
        --ckpt ~/sokubot-runs/bc/bc-cirno-s0.pt ~/sokubot-runs/bc/bc-cirno-s1.pt --json out.json

Pre-registration: docs/experiments/2026-10-08-contact-decomposition-prereg.md, stage C as amended.

PRIMARY (amendment 1). Decisions d with Cirno free, put in subsets from the OPPONENT's side at d,
whether or not a contact follows. Conditioning on a contact would select the moments the human
failed to dodge. Within reach = 2-D separation <= REACH.
  visible  a top-8 bullet threat (contact_decomp.threat), or a live opponent hitbox within reach.
           The information is in the observation: the calibration check
  startup  within reach, the opponent is in an attack/skill/spell (300-699) with no hitbox yet in
           this action, and no visible threat. Only the action's identity says what is coming
  decoy    within reach, the opponent began a free-class action (walk, jump, stand) <= 5 ticks
           ago, and no threat. To the observation it is also "something new started"
  quiet    the opponent has been free-class for more than 5 ticks, and no threat (a 20% sample)
On each of the chunk's 5 ticks it compares the human's actual hold-away with the BC's P(away),
its left/right categorical on that tick, with away taken from the positions on that tick.
Gap = human - BC per subset; replay-cluster bootstrap.

DESCRIPTIVE. The same comparison at t - 1 before contacts (contact_decomp's categories) and at
quiet free ticks: biased by the conditioning above, kept for comparison with stage A.

The bank's decisions are joined to the capture's rows through ROW, and the join is checked: both
players' hp in the bank must match the capture's at every decision of a replay, or the replay is
dropped and counted.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from scripts import contact_decomp as cd
from scripts.flicker_eval import action_class
from scripts.train_bc_state import bc_obs
from sokubot.data.state import CH, FULL_HP, STAGE_SPAN
from sokubot.rl.policy_io import load_agent

QUIET = 10
REACH = 0.3 * STAGE_SPAN
NEW = 5
QUIET_SAMPLE = 0.2
SUBSETS = ("visible", "startup", "decoy", "quiet")
CONTACT_CATS = cd.CATS + ("baseline",)


def opp_run(a2: np.ndarray, hb2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row: ticks since the opponent's current action began, and whether it has had a live
    hitbox at any tick since then."""
    n = len(a2)
    change = np.r_[True, a2[1:] != a2[:-1]]
    start = np.maximum.accumulate(np.where(change, np.arange(n), 0))
    hb = (hb2 > 0).astype(np.int64)
    cs = np.cumsum(hb)
    return np.arange(n) - start, (cs - (cs[start] - hb[start])) > 0


def load_replay(rep: dict, f: str, np_bank: dict):
    """-> (capture columns, the replay's decision rows) or None if the hp join fails."""
    side, off, n = rep["side"], rep["offset"], rep["decisions"]
    d = cd.read(f, side, dedup=False)
    rows = np.asarray(np_bank["ROW"][off:off + n]).astype(np.int64)
    if rows.max() + 5 >= len(d["hp"]):
        return None
    S = np.asarray(np_bank["S"][off:off + n]).astype(np.float32)
    hp = np.stack([d["hp"], d["hp2"]], 1) if side == 0 else np.stack([d["hp2"], d["hp"]], 1)
    if np.abs(S[:, :, CH["hp"]] - hp[rows] / FULL_HP).max() > 2e-3:
        return None
    return d, rows


def away_held(d: dict, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(away is left, the human held away) on rows u."""
    left = d["x2"][u] > d["x"][u]
    return left, np.where(left, d["left"][u], d["right"][u]) > 0


def decision_subsets(d: dict, rows: np.ndarray, off: int, rng) -> dict:
    """PRIMARY: the replay's decisions with Cirno free, by subset, with the 5 chunk ticks."""
    rid = cd.rounds(d)
    cls, cls2 = action_class(d["a"][rows]), action_class(d["a2"][rows])
    age, seen = opp_run(d["a2"], d["hb2"])
    reach = np.hypot(d["x2"][rows] - d["x"][rows], d["y2"][rows] - d["y"][rows]) <= REACH
    visible = cd.threat(d, rows, cd.POLICY_SLOTS) | ((d["hb2"][rows] > 0) & reach)
    free2 = cls2 == cd.FREE
    sub = np.full(len(rows), -1)
    sub[~visible & free2 & (age[rows] > NEW) & (rng.random(len(rows)) < QUIET_SAMPLE)] = 3
    sub[~visible & reach & free2 & (age[rows] <= NEW)] = 2
    sub[~visible & reach & cd.ATTACK[cls2] & ~seen[rows]] = 1
    sub[visible] = 0
    keep = (cls == cd.FREE) & (sub >= 0) & (rid[rows + 5] == rid[rows])
    u = rows[keep, None] + 1 + np.arange(5)[None, :]                   # [m, 5] chunk ticks
    left, human = away_held(d, u)
    return {"sub": sub[keep], "dec": off + np.flatnonzero(keep), "left": left, "human": human}


def contact_rows(d: dict, rows: np.ndarray, off: int, rng) -> dict:
    """DESCRIPTIVE: t - 1 before each contact with Cirno free then, and quiet free ticks."""
    rid = cd.rounds(d)
    out = {k: [] for k in ("cat", "dec", "k", "human", "left")}
    for q in np.unique(rid):
        idx = np.flatnonzero(rid == q)
        if len(idx) <= cd.LEAD + 1:
            continue
        c = cd.contacts(d, idx)
        t1 = idx[c["t"] - 1]
        keep = c["free_before"]
        ticks, cats = list(t1[keep]), list(c["cat"][keep])
        on = np.zeros(len(idx), bool)
        on[c["t"]] = True
        near = np.convolve(on, np.ones(2 * QUIET + 1), "same") > 0
        base = np.flatnonzero((c["cls"] == cd.FREE) & c["alive"] & ~near)
        if len(base):
            pick = rng.choice(base, size=min(len(base), max(1, len(t1))), replace=False)
            ticks += list(idx[pick])
            cats += [3] * len(pick)
        for t, cat in zip(ticks, cats):
            j = int(np.searchsorted(rows, t - 1, side="right")) - 1   # the chunk covering t
            if j < 0 or not (rows[j] + 1 <= t <= rows[j] + 5) or rid[rows[j]] != q:
                continue
            left, human = away_held(d, np.array([t]))
            out["cat"].append(cat)
            out["dec"].append(off + j)
            out["k"].append(t - rows[j] - 1)
            out["left"].append(left[0])
            out["human"].append(human[0])
    return {k: np.asarray(v) for k, v in out.items()}


def bc_lr(ckpt: Path, np_bank: dict, reps: list[dict], dec: np.ndarray) -> np.ndarray:
    """The policy's left/right probabilities [len(dec), ticks, 3] (none, left, right) at bank
    decisions `dec`, built from a small bank of just their replays (R0 re-based) by bc_obs."""
    pol, obs, H, _, _, _ = load_agent(ckpt, "cpu")
    offs_all = np.array([r["offset"] for r in reps])
    assert (np.diff(offs_all) > 0).all(), "replays.json offsets must increase"
    owner = np.searchsorted(offs_all, dec, side="right") - 1
    owners = np.unique(owner)
    parts = {k: [] for k in ("S", "P", "H", "R0")}
    side, chars, base_of, base = [], [], {}, 0
    for o in owners:
        r = reps[o]
        a, n = r["offset"], r["decisions"]
        for k in ("S", "P", "H"):
            parts[k].append(np.asarray(np_bank[k][a:a + n]))
        parts["R0"].append(np.asarray(np_bank["R0"][a:a + n]).astype(np.int64) - a + base)
        side += [r["side"]] * n
        chars += [r["chars"]] * n
        base_of[o] = base
        base += n
    bank = {k: torch.from_numpy(np.concatenate(v)) for k, v in parts.items()}
    bank["R0"] = bank["R0"].long()
    bank["side"] = torch.tensor(side)
    bank["chars"] = torch.tensor(chars)
    loc = np.array([base_of[o] for o in owner]) + dec - offs_all[owner]
    out = []
    with torch.no_grad():
        for s in range(0, len(dec), 4096):
            z, sd = bc_obs(obs, bank, torch.from_numpy(loc[s:s + 4096]), H)
            lr, _, _ = pol.logits(z, sd)
            out.append(torch.softmax(lr, -1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 5, 3))


def gap_table(sub: np.ndarray, human: np.ndarray, bc: np.ndarray, rep: np.ndarray, names, B: int,
              rng, label: str) -> dict:
    """Per subset: mean human, mean BC, gap and its replay-cluster bootstrap CI."""
    print(f"\n{label}")
    print(f"{'subset':10s} | {'n':>7s} | human away | BC P(away) | gap (human - BC) [95% CI]")
    _, inv = np.unique(rep, return_inverse=True)
    R = inv.max() + 1 if len(inv) else 0
    out = {}
    for c, name in enumerate(names):
        m = sub == c
        if m.sum() == 0:
            continue
        sh = np.bincount(inv[m], human[m], R)
        sb = np.bincount(inv[m], bc[m], R)
        cnt = np.bincount(inv[m], minlength=R).astype(float)
        ix = rng.integers(0, R, (B, R))
        gaps = (sh[ix].sum(1) - sb[ix].sum(1)) / np.maximum(cnt[ix].sum(1), 1)
        lo, hi = np.percentile(gaps, [2.5, 97.5])
        h, b = sh.sum() / cnt.sum(), sb.sum() / cnt.sum()
        out[name] = {"n": int(cnt.sum()), "human": h, "bc": b, "gap": h - b, "lo": lo, "hi": hi}
        print(f"{name:10s} | {int(cnt.sum()):7d} | {h:10.3f} | {b:10.3f} | {h - b:+.3f} "
              f"[{lo:+.3f}, {hi:+.3f}]")
    return out


def reading(res: dict) -> str:
    """Amendment 1's rule for one checkpoint (all opponents)."""
    g = res["primary"]["all"]
    st, de = g.get("startup"), g.get("decoy")
    if st is None or de is None:
        return "INCONCLUSIVE (a subset is empty)"
    if st["hi"] - st["lo"] > 0.10 or de["hi"] - de["lo"] > 0.10:
        call = "INCONCLUSIVE"
    elif st["gap"] >= 0.05 and st["lo"] > 0 and de["hi"] < 0:
        call = "SUPPORTED"
    elif st["hi"] < 0.03:
        call = "REFUTED"
    else:
        call = "PARTIAL"
    vi, qu = g.get("visible", {}), g.get("quiet", {})
    cal = ("calibrated" if abs(vi.get("gap", 1)) < 0.05 and abs(qu.get("gap", 1)) < 0.03 else
           "UNDER-GUARDS VISIBLE THREATS (H2 at the BC level)" if vi.get("gap", 0) >= 0.05 else
           "miscalibrated")
    return (f"H1 {call} [startup {st['gap']:+.3f} ({st['lo']:+.3f},{st['hi']:+.3f}), decoy "
            f"{de['gap']:+.3f} ({de['lo']:+.3f},{de['hi']:+.3f})] | calibration: {cal} [visible "
            f"{vi.get('gap', float('nan')):+.3f}, quiet {qu.get('gap', float('nan')):+.3f}]")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--captures", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, nargs="+", required=True)
    ap.add_argument("--opponent", type=int, default=7, help="also reported alone")
    ap.add_argument("--max-replays", type=int, default=0, help="0 = every held-out replay")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--dry-run", type=int, default=0, metavar="N",
                    help="exercise the pipeline on N TRAINING replays; print counts, no tables")
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    reps = json.loads((a.bank / "replays.json").read_text())
    np_bank = {k: np.load(a.bank / f"{k}.npy", mmap_mode="r") for k in ("S", "P", "H", "R0", "ROW")}
    where = {p.split("/")[-2]: p for p in glob.glob(str(a.captures / "w*" / "*" / "inputs.csv.gz"))}
    result = {}
    for ck in a.ckpt:
        ck = ck.expanduser()
        held = set(torch.load(ck, map_location="cpu", weights_only=False)["bc"]["val_replays"])
        mine = [k for k, r in enumerate(reps) if (r["id"] in held) != bool(a.dry_run)
                and r["dir"] in where]
        mine = mine[:a.dry_run] if a.dry_run else (mine[:a.max_replays] if a.max_replays else mine)
        rng = np.random.default_rng(0)
        P = {k: [] for k in ("sub", "dec", "left", "human", "rep", "opp")}
        C = {k: [] for k in ("cat", "dec", "k", "human", "left", "rep", "opp")}
        dropped = 0
        for k in mine:
            got = load_replay(reps[k], where[reps[k]["dir"]], np_bank)
            if got is None:
                dropped += 1
                continue
            d, rows = got
            opp = reps[k]["chars"][1 - reps[k]["side"]]
            p = decision_subsets(d, rows, reps[k]["offset"], rng)
            c = contact_rows(d, rows, reps[k]["offset"], rng)
            for q in p:
                P[q].append(p[q])
            for q in c:
                C[q].append(c[q])
            P["rep"].append(np.full(len(p["sub"]), k))
            P["opp"].append(np.full(len(p["sub"]), opp))
            C["rep"].append(np.full(len(c["cat"]), k))
            C["opp"].append(np.full(len(c["cat"]), opp))
        P = {q: np.concatenate(x) for q, x in P.items()}
        C = {q: np.concatenate(x) for q, x in C.items()}
        dec = np.unique(np.r_[P["dec"], C["dec"]])
        lr = bc_lr(ck, np_bank, reps, dec)
        pos = lambda x: np.searchsorted(dec, x)
        lp = lr[pos(P["dec"])]                                          # [m, 5, 3]
        p_bc = np.where(P["left"], lp[..., 1], lp[..., 2]).mean(1)
        p_hu = P["human"].mean(1)
        lc = lr[pos(C["dec"]), C["k"]]                                  # [m, 3]
        c_bc = np.where(C["left"], lc[:, 1], lc[:, 2])
        kind = "TRAINING (dry run)" if a.dry_run else "held-out"
        print(f"\n== {ck.name}: {len(mine)} {kind} replays, {dropped} dropped by the hp join check")
        if a.dry_run:
            print("  decisions per subset: " + " ".join(
                f"{c} {(P['sub'] == i).sum()}" for i, c in enumerate(SUBSETS))
                + " | contacts per category: " + " ".join(
                f"{c} {(C['cat'] == i).sum()}" for i, c in enumerate(CONTACT_CATS))
                + f" | P(away) finite {np.isfinite(lr).all()}")
            continue
        y, yc = P["opp"] == a.opponent, C["opp"] == a.opponent
        res = {"replays": len(mine), "dropped": dropped, "primary": {
            "all": gap_table(P["sub"], p_hu, p_bc, P["rep"], SUBSETS, a.boot,
                             np.random.default_rng(1), "PRIMARY, all opponents: decisions with Cirno free"),
            "opponent": gap_table(P["sub"][y], p_hu[y], p_bc[y], P["rep"][y], SUBSETS, a.boot,
                                  np.random.default_rng(2), f"PRIMARY, opponent {a.opponent} only")},
            "contacts": {
            "all": gap_table(C["cat"], C["human"].astype(float), c_bc, C["rep"], CONTACT_CATS, a.boot,
                             np.random.default_rng(3), "DESCRIPTIVE (contact-conditioned, biased): t - 1"),
            "opponent": gap_table(C["cat"][yc], C["human"][yc].astype(float), c_bc[yc], C["rep"][yc],
                                  CONTACT_CATS, a.boot, np.random.default_rng(4),
                                  f"DESCRIPTIVE, opponent {a.opponent} only")}}
        result[ck.name] = res
    if a.dry_run:
        return 0
    a.json.write_text(json.dumps(result, indent=1, default=float))
    print("\nREADING (amendment 1; gap = human - BC, all opponents; both bc-cirno seeds must agree)")
    for name, res in result.items():
        print(f"  {name}: {reading(res)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
