"""Does the BC Cirno guard where the humans it copies guard? On its own held-out human replays.

    python -m scripts.bc_guard_check --bank /scratch/$USER/bc-bank --captures /scratch/$USER/statecap-soku \
        --ckpt ~/sokubot-runs/bc/bc-cirno-s0.pt ~/sokubot-runs/bc/bc-cirno-s1.pt --json out.json

Pre-registration: docs/experiments/2026-10-08-contact-decomposition-prereg.md, stage C.

For every contact (scripts/contact_decomp.py) with Cirno free at t - 1, it compares two things
at t - 1, the tick whose input decides the guard:
* whether the human was actually holding away;
* the BC's probability of holding away: its left/right categorical on the chunk tick covering t - 1,
  from the decision that set it, with away taken from the positions at t - 1.

The comparison is split by the contact's category: visible, hidden (an attack under way that only
its identity reveals) or unseeable. BASELINE is the same at free ticks with no contact within 10
ticks either way.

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
from scripts.train_bc_state import bc_obs
from sokubot.data.state import CH, FULL_HP
from sokubot.rl.policy_io import load_agent

QUIET = 10
CATS = cd.CATS + ("baseline",)


def replay_rows(rep: dict, f: str, np_bank: dict, rng) -> dict | None:
    """One held-out replay -> its contacts and baseline ticks, each with the decision governing
    t - 1 and the chunk tick k; None if the join fails."""
    side, off, n = rep["side"], rep["offset"], rep["decisions"]
    d = cd.read(f, side, dedup=False)
    rows = np.asarray(np_bank["ROW"][off:off + n]).astype(np.int64)
    if rows.max() >= len(d["hp"]):
        return None
    S = np.asarray(np_bank["S"][off:off + n]).astype(np.float32)
    hp = np.stack([d["hp"], d["hp2"]], 1) if side == 0 else np.stack([d["hp2"], d["hp"]], 1)
    if np.abs(S[:, :, CH["hp"]] - hp[rows] / FULL_HP).max() > 2e-3:
        return None
    rid = cd.rounds(d)
    out = {k: [] for k in ("cat", "dec", "k", "human", "left")}
    for q in np.unique(rid):
        idx = np.flatnonzero(rid == q)
        if len(idx) <= cd.LEAD + 1:
            continue
        c = cd.contacts(d, idx)
        free = c["cls"] == cd.FREE
        t1 = idx[c["t"] - 1]                                        # raw row of t - 1
        keep = c["free_before"]
        ticks, cats = list(t1[keep]), list(c["cat"][keep])
        # baseline: free fight ticks with no contact onset within QUIET either way
        on = np.zeros(len(idx), bool)
        on[c["t"]] = True
        near = np.convolve(on, np.ones(2 * QUIET + 1), "same") > 0
        base = np.flatnonzero(free & c["alive"] & ~near)
        if len(base):
            pick = rng.choice(base, size=min(len(base), max(1, len(t1))), replace=False)
            ticks += list(idx[pick])
            cats += [3] * len(pick)
        for t, cat in zip(ticks, cats):
            # the decision whose chunk (rows + 1 .. rows + 5) covers t
            j = int(np.searchsorted(rows, t - 1, side="right")) - 1
            if j < 0 or not (rows[j] + 1 <= t <= rows[j] + 5) or rid[rows[j]] != q:
                continue
            out["cat"].append(cat)
            out["dec"].append(off + j)
            out["k"].append(t - rows[j] - 1)
            left = d["x2"][t] > d["x"][t]                           # away is left
            out["left"].append(left)
            out["human"].append(bool((d["left"][t] if left else d["right"][t]) > 0))
    return {k: np.asarray(v) for k, v in out.items()}


def bc_away(ckpt: Path, np_bank: dict, reps: list[dict], dec: np.ndarray, k: np.ndarray,
            left: np.ndarray) -> np.ndarray:
    """The policy's P(away) on chunk tick k of decisions `dec` (global bank indices)."""
    pol, obs, H, _, _, _ = load_agent(ckpt, "cpu")
    # A small bank of just the decisions' replays, R0 re-based, for bc_obs.
    owners = sorted({int(np.searchsorted([r["offset"] for r in reps], i, side="right") - 1)
                     for i in dec})
    parts, base, glob_to_loc = {k_: [] for k_ in ("S", "P", "H", "R0")}, 0, {}
    side, chars = [], []
    for o in owners:
        r = reps[o]
        a, n = r["offset"], r["decisions"]
        for k_ in ("S", "P", "H"):
            parts[k_].append(np.asarray(np_bank[k_][a:a + n]))
        parts["R0"].append(np.asarray(np_bank["R0"][a:a + n]).astype(np.int64) - a + base)
        side += [r["side"]] * n
        chars += [r["chars"]] * n
        glob_to_loc[a] = base
        base += n
    bank = {k_: torch.from_numpy(np.concatenate(v)) for k_, v in parts.items()}
    bank["R0"] = bank["R0"].long()
    bank["side"] = torch.tensor(side)
    bank["chars"] = torch.tensor(chars)
    offs = np.array([reps[o]["offset"] for o in owners])
    loc = np.array([glob_to_loc[offs[np.searchsorted(offs, i, side="right") - 1]]
                    + i - offs[np.searchsorted(offs, i, side="right") - 1] for i in dec])
    p = np.empty(len(dec))
    with torch.no_grad():
        for s in range(0, len(dec), 4096):
            i = torch.from_numpy(loc[s:s + 4096])
            z, sd = bc_obs(obs, bank, i, H)
            lr, _, _ = pol.logits(z, sd)
            pr = torch.softmax(lr, -1).numpy()                     # [b, ticks, 3]: none, left, right
            kk = k[s:s + 4096]
            rows = np.arange(len(kk))
            p[s:s + 4096] = np.where(left[s:s + 4096], pr[rows, kk, 1], pr[rows, kk, 2])
    return p


def table(cat, human, bc, rep, opp, B, rng, label) -> dict:
    out = {}
    print(f"\n{label}")
    print(f"{'category':10s} | {'n':>6s} | human away | BC P(away) | gap (human - BC) [95% CI, replay clusters]")
    reps_u = np.unique(rep)
    by = {r: np.flatnonzero(rep == r) for r in reps_u}
    for c, name in enumerate(CATS):
        m = cat == c
        if m.sum() == 0:
            continue
        g = human[m].mean() - bc[m].mean()
        vals = []
        for _ in range(B):
            ix = np.concatenate([by[r] for r in rng.choice(reps_u, len(reps_u))])
            mm = ix[cat[ix] == c]
            if len(mm):
                vals.append(human[mm].mean() - bc[mm].mean())
        lo, hi = np.percentile(vals, [2.5, 97.5])
        out[name] = {"n": int(m.sum()), "human": float(human[m].mean()), "bc": float(bc[m].mean()),
                     "gap": float(g), "lo": float(lo), "hi": float(hi)}
        print(f"{name:10s} | {m.sum():6d} | {human[m].mean():10.3f} | {bc[m].mean():10.3f} | "
              f"{g:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    return out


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
        if a.dry_run:
            mine = mine[:a.dry_run]
        elif a.max_replays:
            mine = mine[:a.max_replays]
        rng = np.random.default_rng(0)
        acc = {k: [] for k in ("cat", "dec", "k", "human", "left", "rep", "opp")}
        dropped = 0
        for k in mine:
            r = replay_rows(reps[k], where[reps[k]["dir"]], np_bank, rng)
            if r is None:
                dropped += 1
                continue
            for q in ("cat", "dec", "k", "human", "left"):
                acc[q].append(r[q])
            acc["rep"].append(np.full(len(r["cat"]), k))
            acc["opp"].append(np.full(len(r["cat"]), reps[k]["chars"][1 - reps[k]["side"]]))
        v = {q: np.concatenate(x) for q, x in acc.items()}
        bc = bc_away(ck, np_bank, reps, v["dec"], v["k"], v["left"])
        print(f"\n== {ck.name}: {len(mine)} {'TRAINING (dry run)' if a.dry_run else 'held-out'} "
              f"replays, {dropped} dropped by the hp join check")
        if a.dry_run:
            print("  rows per category: " + " ".join(f"{c} {(v['cat'] == i).sum()}" for i, c in
                                                     enumerate(CATS))
                  + f" | P(away) finite {np.isfinite(bc).all()} in [{bc.min():.3f}, {bc.max():.3f}]")
            continue
        res = {"replays": len(mine), "dropped": dropped,
               "all": table(v["cat"], v["human"].astype(float), bc, v["rep"], v["opp"], a.boot,
                            np.random.default_rng(1), "ALL opponents (contacts with Cirno free at t - 1)")}
        y = v["opp"] == a.opponent
        res["opponent"] = table(v["cat"][y], v["human"][y].astype(float), bc[y], v["rep"][y],
                                v["opp"][y], a.boot, np.random.default_rng(2),
                                f"opponent {a.opponent} only")
        result[ck.name] = res
    if a.dry_run:
        return 0
    a.json.write_text(json.dumps(result, indent=1))
    print("\nREADING (pre-registered, gap = human - BC, both seeds, all opponents)")
    for name, res in result.items():
        g = {c: res["all"].get(c, {}).get("gap", float("nan")) for c in CATS}
        h1 = g["hidden"] >= 0.10 and g["hidden"] > g["visible"]
        h2 = g["visible"] >= 0.10
        neither = all(abs(g[c]) < 0.05 for c in cd.CATS)
        print(f"  {name}: H1 signature {'YES' if h1 else 'no'} | H2 signature {'YES' if h2 else 'no'}"
              f" | neither {'YES' if neither else 'no'}  [gaps " + " ".join(
                  f"{c} {g[c]:+.3f}" for c in CATS) + "]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
