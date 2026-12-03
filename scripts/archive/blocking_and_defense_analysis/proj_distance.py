"""Do humans -- and the policies cloned from them -- block more when a bullet is CLOSE?

    python -m scripts.archive.blocking_and_defense_analysis.proj_distance --bank /scratch/$USER/bc-bank --policy bc-s0=... [--n 40000]

Cirno's decisions from the BC bank, binned by the distance (stage widths) from Cirno to the nearest
live-hitbox object the opponent owns at that step, plus a "none" bin. Per bin: what the human did
(P(back) = holding away from the opponent, P(D) = dash) and what each policy does on the very same
observation. A human curve that falls with distance while a policy's stays flat means the policy
failed to learn something the data contains; two flat curves mean the data never taught it.

Asked 2026-10-07 after proj_sensitivity showed every policy indifferent to WHERE incoming bullets
are (moving them across the screen: KL 0.03), BC included.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.archive.blocking_and_defense_analysis.proj_sensitivity import IDX_D, PF, back_prob, gather, obs_of
from sokubot.rl.policy import IDX_LEFT, IDX_RIGHT
from sokubot.rl.policy_io import load_agent
from sokubot.data.state import CH

EDGES = [0.0, 0.1, 0.2, 0.4, 0.8, 9.0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--policy", action="append", default=[], help="name=path, repeatable")
    ap.add_argument("--n", type=int, default=40000, help="decisions sampled")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    rng = np.random.default_rng(a.seed)
    reps = json.loads((a.bank / "replays.json").read_text())
    bank = {k: np.load(a.bank / f"{k}.npy", mmap_mode="r") for k in ("S", "P", "H", "A", "R0", "RID")}
    rid = np.asarray(bank["RID"])
    bank["R0"] = np.asarray(bank["R0"]).astype(np.int64)
    bank["side"] = np.array([r["side"] for r in reps], np.int64)[rid]
    bank["chars"] = np.array([r["chars"] for r in reps], np.int64)[rid]
    idx = np.sort(rng.choice(len(rid), size=a.n, replace=False))
    S, P, Hh, side, chars, A = gather(bank, idx, 8)
    B = len(idx)
    Hh = Hh.view(B, 8, 2, -1)                       # per decision, so it slices with S and P
    po = P[torch.arange(B), -1, 1 - side]                             # [B, K, F] latest step
    live = (po[..., PF["present"]] > 0) & (po[..., PF["hb"]] > 0)
    dist = torch.sqrt(po[..., PF["dx"]] ** 2 + po[..., PF["dy"]] ** 2)
    dist = torch.where(live, dist, torch.full_like(dist, 99.0)).min(-1).values
    bins = {"none": dist >= 99.0}
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        bins[f"{lo:.1f}-{hi:.1f}"] = (dist >= lo) & (dist < hi)
    dx_opp = S[torch.arange(B), -1, side, CH["dx"]]
    h_back = torch.where(dx_opp[:, None] > 0, A[..., IDX_LEFT], A[..., IDX_RIGHT]).mean(-1)
    h_dash = A[..., IDX_D].mean(-1)
    rows = {"human": {}}
    pol_rates = {}
    for bn, m in bins.items():
        rows["human"][bn] = (int(m.sum()), float(h_back[m].mean()), float(h_dash[m].mean()))
    for spec in a.policy:
        name, path = spec.split("=", 1)
        pol, obs, *_ = load_agent(Path(path).expanduser())
        backs, dashes = [], []
        with torch.no_grad():
            for s in range(0, B, 4096):
                sl = slice(s, s + 4096)
                z = obs_of(obs, S[sl], P[sl], Hh[sl], side[sl], chars[sl])
                d = pol.distributions(z, side[sl])
                backs.append(back_prob(d[0].probs, S[sl], side[sl]))
                dashes.append(d[2].probs[..., IDX_D - 4].mean(-1))
        pb, pd = torch.cat(backs), torch.cat(dashes)
        pol_rates[name] = (pb, pd)
        rows[name] = {bn: (int(m.sum()), float(pb[m].mean()), float(pd[m].mean()))
                      for bn, m in bins.items()}
    print(f"{'nearest live incoming bullet':30s} " + "  ".join(f"{bn:>11s}" for bn in bins))
    print(f"{'decisions':30s} " + "  ".join(f"{rows['human'][bn][0]:>11,}" for bn in bins))
    for who, r in rows.items():
        print(f"{who + '  P(back)':30s} " + "  ".join(f"{r[bn][1]:>11.3f}" for bn in bins))
        print(f"{who + '  P(D)':30s} " + "  ".join(f"{r[bn][2]:>11.3f}" for bn in bins))
    # The shortcut test: a bullet is close (< 0.2 stage widths) but the SHOOTER is near or far. In
    # human play a close bullet usually comes with a close opponent who just fired; the COM's
    # lingering storms break that. A policy that blocks on the opponent, not the bullet, under-blocks
    # (relative to humans) only when the shooter is far.
    close = dist < 0.2
    opp_far = dx_opp.abs() >= 0.5
    print("\nbullet within 0.2, shooter near (|dx| < 0.35) vs far (|dx| >= 0.5):")
    groups = {"shooter near": close & (dx_opp.abs() < 0.35), "shooter far": close & opp_far,
              "no bullet, shooter far": bins["none"] & opp_far}
    for gn, m in groups.items():
        line = f"  {gn:24s} n={int(m.sum()):6,} | human back {float(h_back[m].mean()):.3f}"
        for name, (pb, pd) in pol_rates.items():
            line += f" | {name} back {float(pb[m].mean()):.3f}"
        print(line)
        rows.setdefault("shortcut", {})[gn] = {"n": int(m.sum()), "human": float(h_back[m].mean()),
                                               **{n: float(pb[m].mean()) for n, (pb, _) in pol_rates.items()}}
    if a.out:
        a.out.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
