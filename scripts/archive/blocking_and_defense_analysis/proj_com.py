"""Bullets in the COM's storms: does the bot's blocking still depend on how close they are?

    python -m scripts.archive.blocking_and_defense_analysis.proj_com --capture <dir>/inputs.csv --opp 7 \
        --policy bc-s0=~/sokubot-runs/bc/bc-cirno-s0.pt [--policy ...]

Takes a recorded vs-COM capture (the bot on P1, the Lunatic COM on P2), rebuilds the policy's
observation exactly as the live actor does (RowParser rows, decisions every 5 ticks from each round's
start, 8-decision windows padded at the round start, the policy's extra block (rl/extra.py), the
first 8 of 24 projectile slots), and bins the decisions by the distance from the bot to the nearest live COM
bullet. Per bin: each policy's P(back) (holding away from the COM) and P(D), and what the bot that
played the capture actually did on the next 5 ticks -- for the capture's own policy those two must
agree, which checks that this rebuild is the live observation.

Also, per bin, the ablations of scripts/archive/blocking_and_defense_analysis/proj_sensitivity: KL when the COM's bullets are blanked,
and when they are moved across the screen (dx and dy). The extra block is rebuilt from the changed
bullets for every ablation: a threat-input policy (rl/threat.py) reads bullet arrival times there,
and a block built from the originals would still report the bullet that was moved.

Asked 2026-10-07: in human replays the policy's blocking follows bullet distance like a human's,
yet in the COM's storms the bot "doesn't react to projectiles at all".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import kl_divergence

from sokubot.data.state import CH, PROJ_FEATURES, RowParser
from sokubot.rl.extra import extra_torch
from sokubot.rl.policy_io import load_agent

PF = {f: i for i, f in enumerate(PROJ_FEATURES)}
BUTTONS = ("up", "down", "left", "right", "a", "b", "c", "d", "change", "spell")
EDGES = [0.0, 0.1, 0.2, 0.4, 0.8, 9.0]
TICKS, H, SLOTS = 5, 8, 8


def load(capture: Path, opp: int):
    lines = capture.read_text().splitlines()
    rp = RowParser(lines[0])
    head = lines[0].split(",")
    col = {c: i for i, c in enumerate(head)}
    rows = [ln.split(",") for ln in lines[1:]]
    states, projs, hands = [], [], []
    for ln in lines[1:]:
        s, p, h = rp.parse_full(ln)
        states.append(s), projs.append(p[:, :SLOTS]), hands.append(h)
    S, P, Hh = np.stack(states), np.stack(projs), np.stack(hands)
    num = lambda c: np.array([float(r[col[c]]) for r in rows])
    bf, hp1, hp2 = num("battle_frame"), num("p1_hp"), num("p2_hp")
    btn = np.stack([num(f"p1_{b}") for b in BUTTONS], 1)
    # Decisions on the BC bank's grid: each round's rows a, a+5, ... up to the first KO.
    starts = [0] + list(np.flatnonzero(bf[1:] < bf[:-1]) + 1)
    ends = starts[1:] + [len(rows)]
    dec, win = [], []
    for a, b in zip(starts, ends):
        dead = np.flatnonzero((hp1[a:b] <= 0) | (hp2[a:b] <= 0))
        stop = a + int(dead[0]) if len(dead) else b
        f = list(range(a, stop - TICKS, TICKS))
        for k, r in enumerate(f):
            w = f[max(0, k - H + 1):k + 1]
            win.append([w[0]] * (H - len(w)) + w)
            dec.append(r)
    dec, win = np.array(dec), np.array(win)
    chunk = np.stack([btn[dec + 1 + k] for k in range(TICKS)], 1)          # [D, 5, 10]
    return S, P, Hh, dec, win, chunk


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--opp", type=int, default=7)
    ap.add_argument("--policy", action="append", required=True)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    S, P, Hh, dec, win, chunk = load(a.capture, a.opp)
    D = len(dec)
    Sw = torch.from_numpy(S[win]).float()                                  # [D, H, 2, C]
    Pw = torch.from_numpy(P[win]).float()                                  # [D, H, 2, K, F]
    Hw = torch.from_numpy(Hh[win]).float().reshape(D * H, 2, -1)
    side = torch.zeros(D, dtype=torch.long)
    chars = torch.tensor([[16, a.opp]] * (D * H))

    def observe(obs, pv: torch.Tensor) -> torch.Tensor:
        """The observation for bullets `pv`, its extra block built from those same bullets."""
        x = None
        if obs.n_extra:
            x = extra_torch(obs.spec, Hw, chars, torch.zeros(D * H, dtype=torch.long),
                            Sw.reshape(D * H, *Sw.shape[2:]),
                            pv.reshape(D * H, *pv.shape[2:])).view(D, H, -1)
        return obs(Sw, pv, side, x)
    po = Pw[:, -1, 1]                                                      # the COM's objects
    live = (po[..., PF["present"]] > 0) & (po[..., PF["hb"]] > 0)
    dist = torch.sqrt(po[..., PF["dx"]] ** 2 + po[..., PF["dy"]] ** 2)
    dist = torch.where(live, dist, torch.full_like(dist, 99.0)).min(-1).values
    n_hb = torch.from_numpy(S[dec, 1, CH["proj_hb"]] * 10).round()
    bins = {"none": dist >= 99.0}
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        bins[f"{lo:.1f}-{hi:.1f}"] = (dist >= lo) & (dist < hi)
    dx = Sw[:, -1, 0, CH["dx"]]
    act = torch.from_numpy(chunk).float()
    real_back = torch.where(dx[:, None] > 0, act[..., 2], act[..., 3]).mean(-1)
    real_dash = act[..., 7].mean(-1)
    out = {"decisions": D, "storm_share": float((n_hb > 8).float().mean()), "bins": {}}
    print(f"{a.capture}: {D} decisions | COM has > 8 live bullets on {100 * out['storm_share']:.0f}% "
          f"of them | live COM bullet present on {100 * float((dist < 99).float().mean()):.0f}%")
    print(f"{'nearest live COM bullet':26s} " + "  ".join(f"{b:>10s}" for b in bins))
    print(f"{'decisions':26s} " + "  ".join(f"{int(m.sum()):>10,}" for m in bins.values()))
    print(f"{'played  back':26s} " + "  ".join(f"{float(real_back[m].mean()):>10.3f}" for m in bins.values()))
    print(f"{'played  D':26s} " + "  ".join(f"{float(real_dash[m].mean()):>10.3f}" for m in bins.values()))
    for spec in a.policy:
        name, path = spec.split("=", 1)
        pol, obs, *_ = load_agent(Path(path).expanduser())
        with torch.no_grad():
            z = observe(obs, Pw)
            d0 = pol.distributions(z, side)
            lr = d0[0].probs
            back = torch.where(dx > 0, lr[..., 1].mean(-1), lr[..., 2].mean(-1))
            dash = d0[2].probs[..., 3].mean(-1)
            P_no = Pw.clone()
            P_no[:, :, 1] = 0.0
            P_far = Pw.clone()
            q = P_far[:, :, 1]
            lv = q[..., PF["present"]] > 0
            for f in ("dx", "dy"):
                q[..., PF[f]] = torch.where(lv, torch.where(q[..., PF[f]] >= 0, 0.9, -0.9),
                                            q[..., PF[f]])
            P_far[:, :, 1] = q
            kls = {}
            for vn, pv in (("no_bullets", P_no), ("far_xy", P_far)):
                dv = pol.distributions(observe(obs, pv), side)
                kls[vn] = sum(kl_divergence(p, r).flatten(1).sum(-1) for p, r in zip(d0, dv))
        print(f"{name + '  back':26s} " + "  ".join(f"{float(back[m].mean()):>10.3f}" for m in bins.values()))
        print(f"{name + '  D':26s} " + "  ".join(f"{float(dash[m].mean()):>10.3f}" for m in bins.values()))
        for vn, kl in kls.items():
            print(f"{name + '  KL ' + vn:26s} " + "  ".join(
                f"{float(kl[m].mean()) if m.any() else float('nan'):>10.3f}" for m in bins.values()))
        out["bins"][name] = {b: {"n": int(m.sum()), "back": float(back[m].mean()),
                                 "dash": float(dash[m].mean()),
                                 **{f"kl_{vn}": float(kl[m].mean()) for vn, kl in kls.items()}}
                             for b, m in bins.items() if m.any()}
    out["played"] = {b: {"back": float(real_back[m].mean()), "dash": float(real_dash[m].mean())}
                     for b, m in bins.items() if m.any()}
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
