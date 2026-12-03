"""Does the policy react to the bullets it is shown? An ablation test on real game moments.

    python -m scripts.archive.blocking_and_defense_analysis.proj_sensitivity --bank /scratch/$USER/bc-bank \
        --policy bc-s0=~/sokubot-runs/bc/bc-cirno-s0.pt --policy ppo-s0=... [--n 3000]

Moments come from the BC bank (human replays, Cirno's side), exactly as the BC trainer builds them
(8-step windows, matchup + hand block):
    threat  the opponent has a live-hitbox object within 0.2 stage widths, closing on Cirno
    calm    the opponent owns no objects at all
For each policy, the analytic KL between its action distribution (5 ticks of direction categoricals
and button Bernoullis) on the real observation and on an ablated one:
    no_incoming     the opponent's projectile block set to "no objects" over the whole window
    no_own          Cirno's own projectile block set to "no objects" (a control)
    swap_opp_state  the opponent's state channels taken from another random moment (a yardstick:
                    a large change in something the policy certainly uses)
and the behaviour that answers the expert's "never blocks, always grazes": P(holding back, away from
the opponent) and P(dash button D), on threat vs calm moments -- next to what the human players did
in those very moments.

Asked 2026-10-07: the bot "doesn't seem to react to projectiles at all". If blanking the incoming
bullets barely moves the policy, it ignores them (learned); if it moves the policy a lot, the
policy sees them and chooses to play through them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import kl_divergence

from sokubot.data.state import CH, PROJ_FEATURES
from sokubot.rl.extra import extra_torch
from sokubot.rl.policy import IDX_LEFT, IDX_RIGHT
from sokubot.rl.policy_io import load_agent

PF = {f: i for i, f in enumerate(PROJ_FEATURES)}
IDX_D = 7          # the ten-wide block: up, down, left, right, A, B, C, D, change, spell


def windows(i: np.ndarray, r0: np.ndarray, H: int) -> np.ndarray:
    ii = i[:, None] - (H - 1) + np.arange(H)[None, :]
    return np.maximum(ii, r0[i][:, None])


def pick(P, S, side, rng, n_scan: int, n: int):
    """Random decisions -> (threat indices, calm indices), judged at the decision's own step."""
    N = len(side)
    cand = np.sort(rng.choice(N, size=min(n_scan, N), replace=False))
    p = np.asarray(P[cand], dtype=np.float32)                      # [m, 2, K, F]
    opp = 1 - side[cand]
    po = p[np.arange(len(cand)), opp]                             # [m, K, F] the opponent's objects
    close = ((po[..., PF["present"]] > 0) & (po[..., PF["hb"]] > 0) & (po[..., PF["closing"]] > 0)
             & (np.abs(po[..., PF["dx"]]) < 0.2) & (np.abs(po[..., PF["dy"]]) < 0.2)).any(-1)
    s = np.asarray(S[cand][np.arange(len(cand)), opp], dtype=np.float32)
    calm = s[:, CH["proj_n"]] == 0
    t, c = cand[close], cand[calm]
    return (rng.choice(t, size=min(n, len(t)), replace=False),
            rng.choice(c, size=min(n, len(c)), replace=False))


def gather(bank, idx, H):
    ii = windows(idx, bank["R0"], H)
    S = torch.from_numpy(np.asarray(bank["S"][ii.ravel()], dtype=np.float32)).view(*ii.shape, 2, -1)
    P = torch.from_numpy(np.asarray(bank["P"][ii.ravel()], dtype=np.float32)).view(
        *ii.shape, *bank["P"].shape[1:])
    Hh = torch.from_numpy(np.asarray(bank["H"][ii.ravel()], dtype=np.float32))
    side = torch.from_numpy(bank["side"][idx])
    chars = torch.from_numpy(bank["chars"][idx])
    A = torch.from_numpy(np.asarray(bank["A"][idx], dtype=np.float32))
    return S, P, Hh, side, chars, A


def obs_of(obs, S, P, Hh, side, chars):
    """The policy's observation of windows S [B,H,2,C], P [B,H,2,K,F]. The extra block is built from
    THESE arrays, so an ablation that moves or removes bullets reaches the threat inputs too."""
    B, Hn = S.shape[:2]
    extra = None
    if obs.n_extra:
        extra = extra_torch(obs.spec, Hh.view(B * Hn, 2, -1), chars.repeat_interleave(Hn, 0),
                            side.repeat_interleave(Hn, 0), S.reshape(B * Hn, *S.shape[2:]),
                            P.reshape(B * Hn, *P.shape[2:])).view(B, Hn, -1)
    return obs(S, P, side, extra)


def back_prob(lr_probs, S, side):
    """P(holding the direction away from the opponent), averaged over the chunk's ticks."""
    B = S.shape[0]
    dx = S[torch.arange(B), -1, side, CH["dx"]]                   # them - me, latest step
    away_left = (dx > 0).float()                                  # opponent to the right: back = left
    return (lr_probs[..., 1].mean(-1) * away_left + lr_probs[..., 2].mean(-1) * (1 - away_left))


def human_rates(A, S, side):
    B = S.shape[0]
    dx = S[torch.arange(B), -1, side, CH["dx"]]
    back = torch.where(dx[:, None] > 0, A[..., IDX_LEFT], A[..., IDX_RIGHT]).mean(-1)
    return float(back.mean()), float(A[..., IDX_D].mean())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--policy", action="append", required=True, help="name=path, repeatable")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--scan", type=int, default=600_000)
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
    t_idx, c_idx = pick(bank["P"], bank["S"], bank["side"], rng, a.scan, a.n)
    print(f"moments: {len(t_idx)} threat, {len(c_idx)} calm (from {a.scan:,} scanned)", flush=True)

    out = {"threat_n": len(t_idx), "calm_n": len(c_idx), "policies": {}}
    sets = {}
    for name, idx in (("threat", t_idx), ("calm", c_idx)):
        S, P, Hh, side, chars, A = gather(bank, idx, 8)
        sets[name] = (S, P, Hh, side, chars)
        hb, hd = human_rates(A, S, side)
        out[f"human_{name}"] = {"back": hb, "dash": hd}
        print(f"humans  {name:6s}: P(back) {hb:.3f}  P(D) {hd:.3f}", flush=True)

    for spec in a.policy:
        name, path = spec.split("=", 1)
        pol, obs, H, ticks, slots, _ = load_agent(Path(path).expanduser())
        res = {}
        with torch.no_grad():
            for set_name, (S, P, Hh, side, chars) in sets.items():
                B = S.shape[0]
                z = obs_of(obs, S, P, Hh, side, chars)
                d0 = pol.distributions(z, side)
                back = float(back_prob(d0[0].probs, S, side).mean())
                dash = float(d0[2].probs[..., IDX_D - 4].mean())        # Bernoullis start at A
                res[set_name] = {"back": back, "dash": dash}
                if set_name != "threat":
                    continue
                opp = (1 - side).view(B, 1, 1, 1, 1).expand(B, P.shape[1], 1, *P.shape[3:])
                me = side.view(B, 1, 1, 1, 1).expand(B, P.shape[1], 1, *P.shape[3:])
                variants = {}
                P_no_in = P.clone()
                P_no_in.scatter_(2, opp, 0.0)
                variants["no_incoming"] = (S, P_no_in)
                # The opponent's state also carries its object COUNTS (proj_n, proj_hb): blank those
                # too, or the policy still knows bullets exist without seeing where.
                S_nc = S.clone()
                for ch in ("proj_n", "proj_hb"):
                    S_nc[torch.arange(B), :, 1 - side, CH[ch]] = 0.0
                variants["no_incoming_all"] = (S_nc, P_no_in)
                # Same bullets, same count, but far away (0.9 stage widths, keeping the side they
                # are on): does the policy care WHERE they are?
                P_far = P.clone()
                po = P_far[torch.arange(B), :, 1 - side]                 # [B, H, K, F]
                live = po[..., PF["present"]] > 0
                po[..., PF["dx"]] = torch.where(live, torch.sign(po[..., PF["dx"]]).clamp(min=0) * 2 - 1,
                                                po[..., PF["dx"]]) * torch.where(live, 0.9, 1.0)
                P_far[torch.arange(B), :, 1 - side] = po
                variants["far_incoming"] = (S, P_far)
                P_no_own = P.clone()
                P_no_own.scatter_(2, me, 0.0)
                variants["no_own"] = (S, P_no_own)
                perm = torch.from_numpy(rng.permutation(B))
                S_sw = S.clone()
                o_idx = (1 - side)
                S_sw[torch.arange(B), :, o_idx] = S[perm][torch.arange(B), :, o_idx[perm]]
                variants["swap_opp_state"] = (S_sw, P)
                for vn, (Sv, Pv) in variants.items():
                    zv = obs_of(obs, Sv, Pv, Hh, side, chars)
                    dv = pol.distributions(zv, side)
                    kl = sum(kl_divergence(p, q).flatten(1).sum(-1) for p, q in zip(d0, dv))
                    vb = float(back_prob(dv[0].probs, Sv, side).mean())
                    vd = float(dv[2].probs[..., IDX_D - 4].mean())
                    res[vn] = {"kl_mean": float(kl.mean()), "kl_median": float(kl.median()),
                               "back": vb, "dash": vd}
        out["policies"][name] = res
        t = res["threat"]
        print(f"{name:10s} threat back {t['back']:.3f} D {t['dash']:.3f} | calm back "
              f"{res['calm']['back']:.3f} D {res['calm']['dash']:.3f} | " + " | ".join(
                  f"{v} KL {res[v]['kl_mean']:.3f} back {res[v]['back']:.3f}"
                  for v in ("no_incoming", "no_incoming_all", "far_incoming", "no_own",
                            "swap_opp_state")), flush=True)
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
