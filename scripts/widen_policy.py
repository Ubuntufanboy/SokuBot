"""Give a state policy the matchup + card-hand inputs without changing what it does.

    python -m scripts.widen_policy --init ~/sokubot-runs/vscom-arms/init-s0.pt \
        --out ~/sokubot-runs/vscom-arms/init-hand-s0.pt

The observation grows by `matchup.N_EXTRA` columns per history step (who is playing whom, and both
card hands; `sokubot/rl/matchup.py`). The policy's first layer grows by the matching input columns,
initialised to ZERO, so the widened policy computes exactly the old function whatever the new
inputs say: same start, same KL reference, and anything it learns from the new inputs is learned in
training. Everything else is copied unchanged.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from sokubot.rl.matchup import N_EXTRA, SPEC
from sokubot.rl.policy import SokuPolicy
from sokubot.rl.policy_io import load_agent
from sokubot.rl.state_arena import StateObs


def widen(pol: SokuPolicy, obs: StateObs, n_extra: int) -> tuple[SokuPolicy, StateObs]:
    if obs.n_extra:
        raise ValueError(f"this observation already has an extra block ({obs.n_extra})")
    wide_obs = StateObs(obs.s_mu, obs.s_sd, obs.p_mu, obs.p_sd, obs.slots, obs.clip,
                        n_extra=n_extra)
    wide = SokuPolicy(wide_obs.dim, pol.history, pol.ticks, logit_bound=pol.logit_bound)
    sd = pol.state_dict()
    w = sd["trunk.0.weight"]                               # [width, H * old_dim], step-major
    width, old = w.shape[0], obs.dim
    if w.shape[1] != pol.history * old:
        raise ValueError(f"first layer takes {w.shape[1]} inputs, expected {pol.history} x {old}")
    grown = torch.zeros(width, pol.history, wide_obs.dim, dtype=w.dtype)
    grown[:, :, :old] = w.view(width, pol.history, old)
    sd["trunk.0.weight"] = grown.view(width, -1)
    wide.load_state_dict(sd)
    wide.eval()
    return wide, wide_obs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    pol, obs, H, ticks, slots, ck = load_agent(a.init.expanduser(), "cpu")
    wide, wide_obs = widen(pol, obs, N_EXTRA)
    out = dict(ck)
    out.update(policy=wide.state_dict(), obs=wide_obs.state_dict(), obs_extra=N_EXTRA,
               obs_spec=SPEC, widened_from=str(a.init))
    a.out.expanduser().parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out.expanduser())
    print(f"{a.init} -> {a.out}: observation {obs.dim} -> {wide_obs.dim} per step "
          f"(+{N_EXTRA} {SPEC}), first layer {H * obs.dim} -> {H * wide_obs.dim} inputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
