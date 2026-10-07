"""Give a state policy more per-step inputs without changing what it does.

    python -m scripts.widen_policy --init ~/sokubot-runs/vscom-arms/init-s0.pt \
        --out ~/sokubot-runs/vscom-arms/init-hand-s0.pt                        # + matchup-v1
    python -m scripts.widen_policy --init ~/sokubot-runs/bc/bc-cirno-s0.pt \
        --out ~/sokubot-runs/bc/bc-cirno-s0-threat-init.pt --spec matchup-v1+threat-v1

The observation's extra block (`sokubot/rl/extra.py`) grows to the new spec's width: from nothing
to the matchup + card-hand block (`rl/matchup.py`), or from that block to it plus the bullet threat
features (`rl/threat.py`). New columns are appended at the end of every history step, which is
where `StateObs` puts the extra block, so a spec may only EXTEND the one it replaces. The policy's
first layer grows by the matching input columns, initialised to ZERO, so the widened policy
computes exactly the old function whatever the new inputs say: same start, same KL reference, and
anything it learns from the new inputs is learned in training. Everything else is copied unchanged.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from sokubot.rl.extra import DEFAULT, extra_dim
from sokubot.rl.policy import SokuPolicy
from sokubot.rl.policy_io import load_agent
from sokubot.rl.state_arena import StateObs


def widen(pol: SokuPolicy, obs: StateObs, spec: str) -> tuple[SokuPolicy, StateObs]:
    """-> (policy, observation) for `spec`, computing the same function as (pol, obs)."""
    n_extra = extra_dim(spec)
    if obs.spec is not None and not spec.startswith(obs.spec):
        raise ValueError(f"spec {spec!r} does not extend this observation's {obs.spec!r}")
    if n_extra <= obs.n_extra:
        raise ValueError(f"spec {spec!r} is {n_extra} wide, not wider than the current "
                         f"{obs.n_extra}")
    wide_obs = StateObs(obs.s_mu, obs.s_sd, obs.p_mu, obs.p_sd, obs.slots, obs.clip,
                        n_extra=n_extra, spec=spec)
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
    ap.add_argument("--spec", default=DEFAULT, help="the observation spec to widen to")
    a = ap.parse_args(argv)
    pol, obs, H, ticks, slots, ck = load_agent(a.init.expanduser(), "cpu")
    wide, wide_obs = widen(pol, obs, a.spec)
    out = dict(ck)
    out.update(policy=wide.state_dict(), obs=wide_obs.state_dict(), obs_extra=wide_obs.n_extra,
               obs_spec=wide_obs.spec, widened_from=str(a.init))
    a.out.expanduser().parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out.expanduser())
    print(f"{a.init} -> {a.out}: observation {obs.dim} -> {wide_obs.dim} per step "
          f"({obs.spec} -> {wide_obs.spec}), first layer {H * obs.dim} -> {H * wide_obs.dim} inputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
