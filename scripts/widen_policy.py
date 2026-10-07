"""Give a state policy more per-step inputs without changing what it does.

    python -m scripts.widen_policy --init ~/sokubot-runs/vscom-arms/init-s0.pt \
        --out ~/sokubot-runs/vscom-arms/init-hand-s0.pt                        # + matchup-v1
    python -m scripts.widen_policy --init ~/sokubot-runs/bc/bc-cirno-s0.pt \
        --out ~/sokubot-runs/bc/bc-cirno-s0-threat-init.pt --spec matchup-v1+threat-v1
    python -m scripts.widen_policy --learner --init ~/sokubot-runs/vscom-bcppo-s0/latest.pt \
        --out ~/sokubot-runs/vscom-bcppo-s0/latest-threat.pt \
        --init-out ~/sokubot-runs/vscom-bcppo-s0/init-threat.pt --spec matchup-v1+threat-v1

The observation's extra block (`sokubot/rl/extra.py`) grows to the new spec's width: from nothing
to the matchup + card-hand block (`rl/matchup.py`), or from that block to it plus the bullet threat
features (`rl/threat.py`). New columns are appended at the end of every history step, which is
where `StateObs` puts the extra block, so a spec may only EXTEND the one it replaces. The policy's
first layer grows by the matching input columns, initialised to ZERO, so the widened policy
computes exactly the old function whatever the new inputs say: same start, same KL reference, and
anything it learns from the new inputs is learned in training. Everything else is copied unchanged.

`--learner` widens a vs-COM learner checkpoint (train_vscom_ppo's latest.pt) for `--continue-from`:
the policy, the frozen BC reference and the critic the same way (zero columns: same actions, same
KL, same values), the two Adam optimisers' moments to match, and the run's `init` -- which decides
the observation the learner and its actors build -- replaced by a widened copy (`--init-out`). The
new columns' first moment starts at 0 and their second at the mean of their row's old columns:
Adam's step count is in the thousands, so bias correction is ~1, and a zero second moment would
make their first steps ~3x the size of everyone else's.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch

from sokubot.rl.extra import DEFAULT, extra_dim
from sokubot.rl.policy import SokuPolicy
from sokubot.rl.policy_io import load_agent
from sokubot.rl.state_arena import StateObs
from sokubot.rl.state_critic import StateCritic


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


def pad_steps(w: torch.Tensor, history: int, old: int, new: int,
              fill: torch.Tensor | None = None) -> torch.Tensor:
    """[rows, history * old] step-major -> [rows, history * new]: each step's `new - old` appended
    columns are 0, or `fill` [rows] broadcast."""
    rows = w.shape[0]
    if w.shape[1] != history * old:
        raise ValueError(f"{tuple(w.shape)} is not [rows, {history} x {old}]")
    grown = torch.zeros(rows, history, new, dtype=w.dtype)
    if fill is not None:
        grown[:, :, old:] = fill.to(w.dtype)[:, None, None]
    grown[:, :, :old] = w.view(rows, history, old)
    return grown.view(rows, -1)


def widen_adam(state: dict, module: torch.nn.Module, name: str, history: int, old: int,
               new: int) -> dict:
    """An optimiser state_dict over `module.parameters()` with parameter `name` widened."""
    names = [n for n, _ in module.named_parameters()]
    groups = [i for g in state["param_groups"] for i in g["params"]]
    if len(groups) != len(names):
        raise ValueError(f"optimiser holds {len(groups)} parameters, the module {len(names)}")
    out = copy.deepcopy(state)
    st = out["state"].get(groups[names.index(name)])
    if st is None:
        return out                                            # never stepped: nothing to grow
    st["exp_avg"] = pad_steps(st["exp_avg"], history, old, new)
    v = st["exp_avg_sq"]
    st["exp_avg_sq"] = pad_steps(v, history, old, new, fill=v.mean(1))
    if st.get("max_exp_avg_sq") is not None:
        st["max_exp_avg_sq"] = pad_steps(st["max_exp_avg_sq"], history, old, new,
                                         fill=st["max_exp_avg_sq"].mean(1))
    return out


def widen_learner(ck: dict, spec: str, init_out: Path) -> dict:
    """A train_vscom_ppo latest.pt -> the same run at `spec` (see the module docstring); writes the
    widened init to `init_out`."""
    pol0, obs0, H, ticks, slots, init_ck = load_agent(Path(ck["init"]).expanduser(), "cpu")
    wide_init, wide_obs = widen(pol0, obs0, spec)
    init_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**init_ck, "policy": wide_init.state_dict(), "obs": wide_obs.state_dict(),
                "obs_extra": wide_obs.n_extra, "obs_spec": wide_obs.spec,
                "widened_from": str(ck["init"])}, init_out)
    old, new = obs0.dim, wide_obs.dim
    out = dict(ck)
    for key in ("policy", "reference"):
        sd = dict(ck[key])
        sd["trunk.0.weight"] = pad_steps(sd["trunk.0.weight"], H, old, new)
        out[key] = sd
    csd = dict(ck["critic"])
    csd["net.0.weight"] = pad_steps(csd["net.0.weight"], H, old, new)
    out["critic"] = csd
    out["opt"] = widen_adam(ck["opt"], SokuPolicy(old, H, ticks), "trunk.0.weight", H, old, new)
    out["critic_opt"] = widen_adam(ck["critic_opt"], StateCritic(old, H), "net.0.weight", H,
                                   old, new)
    out["init"] = str(init_out)
    out["widened_from"] = {"init": str(ck["init"]), "spec": spec}
    # Everything must load at the new width, moments included: Optimizer.load_state_dict does not
    # check shapes, and a mismatch would surface only at the first update, on a running cluster.
    pol, critic = SokuPolicy(new, H, ticks), StateCritic(new, H)
    for module, key, okey in ((pol, "policy", "opt"), (pol, "reference", None),
                              (critic, "critic", "critic_opt")):
        module.load_state_dict(out[key])
        if okey is None:
            continue
        params = list(module.parameters())
        for i, st in out[okey]["state"].items():
            for m in ("exp_avg", "exp_avg_sq"):
                if st[m].shape != params[i].shape:
                    raise AssertionError(f"{okey} state {i} {m}: {tuple(st[m].shape)} for a "
                                         f"parameter of {tuple(params[i].shape)}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--spec", default=DEFAULT, help="the observation spec to widen to")
    ap.add_argument("--learner", action="store_true",
                    help="--init is a vs-COM learner checkpoint (latest.pt), for --continue-from")
    ap.add_argument("--init-out", type=Path, help="with --learner: where the widened init goes")
    a = ap.parse_args(argv)
    if a.learner:
        if a.init_out is None:
            ap.error("--learner needs --init-out")
        ck = torch.load(a.init.expanduser(), map_location="cpu", weights_only=False)
        out = widen_learner(ck, a.spec, a.init_out.expanduser())
        a.out.expanduser().parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, a.out.expanduser())
        print(f"{a.init} -> {a.out} at {a.spec}: policy, reference, critic and both optimisers "
              f"widened; init {ck['init']} -> {a.init_out}; {ck['decisions']:,} decisions, "
              f"version {ck['version']}")
        return 0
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
