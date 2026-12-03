"""Held-out surrogate improvement of trained policies, on fresh batches from the START policy.

    python -m scripts.heldout_surrogate --heldout DIR_A DIR_B --policy k4-b0064=out/policy_b0064.pt ... [--json OUT]

The held-out batches are `--diag-save` shards of a FROZEN collection of the policy every arm started
from (so their `logp_old` is exactly the start policy's, and their stored advantages are its critic's).
For a trained policy pi' the first-order gain in expected advantage on that data is

    dL = mean_rows( (pi'(a|s) / pi_start(a|s) - 1) * adv )          (importance-weighted, per-row temperature
                                                                      as in training)

with a standard error over batches. It needs no games and no critic of pi'; it is valid while pi' stays
close to the start (the report prints the KL and the effective sample size of the ratios so a large
KL is visible), and it measures exactly what PPO optimises. `dL_ppo` uses PPO's clipped surrogate
(clip 0.2) instead. All gains are in units of normalised advantage (the stored per-batch z-score).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sokubot.rl.policy import SokuPolicy


@torch.no_grad()
def score(policy: SokuPolicy, sh: dict, chunk: int = 4096, clip: float = 0.2) -> dict:
    n = len(sh["adv"])
    lr_all = np.empty(n, np.float64)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        obs = torch.from_numpy(sh["obs"][s:e].astype(np.float32))
        act = torch.from_numpy(sh["act"][s:e].astype(np.float32))
        side = torch.zeros(e - s, dtype=torch.long)
        if "temp" in sh:
            policy.temperature = torch.from_numpy(sh["temp"][s:e])[:, None, None]
            policy.temperature_btn = torch.from_numpy(sh["temp_btn"][s:e])[:, None, None]
        try:
            lp, _ = policy.log_prob_of(obs, side, act)
        finally:
            policy.temperature, policy.temperature_btn = 1.0, None
        lr_all[s:e] = (lp.numpy().astype(np.float64) - sh["logp_old"][s:e].astype(np.float64))
    lr_all = np.clip(lr_all, -5, 5)
    ratio = np.exp(lr_all)
    adv = sh["adv"].astype(np.float64)
    ppo = np.minimum(ratio * adv, np.clip(ratio, 1 - clip, 1 + clip) * adv) - adv
    return {"dL": float(((ratio - 1) * adv).mean()), "dL_ppo": float(ppo.mean()),
            "kl": float((ratio - 1 - lr_all).mean()), "ess": float(ratio.sum() ** 2 / (ratio ** 2).sum() / n),
            "abs_log_ratio": float(np.abs(lr_all).mean())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--heldout", type=Path, nargs="+", required=True)
    ap.add_argument("--policy", action="append", required=True, help="LABEL=PATH (a state dict under 'policy')")
    ap.add_argument("--limit", type=int, default=0, help="held-out batches to use (0: all)")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    paths = [p for d in a.heldout for p in sorted(d.glob("batch_*.npz"))]
    if a.limit:
        paths = paths[:a.limit]
    z0 = np.load(paths[0])
    n, H, dim = z0["obs"].shape
    ticks = z0["act"].shape[1]
    pols = {}
    for spec in a.policy:
        lab, _, path = spec.partition("=")
        pol = SokuPolicy(dim, H, ticks)
        pol.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["policy"])
        pols[lab] = pol.eval()
    res = {lab: [] for lab in pols}
    for i, p in enumerate(paths):
        z = np.load(p)
        sh = {k: z[k] for k in ("obs", "act", "adv", "logp_old", "temp", "temp_btn") if k in z.files}
        for lab, pol in pols.items():
            res[lab].append(score(pol, sh))
        print(f"held-out batch {i + 1}/{len(paths)}", flush=True)
    out = {}
    print(f"\n{len(paths)} held-out batches of {n} rows; gains in normalised-advantage units (x1e3)")
    print(f"{'policy':20s} {'dL x1e3':>16s} {'dL_ppo x1e3':>16s} {'KL':>8s} {'ESS':>6s} {'dL / KL':>9s}")
    for lab, rows in res.items():
        m = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        se = lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")     # noqa: E731
        out[lab] = {k: {"mean": float(v.mean()), "se": float(se(v))} for k, v in m.items()}
        print(f"{lab:20s} {1e3 * m['dL'].mean():8.3f} ±{1e3 * se(m['dL']):5.3f} {1e3 * m['dL_ppo'].mean():8.3f} ±{1e3 * se(m['dL_ppo']):5.3f} "
              f"{m['kl'].mean():8.4f} {m['ess'].mean():6.3f} {1e3 * m['dL'].mean() / max(m['kl'].mean(), 1e-9):9.2f}")
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
