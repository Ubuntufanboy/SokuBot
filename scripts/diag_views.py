"""Measure gradient signal/noise on row SUBSETS of saved diagnostic batches.

    python -m scripts.diag_views --batches DIR_A DIR_B --ckpt sp1/latest.pt \
        --views all,free,stunned,committed --out views-act.npz [--limit K]

DIR_* are `--diag-save` directories of frozen-policy collection runs (one run each: pairs of batches
from different runs share no game slot, actor or pool draw). `--ckpt` is the checkpoint those runs
froze (policy + BC reference). Read the result with scripts/diag_views_report.py. Views: see
sokubot/rl/diag_views.py (make_views). One job = one list of views; the cross-view inner products
(shares, cosines to the full gradient) need the views in the SAME job, so always include `all`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from sokubot.rl.diag_views import measure
from sokubot.rl.policy import SokuPolicy
from sokubot.rl.ppo import PPOConfig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--batches", type=Path, nargs="+", required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--views", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--seg-len", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="batches per directory (0: all)")
    ap.add_argument("--kl-ref-coef", type=float, default=0.05)
    ap.add_argument("--ent-alpha", type=float, default=float(np.exp(-4.0)))
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--obs-from", type=Path, default=None,
                    help="a policy file carrying the observation statistics (needed for the threat views)")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    views = [v for v in a.views.split(",") if v]
    if "all" not in views:
        views.insert(0, "all")
    paths, tag_maps = [], {}
    for run, d in enumerate(a.batches):
        shards = sorted(d.glob("batch_*.npz"))
        if a.limit:
            shards = shards[:a.limit]
        if not shards:
            raise SystemExit(f"no batch_*.npz in {d}")
        paths += [(run, p) for p in shards]
        tag_maps[run] = json.loads((d / "meta.json").read_text()).get("tags", {}) if (d / "meta.json").exists() else {}
    z0 = np.load(paths[0][1])
    n, H, dim = z0["obs"].shape
    ticks = z0["act"].shape[1]
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    policy, reference = SokuPolicy(dim, H, ticks), SokuPolicy(dim, H, ticks)
    policy.load_state_dict(ck["policy"])
    reference.load_state_dict(ck["reference"])
    for p in reference.parameters():
        p.requires_grad_(False)
    cfg = PPOConfig(kl_ref_coef=a.kl_ref_coef)
    obs_stats = None
    if a.obs_from is not None:
        oc = torch.load(a.obs_from, map_location="cpu", weights_only=False)
        obs_stats = {k: oc["obs"][k].numpy() for k in ("s_mu", "s_sd", "p_mu", "p_sd")}
        obs_stats["slots"] = int(oc["slots"])
    t0 = time.time()
    print(f"{len(paths)} batches of {n} rows, views {views}, ckpt {a.ckpt.name}, "
          f"{torch.get_num_threads()} threads", flush=True)
    out = measure(paths, policy, reference, cfg, a.ent_alpha, views, a.seg_len, a.chunks, tag_maps,
                  log=lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True), obs_stats=obs_stats)
    out["tag_codes"] = np.asarray(json.dumps({str(i): v for i, v in tag_maps.items()}))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"wrote {a.out} in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
