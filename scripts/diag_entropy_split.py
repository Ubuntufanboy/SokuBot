"""Entropy of each policy on the SAME states, split by the player's own action class.

    python -m scripts.diag_entropy_split --sample DIR/sample.npz \
        --policy bc0=bc-cirno-s0.pt --policy ppos0=policy_v002442.pt --policy sp1-3M=sp1-3M.pt \
        [--max-states 8192] [--json OUT.json]

`sample.npz` is a --diag-out collection that logged the game's action ids (aid_me). Classes
(sokubot/rl/actclass.py): free (<50), stunned (50-199: hitstun, blockstun, knockdown, techs; inputs
do nothing), committed (200+: dashes, normals, skills in progress; only cancels respond). Decoders:
T=1 (plain sampling) and rated (T_dir 0.3, T_btn 0.6), which is the TEMPERED distribution the entropy
bonus is computed on during training. All figures are exact expectations (nothing is sampled).

The states are the collection run's (the final policy's own games), so the older policies are scored
off their own state distribution; the change in one policy across checkpoints, and the gap between
classes, are the comparisons that survive that.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.diag_entropy import DECODERS, head_probs, load_policy, metrics, policy_logits
from sokubot.rl.actclass import CLASSES, action_class

KEYS = ("H_total", "H_dir", "H_btn", "mode_lr", "mode_ud", "press_per_s", "dir_change_per_s")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--policy", action="append", required=True)
    ap.add_argument("--max-states", type=int, default=0)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    z = np.load(a.sample)
    obs, aid = z["obs"], z["aid_me"]
    if (aid < 0).all():
        raise SystemExit("this sample carries no action ids (aid_me): collect again with the new actors")
    if a.max_states and len(obs) > a.max_states:
        step = len(obs) // a.max_states
        obs, aid = obs[::step], aid[::step]
    cls = action_class(aid)
    N, H, dim = obs.shape
    x = torch.from_numpy(obs.astype(np.float32))
    groups = {"all": np.ones(N, bool), **{c: cls == i for i, c in enumerate(CLASSES)}}
    print(f"{N:,} states; class shares: " + ", ".join(f"{c} {100 * groups[c].mean():.1f}%" for c in CLASSES))
    res = {"n_states": N, "share": {c: float(groups[c].mean()) for c in CLASSES}, "policies": {}}
    for spec in a.policy:
        lab, pol, _ = load_policy(spec, H, dim, 5)
        lg = policy_logits(pol, x)
        res["policies"][lab] = {}
        for dec in ("T=1", "rated"):
            m = metrics(head_probs(lg, *DECODERS[dec]))
            res["policies"][lab][dec] = {g: {k: float(m[k][mask].mean()) for k in KEYS} for g, mask in groups.items()}
    labs = list(res["policies"])
    for dec in ("T=1", "rated"):
        print(f"\n== decoder {dec}: entropy per decision (nats), dir / btn, by the player's action class")
        print(f"{'policy':10s} " + " ".join(f"{g:>26s}" for g in groups))
        for lab in labs:
            d = res["policies"][lab][dec]
            print(f"{lab:10s} " + " ".join(f"{d[g]['H_total']:7.2f} ({d[g]['H_dir']:5.2f}/{d[g]['H_btn']:5.2f})  " for g in groups))
        print(f"-- change from the first policy ({labs[0]}) to each later one, nats; and the class's contribution "
              f"share x change (sums to the 'all' change)")
        for lab in labs[1:]:
            d, d0 = res["policies"][lab][dec], res["policies"][labs[0]][dec]
            chg = {g: d[g]["H_total"] - d0[g]["H_total"] for g in groups}
            print(f"{lab:10s} " + " ".join(f"{chg[g]:+7.2f} [{(groups[g].mean() * chg[g]) if g != 'all' else chg[g]:+6.2f}]      " for g in groups))
    print("\n== button presses per second (independent ticks) and input changes per second, rated decoder")
    for lab in labs:
        d = res["policies"][lab]["rated"]
        print(f"{lab:10s} " + " ".join(f"{d[g]['press_per_s']:5.1f} / {d[g]['dir_change_per_s']:5.1f}          " for g in groups))
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
