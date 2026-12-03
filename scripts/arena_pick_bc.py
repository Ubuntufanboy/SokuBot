"""For each non-Cirno character, keep whichever BC arm (scratch / warm, plus any extra *-warm* arm) has the
lower held-out NLL on the SAME held-out games, as <out>/<name>.pt + <name>.rates.json, and print the table.

    python -m scripts.arena_pick_bc --bc ~/sokubot-runs/arena/bc
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from sokubot.arena import roster


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bc", type=Path, required=True)
    a = ap.parse_args(argv)
    out = a.bc / "best"
    out.mkdir(exist_ok=True)
    table, missing = {}, []
    for c, name in enumerate(roster.NAMES):
        if c == roster.CIRNO:
            continue
        arms = {}
        for p in sorted(a.bc.glob(f"{name}-*.pt")):
            ck = torch.load(p, map_location="cpu", weights_only=False)
            arm = p.stem[len(name) + 1:]
            arms[arm] = (ck["bc"]["val"]["nll"], ck["bc"]["step"], set(ck["bc"]["val_replays"]), p, ck)
        if not {"scratch", "warm"} <= set(arms):
            missing.append(f"{name} (has {sorted(arms)})")
            continue
        held = {frozenset(v[2]) for v in arms.values()}
        if len(held) != 1:
            raise SystemExit(f"{name}: the arms held out different games, their NLLs do not compare")
        best = min(arms, key=lambda k: arms[k][0])
        nll, step, _, path, ck = arms[best]
        shutil.copy2(path, out / f"{name}.pt")
        (out / f"{name}.rates.json").write_text(json.dumps(ck["button_rates"]))
        table[name] = {"arm": best, "nll": nll, "step": step, "prior_nll": ck["bc"]["prior_val"]["nll"],
                       "all": {k: round(v[0], 3) for k, v in arms.items()}}
        print(f"{name:10s} -> {best:12s} step {step:5d} | " + "  ".join(f"{k} {v[0]:.3f}" for k, v in sorted(arms.items())))
    (out / "table.json").write_text(json.dumps(table, indent=1))
    if missing:
        print("MISSING an arm: " + ", ".join(missing))
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
