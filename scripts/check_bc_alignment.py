"""The BC bank's observations ARE the live actor's: replay a capture's rows through the live path.

    python -m scripts.check_bc_alignment --bank /scratch/ajt270/bc-bank-pilot \
        --captures /scratch/ajt270/statecap-soku --replays 3

For each checked replay: every row is parsed by the live `RowParser` into a `Tick`, and the bank's
decision rows are pushed, round by round, through `real_ppo.Window` and `vscom_actor.observe` --
exactly what an actor does in a game. The result must equal `train_bc_state.bc_obs` on the bank for
the same decisions (to float16 rounding, which is how the bank stores state). Checked for every
observation spec (rl/extra.py): the threat inputs are computed from the window's own states and
bullets, so their round-start padding must match too.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from scripts.build_bc_bank import SLOTS
from scripts.train_bc_state import HISTORY, bc_obs
from sokubot.data.state import RowParser
from sokubot.env.vscom import Tick
from sokubot.rl.extra import DEFAULT, THREAT, extra_dim
from sokubot.rl.real_ppo import Window
from sokubot.rl.state_arena import StateObs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--captures", type=Path, required=True)
    ap.add_argument("--replays", type=int, default=3)
    a = ap.parse_args(argv)
    reps = json.loads((a.bank / "replays.json").read_text())
    B = {k: np.load(a.bank / f"{k}.npy") for k in ("S", "P", "H", "A", "R0", "ROW")}
    bank = {k: torch.from_numpy(B[k]) for k in ("S", "P", "H", "A")}
    bank["R0"] = torch.from_numpy(B["R0"]).long()
    rid = np.concatenate([np.full(r["decisions"], j) for j, r in enumerate(reps)])
    bank["side"] = torch.tensor([reps[j]["side"] for j in rid])
    bank["chars"] = torch.tensor([reps[j]["chars"] for j in rid])
    C = B["S"].shape[-1]
    worst = 0.0
    for spec in (DEFAULT, THREAT):
        obs = StateObs(np.zeros(C, np.float32), np.ones(C, np.float32), np.zeros(7, np.float32),
                       np.ones(7, np.float32), SLOTS, clip=1e9, n_extra=extra_dim(spec), spec=spec)
        worst = max(worst, check(obs, a, reps, B, bank))
    print("ALIGNED" if worst < 1e-3 else "MISMATCH", f"(worst {worst:.2e})")
    return 0 if worst < 1e-3 else 1


def check(obs: StateObs, a, reps, B, bank) -> float:
    worst = 0.0
    for r in reps[:a.replays]:
        path = next(a.captures.glob(f"w*/{r['dir']}/inputs.csv.gz"))
        with gzip.open(path, "rt") as fh:
            header = fh.readline()
            parser = RowParser(header)
            lines = fh.read().splitlines()
        i0, d = r["offset"], r["decisions"]
        rows, r0 = B["ROW"][i0:i0 + d], B["R0"][i0:i0 + d]
        side = r["side"]
        win = Window(HISTORY, SLOTS, spec=obs.spec)
        live = []
        for k in range(d):
            if k == 0 or r0[k] != r0[k - 1]:
                win.reset()
            st, pr, hand = parser.parse_full(lines[rows[k]])
            st = st.astype(np.float16).astype(np.float32)          # the bank's storage precision
            pr = pr.astype(np.float16).astype(np.float32)
            t = Tick(2, 0, (0, 0), np.zeros((2, 5), np.uint16), st, pr, (1, 1),
                     tuple(r["chars"]), hand)
            # The live actor is always P1; a P2-side replay is checked with the bank's own side.
            s_win, p_win = win.push(t)
            x = torch.from_numpy(win.features(side))[None]
            sd = torch.tensor([side])
            with torch.no_grad():
                live.append(obs(torch.from_numpy(s_win)[None], torch.from_numpy(p_win)[None], sd, x)[0])
        live = torch.stack(live)
        with torch.no_grad():
            mine, _ = bc_obs(obs, bank, torch.arange(i0, i0 + d), HISTORY)
        err = float((live - mine).abs().max())
        worst = max(worst, err)
        print(f"{obs.spec} {r['dir']}: {d} decisions, side {side}, max |live - bank| = {err:.2e}")
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
