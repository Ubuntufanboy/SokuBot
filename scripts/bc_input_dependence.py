"""How much does a BC policy depend on its matchup-v1 inputs (card hands, characters) on HELD-OUT human decisions?

    python -m scripts.bc_input_dependence --bank /scratch/$USER/bc-bank --policy ~/sokubot-runs/bc/bc-cirno-s0.pt \\
        --out dep.json [--samples 100000]

Teacher-forced, no game: for each ablation of rl/extra.ABLATIONS (plus `none`) the held-out NLL per decision, the
spell button's NLL, and where the card block matters most -- decisions where Cirno HAS a castable spell
(rl/matchup `castable`) -- the spell button's NLL, AUC and mean predicted press probability. The spell button is a rare
dimension (the pooled NLL hides it: 'rare-dimensions-hide-under-an-average'), and a card block can only help there.
`oppchar` names a different opponent character per decision (same across its history window).
If a model's NLL does not move when its inputs are scrambled, the data's signal is not being read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.train_bc_state import HISTORY, auc, window_index
from sokubot.rl import matchup
from sokubot.rl.extra import ABLATIONS, extra_torch
from sokubot.rl.policy import FREE_BUTTONS
from sokubot.rl.policy_io import load_agent

CASTABLE_COL = 3 + matchup.MAX_HAND * 5          # in the ego player's block: head(3), 5 slots x 5, castable


def ablate_torch(x: torch.Tensor, mode: str, wrong: torch.Tensor | None) -> torch.Tensor:
    """`rl/extra.ablate` on a torch block [N, N_EXTRA]; `wrong` [N] long names the lie for `oppchar`."""
    pd, nc = matchup.PLAYER_DIM, matchup.N_CHARS
    x = x.clone()
    if mode in ("hands", "myhand"):
        x[:, :pd] = 0
    if mode in ("hands", "ophand"):
        x[:, pd:2 * pd] = 0
    if mode == "chars":
        x[:, 2 * pd:2 * pd + 2 * nc] = 0
    if mode == "oppchar":
        x[:, 2 * pd + nc:2 * pd + 2 * nc] = 0
        x[torch.arange(len(x)), 2 * pd + nc + wrong] = 1
    return x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    torch.set_num_threads(4)

    pol, obs, H, _, _, ck = load_agent(a.policy.expanduser(), "cpu")
    if H != HISTORY or not obs.n_extra:
        raise SystemExit("needs a history-8 policy with a matchup-v1 block")
    held = set(ck["bc"]["val_replays"])
    reps = json.loads((a.bank / "replays.json").read_text())
    bank = {k: np.load(a.bank / f"{k}.npy", mmap_mode="r") for k in ("S", "P", "H", "A", "R0", "RID")}
    rid = np.asarray(bank["RID"])
    side_r = np.array([r["side"] for r in reps]); chars_r = np.array([r["chars"] for r in reps])
    val_r = np.array([r["id"] in held for r in reps])
    off = np.array([r["offset"] for r in reps]); cnt = np.array([r["decisions"] for r in reps])
    w = np.array([r["weight"] for r in reps], np.float64) * val_r
    rng = np.random.default_rng(a.seed)
    rr = rng.choice(len(reps), a.samples, p=w / w.sum())
    i_all = np.sort(off[rr] + (rng.random(a.samples) * cnt[rr]).astype(np.int64).clip(max=cnt[rr] - 1))
    R0 = np.asarray(bank["R0"]).astype(np.int64)
    wrong_all = None
    res = {m: {"lp": [], "spell_lp": [], "spell_castable_lp": [], "p_castable": [], "p_other": [], "pc": [], "yc": []}
           for m in ("none",) + ABLATIONS}
    pol.eval()
    with torch.no_grad():
        for k in range(0, len(i_all), 4096):
            i = i_all[k:k + 4096]
            B = len(i)
            ii = np.maximum(i[:, None] - (H - 1) + np.arange(H)[None, :], R0[i][:, None])
            flat = ii.reshape(-1)
            S = torch.from_numpy(np.array(bank["S"][flat])).float().reshape(B, H, *bank["S"].shape[1:])
            P = torch.from_numpy(np.array(bank["P"][flat])).float().reshape(B, H, *bank["P"].shape[1:])
            hand = torch.from_numpy(np.array(bank["H"][flat])).reshape(B * H, 2, -1)
            side = torch.from_numpy(side_r[rid[i]]); chars = torch.from_numpy(chars_r[rid[i]])
            act = torch.from_numpy(np.array(bank["A"][i])).float()
            ex0 = extra_torch(obs.spec, hand, chars.repeat_interleave(H, 0), side.repeat_interleave(H, 0),
                              S.reshape(B * H, *S.shape[2:]), P.reshape(B * H, *P.shape[2:]))
            castable = ex0.reshape(B, H, -1)[:, -1, CASTABLE_COL] > 0.5
            true_opp = chars[torch.arange(B), 1 - side]
            wrong = (true_opp + torch.randint(1, matchup.N_CHARS, (B,))) % matchup.N_CHARS
            spell = act[..., FREE_BUTTONS[-1]]                                     # [B, ticks] spell held per tick
            for m, d in res.items():
                ex = ex0 if m == "none" else ablate_torch(ex0, m, wrong.repeat_interleave(H, 0))
                z = obs(S, P, side, ex.reshape(B, H, -1))
                lp, _ = pol.log_prob_of(z, side, act)
                _, _, btn = pol.logits(z, side)
                ps = torch.sigmoid(btn[..., -1])                                  # [B, ticks]
                sl = -(spell * torch.log(ps.clamp(1e-6)) + (1 - spell) * torch.log((1 - ps).clamp(1e-6))).sum(1)
                d["lp"].append(lp); d["spell_lp"].append(sl)
                d["spell_castable_lp"].append(sl[castable])
                d["p_castable"].append(ps[castable].mean(1)); d["p_other"].append(ps[~castable].mean(1))
                d["pc"].append(ps[castable].flatten()); d["yc"].append(spell[castable].flatten())
    out = {"policy": str(a.policy), "decisions": int(len(i_all)), "castable_share": None}
    for m, d in res.items():
        lp = torch.cat(d["lp"]); sl = torch.cat(d["spell_lp"]); scl = torch.cat(d["spell_castable_lp"])
        pc = torch.cat(d["pc"]); yc = torch.cat(d["yc"])
        out[m] = {"nll": float(-lp.mean()), "spell_nll_all": float(sl.mean()), "spell_nll_castable": float(scl.mean()),
                  "n_castable": int(len(scl)), "spell_auc_castable": auc(pc, yc),
                  "mean_p_spell_castable": float(torch.cat(d["p_castable"]).mean()),
                  "mean_p_spell_not_castable": float(torch.cat(d["p_other"]).mean())}
    out["castable_share"] = out["none"]["n_castable"] / out["decisions"]
    a.out.write_text(json.dumps(out, indent=1))
    for m in res:
        print(m, {k: round(v, 4) if isinstance(v, float) else v for k, v in out[m].items()}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
