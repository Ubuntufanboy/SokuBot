"""Does the policy network compute "how soon will this bullet hit me"? A linear probe.

    python -m scripts.archive.blocking_and_defense_analysis.proj_probe --bank /scratch/$USER/bc-bank --policy bc-s0=... [--n 200000]

Moments from the BC bank (human replays, Cirno's side) where an incoming live-hitbox object is level
with Cirno (|dy| < 60 px) and closing. Label: it arrives within 20 ticks (time = |dx| / |vx| at the
latest step), against later. Presence and vertical alignment are the same for both classes, so only
horizontal distance and speed separate them: the very thing proj_sensitivity found the policies
ignore (moving bullets in dx: KL 0.03).

Logistic probes, trained on 70% of the REPLAYS and tested on the rest (AUC):
    raw         the flat observation the policy reads
    hidden      the policy's last hidden layer (what its action head reads), per policy
    ceiling     a small MLP on the incoming bullets' latest-step features alone: the label is a
                function of these, so this shows how learnable it is from the policy's own inputs
and the same raw/hidden probes for a positive control the policy surely uses: the opponent within
0.25 stage widths. A hidden-layer AUC near the ceiling: the network computes time-to-impact and the
action head simply does not use it. Near the raw probe or below: the network never computed it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from scripts.archive.blocking_and_defense_analysis.proj_sensitivity import PF, gather, obs_of
from sokubot.data.state import CH, STAGE_SPAN, VEL_SCALE
from sokubot.rl.policy_io import load_agent


def auc(score: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0))


def fit_probe(X: torch.Tensor, y: torch.Tensor, tr: torch.Tensor, te: torch.Tensor,
              hidden: int = 0, epochs: int = 300) -> float:
    mu, sd = X[tr].mean(0), X[tr].std(0).clamp(min=1e-4)
    Xs = (X - mu) / sd
    model = (nn.Linear(X.shape[1], 1) if not hidden else
             nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                           nn.ReLU(), nn.Linear(hidden, 1)))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3 if hidden else 1e-2,
                           weight_decay=0.0 if hidden else 1e-4)
    pw = (y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xt, yt = Xs[tr], y[tr].float()
    for _ in range(epochs):
        for s in range(0, len(Xt), 8192):
            opt.zero_grad()
            loss = lossf(model(Xt[s:s + 8192]).squeeze(-1), yt[s:s + 8192])
            loss.backward()
            opt.step()
    with torch.no_grad():
        return auc(model(Xs[te]).squeeze(-1).numpy(), y[te].numpy())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--policy", action="append", required=True)
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--tti", type=float, default=20.0, help="ticks: 'arrives soon' threshold")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(a.seed)
    reps = json.loads((a.bank / "replays.json").read_text())
    bank = {k: np.load(a.bank / f"{k}.npy", mmap_mode="r") for k in ("S", "P", "H", "A", "R0", "RID")}
    rid = np.asarray(bank["RID"])
    bank["R0"] = np.asarray(bank["R0"]).astype(np.int64)
    bank["side"] = np.array([r["side"] for r in reps], np.int64)[rid]
    bank["chars"] = np.array([r["chars"] for r in reps], np.int64)[rid]
    cand = np.sort(rng.choice(len(rid), size=a.n, replace=False))

    # Select on the latest step only (cheap), then gather windows for the selected moments.
    p_last = torch.from_numpy(np.asarray(bank["P"][cand], dtype=np.float32))      # [n, 2, K, F]
    side_c = torch.from_numpy(bank["side"][cand])
    po = p_last[torch.arange(len(cand)), 1 - side_c]                              # [n, K, F]
    live = (po[..., PF["present"]] > 0) & (po[..., PF["hb"]] > 0) & (po[..., PF["closing"]] > 0)
    dx_px = po[..., PF["dx"]] * STAGE_SPAN
    dy_px = po[..., PF["dy"]] * STAGE_SPAN
    vx_px = po[..., PF["vx"]] * VEL_SCALE
    ok = live & (dy_px.abs() < 60) & (vx_px.abs() > 0.5)
    tti = torch.where(ok, dx_px.abs() / vx_px.abs().clamp(min=0.5), torch.full_like(dx_px, 1e9))
    tti_min = tti.min(-1).values
    keep = (tti_min < 1e8).numpy()
    idx = cand[keep]
    y = torch.from_numpy((tti_min[torch.from_numpy(keep)] < a.tti).numpy().astype(np.int64))
    S, P, Hh, side, chars, _ = gather(bank, idx, 8)
    B = len(idx)
    Hh = Hh.view(B, 8, 2, -1)
    y_ctrl = (S[torch.arange(B), -1, side, CH["dx"]].abs() < 0.25).long()
    # Split by replay so no game is in both halves.
    reps_k = rid[idx]
    ur = np.unique(reps_k)
    test_r = set(rng.choice(ur, size=max(1, int(0.3 * len(ur))), replace=False).tolist())
    te = torch.from_numpy(np.array([r in test_r for r in reps_k]))
    tr = ~te
    print(f"{B:,} aligned closing-bullet moments ({int(y.sum()):,} arrive within {a.tti:g} ticks, "
          f"{100 * float(y.float().mean()):.0f}%) | {len(ur)} replays, {int(te.sum()):,} test moments",
          flush=True)

    out = {"n": B, "pos_frac": float(y.float().mean()), "tti_ticks": a.tti, "auc": {}}
    po_w = P[torch.arange(B), -1, 1 - side].reshape(B, -1)                        # incoming, latest
    out["auc"]["ceiling_mlp_on_incoming_bullets"] = fit_probe(po_w, y, tr, te, hidden=128,
                                                              epochs=a.epochs)
    raw_done = False
    for spec in a.policy:
        name, path = spec.split("=", 1)
        pol, obs, *_ = load_agent(Path(path).expanduser())
        zs, hs = [], []
        with torch.no_grad():
            for s in range(0, B, 4096):
                sl = slice(s, s + 4096)
                z = obs_of(obs, S[sl], P[sl], Hh[sl], side[sl], chars[sl])
                zf = z.reshape(z.shape[0], -1)
                hs.append(pol.trunk(zf) + pol.side_emb(side[sl]))
                if not raw_done:
                    zs.append(zf)
        Hd = torch.cat(hs)
        if not raw_done:
            Z = torch.cat(zs)
            out["auc"]["raw_linear"] = fit_probe(Z, y, tr, te, epochs=a.epochs)
            out["auc"]["control_raw_linear"] = fit_probe(Z, y_ctrl, tr, te, epochs=a.epochs)
            raw_done = True
            del Z, zs
        out["auc"][f"hidden_linear_{name}"] = fit_probe(Hd, y, tr, te, epochs=a.epochs)
        out["auc"][f"control_hidden_linear_{name}"] = fit_probe(Hd, y_ctrl, tr, te, epochs=a.epochs)
        print({k: round(v, 3) for k, v in out["auc"].items()}, flush=True)
    print("\nAUC, 'arrives within %g ticks' (0.5 = no information):" % a.tti)
    for k, v in out["auc"].items():
        print(f"  {k:40s} {v:.3f}")
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
