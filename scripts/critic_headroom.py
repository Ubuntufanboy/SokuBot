"""Is the critic undertrained? Keep training it on saved batches and watch HELD-OUT explained variance.

    python -m scripts.critic_headroom --stream DIR_A DIR_B --ckpt sp1/latest.pt [--epochs 8] [--lr 1e-4]

The saved batches (learner `--diag-save`) hold each row's observation and its lambda-return target. The
deployed critic (the checkpoint's) is scored on held-out batches (every 8th batch, so other games and other
times), then trained further on the rest for several epochs, scoring the held-out batches after each. If
held-out explained variance keeps climbing, the critic had headroom (undertrained, or the training budget
too small); if it flattens at once, the critic sits at what its inputs and size can express.

Why it matters: a baseline changes only the VARIANCE of the policy gradient, not its mean. The noise in a
batch gradient scales with E[A^2] = Var(return - V), so the SNR scales as 1 / (1 - EV): a critic that
explained 90% instead of 82% of the return variance would raise the SNR by (1-0.82)/(1-0.90) = 1.8x, one
at 95% by 3.6x. The printout gives that factor for each epoch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sokubot.rl.state_critic import StateCritic


def ev(v: np.ndarray, r: np.ndarray) -> float:
    return float(1 - ((r - v) ** 2).sum() / ((r - r.mean()) ** 2).sum())


@torch.no_grad()
def predict(critic: StateCritic, obs: np.ndarray, chunk: int = 8192) -> np.ndarray:
    out = [critic.value(torch.from_numpy(obs[i:i + chunk].astype(np.float32))).numpy() for i in range(0, len(obs), chunk)]
    return np.concatenate(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stream", type=Path, nargs="+", required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-every", type=int, default=8)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    paths = [p for d in a.stream for p in sorted(d.glob("batch_*.npz"))]
    val_idx = set(range(a.val_every // 2 - 1, len(paths), a.val_every))
    tr = {"obs": [], "ret": []}
    va = {"obs": [], "ret": [], "value": []}
    for i, p in enumerate(paths):
        z = np.load(p)
        dst = va if i in val_idx else tr
        dst["obs"].append(z["obs"]); dst["ret"].append(z["ret"].astype(np.float32))
        if i in val_idx:
            va["value"].append(z["value"].astype(np.float32))
    tr = {k: np.concatenate(v) for k, v in tr.items()}
    va = {k: np.concatenate(v) for k, v in va.items()}
    n, H, dim = tr["obs"].shape
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    critic = StateCritic(dim, H)
    critic.load_state_dict(ck["critic"])
    print(f"train {n:,} rows ({len(paths) - len(val_idx)} batches), held-out {len(va['ret']):,} rows "
          f"({len(val_idx)} batches); ret std {va['ret'].std():.3f}", flush=True)
    sub = np.random.default_rng(0).choice(n, 30000, replace=False)
    rows = []

    def score(epoch):
        pv = predict(critic, va["obs"])
        e_va, e_tr = ev(pv, va["ret"]), ev(predict(critic, tr["obs"][np.sort(sub)]), tr["ret"][np.sort(sub)])
        rec = {"epoch": epoch, "ev_heldout": e_va, "ev_train": e_tr, "snr_factor": (1 - rows[0]["ev_heldout"]) / (1 - e_va) if rows else 1.0}
        rows.append(rec)
        print(f"epoch {epoch:2d}: held-out EV {e_va:.4f} | train EV {e_tr:.4f} | SNR x{rec['snr_factor']:.3f} vs the deployed critic", flush=True)

    print(f"stored value (the stream's critic) held-out EV {ev(va['value'], va['ret']):.4f}", flush=True)
    score(0)
    opt = torch.optim.AdamW(critic.parameters(), lr=a.lr)
    rng = np.random.default_rng(1)
    critic.train()
    for epoch in range(1, a.epochs + 1):
        perm = rng.permutation(n)
        for s in range(0, n - 4095, 4096):
            idx = np.sort(perm[s:s + 4096])
            loss = critic.loss(torch.from_numpy(tr["obs"][idx].astype(np.float32)), torch.from_numpy(tr["ret"][idx])).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
            opt.step()
        critic.eval()
        score(epoch)
        critic.train()
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
