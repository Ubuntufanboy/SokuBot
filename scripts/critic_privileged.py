"""Does a PRIVILEGED critic explain more return variance than the deployed one can?

    python -m scripts.critic_privileged --stream DIR_A DIR_B --ckpt sp1/latest.pt \
        [--variants head,kind,aid,both] [--epochs 6] [--json OUT]

Privileged = inputs the critic may use because it is thrown away at deployment, but the actor does not see:
the game's action ids of both players at the decision (`aid`, read from the game state BEFORE the step, so
they cannot depend on the action being scored and the baseline stays unbiased) and the kind of opponent
(`kind`: the Lunatic COM, a past self, a BC clone, ppos0; from the shard directory's meta.json).

Every variant starts from the deployed critic and is fine-tuned on the same rows for the same epochs, so the
comparison is paired. A variant is the deployed trunk plus a residual head on its penultimate features and
the side inputs, zero-initialised, so epoch 0 reproduces the deployed critic exactly:

    base   no head                          (the control scripts/critic_headroom.py measured)
    head   head on the trunk features only  (control for "more capacity")
    kind   + opponent-kind embedding
    aid    + action-id embeddings (me, opponent)
    both   + both

Gain over `head` is the information; gain of `head` over `base` is capacity. The held-out batches are every
8th batch with their neighbours dropped from the training rows (a game's segments land in adjacent batches),
so the number is stricter than critic_headroom's. A baseline changes only the VARIANCE of the gradient, so the
SNR factor is (1 - EV_deployed) / (1 - EV_variant), as there.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sokubot.rl.actclass import CLASSES, action_class
from sokubot.rl.state_critic import StateCritic

KINDS = ("com", "self", "bc", "ppos0", "other")
N_AID = 1025                                    # ids 0..1023, 1024 = not logged


def kind_of(label: str) -> int:
    if label == "com":
        return 0
    if label.startswith("self_"):
        return 1
    if "bc" in label:
        return 2
    if label.startswith("policy_"):
        return 3
    return 4


class PrivCritic(nn.Module):
    """The deployed critic plus a zero-initialised residual head over its features and the side inputs."""

    def __init__(self, base: StateCritic, head: bool, kind: bool, aid: bool, d: int = 16, hidden: int = 256):
        super().__init__()
        self.base, self.use_kind, self.use_aid = base, kind, aid
        self.emb_kind = nn.Embedding(len(KINDS), d) if kind else None
        self.emb_me = nn.Embedding(N_AID, d) if aid else None
        self.emb_opp = nn.Embedding(N_AID, d) if aid else None
        side = d * (int(kind) + 2 * int(aid))
        width, bins = base.net[-1].in_features, base.bins
        self.head = None
        if head or kind or aid:
            self.head = nn.Sequential(nn.Linear(width + side, hidden), nn.SiLU(), nn.Linear(hidden, bins))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def new_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("base.")]

    def logits(self, obs, kind, aid):
        h = self.base.net[:-1](obs.flatten(-2))
        out = self.base.net[-1](h)
        if self.head is None:
            return out
        parts = [h]
        if self.use_kind:
            parts.append(self.emb_kind(kind))
        if self.use_aid:
            parts += [self.emb_me(aid[:, 0]), self.emb_opp(aid[:, 1])]
        return out + self.head(torch.cat(parts, -1))

    def value(self, obs, kind, aid):
        return (torch.softmax(self.logits(obs, kind, aid), -1) * self.base.centres).sum(-1)

    def loss(self, obs, kind, aid, target):
        return -(self.base.twohot(target) * torch.log_softmax(self.logits(obs, kind, aid), -1)).sum(-1)


def ev(v: np.ndarray, r: np.ndarray) -> float:
    return float(1 - ((r - v) ** 2).sum() / ((r - r.mean()) ** 2).sum())


def aid_index(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.int64)
    return np.where(a < 0, N_AID - 1, np.clip(a, 0, N_AID - 2))


def load(streams: list[Path], limit: int, val_every: int, purge: int):
    """-> train, val dicts of obs (fp16), ret, kind, aid; rows from batches split as described above."""
    items = []
    for d in streams:
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {"tags": {}}
        kinds = {int(c): kind_of(lbl) for lbl, c in meta.get("tags", {}).items()}
        paths = sorted(d.glob("batch_*.npz"))
        items += [(p, kinds) for p in (paths[:limit] if limit else paths)]
    centre = val_every // 2 - 1
    val_idx = {i for i in range(len(items)) if i % val_every == centre}
    drop = {j for i in val_idx for j in range(i - purge, i + purge + 1) if j != i}
    tr: dict[str, list] = {"obs": [], "ret": [], "kind": [], "aid": []}
    va: dict[str, list] = {"obs": [], "ret": [], "kind": [], "aid": [], "value": []}
    for i, (p, kinds) in enumerate(items):
        if i in drop and i not in val_idx:
            continue
        z = np.load(p)
        dst = va if i in val_idx else tr
        dst["obs"].append(z["obs"])
        dst["ret"].append(z["ret"].astype(np.float32))
        tag = z["tag"].astype(np.int64)
        dst["kind"].append(np.asarray([kinds.get(int(t), 4) for t in tag], np.int64))
        aid = z["aid"] if "aid" in z.files else np.full((len(tag), 2), -1, np.int16)
        dst["aid"].append(aid_index(aid))
        if i in val_idx:
            va["value"].append(z["value"].astype(np.float32))
    cat = lambda d: {k: np.concatenate(v) for k, v in d.items()}      # noqa: E731
    return cat(tr), cat(va), len(items), len(val_idx), len(drop - val_idx)


@torch.no_grad()
def predict(m: PrivCritic, d: dict, chunk: int = 8192) -> np.ndarray:
    out = []
    for i in range(0, len(d["ret"]), chunk):
        s = slice(i, i + chunk)
        out.append(m.value(torch.from_numpy(d["obs"][s].astype(np.float32)), torch.from_numpy(d["kind"][s]),
                           torch.from_numpy(d["aid"][s])).numpy())
    return np.concatenate(out)


def residual_table(va: dict, pred: dict[str, np.ndarray], names: list[str]) -> list[str]:
    """Where the unexplained variance sits: each subset's share of the TOTAL held-out variance (they add up)."""
    r = va["ret"]
    sst = ((r - r.mean()) ** 2).sum()
    cls_me = action_class(np.where(va["aid"][:, 0] == N_AID - 1, -1, va["aid"][:, 0]))
    cls_opp = action_class(np.where(va["aid"][:, 1] == N_AID - 1, -1, va["aid"][:, 1]))
    subsets = [(f"opp {KINDS[k]}", va["kind"] == k) for k in range(len(KINDS))]
    subsets += [(f"me {c}", cls_me == i) for i, c in enumerate(CLASSES)]
    subsets += [(f"opp {c}", cls_opp == i) for i, c in enumerate(CLASSES)]
    lines = ["unexplained variance as a share of the TOTAL held-out variance (the rows of each group add to 1 - EV):",
             f"{'subset':16s} {'rows':>6s} | " + " ".join(f"{n:>9s}" for n in names)]
    for label, m in subsets:
        if not m.any():
            continue
        lines.append(f"{label:16s} {m.mean():6.1%} | "
                     + " ".join(f"{((r[m] - pred[n][m]) ** 2).sum() / sst:9.4f}" for n in names))
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stream", type=Path, nargs="+", required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--variants", default="head,kind,aid,both")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4, help="the trunk (as scripts/critic_headroom.py)")
    ap.add_argument("--head-lr", type=float, default=1e-3, help="the new head and embeddings")
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--val-every", type=int, default=8)
    ap.add_argument("--purge", type=int, default=1, help="drop this many batches either side of a held-out one")
    ap.add_argument("--limit", type=int, default=0, help="batches per stream directory (0: all)")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    tr, va, n_all, n_val, n_purged = load(a.stream, a.limit, a.val_every, a.purge)
    n, H, dim = tr["obs"].shape
    print(f"{n_all} batches: train {n:,} rows, held-out {len(va['ret']):,} rows ({n_val} batches), "
          f"{n_purged} neighbours purged; ret std {va['ret'].std():.3f}", flush=True)
    if n < a.minibatch:
        raise SystemExit(f"only {n} training rows for minibatches of {a.minibatch}")
    logged = (tr["aid"][:, 0] != N_AID - 1).mean()
    print(f"action ids logged on {logged:.1%} of train rows (max id {tr['aid'][tr['aid'] < N_AID - 1].max(initial=0)}); "
          f"opponent kinds: " + ", ".join(f"{KINDS[k]} {(tr['kind'] == k).mean():.0%}" for k in range(len(KINDS))), flush=True)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    deployed = StateCritic(dim, H)
    deployed.load_state_dict(ck["critic"])
    spec = {"base": (False, False, False), "head": (True, False, False), "kind": (True, True, False),
            "aid": (True, False, True), "both": (True, True, True)}
    names = ["base"] + [v for v in a.variants.split(",") if v and v != "base"]
    sub = np.sort(np.random.default_rng(0).choice(n, min(30000, n), replace=False))
    trs = {k: v[sub] for k, v in tr.items()}
    results, best_pred, e0 = {}, {}, None
    for name in names:
        torch.manual_seed(0)
        m = PrivCritic(copy.deepcopy(deployed), *spec[name])
        groups = [{"params": m.base.parameters(), "lr": a.lr}]
        if m.new_parameters():
            groups.append({"params": m.new_parameters(), "lr": a.head_lr})
        opt = torch.optim.AdamW(groups)
        rng = np.random.default_rng(1)
        rows, best = [], (-1e9, None)

        def score(epoch):
            m.eval()
            pv = predict(m, va)
            rec = {"epoch": epoch, "ev_heldout": ev(pv, va["ret"]), "ev_train": ev(predict(m, trs), trs["ret"])}
            m.train()
            rows.append(rec)
            return rec, pv

        rec, pv = score(0)
        e0 = rec["ev_heldout"] if e0 is None else e0
        if name == "base":
            best_pred["deployed"] = pv
        m.train()
        for epoch in range(1, a.epochs + 1):
            perm = rng.permutation(n)
            for s in range(0, n - a.minibatch + 1, a.minibatch):
                idx = np.sort(perm[s:s + a.minibatch])
                loss = m.loss(torch.from_numpy(tr["obs"][idx].astype(np.float32)), torch.from_numpy(tr["kind"][idx]),
                              torch.from_numpy(tr["aid"][idx]), torch.from_numpy(tr["ret"][idx])).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0)
                opt.step()
            rec, pv = score(epoch)
            rec["snr_factor"] = (1 - e0) / (1 - rec["ev_heldout"])
            if rec["ev_heldout"] > best[0]:
                best = (rec["ev_heldout"], pv)
            print(f"{name:5s} epoch {epoch}: held-out EV {rec['ev_heldout']:.4f} | train EV {rec['ev_train']:.4f} | "
                  f"SNR x{rec['snr_factor']:.3f} vs deployed", flush=True)
        best_pred[name] = best[1] if best[1] is not None else pv
        results[name] = {"epochs": rows, "best_ev_heldout": best[0], "snr_factor_best": (1 - e0) / (1 - best[0])}
    print("\nbest held-out EV per variant (deployed critic: %.4f)" % e0)
    for name in names:
        r = results[name]
        print(f"  {name:5s} EV {r['best_ev_heldout']:.4f}  ({r['best_ev_heldout'] - e0:+.4f})  SNR x{r['snr_factor_best']:.3f}")
    print()
    for line in residual_table(va, best_pred, ["deployed"] + names):
        print(line)
    if a.json:
        a.json.write_text(json.dumps({"deployed_ev": e0, "variants": results}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
