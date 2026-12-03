"""Measurements on a FROZEN policy: gradient noise, advantage shape, decoder entropy.

The PPO learner logs means (return, KL, clip fraction, a critic R^2 taken on the data the critic
just trained on) and normalises the advantages to mean 0 / std 1 before anything is logged, so none
of its numbers can say whether an update direction is signal or noise. This module is what a
`--diag-out` learner run uses instead: the policy and critic never move, so every batch is drawn
from the same parameters and the batches are repeated measurements of one gradient.

Per batch the collector splits the rows into C chunks of whole games (segments sorted by game, cut
into equal contiguous blocks) and takes, for each chunk, the gradient of each loss term separately:

    pg      -mean(ratio * adv)             the policy-gradient surrogate (ratio = 1 at fixed weights)
    anchor  kl_ref_coef * anchored KL(ref)  the pull back to the BC reference
    ent     -(entropy_coef + alpha) * H     the entropy bonus

Only dot products between those gradients are kept (the Gram matrix), plus each batch's mean
gradient for the cross-batch Gram. Everything the report prints (gradient noise scale, the cosine
between independent batches, the share of the update owned by each term) is a function of them.

GRADIENT NOISE, in one line: for a mini-batch of n rows, E|g_n|^2 = |G|^2 + S/n, where G is the
true gradient and S = trace of the per-row covariance. S/|G|^2 is the "simple noise scale"
(McCandlish et al. 2018): the batch size at which noise equals signal. A batch of 16384 rows has
SNR |G|^2 / (S/16384) = 16384 / B_noise.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from sokubot.rl.grpo import _anchored_kl

TERMS = ("pg", "anchor", "ent")


def flat_grad(loss: torch.Tensor, params: list[torch.Tensor]) -> torch.Tensor:
    gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                      for g, p in zip(gs, params)]).detach()


def term_grads(policy, reference, batch: dict, idx: torch.Tensor, cfg, ent_alpha: float) -> dict:
    """The three loss terms' gradients over rows `idx`, scored exactly as `ppo_update` scores them
    (per-row temperature around both forwards). Returns flat float32 vectors and a few scalars."""
    obs, side, act = batch["obs"][idx], batch["side"][idx], batch["act"][idx]
    adv, old = batch["adv"][idx], batch["logp_old"][idx]
    tempered = "temp" in batch
    if tempered:
        t = batch["temp"][idx][:, None, None]
        tb = batch.get("temp_btn", batch["temp"])[idx][:, None, None]
        policy.temperature = reference.temperature = t
        policy.temperature_btn = reference.temperature_btn = tb
    try:
        logp, ent = policy.log_prob_of(obs, side, act)
        with torch.no_grad():
            ref_logp, _ = reference.log_prob_of(obs, side, act)
    finally:
        policy.temperature = reference.temperature = 1.0
        policy.temperature_btn = reference.temperature_btn = None
    log_ratio = (logp - old).clamp(-cfg.max_log_ratio, cfg.max_log_ratio)
    pg = -(torch.exp(log_ratio) * adv).mean()
    anchor = cfg.kl_ref_coef * _anchored_kl(ref_logp - logp, cfg.max_log_ratio).mean()
    ent_t = -(cfg.entropy_coef + ent_alpha) * ent.mean()
    params = [p for p in policy.parameters() if p.requires_grad]
    out = {"pg": flat_grad(pg, params), "anchor": flat_grad(anchor, params),
           "ent": flat_grad(ent_t, params)}
    out["scalars"] = {"abs_log_ratio": float(log_ratio.detach().abs().mean()),
                      "entropy": float(ent.detach().mean()), "anchor": float(anchor.detach()),
                      "pg": float(pg.detach())}
    return out


def chunk_rows(n_rows: int, seg_len: int, gids: list | None, chunks: int) -> list[np.ndarray]:
    """Row indices of `chunks` equal blocks of whole segments, ordered by game so a chunk holds a
    few complete games' decisions (the rows of one game share its rounds' outcomes, so they are
    NOT independent samples; a chunk has to carry that correlation, as the real batch does)."""
    n_seg = n_rows // seg_len
    order = np.arange(n_seg)
    if gids is not None and len(gids) == n_seg:
        order = np.asarray(sorted(range(n_seg), key=lambda s: (str(gids[s]), s)))
    per = n_seg // chunks
    out = []
    for c in range(chunks):
        segs = order[c * per:(c + 1) * per]
        out.append((segs[:, None] * seg_len + np.arange(seg_len)[None, :]).reshape(-1))
    return out


def gram_of(vectors: torch.Tensor) -> np.ndarray:
    v = vectors.double()
    return (v @ v.T).numpy()


# ---------------------------------------------------------------------------------------------
# estimators on the Gram matrices (also used by the offline report)
# ---------------------------------------------------------------------------------------------
def group_sq(gram: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    """|mean of the members' gradients|^2 for each group of unit indices."""
    out = []
    for g in groups:
        sub = gram[np.ix_(g, g)]
        out.append(sub.sum() / len(g) ** 2)
    return np.asarray(out)


def fit_noise(sizes: list[int], sq: list[float], counts: list[int] | None = None) -> dict:
    """E|g_n|^2 = |G|^2 + S/n by weighted least squares over the sizes given.
    Returns |G|^2, S, B_noise = S/|G|^2 (inf when |G|^2 <= 0)."""
    x = 1.0 / np.asarray(sizes, float)
    y = np.asarray(sq, float)
    w = np.asarray(counts if counts is not None else np.ones(len(x)), float)
    X = np.stack([np.ones_like(x), x], 1)
    beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    g2, s = float(beta[0]), float(beta[1])
    return {"G2": g2, "S": s, "B_noise": (s / g2) if g2 > 0 else float("inf")}


class Collector:
    """Accumulates one frozen-policy diagnostic over several batches."""

    def __init__(self, out_dir: Path, cfg, chunks: int, seg_len: int, ent_alpha: float,
                 obs_sample: int = 1024, seed: int = 0, save_dir: Path | None = None,
                 compute: bool = True):
        """`save_dir`: also write every batch whole (observations, actions, advantages, tags, the
        game's action ids) as `batch_NNN.npz`, so any subset of rows can be re-measured offline
        (scripts/diag_views.py). `compute=False` skips the online gradients (a pure collection)."""
        self.dir, self.cfg, self.C, self.seg_len = Path(out_dir), cfg, chunks, seg_len
        self.save_dir = None if save_dir is None else Path(save_dir)
        self.compute = compute
        self.n_batches = 0
        self.ent_alpha = ent_alpha
        self.obs_sample = obs_sample
        self.rng = np.random.default_rng(seed)
        self.grams: list[np.ndarray] = []
        self.mean_grads: list[torch.Tensor] = []      # per batch [3, P]
        self.rows: dict[str, list] = {}
        self.sample: dict[str, list] = {}
        self.scalars: list[dict] = []
        self.tags: dict[str, int] = {}

    def _tag_codes(self, fresh: list[dict], n_rows: int) -> tuple[np.ndarray, np.ndarray]:
        tag = np.full(n_rows, -1, np.int16)
        gid = np.full(n_rows // self.seg_len, "", dtype=object)
        for i, s in enumerate(fresh):
            if "tag" in s:
                for j, t in enumerate(s["tag"]):
                    code = self.tags.setdefault(str(t), len(self.tags))
                    tag[i * self.seg_len + j] = code
            if "gid" in s:
                gid[i] = str(s["gid"])
        return tag, gid

    def add(self, batch: dict, fresh: list[dict], policy, reference) -> dict:
        n = len(batch["adv"])
        if n != len(fresh) * self.seg_len:
            raise ValueError(f"batch has {n} rows but {len(fresh)} segments of {self.seg_len}")
        tag, gid = self._tag_codes(fresh, n)
        if self.compute:
            idxs = chunk_rows(n, self.seg_len, list(gid) if any(gid) else None, self.C)
            grads = {t: [] for t in TERMS}
            sc = []
            for ix in idxs:
                g = term_grads(policy, reference, batch, torch.from_numpy(ix).to(batch["adv"].device),
                               self.cfg, self.ent_alpha)
                for t in TERMS:
                    grads[t].append(g[t])
                sc.append(g["scalars"])
            # unit order: term-major, chunk-minor -> index = k * C + c
            stack = torch.stack([v for t in TERMS for v in grads[t]])
            self.grams.append(gram_of(stack))
            self.mean_grads.append(torch.stack([torch.stack(grads[t]).mean(0) for t in TERMS]))
            self.scalars.append({k: float(np.mean([s[k] for s in sc])) for k in sc[0]})
        else:
            self.scalars.append({})
        # per-row arrays, in batch order (segments x seg_len)
        b = self.n_batches
        self.n_batches += 1
        rows = {"adv_raw": batch["adv_raw"], "adv": batch["adv"], "ret": batch["ret"],
                "value": batch["value"], "logp_old": batch["logp_old"]}
        for k, v in rows.items():
            self.rows.setdefault(k, []).append(v.detach().cpu().numpy().astype(np.float32))
        term = np.zeros(n, np.float32)
        for i, s in enumerate(fresh):
            term[i * self.seg_len:(i + 1) * self.seg_len] = s["terminal"]
        self.rows.setdefault("terminal", []).append(term)
        self.rows.setdefault("tag", []).append(tag)
        aid = np.full((n, 2), -1, np.int16)                  # the game's action ids (me, opponent) at the decision
        for i, s in enumerate(fresh):
            if "aid" in s:
                aid[i * self.seg_len:(i + 1) * self.seg_len] = s["aid"]
        self.rows.setdefault("aid_me", []).append(aid[:, 0])
        self.rows.setdefault("aid_opp", []).append(aid[:, 1])
        self.rows.setdefault("batch", []).append(np.full(n, b, np.int16))
        self.rows.setdefault("seg", []).append(np.arange(n) // self.seg_len + b * (n // self.seg_len))
        gcode = {g: i for i, g in enumerate(sorted(set(gid.tolist())))}
        codes = np.asarray([gcode.get(g, -1) for g in gid], np.int32)
        self.rows.setdefault("gid", []).append(np.repeat(codes, self.seg_len) + 1000 * b)
        # a random subsample of states, for the offline decoder / entropy panel
        pick = np.sort(self.rng.choice(n, min(self.obs_sample, n), replace=False))
        pi = torch.from_numpy(pick).to(batch["obs"].device)
        self.sample.setdefault("obs", []).append(batch["obs"][pi].half().cpu().numpy())
        self.sample.setdefault("act", []).append(batch["act"][pi].cpu().numpy().astype(np.uint8))
        self.sample.setdefault("row", []).append(pick + b * n)
        self.sample.setdefault("tag", []).append(tag[pick])
        self.sample.setdefault("aid_me", []).append(aid[pick, 0])
        self.sample.setdefault("aid_opp", []).append(aid[pick, 1])
        if "temp" in batch:
            self.sample.setdefault("temp", []).append(batch["temp"][pi].cpu().numpy())
            self.sample.setdefault("temp_btn", []).append(batch.get("temp_btn", batch["temp"])[pi]
                                                          .cpu().numpy())
        if self.save_dir is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            shard = {"obs": batch["obs"].half().cpu().numpy(), "act": batch["act"].cpu().numpy().astype(np.uint8),
                     "adv": batch["adv"].cpu().numpy(), "adv_raw": batch["adv_raw"].cpu().numpy(),
                     "ret": batch["ret"].cpu().numpy(), "value": batch["value"].cpu().numpy(),
                     "logp_old": batch["logp_old"].cpu().numpy(), "tag": tag, "aid": aid,
                     "gid": np.repeat(np.asarray([{g: i for i, g in enumerate(sorted(set(gid.tolist())))}[g]
                                                  for g in gid], np.int32), self.seg_len),
                     "terminal": self.rows["terminal"][-1]}
            if "temp" in batch:
                shard["temp"] = batch["temp"].cpu().numpy()
                shard["temp_btn"] = batch.get("temp_btn", batch["temp"]).cpu().numpy()
            np.savez(self.save_dir / f"batch_{b:03d}.npz", **shard)
        return self.scalars[-1]

    def finalize(self, meta: dict) -> dict:
        self.dir.mkdir(parents=True, exist_ok=True)
        K = self.n_batches
        if self.grams:
            mg = torch.stack(self.mean_grads)                  # [K, 3, P]
            flat = mg.permute(1, 0, 2).reshape(3 * K, -1)      # term-major, batch-minor
            np.savez_compressed(self.dir / "gram.npz", within=np.stack(self.grams), cross=gram_of(flat),
                                terms=np.asarray(TERMS), chunks=self.C, batches=K)
            torch.save({"mean_grad": mg.mean(0).clone(), "terms": TERMS}, self.dir / "mean_grad.pt")
        np.savez_compressed(self.dir / "rows.npz", **{k: np.concatenate(v) for k, v in self.rows.items()})
        np.savez_compressed(self.dir / "sample.npz", **{k: np.concatenate(v) for k, v in self.sample.items()})
        out = {"batches": K, "chunks": self.C, "seg_len": self.seg_len, "ent_alpha": self.ent_alpha,
               "tags": self.tags, "scalars": self.scalars, **meta}
        (self.dir / "meta.json").write_text(json.dumps(out, indent=1))
        if self.save_dir is not None:       # the shards' tag codes mean nothing without this
            (self.save_dir / "meta.json").write_text(json.dumps(out, indent=1))
        return out
