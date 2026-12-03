"""Behaviour-clone Cirno's state policy from the sokureplays bank (scripts/build_bc_bank.py).

    python -m scripts.train_bc_state --bank data/bc-bank \
        --out ~/sokubot-runs/bc/bc-cirno-s0.pt --seed 0 --steps 40000

WHY (2026-10-03): no state policy had ever been behaviour-cloned. Every PPO run started from
`init_policy_from_corpus` -- an untrained net whose head bias is the corpus's MARGINAL button
rates, blind to the state -- and its "KL to the human prior" was KL to those blind rates. The
matchup failure was diagnosed as exploration; this is the human prior it was missing.

PLAIN, CALIBRATED LIKELIHOOD. The loss is the policy's own `log_prob_of` of what the human
pressed, no positive-class weighting: this model becomes PPO's start AND its KL reference, so its
probabilities must be the human rates, not a reweighted version of them.

SAMPLING IS FIXED BY SPEC. A replay is drawn with its `weight` (select_set.py: Cirno-player
league 68.2/27.2/4.6% diamond/platinum/gold, opponent multipliers Yuyuko x3, Yukari x2, Youmu x1/2,
Meiling x1/3, looisin2 half of diamond), then one of its decisions uniformly -- the same as
sampling decisions with weight/decisions, without a 28M-way multinomial (torch caps at 2^24).

THE OBSERVATION is `bc_obs`, the same StateObs + extra block (`rl/extra.py`, `--spec`) the live
actor builds through `real_ppo.Window`: windows of H decisions within one round, padded with the
round's first.

FINE-TUNING (`--init`, 2026-10-07): start from a trained checkpoint instead of from scratch -- its
normalisation, its held-out replays (so nothing it trained on is scored as held out), no new action
prior. A `--spec` wider than the checkpoint's widens it first with zero-initialised input columns
(scripts/widen_policy.py), so step 0 is exactly the old policy: the first evaluation must reproduce
the checkpoint's own best held-out NLL. Made for the bullet threat inputs (`rl/threat.py`): the
policies never computed time-to-impact, so it is computed for them and BC teaches them to use it.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from scripts.train_state_dynamics import channel_mean_std
from sokubot.data.soku import BUTTONS
from sokubot.rl.extra import DEFAULT, THREAT, extra_dim, extra_torch
from sokubot.rl.policy import FREE_BUTTONS, SokuPolicy
from sokubot.rl.policy_io import load_agent
from sokubot.rl.ppo import representable_prior
from sokubot.rl.state_arena import StateObs
from sokubot.rl.threat import COL_MAX_HIT, threat_features_torch
from sokubot.util.device import default_device

HISTORY = 8
DOMINANT = 746115                      # looisin2: reported separately


def window_index(i: torch.Tensor, r0: torch.Tensor, H: int) -> torch.Tensor:
    """Decision indices [B] -> their history windows [B, H], never before the round's first
    decision -- `real_ppo.Window`'s reset-and-pad rule, in index form."""
    ii = i[:, None] - (H - 1) + torch.arange(H, device=i.device)[None, :]
    return torch.maximum(ii, r0[i][:, None])


def bc_obs(obs: StateObs, bank: dict, i: torch.Tensor, H: int) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (z [B, H, obs.dim], side [B]) for decisions i, on `obs`'s device.

    The bank may live on the host (it is 18 GB -- more than a 24 GB card can spare): indices are
    taken where the bank is, and only the gathered batch moves to the device."""
    dev = obs.s_mu.device
    i = i.to(bank["R0"].device)
    ii = window_index(i, bank["R0"], H)
    B = len(i)
    side = bank["side"][i].to(dev)
    chars = bank["chars"][i].to(dev)
    hand = bank["H"][ii].to(dev).reshape(B * H, 2, -1)
    S = bank["S"][ii].to(dev).float()
    P = bank["P"][ii].to(dev).float()
    extra = extra_torch(obs.spec, hand, chars.repeat_interleave(H, 0), side.repeat_interleave(H, 0),
                        S.reshape(B * H, *S.shape[2:]), P.reshape(B * H, *P.shape[2:]))
    z = obs(S, P, side, extra.reshape(B, H, -1))
    return z, side


def auc(score: torch.Tensor, label: torch.Tensor) -> float:
    """Rank AUC; nan when one class is absent."""
    pos, n = int(label.sum()), len(label)
    if pos == 0 or pos == n:
        return float("nan")
    r = torch.empty_like(score)
    r[score.argsort()] = torch.arange(1, n + 1, device=score.device, dtype=score.dtype)
    return float((r[label > 0.5].sum() - pos * (pos + 1) / 2) / (pos * (n - pos)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--val-samples", type=int, default=200_000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--init", type=Path, default=None,
                    help="fine-tune this checkpoint (its normalisation and held-out replays)")
    ap.add_argument("--spec", default=None,
                    help=f"observation spec ({DEFAULT} / {THREAT}); default: the --init "
                         f"checkpoint's, else {DEFAULT}")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--val-from", type=Path, default=None,
                    help="from scratch, but hold out the replays this train_bc_state checkpoint held "
                         "out: the from-scratch arm of a warm-start comparison, scored on the same rows")
    a = ap.parse_args(argv)
    if a.init is not None and a.val_from is not None:
        ap.error("--init already takes the held-out replays from its checkpoint; drop --val-from")
    dev = a.device
    torch.manual_seed(a.seed)
    t0 = time.time()

    # ---- the bank ------------------------------------------------------------------------------
    reps = json.loads((a.bank / "replays.json").read_text())
    meta = json.loads((a.bank / "meta.json").read_text())
    np_bank = {k: np.load(a.bank / f"{k}.npy", mmap_mode="r") for k in ("S", "P", "H", "A", "R0", "RID")}
    N = len(np_bank["A"])
    rid = np.asarray(np_bank["RID"])
    side_r = np.array([r["side"] for r in reps], np.int64)
    chars_r = np.array([r["chars"] for r in reps], np.int64)
    rng = np.random.default_rng(a.seed)
    init = None
    if a.init is not None:
        init_pol, init_obs, init_H, _, _, init_ck = load_agent(a.init.expanduser(), "cpu")
        if init_H != HISTORY or int(init_ck["slots"]) != meta["slots"]:
            raise ValueError(f"{a.init}: history {init_H} / slots {init_ck['slots']}, the bank "
                             f"needs {HISTORY} / {meta['slots']}")
        if "bc" not in init_ck:
            raise ValueError(f"{a.init} records no held-out replays (not a train_bc_state "
                             f"checkpoint): fine-tuning on them would score training data as held out")
        held = set(init_ck["bc"]["val_replays"])
        val_r = np.array([r["id"] in held for r in reps])
        init = (init_pol, init_obs, init_ck)
    elif a.val_from is not None:
        held = set(torch.load(a.val_from.expanduser(), map_location="cpu",
                              weights_only=False)["bc"]["val_replays"])
        val_r = np.array([r["id"] in held for r in reps])
    else:
        val_r = rng.random(len(reps)) < a.val_frac
    if not val_r.any() or val_r.all():
        raise ValueError(f"{int(val_r.sum())} of {len(reps)} replays held out: need some of each")
    spec = a.spec or (init[1].spec if init else DEFAULT)
    print(f"bank: {N:,} decisions from {len(reps)} replays ({val_r.sum()} held out) | "
          f"{meta['pairing']}", flush=True)

    if init is None:
        # Normalisation from the TRAINING replays, float64, pooled across both players (corpus_stats).
        tr_rows = ~val_r[rid]
        S_tr = np.asarray(np_bank["S"])[tr_rows]
        s_mu, s_sd = channel_mean_std(S_tr.reshape(-1, S_tr.shape[-1]).astype(np.float32))
        del S_tr
        P_tr = np.asarray(np_bank["P"])[tr_rows]
        p_mu, p_sd = channel_mean_std(P_tr.reshape(-1, P_tr.shape[-1]).astype(np.float32))
        del P_tr
        s_sd, p_sd = np.maximum(s_sd, 1e-3), np.maximum(p_sd, 1e-3)
        obs = StateObs(s_mu, s_sd, p_mu, p_sd, meta["slots"], n_extra=extra_dim(spec),
                       spec=spec).to(dev)
    else:
        from scripts.widen_policy import widen
        init_pol, obs, init_ck = init
        if spec != obs.spec:
            init_pol, obs = widen(init_pol, obs, spec)
            print(f"widened {init_ck.get('obs_spec')} -> {spec}: zero-initialised inputs", flush=True)
        obs = obs.to(dev)

    # The bank stays in HOST memory (np.array copies, not the read-only memmaps); batches go to
    # the device. Sampling and window indices are host-side too.
    bank = {k: torch.from_numpy(np.array(np_bank[k])) for k in ("S", "P", "H", "A", "R0")}
    bank["R0"] = bank["R0"].long()
    bank["side"] = torch.from_numpy(side_r[rid])
    bank["chars"] = torch.from_numpy(chars_r[rid])
    off = torch.tensor([r["offset"] for r in reps])
    cnt = torch.tensor([r["decisions"] for r in reps])
    w_r = torch.tensor([r["weight"] for r in reps], dtype=torch.float64)
    w_tr = torch.where(torch.from_numpy(~val_r), w_r, torch.zeros_like(w_r))
    w_va = torch.where(torch.from_numpy(val_r), w_r, torch.zeros_like(w_r))
    gen = torch.Generator().manual_seed(a.seed)

    def draw(w: torch.Tensor, B: int, g: torch.Generator) -> torch.Tensor:
        r = torch.multinomial(w.float(), B, replacement=True, generator=g)
        u = torch.rand(B, generator=g)
        return off[r] + (u * cnt[r]).long().clamp(max=cnt[r] - 1)

    # Cirno's per-tick press rates under the training distribution: the action prior the policy
    # starts from, and the human rates PPO's button ceiling should hold to.
    i_rates = draw(w_tr, 400_000, torch.Generator().manual_seed(a.seed + 1))
    rates = bank["A"][i_rates].float().mean((0, 1)).cpu().numpy()             # [10], BUTTONS order
    lr_p = np.array([1 - rates[2] - rates[3], rates[2], rates[3]])
    ud_p = np.array([1 - rates[0] - rates[1], rates[0], rates[1]])
    if init is None:
        policy = SokuPolicy(obs.dim, HISTORY, meta["ticks"]).to(dev)
        policy.set_action_prior(lr_p / lr_p.sum(), ud_p / ud_p.sum(),
                                representable_prior(rates[4:10], policy.logit_bound, BUTTONS[4:10]))
    else:
        policy = init_pol.to(dev)
    print("Cirno press rates per tick: " + " ".join(f"{b}={r:.4f}" for b, r in zip(BUTTONS, rates)),
          flush=True)

    # A fixed held-out sample, split looisin2 / everyone else.
    vgen = torch.Generator().manual_seed(a.seed + 2)
    i_val = draw(w_va, a.val_samples, vgen)
    dom = torch.from_numpy(np.array([r["player"] == DOMINANT for r in reps]))[
        torch.from_numpy(rid)[i_val]].to(dev)
    # Held-out moments with a bullet arriving on Cirno (rl/threat.py's max hit > 0.25 at the
    # decision), whatever the policy's spec: where a policy that reads the threat inputs should gain.
    thr = threat_features_torch(bank["S"][i_val].float(), bank["P"][i_val].float(),
                                bank["side"][i_val])[:, COL_MAX_HIT]
    danger = (thr > 0.25).to(dev)
    print(f"held out: {len(i_val):,} decisions, {int(danger.sum()):,} with a bullet arriving "
          f"({100 * float(danger.float().mean()):.1f}%)", flush=True)

    @torch.no_grad()
    def evaluate() -> dict:
        policy.eval()
        lps, probs = [], []
        for k in range(0, len(i_val), 8192):
            i = i_val[k:k + 8192]
            z, side = bc_obs(obs, bank, i, HISTORY)
            lp, _ = policy.log_prob_of(z, side, bank["A"][i].to(dev).float())
            lps.append(lp)
            _, _, btn = policy.logits(z, side)
            probs.append(torch.sigmoid(btn))                               # [b, ticks, 6]
        lp = torch.cat(lps)
        pb = torch.cat(probs)
        act = bank["A"][i_val].to(dev).float()[..., list(FREE_BUTTONS)]
        out = {"nll": float(-lp.mean()), "nll_looisin2": float(-lp[dom].mean()),
               "nll_others": float(-lp[~dom].mean()), "nll_danger": float(-lp[danger].mean()),
               "nll_safe": float(-lp[~danger].mean())}
        for j, b in enumerate(BUTTONS[4:10]):
            out[f"auc_{b}"] = auc(pb[..., j].flatten(), act[..., j].flatten())
        policy.train()
        return out

    prior_eval = evaluate()
    if init is None:
        print(f"marginal prior (what every earlier PPO run started from): val NLL "
              f"{prior_eval['nll']:.3f} per decision", flush=True)
    else:
        rec = init_ck["bc"]["val"]
        print(f"step 0 = {a.init}: val NLL {prior_eval['nll']:.4f} (its own record: "
              f"{rec['nll']:.4f}; they must agree -- same held-out sample, same function)",
              flush=True)

    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    best, hist = float("inf"), []
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for step in range(1, a.steps + 1):
        i = draw(w_tr, a.batch, gen)
        z, side = bc_obs(obs, bank, i, HISTORY)
        lp, _ = policy.log_prob_of(z, side, bank["A"][i].to(dev).float())
        loss = -lp.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate()
            ev.update(step=step, train_nll=float(loss), elapsed_min=(time.time() - t0) / 60)
            hist.append(ev)
            print(f"step {step:6d} | train {float(loss):.3f} | val {ev['nll']:.3f} (prior "
                  f"{prior_eval['nll']:.3f}; looisin2 {ev['nll_looisin2']:.3f}, others "
                  f"{ev['nll_others']:.3f}; bullet arriving {ev['nll_danger']:.3f} (step 0 "
                  f"{prior_eval['nll_danger']:.3f}), none {ev['nll_safe']:.3f}) | AUC " + " ".join(
                      f"{b}={ev[f'auc_{b}']:.3f}" for b in BUTTONS[4:10]) +
                  f" | {ev['elapsed_min']:.1f} min", flush=True)
            if ev["nll"] < best:
                best = ev["nll"]
                torch.save({"policy": {k: v.cpu() for k, v in policy.state_dict().items()},
                            "obs": {k: v.cpu() for k, v in obs.state_dict().items()},
                            "history": HISTORY, "ticks": meta["ticks"], "slots": meta["slots"],
                            "obs_extra": obs.n_extra, "obs_spec": obs.spec,
                            "button_rates": rates.tolist(),
                            "bc": {"step": step, "val": ev, "prior_val": prior_eval,
                                   "args": {k: str(v) for k, v in vars(a).items()},
                                   "val_replays": [r["id"] for r, v in zip(reps, val_r) if v],
                                   "bank": str(a.bank), "pairing": meta["pairing"],
                                   "init": None if a.init is None else str(a.init)}}, a.out)
    (a.out.with_suffix(".json")).write_text(json.dumps(
        {"prior": prior_eval, "history": hist, "button_rates": rates.tolist()}, indent=1))
    print(f"done: best val NLL {best:.3f} vs prior {prior_eval['nll']:.3f} -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
