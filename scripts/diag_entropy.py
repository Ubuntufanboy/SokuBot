"""Decoder and entropy panel: what each decoding does to the SAME states, analytically.

    python -m scripts.diag_entropy --sample DIR/sample.npz \
        --policy bc0=bc-cirno-s0.pt --policy ppos0=policy_v002442.pt \
        --policy sp1-final=latest.pt --ref ppos0 [--out OUT] [--json OUT.json]

`--policy LABEL=PATH[#KEY]`: a policy file, or a run's latest.pt (KEY defaults to "policy"; "#reference"
picks the BC anchor stored inside it). The states are the diagnostic run's sample (obs [N, H, dim]).

Nothing is sampled: every figure is an expectation under the policy's per-tick factorised heads
(3 lr + 3 ud categorical, 6 Bernoulli buttons, 5 ticks, conditionally independent given the state),
so it costs seconds and is exact for the decoder it names. Decoders:

    T=1        plain sampling
    rated      T_dir 0.3, T_btn 0.6 (the decoder sp1-3M was rated and trained with)
    dir0.3     directions sharpened only          btn0.6   buttons sharpened only
    greedy     T -> 0: argmax directions, button pressed iff p > 0.5 (scored 0% against the CPU)

Rates are per second (60 ticks/s); "edges" are button rising edges, the unit the human scorecard
(scripts/human_scorecard.py) counts. The "comonotone" columns are the expected rates if the five ticks
of a decision shared ONE uniform draw (`--couple btn` / `dir`), computed from the same heads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sokubot.data.state import CH, STAGE_SPAN
from sokubot.rl.policy import N_FREE, SokuPolicy
from sokubot.rl.state_arena import N_STATE

BUTTONS = ("a", "b", "c", "d", "change", "spell")
DECODERS = {"T=1": (1.0, 1.0), "rated": (0.3, 0.6), "dir0.3": (0.3, 1.0), "btn0.6": (1.0, 0.6),
            "btn0.3": (1.0, 0.3), "greedy": (1e-3, 1e-3)}
TPS = 60.0


def load_policy(spec: str, H: int, dim: int, ticks: int):
    label, _, rest = spec.partition("=")
    path, _, key = rest.partition("#")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    pol = SokuPolicy(dim, int(ck.get("history", H)), int(ck.get("ticks", ticks)))
    pol.load_state_dict(ck[key or "policy"])
    return label, pol.eval(), ck


@torch.no_grad()
def policy_logits(pol: SokuPolicy, obs: torch.Tensor, chunk: int = 1024):
    """The heads' raw logits, once per policy: the decoders below only rescale them."""
    side = torch.zeros(len(obs), dtype=torch.long)
    parts = [pol.logits(obs[i:i + chunk], side[i:i + chunk]) for i in range(0, len(obs), chunk)]
    return tuple(torch.cat(p) for p in zip(*parts))


def head_probs(logits, t_dir: float, t_btn: float):
    lr, ud, bt = logits
    return ((lr / t_dir).softmax(-1), (ud / t_dir).softmax(-1), torch.sigmoid(bt / t_btn))


def _h_cat(p):
    return -(p * torch.log(p.clamp_min(1e-12))).sum(-1)


def _h_ber(p):
    return -(p * torch.log(p.clamp_min(1e-12)) + (1 - p) * torch.log((1 - p).clamp_min(1e-12)))


def _kl_cat(p, q):
    return (p * (torch.log(p.clamp_min(1e-12)) - torch.log(q.clamp_min(1e-12)))).sum(-1)


def _kl_ber(p, q):
    return (p * (torch.log(p.clamp_min(1e-12)) - torch.log(q.clamp_min(1e-12)))
            + (1 - p) * (torch.log((1 - p).clamp_min(1e-12)) - torch.log((1 - q).clamp_min(1e-12))))


def metrics(P, ref=None) -> dict:
    """Per-state arrays [N] for one policy x decoder; `ref` = the reference policy's probs, same decoder."""
    lr, ud, bt = P
    unch_lr = (lr[:, 1:] * lr[:, :-1]).sum(-1)               # P(same index on consecutive ticks) [N, ticks-1]
    unch_ud = (ud[:, 1:] * ud[:, :-1]).sum(-1)
    unch_bt = bt[:, 1:] * bt[:, :-1] + (1 - bt[:, 1:]) * (1 - bt[:, :-1])
    any_unch = unch_lr * unch_ud * unch_bt.prod(-1)
    edges = (bt[:, 1:] * (1 - bt[:, :-1]))                   # independent ticks [N, ticks-1, 6]
    edges_co = (bt[:, 1:] - bt[:, :-1]).clamp_min(0)         # one shared uniform per decision
    clr = torch.cumsum(lr, -1)[..., :2]
    cud = torch.cumsum(ud, -1)[..., :2]
    ch_co_lr = (clr[:, 1:] - clr[:, :-1]).abs().sum(-1).clamp(max=1.0)
    ch_co_ud = (cud[:, 1:] - cud[:, :-1]).abs().sum(-1).clamp(max=1.0)
    out = {"H_dir": (_h_cat(lr) + _h_cat(ud)).sum(-1), "H_btn": _h_ber(bt).sum((-1, -2)),
           "mode_lr": lr.max(-1).values.mean(-1), "mode_ud": ud.max(-1).values.mean(-1),
           "btn_over_half": (bt > 0.5).float().mean((-1, -2)),
           "press_per_s": TPS * edges.mean(1).sum(-1), "press_per_s_comonotone": TPS * edges_co.mean(1).sum(-1),
           "dir_change_per_s": TPS * ((1 - unch_lr).mean(-1) + (1 - unch_ud).mean(-1)),
           "dir_change_per_s_comonotone": TPS * (ch_co_lr.mean(-1) + ch_co_ud.mean(-1)),
           "any_change_per_s": TPS * (1 - any_unch).mean(-1),
           "btn_marginal_mean": bt.mean((-1, -2))}
    for i, b in enumerate(BUTTONS):
        out[f"press_{b}"] = TPS * edges[..., i].mean(-1)
    out["H_total"] = out["H_dir"] + out["H_btn"]
    if ref is not None:
        rl, ru, rb = ref
        out["KL_to_ref"] = (_kl_cat(lr, rl) + _kl_cat(ud, ru)).sum(-1) + _kl_ber(bt, rb).sum((-1, -2))
        out["mode_disagree_ref"] = ((lr.argmax(-1) != rl.argmax(-1)).float().mean(-1)
                                    + (ud.argmax(-1) != ru.argmax(-1)).float().mean(-1))
    return {k: v.numpy() for k, v in out.items()}


def situations(obs: np.ndarray, s_mu: np.ndarray, s_sd: np.ndarray) -> dict[str, np.ndarray]:
    last = obs[:, -1, :N_STATE].astype(np.float64) * s_sd[:N_STATE] + s_mu[:N_STATE]       # my channels, raw
    dist = np.abs(last[:, CH["dx"]])                                                    # stage spans
    air = last[:, CH["airborne"]] > 0.5
    blk = (last[:, CH["guarding"]] > 0.5) | (last[:, CH["wrongblock"]] > 0.5)
    # `untech` is "frames before I can act again", so it is also positive in attack startup and
    # recovery (71% of sampled states): this bin is "cannot act", not hitstun
    busy = (last[:, CH["untech"]] > 0.01) & ~blk
    return {"near (<0.15)": dist < 0.15, "mid": (dist >= 0.15) & (dist < 0.30), "far (>=0.30)": dist >= 0.30,
            "airborne": air, "in blockstun": blk, "can't act (untech>0)": busy}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--policy", action="append", required=True)
    ap.add_argument("--ref", default=None, help="label of the policy the KL / disagreement is against")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--max-states", type=int, default=0)
    a = ap.parse_args(argv)
    z = np.load(a.sample)
    obs, tag = z["obs"], z["tag"]
    if a.max_states:                                   # an even stride keeps every batch represented
        step = max(1, len(obs) // a.max_states)
        obs, tag = obs[::step], tag[::step]
    obs = obs.astype(np.float32)
    N, H, dim = obs.shape
    pols, cks = {}, {}
    for spec in a.policy:
        lab, pol, ck = load_policy(spec, H, dim, 5)
        pols[lab], cks[lab] = pol, ck
    first = next(c for c in cks.values() if "obs" in c)
    sit = situations(obs, first["obs"]["s_mu"].numpy(), first["obs"]["s_sd"].numpy())
    x = torch.from_numpy(obs)
    lg = {lab: policy_logits(pol, x) for lab, pol in pols.items()}
    res: dict = {"n_states": N, "decoders": DECODERS, "policies": {}}
    for dec, (td, tb) in DECODERS.items():
        refp = head_probs(lg[a.ref], td, tb) if a.ref else None
        for lab in pols:
            m = metrics(head_probs(lg[lab], td, tb), refp if lab != a.ref else None)
            res["policies"].setdefault(lab, {})[dec] = {
                "mean": {k: float(v.mean()) for k, v in m.items()},
                "by_situation": {s: {k: float(v[mask].mean()) for k, v in m.items()
                                     if k in ("H_total", "H_dir", "H_btn", "press_per_s", "dir_change_per_s",
                                              "any_change_per_s", "mode_lr", "mode_ud")}
                                 for s, mask in sit.items() if mask.sum() >= 50},
                "by_situation_n": {s: int(mask.sum()) for s, mask in sit.items()}}
            if dec in ("T=1", "rated"):
                res["policies"][lab][dec]["button_marginal_hist"] = np.histogram(
                    head_probs(lg[lab], td, tb)[2].numpy().ravel(), bins=[0, .01, .05, .1, .25, .5, .75, .9, .95, .99, 1.0]
                )[0].tolist()
    cols = ["H_total", "H_dir", "H_btn", "mode_lr", "mode_ud", "btn_over_half", "press_per_s",
            "press_per_s_comonotone", "dir_change_per_s", "dir_change_per_s_comonotone", "any_change_per_s"]
    if a.ref:
        cols += ["KL_to_ref", "mode_disagree_ref"]
    for dec in DECODERS:
        print(f"\n== decoder {dec}  (T_dir {DECODERS[dec][0]}, T_btn {DECODERS[dec][1]}), {N:,} states")
        print(f"{'policy':12s} " + " ".join(f"{c[:11]:>11s}" for c in cols))
        for lab in pols:
            mm = res["policies"][lab][dec]["mean"]
            print(f"{lab:12s} " + " ".join(f"{mm.get(c, float('nan')):11.3f}" for c in cols))
    for dec in ("T=1", "rated"):
        print(f"\n== by situation, decoder {dec}: entropy (nats / decision), button edges per s, input changes per s")
        for lab in pols:
            bs = res["policies"][lab][dec]["by_situation"]
            print(f"  {lab}")
            for s, v in bs.items():
                n = res["policies"][lab][dec]["by_situation_n"][s]
                print(f"    {s:14s} n {n:6d}  H {v['H_total']:6.2f} (dir {v['H_dir']:5.2f} btn {v['H_btn']:5.2f})  "
                      f"edges/s {v['press_per_s']:5.2f}  dir changes/s {v['dir_change_per_s']:5.2f}  "
                      f"any change/s {v['any_change_per_s']:5.1f}")
    names = {v: k for k, v in json.loads((a.sample.parent / "meta.json").read_text()).get("tags", {}).items()} \
        if (a.sample.parent / "meta.json").exists() else {}
    if names:
        print("\n== by opponent tag, rated decoder (policy = first listed)")
        lab = next(iter(pols))
        m = metrics(head_probs(lg[lab], *DECODERS["rated"]))
        for code in sorted(set(tag.tolist())):
            mask = tag == code
            if mask.sum() >= 50:
                print(f"    {names.get(code, code):18s} n {int(mask.sum()):6d}  H {m['H_total'][mask].mean():6.2f}  "
                      f"edges/s {m['press_per_s'][mask].mean():5.2f}")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
