"""The gates a HitQ must pass before a planner may use it.

    python -m scripts.hitq_gates (--games G.npz | --bank sim_corpus_full.npz) --run RUN_DIR [--fold 0 --folds 4]

Reads `real.pt` and `noact.pt` written by scripts.hitq_train, evaluates on the held-out replays (split by
replay id, same rule as the trainer), and prints:

  GATE 1  ACTION SIGNAL, BY PREFIX LENGTH j.  Held-out log-loss of Q(context, first j chunks) against the
          SAME net with the chunk removed, V(context), and against Q fed chunks from ANOTHER ROUND.  j = 1
          is the causal reading: chunk 1 is pressed on the state the net already sees.  Chunks 2..K were
          pressed after the player saw rows t+1..: they reveal what the opponent did in between, so a gain
          that appears only at j >= 3 is REACTION LEAKAGE.  (Chunks from later in the SAME round are not a
          valid control either: they carry the outcome.)  Reported on all decisions and on NEUTRAL ones
          (nobody mid-combo, in hitstop or down); a planner with no gain at j = 1 on neutral decisions has
          nothing to optimise: stop.  Cluster bootstrap over replays.

  GATE 2  BLOCKING.  At arrival frames (the opponent's hitbox goes live next step, within 250 units,
          neutral, I am not already guarding), compare what the HELD-OUT data says about holding AWAY vs
          TOWARD with what Q says if its first chunks are forced to AWAY vs TOWARD.  Judged on the RATIO
          P(away)/P(toward) and on mean |change| (see `gate2`): arrivals are selected with a row Q cannot
          see, so its absolute effect is diluted.  The data's contrast is observational and flatters
          humans (they block what they see coming): a floor on sign and rough size, not an oracle.  The
          game's own matched-channel contrast is +0.564 blocked (blocking-causal-effect-ground-truth).
          Real histories, interventions only on the FUTURE chunk.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sokubot.data.state import CH
from sokubot.planning import hitq as hq
from sokubot.planning import hitq_data as hd

LEFT, RIGHT = 2, 3            # indices in data/state_bank.BUTTONS
ARRIVAL_RANGE = 250 / 1200    # 250 units in the state's normalised dx (STAGE_SPAN = 1200)


def load_model(path: Path) -> hq.HitQ:
    ck = torch.load(path, map_location="cpu")
    m = hq.HitQ(ck["d_in"], ck["d"], ck["dd"], ck["K"], use_actions=ck["use_actions"], dropout=0.0,
                act_ids=ck.get("act_ids", False), ints=ck.get("ints"))
    m.load_state_dict(ck["state"])
    return m.eval()


def per_sample_nll(pred: dict) -> tuple[np.ndarray, np.ndarray]:
    ok = pred["outcome"] >= 0
    y = pred["outcome"][ok].astype(int)
    return -np.log(np.clip(pred["p"][ok][np.arange(len(y)), y], 1e-6, 1)), ok


def cluster_boot(delta: np.ndarray, groups: np.ndarray, n: int = 2000, seed: int = 0):
    """Mean of `delta` with a 95% interval from resampling whole groups (replays)."""
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    s = np.bincount(inv, weights=delta, minlength=len(ug))
    c = np.bincount(inv, minlength=len(ug)).astype(float)
    means = []
    for _ in range(n):
        pick = rng.integers(0, len(ug), len(ug))
        means.append(s[pick].sum() / max(c[pick].sum(), 1))
    return float(delta.mean()), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def arrival_mask(corp, segs, n_within: int = 2, min_ctx: int = 30) -> np.ndarray:
    """[2, rows] True where gate 2 would test blocking: the opponent's hitbox goes live NEXT row, within
    ARRIVAL_RANGE, I am neutral and not already guarding.  The same rule as `gate2`, so gate 1's `arrival`
    subset and gate 2's contrast are about the same decisions."""
    S = corp.g.S
    arr = np.zeros((2, len(corp.g)), bool)
    for a, b in segs:
        rows = np.arange(a, b)
        r = rows[min_ctx:-n_within - 1]
        for m in (0, 1):
            o = 1 - m
            live = (S[r + 1, o, CH["hitboxes"]] > 0) & (S[r, o, CH["hitboxes"]] <= 0)
            near = np.abs(S[r, m, CH["dx"]]) < ARRIVAL_RANGE
            free = (S[r, m, CH["guarding"]] <= 0.5) & (S[r, m, CH["wrongblock"]] <= 0.5) & corp.neutral[r]
            arr[m, r[live & near & free]] = True
    return arr


def gate1(corp, segs, q, v, tr_outcomes: np.ndarray) -> dict:
    """Action signal BY PREFIX LENGTH j (how many candidate chunks the net is given).

    j = 1 is the causal reading: chunk 1 is pressed on the state the net already sees, so it cannot
    reveal anything that happened after the decision.  Chunks 2..K were pressed after the player saw rows
    t+1..: they reveal what the opponent did in between.  So a gain that shows up only at j >= 3 and is
    absent at j = 1 is REACTION LEAKAGE, not evidence that actions matter.
    """
    pv = hq.predict_rounds(v, corp, segs)
    nv, ok = per_sample_nll(pv)
    grp = corp.g.E[pv["row"]][ok]   # bootstrap over REPLAYS even when the split is by player
    neu = pv["neutral"][ok]
    cir = pv["cirno"][ok]
    arr = arrival_mask(corp, segs)[pv["seat"][ok], pv["row"][ok]]    # where blocking decides: the sharpest place to look
    pri =np.bincount(tr_outcomes[tr_outcomes >= 0].astype(int), minlength=3) / max((tr_outcomes >= 0).sum(), 1)
    yv = pv["outcome"][ok].astype(int)
    out = {"constant_prior_nll": {"all": float(-np.log(np.clip(pri[yv], 1e-6, 1)).mean()),
                                  "neutral": float(-np.log(np.clip(pri[yv[neu]], 1e-6, 1)).mean())},
           "V_nll": {"all": float(nv.mean()), "neutral": float(nv[neu].mean())}}
    for j in sorted({1, 2, 3, q.K}):
        pq = hq.predict_rounds(q, corp, segs, j=j)
        ps = hq.predict_rounds(q, corp, segs, j=j, mode="other_round")
        assert (pq["row"] == pv["row"]).all() and (pq["seat"] == pv["seat"]).all()
        nq, _ = per_sample_nll(pq)
        ns, _ = per_sample_nll(ps)
        res = {}
        for tag, m in (("all", np.ones(len(nq), bool)), ("neutral", neu), ("non_neutral", ~neu),
                       ("cirno_neutral", neu & cir), ("arrival", arr)):
            if m.sum() == 0:
                continue
            res[tag] = {"n": int(m.sum()), "nll_Q": float(nq[m].mean()), "nll_other_round": float(ns[m].mean()),
                        "V_minus_Q": cluster_boot((nv - nq)[m], grp[m]),
                        "other_round_minus_Q": cluster_boot((ns - nq)[m], grp[m])}
        res["value_sd"] = float(pq["value"][pq["neutral"]].std())
        out[f"j={j}"] = res
    return out


def p_within(hz: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """P(I land / they land) within the first n steps, from hazard logits [M, K, 3]."""
    p = F.softmax(hz, -1)[:, :n]
    surv = torch.cumprod(p[..., 0], 1)
    prev = torch.cat([torch.ones_like(surv[:, :1]), surv[:, :-1]], 1)
    return (prev * p[..., 1]).sum(1), (prev * p[..., 2]).sum(1)


@torch.no_grad()
def gate2(corp, segs, q, n_within: int = 2, min_ctx: int = 30) -> dict:
    """Blocking, judged on the RATIO and on mean |change|, not on the signed absolute effect.

    Arrivals are selected with the NEXT row (the opponent's hitbox goes live), which Q cannot see; its
    absolute P(hit) is therefore diluted by P(arrival | state) and a sound model can fail a "half the
    observed contrast" test on absolute terms.  The ratio P(forced away) / P(forced toward) is free of that
    dilution, to be read against the observed hit rates away / toward.  Left/right are ABSOLUTE inputs, so a
    model that reacts to the opponent's side in both directions can cancel in the signed mean: mean |change|
    is reported too.  Forced chunks are the first `n_within` decisions (j = n_within: the hits counted
    happen within them, and the later chunks are marginalised).
    """
    g, K = corp.g, q.K
    S = g.S
    recs = []
    for a, b in segs:
        n = b - a
        if n <= min_ctx + n_within + 1:
            continue
        rows = np.arange(a, b)
        for m in (0, 1):
            o = 1 - m
            r = rows[min_ctx:-n_within - 1]
            live_next = (S[r + 1, o, CH["hitboxes"]] > 0) & (S[r, o, CH["hitboxes"]] <= 0)
            near = np.abs(S[r, m, CH["dx"]]) < ARRIVAL_RANGE
            free = ((S[r, m, CH["guarding"]] <= 0.5) & (S[r, m, CH["wrongblock"]] <= 0.5)
                    & corp.neutral[r])
            r = r[live_next & near & free]
            if not len(r):
                continue
            x = hq.build_x(g, rows[None, :], np.array([m]), corp.sstart, corp.feat)    # the WHOLE Feat, not its .act bit
            H, _ = q.encode(torch.from_numpy(x))
            H = H[0, r - a]
            acts = hq.build_actions(g, r, np.full(len(r), m), corp.send, K)       # [M, K, 50]
            opp_right = S[r, o, CH["x"]] > S[r, m, CH["x"]]
            away_b = np.where(opp_right, LEFT, RIGHT)
            tow_b = np.where(opp_right, RIGHT, LEFT)
            c0 = acts[:, 0].reshape(-1, hd.SKIP, hd.BUT)
            m_away = c0[np.arange(len(r)), :, away_b].mean(1)
            m_tow = c0[np.arange(len(r)), :, tow_b].mean(1)
            grp = np.where((m_away >= 0.5) & (m_tow < 0.5), 0, np.where((m_tow >= 0.5) & (m_away < 0.5), 1, -1))

            def forced(btn_hold, btn_clear):
                a2 = acts.copy().reshape(len(r), K, hd.SKIP, hd.BUT)
                for k in range(n_within):
                    a2[np.arange(len(r)), k, :, btn_hold] = 1.0
                    a2[np.arange(len(r)), k, :, btn_clear] = 0.0
                return torch.from_numpy(a2.reshape(len(r), K, -1))

            res = {}
            for name, ac in (("actual", torch.from_numpy(acts)), ("away", forced(away_b, tow_b)),
                             ("toward", forced(tow_b, away_b))):
                hz, _ = q.head(H, ac, n_within)
                res[name] = p_within(hz, n_within)[1].numpy()                       # P(they land) soon
            hit = np.zeros(len(r), bool)
            blocked = np.zeros(len(r), bool)
            for jj in range(1, n_within + 1):
                hit |= corp.ev[r + jj, m]
                blocked |= (S[r + jj, m, CH["guarding"]] > 0.5) | (S[r + jj, m, CH["wrongblock"]] > 0.5)
            cir = corp.cirno[r, m] if corp.cirno is not None else np.zeros(len(r), bool)
            recs.append({"E": g.E[r], "grp": grp, "hit": hit, "blocked": blocked, "cirno": cir, **res})
    if not recs:
        return {"n_arrivals": 0}
    R = {k: np.concatenate([x[k] for x in recs]) for k in recs[0]}
    out = summarize_blocking(R)
    if R["cirno"].any():
        out["cirno_seat_only"] = summarize_blocking({k: v[R["cirno"]] for k, v in R.items()})
    return out


def summarize_blocking(R: dict) -> dict:
    away, tow = R["grp"] == 0, R["grp"] == 1
    f = lambda a: float(a) if a is not None else None
    obs_a = f(R["hit"][away].mean()) if away.any() else None
    obs_t = f(R["hit"][tow].mean()) if tow.any() else None
    pa, pt = float(R["away"].mean()), float(R["toward"].mean())
    return {"n_arrivals": int(len(R["grp"])), "n_held_away": int(away.sum()), "n_held_toward": int(tow.sum()),
            "observed": {"P_hit_on_me|away": obs_a, "P_hit_on_me|toward": obs_t,
                         "ratio_away/toward": (obs_a / obs_t) if obs_a is not None and obs_t else None,
                         "P_blocked|away": f(R["blocked"][away].mean()) if away.any() else None,
                         "P_blocked|toward": f(R["blocked"][tow].mean()) if tow.any() else None},
            "model_forced": {"P_hit|forced_away": pa, "P_hit|forced_toward": pt,
                             "ratio_away/toward": pa / pt if pt > 0 else None,
                             "signed_effect(toward-away)": cluster_boot(R["toward"] - R["away"], R["E"]),
                             "mean_abs_change": float(np.abs(R["toward"] - R["away"]).mean())},
            "model_P_hit_under_actual": {"away_group": f(R["actual"][away].mean()) if away.any() else None,
                                         "toward_group": f(R["actual"][tow].mean()) if tow.any() else None}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games"), ap.add_argument("--bank"), ap.add_argument("--shards")
    ap.add_argument("--run", required=True)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--max-val-rounds", type=int, default=400)
    ap.add_argument("--val-any-hand", action="store_true", help="PRELIMINARY: do not restrict to has-hand replays")
    ap.add_argument("--split", default="val", choices=("val", "test"),
                    help="which held-out players to score; `test` only once, for the arm you will report")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    run = Path(args.run).expanduser()
    g = hd.load_any(args.games, args.bank, args.shards)
    q, v = load_model(run / "real.pt"), load_model(run / "noact.pt")
    ck = torch.load(run / "real.pt", map_location="cpu")
    feat = hq.as_feat(ck.get("feat", bool(ck.get("act_ids", False))))
    corp = hq.Corpus(g, K=q.K, feat=feat)
    if g.SPLIT is not None:
        ok_h = g.HAS_HAND if (g.HAS_HAND is not None and not args.val_any_hand) else np.ones(len(g), bool)
        held = (g.SPLIT == (1 if args.split == "val" else 2)) & ok_h        # same has-hand set as the trainer
        train_rows = g.SPLIT == 0
    else:
        held = (g.groups() % args.folds) == args.fold
        train_rows = ~held
    segs = corp.segments(held, min_len=40)
    if len(segs) > args.max_val_rounds:    # the trainer's rule (same seed), so the same rounds
        pick = np.random.default_rng(0).choice(len(segs), args.max_val_rounds, replace=False)
        segs = [segs[i] for i in sorted(pick)]
    tr_out = np.concatenate([corp.lab[m]["outcome"][train_rows & (g.seg >= 0)] for m in (0, 1)])
    res = {"gate1_action_signal_by_prefix_j": gate1(corp, segs, q, v, tr_out)}
    (run / "gates.json").write_text(json.dumps(res, indent=1))      # gate 1 is minutes of work: keep it if gate 2 dies
    res["gate2_blocking"] = gate2(corp, segs, q)
    (run / "gates.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
