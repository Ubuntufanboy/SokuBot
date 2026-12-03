"""Train the hit-race value net HitQ and its action-blind twin, then print the gates.

    # smoke / pilot on the 17 netplay captures (ONE thread, niced -- so a laptop stays usable):
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 python -m scripts.hitq_train \
        --games scratch/netplay17.npz --out runs/hitq-pilot --steps 1500

    # real data (Amarel; the sim-bank cache holds S,P,A,E,V for 25.9M decisions):
    python -m scripts.hitq_train --bank ~/sokubot-runs/sim_corpus_full.npz --out ~/sokubot-runs/hitq-s0 ...

Two variants are trained on IDENTICAL batches: `real` (the candidate chunk is an input) and `noact` (the
chunk is zeroed, so it is V(context)).  The only claim a planner can rest on is that the first beats the
second on held-out decisions that matter; see `scripts/hitq_gates.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from sokubot.planning import hitq as hq
from sokubot.planning import hitq_data as hd


def split_rows(g: hd.Game, folds: int, fold: int, hand_only: bool = True):
    """(train, val, test) row masks.

    Shards from `hitq_merge` carry a train/val/test assignment BY PLAYER; val and test are further restricted to
    replays whose capture carried the card hand, the SAME set for every ablation arm (the first ~1,000 replays
    converted had none, and an arm must not win or lose by being scored on different replays). Without that
    assignment (older games/banks) it falls back to the player/replay group mod `folds`, no test set.
    """
    if g.SPLIT is not None:
        ok = g.HAS_HAND if (g.HAS_HAND is not None and hand_only) else np.ones(len(g), bool)
        return g.SPLIT == 0, (g.SPLIT == 1) & ok, (g.SPLIT == 2) & ok
    val = (g.groups() % folds) == fold
    return ~val, val, np.zeros(len(g), bool)


def cosine(step: int, total: int, lr: float, warm: int = 50, floor: float = 0.05) -> float:
    if step < warm:
        return lr * (step + 1) / warm
    t = (step - warm) / max(total - warm, 1)
    return lr * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t)))


def save_ckpt(path: Path, model, corp, args, variant: str, step: int, note: str = "", val_nll: float = float("nan")) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "d_in": corp.d_in, "d": args.d, "dd": args.dd, "K": args.K,
                "use_actions": variant == "real", "feat": corp.feat.asdict(), "ints": [list(t) for t in model.ints],
                "step": step, "val_j1_neutral_nll": val_nll, "note": note}, tmp)
    tmp.replace(path)                       # atomic: a kill mid-save never leaves a torn checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games"), ap.add_argument("--bank"), ap.add_argument("--shards")
    ap.add_argument("--device", default="cpu", help="cpu | cuda (the Kaggle kernel uses cuda)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="real,noact",
                    help="'real' (chunk is an input) and/or 'noact' (V: chunk removed). On the cluster run them "
                         "as two jobs with the same seed: they see identical batches")
    ap.add_argument("--feat", default="", help="optional inputs, comma list of: opp_prev, chars, act, hand, proj, or 'all'")
    ap.add_argument("--act-ids", action="store_true", help="alias for adding `act` to --feat")
    ap.add_argument("--val-any-hand", action="store_true",
                    help="PRELIMINARY runs only: score val/test on replays without a hand too (the final ablation uses "
                         "has-hand replays for every arm)")
    ap.add_argument("--patience", type=int, default=0, help="stop after this many evals without a new best (0 = off)")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--W", type=int, default=100, help="context window in decisions")
    ap.add_argument("--burn", type=int, default=30, help="positions before this are context only")
    ap.add_argument("--npos", type=int, default=16, help="supervised positions per window")
    ap.add_argument("--K", type=int, default=hq.K_DEFAULT)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--dd", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=500, help="steps between checkpoint overwrites")
    ap.add_argument("--max-hours", type=float, default=0.0,
                    help="stop cleanly (and save) after this long; the lr schedule is by --steps, so TIME a "
                         "100-step run first and pick --steps that finishes")
    ap.add_argument("--max-val-rounds", type=int, default=400,
                    help="evaluate on a fixed random subset of the held-out rounds (a full-corpus fold is thousands)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda but no GPU is visible")
    if args.threads > 1:
        print(f"WARNING: {args.threads} torch threads; on the dev laptop use 1", flush=True)
    out = Path(args.out).expanduser(); out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    g = hd.load_any(args.games, args.bank, args.shards)
    feat = hq.Feat.parse(args.feat + (",act" if args.act_ids else ""))
    corp = hq.Corpus(g, K=args.K, feat=feat)
    tr_ok, va_ok, te_ok = split_rows(g, args.folds, args.fold, not args.val_any_hand)

    def pick_segs(ok):
        segs = corp.segments(ok, min_len=args.burn + 8)
        if len(segs) > args.max_val_rounds:
            pick = np.random.default_rng(0).choice(len(segs), args.max_val_rounds, replace=False)
            segs = [segs[i] for i in sorted(pick)]
        return segs

    va_segs, te_segs = pick_segs(va_ok), (pick_segs(te_ok) if te_ok.any() else [])
    n_players = lambda m: len(np.unique(g.groups()[m & (g.seg >= 0)]))
    print(f"{len(g)} decisions, {len(np.unique(g.E))} replays; features {feat.asdict()}; "
          f"train rounds {len(corp.segments(tr_ok, args.W + 1))} ({n_players(tr_ok)} players), "
          f"val rounds {len(va_segs)} ({n_players(va_ok)} players), test rounds {len(te_segs)} ({n_players(te_ok)} players); "
          f"setup {time.time()-t0:.0f}s", flush=True)
    print("data:", json.dumps(hd.describe(g)), flush=True)

    report = {"args": vars(args), "variants": {}}
    for variant in args.variants.split(","):
        torch.manual_seed(args.seed)
        model = hq.HitQ(corp.d_in, args.d, args.dd, args.K, use_actions=(variant == "real"),
                        dropout=args.dropout, ints=hq.int_spec(feat))
        model.to(args.device)
        nparam = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        sampler = hq.Sampler(corp, tr_ok, args.W, args.burn, args.npos, seed=args.seed)  # same batches
        log = open(out / f"{variant}.log.jsonl", "w")
        print(f"[{variant}] {nparam} params", flush=True)
        t1 = time.time()
        done, best, best_step, stale = 0, float("inf"), 0, 0
        for step in range(args.steps):
            for gp in opt.param_groups:
                gp["lr"] = cosine(step, args.steps, args.lr)
            model.train()
            loss, parts = hq.train_loss(model, sampler.batch(args.batch))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            done = step + 1
            rec = {"step": step, "loss": float(loss.detach()), **parts}
            timeout = args.max_hours and (time.time() - t1) > args.max_hours * 3600
            stop = False
            if done % args.eval_every == 0 or done == args.steps or timeout:
                pr = hq.predict_rounds(model, corp, va_segs, j=1)      # the causal gate: ONE chunk given
                rec["val_j1"] = hq.score(pr)
                rec["val_j1_neutral"] = hq.score(pr, pr["neutral"])
                cur = rec["val_j1_neutral"].get("nll", float("inf"))
                if cur < best:                                         # keep the BEST by val j=1 neutral loss
                    best, best_step, stale = cur, done, 0
                    save_ckpt(out / f"{variant}.pt", model, corp, args, variant, done, "best", cur)
                else:
                    stale += 1
                    stop = bool(args.patience and stale >= args.patience)
                print(f"[{variant}] step {done}/{args.steps} loss {float(loss.detach()):.3f} "
                      f"val(j=1) nll {rec['val_j1']['nll']:.4f} neutral {cur:.4f} best {best:.4f}@{best_step} "
                      f"({(time.time()-t1)/done:.2f}s/step)", flush=True)
            if done % args.save_every == 0:
                save_ckpt(out / f"{variant}.last.pt", model, corp, args, variant, done, "periodic")
            log.write(json.dumps(rec) + "\n"); log.flush()
            if timeout or stop:
                print(f"[{variant}] stopping at step {done}: " + ("--max-hours" if timeout else f"patience {args.patience}"), flush=True)
                break
        save_ckpt(out / f"{variant}.last.pt", model, corp, args, variant, done, "final")
        ck = torch.load(out / f"{variant}.pt", map_location="cpu")        # report the BEST checkpoint, not the last
        model.load_state_dict(ck["state"]); model.to(args.device)
        res = {"params": nparam, "steps": done, "best_step": best_step, "sec_per_step": (time.time() - t1) / max(done, 1)}
        for split, segs in (("val", va_segs), ("test", te_segs)):
            if not segs:
                continue
            res[split] = {}
            for j in sorted({1, 2, args.K}):
                pr = hq.predict_rounds(model, corp, segs, j=j)
                cir = pr["cirno"]
                res[split][f"j{j}"] = {"all": hq.score(pr), "neutral": hq.score(pr, pr["neutral"]),
                                       "cirno_neutral": hq.score(pr, pr["neutral"] & cir)}
        report["variants"][variant] = res
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()
