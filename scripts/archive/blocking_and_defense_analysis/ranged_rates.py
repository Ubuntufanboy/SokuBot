"""How often is Cirno hit, and how often does she block, with the opponent far? Bot vs humans.

    python -m scripts.archive.blocking_and_defense_analysis.ranged_rates --captures /scratch/$USER/matchup-diag-bc \
        --bank /scratch/$USER/bc-bank [--replays 300]

The anchor for the `ranged_block` weight (state_reward.py), measured with the reward's own
definition (`state_reward.ranged_events`: the opponent 0.3 stage widths away or more at both ends
of a 5-tick decision step). Per decision, per opponent: HP lost, HP lost at range, the share of
steps that take a ranged hit and the median size of one, guard onsets at range, and HP dealt (the
damage signal every shaping weight is quoted against). Captures as in scripts/archive/blocking_and_defense_analysis/damage_sources: the
bot's recorded vs-COM games (P1 = the bot) and Cirno players in the BC bank against the same
characters.

The rule for the weight, fixed before the numbers (2026-10-07):
    ranged_block = min(0.25 x the median ranged hit,
                       0.10 x HP dealt per decision / the human ranged-onset rate)
A block is worth a quarter of a typical hit it may have stopped, and a bot that blocked at range as
often as humans do would draw at most a tenth of its damage signal from the bonus. Both are
reported, per zoner and pooled over them.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from scripts.archive.blocking_and_defense_analysis.damage_sources import NAMES, bot_capture
from sokubot.data.state import CH
from sokubot.rl.state_reward import StateRewardConfig, ranged_events

ZONERS = (4, 7, 8, 10)          # Patchouli, Yuyuko, Yukari, Reisen


def tally(S: np.ndarray, me: int, round_id: np.ndarray, out: dict) -> None:
    """S [T, 2, C] raw at one row per decision step -> accumulates into `out`."""
    states = torch.from_numpy(np.array(S, np.float32))[None]
    side = torch.tensor([me])
    lost_far, onsets, far = (x[0].numpy() for x in ranged_events(states, side,
                                                                  StateRewardConfig()))
    same = round_id[1:] == round_id[:-1]
    hp = S[:, me, CH["hp"]]
    them = S[:, 1 - me, CH["hp"]]
    out["decisions"] += float(same.sum())
    out["lost"] += float((np.clip(hp[:-1] - hp[1:], 0, None) * same).sum())
    out["dealt"] += float((np.clip(them[:-1] - them[1:], 0, None) * same).sum())
    out["ranged_lost"] += float((lost_far * same).sum())
    out["ranged_onsets"] += float((onsets * same).sum())
    out["far_steps"] += float((far * same).sum())
    hits = lost_far[same & (lost_far > 0)]
    out["ranged_hit_steps"] += float(len(hits))
    out.setdefault("hit_sizes", []).extend(hits.tolist())


def summary(t: dict) -> dict:
    n = max(t["decisions"], 1.0)
    sizes = t.get("hit_sizes", [])
    return {"decisions": int(t["decisions"]), "lost_per_dec": t["lost"] / n,
            "dealt_per_dec": t["dealt"] / n, "ranged_lost_per_dec": t["ranged_lost"] / n,
            "ranged_share_of_lost": t["ranged_lost"] / max(t["lost"], 1e-9),
            "ranged_hit_rate": t["ranged_hit_steps"] / n,
            "median_ranged_hit": float(np.median(sizes)) if sizes else None,
            "ranged_onsets_per_dec": t["ranged_onsets"] / n, "far_frac": t["far_steps"] / n,
            "ranged_lost_per_far": t["ranged_lost"] / max(t["far_steps"], 1.0),
            "onsets_per_far": t["ranged_onsets"] / max(t["far_steps"], 1.0)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--captures", type=Path, nargs="+", required=True,
                    help="dirs of <name>_c<opponent>/out0/*/inputs.csv, one per policy")
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--replays", type=int, default=300, help="human replays per opponent")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    tabs: dict[str, dict[int, dict]] = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    opps = set()
    for root in a.captures:
        for d in sorted(root.iterdir()):
            if not d.is_dir() or "_c" not in d.name:
                continue
            opp = int(d.name.rsplit("_c", 1)[1])
            opps.add(opp)
            for f in d.glob("out0/*/inputs.csv"):
                S, _, rid = bot_capture(f)
                tally(S, 0, rid, tabs[f"bot:{root.name}"][opp])
    reps = json.loads((a.bank / "replays.json").read_text())
    Sb = np.load(a.bank / "S.npy", mmap_mode="r")
    R0 = np.load(a.bank / "R0.npy", mmap_mode="r")
    for opp in sorted(opps):
        pool = [r for r in reps if r["chars"][1 - r["side"]] == opp]
        for r in rng.choice(pool, size=min(a.replays, len(pool)), replace=False):
            o, n = r["offset"], r["decisions"]
            tally(np.asarray(Sb[o:o + n], np.float32), r["side"], np.asarray(R0[o:o + n]),
                  tabs["human"][opp])

    res: dict = {}
    cols = ("decisions", "lost_per_dec", "dealt_per_dec", "ranged_share_of_lost",
            "ranged_hit_rate", "median_ranged_hit", "ranged_onsets_per_dec", "far_frac",
            "ranged_lost_per_far", "onsets_per_far")
    print(f"{'who':28s} {'opponent':10s} " + " ".join(f"{c[:14]:>14s}" for c in cols))
    for who in sorted(tabs):
        pooled: dict = defaultdict(float)
        for opp in sorted(tabs[who]):
            t = tabs[who][opp]
            if opp in ZONERS:
                for k, v in t.items():
                    if k == "hit_sizes":
                        pooled.setdefault("hit_sizes", []).extend(v)
                    else:
                        pooled[k] += v
            res.setdefault(who, {})[NAMES[opp]] = s = summary(t)
            print(f"{who:28s} {NAMES[opp]:10s} " + " ".join(
                f"{'-' if s[c] is None else (f'{s[c]:14,d}' if c == 'decisions' else f'{s[c]:14.5f}')}"
                for c in cols))
        if pooled:
            res[who]["zoners"] = s = summary(pooled)
            print(f"{who:28s} {'ZONERS':10s} " + " ".join(
                f"{'-' if s[c] is None else (f'{s[c]:14,d}' if c == 'decisions' else f'{s[c]:14.5f}')}"
                for c in cols))

    h = res.get("human", {}).get("zoners")
    bots = [w for w in res if w.startswith("bot:") and "zoners" in res[w]]
    if h and bots:
        b = res[bots[0]]["zoners"]
        by_hit = 0.25 * (b["median_ranged_hit"] or 0.0)
        by_budget = 0.10 * b["dealt_per_dec"] / max(h["ranged_onsets_per_dec"], 1e-9)
        res["ranged_block"] = {"by_hit": by_hit, "by_budget": by_budget,
                               "chosen": min(by_hit, by_budget), "bot": bots[0]}
        print(f"\nranged_block: 0.25 x median ranged hit ({bots[0]}) = {by_hit:.5f}; 0.10 x dealt "
              f"{b['dealt_per_dec']:.5f} / human onsets {h['ranged_onsets_per_dec']:.5f} = "
              f"{by_budget:.5f}  ->  {min(by_hit, by_budget):.5f}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
