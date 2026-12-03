"""One yardstick for Cirno against an opponent, from per-tick captures: humans, the COM, or a cloned
opponent in versus.

    python -m scripts.matchup_profile --name human-vs-yuyuko --bank /scratch/$USER/bc-bank \
        --captures /scratch/$USER/statecap-soku --opponent 7 [--n 300]
    python -m scripts.matchup_profile --name bot-vs-com --dirs '/scratch/$USER/vscom-eval/ppo-ind-*_c7'

Per side-of-Cirno capture (one row per game tick after dedup on battle_frame), over FIGHT ticks:
  damage taken / dealt per second (HP fractions over fight seconds), real hit sequences per
  minute (a sequence = HP drops with < 60 ticks between them; chip through a guard excluded),
  rounds and Cirno's round wins (who reached 0 first; with --profile-other, the other chair's), the share of time Cirno is committed
  (dash, attack, skill, spell) or in blockstun, and REACTIVITY: how often the opponent starts an
  attack (an action entering 300-699) within 20 ticks of Cirno starting a commitment, against
  within 20 ticks of a random free tick, and the ratio of the two.

Made 2026-10-08 for the BC Yuyuko opponent: does the bot's damage-taken gap vs the COM zoners show
up against human-like play? This is the measure the three opponents (COM, BC clone, humans) share.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.flicker_eval import CLASSES, COMMITTED, GAP, action_class

FREE, BLK = CLASSES.index("free"), CLASSES.index("blockstun")
COMMIT = np.isin(np.arange(len(CLASSES)), [CLASSES.index(c) for c in COMMITTED])
WINDOW = 20


def read(f: str, me: int) -> dict:
    op = gzip.open if f.endswith(".gz") else open
    with op(f, "rt") as fh:
        header = fh.readline().strip().split(",")
        body = fh.read()
    col = {c: i for i, c in enumerate(header)}
    m, t = f"p{me + 1}_", f"p{2 - me}_"
    names = ("battle_frame", m + "hp", t + "hp", m + "action", t + "action")
    vals = np.fromstring(body.replace("\n", ","), dtype=np.float64, sep=",")
    n = len(vals) // len(header)
    arr = vals[:n * len(header)].reshape(n, len(header))[:, [col[c] for c in names]]
    bf = arr[:, 0]
    keep = np.r_[True, bf[1:] != bf[:-1]]
    return dict(zip(("bf", "hp", "hp2", "a_me", "a_op"), arr[keep].T))


def tally(d: dict, acc: dict, rng) -> None:
    bf, hp, hp2 = d["bf"], d["hp"], d["hp2"]
    if len(bf) < 100:
        return
    rid = np.r_[0, np.cumsum(bf[1:] < bf[:-1])]
    same = np.r_[False, rid[1:] == rid[:-1]]
    fight = same & (hp > 0) & (hp2 > 0)
    acc["ticks"] += fight.sum()
    lost = np.where(same, np.clip(np.r_[0, hp[:-1] - hp[1:]], 0, None), 0)
    dealt = np.where(same, np.clip(np.r_[0, hp2[:-1] - hp2[1:]], 0, None), 0)
    acc["taken"] += lost.sum() / 1e4
    acc["dealt"] += dealt.sum() / 1e4
    for r in np.unique(rid):
        h1, h2 = hp[rid == r], hp2[rid == r]
        k1, k2 = np.flatnonzero(h1 <= 0), np.flatnonzero(h2 <= 0)
        if len(k1) or len(k2):
            acc["rounds"] += 1
            acc["won"] += (len(k2) > 0) and (not len(k1) or k2[0] < k1[0])
    cls = action_class(d["a_me"])
    acc["committed"] += (fight & COMMIT[cls]).sum()
    acc["blockstun"] += (fight & (cls == BLK)).sum()
    hits, i = np.flatnonzero(lost > 0), 0
    while i < len(hits):
        s = hits[i]
        j, e = i, s
        while j < len(hits) and hits[j] - e < GAP and rid[hits[j]] == rid[s]:
            e = hits[j]
            j += 1
        i = j
        if cls[s] != BLK and cls[s - 1] != BLK:
            acc["hits"] += 1
    op_att = (d["a_op"] >= 300) & (d["a_op"] < 700)
    starts = fight & op_att & ~np.r_[False, op_att[:-1]]
    soon = np.zeros(len(bf), bool)                       # an opponent attack starts in (t, t+W]
    cs = np.r_[0, np.cumsum(starts)]
    idx = np.arange(len(bf))
    soon = (cs[np.minimum(idx + WINDOW + 1, len(bf))] - cs[idx + 1]) > 0
    commit_start = fight & COMMIT[cls] & np.r_[False, cls[:-1] == FREE]
    free = np.flatnonzero(fight & (cls == FREE))
    acc["c_starts"] += commit_start.sum()
    acc["c_soon"] += (commit_start & soon).sum()
    if len(free):
        pick = rng.choice(free, size=min(len(free), 2 * int(commit_start.sum()) + 1))
        acc["f_n"] += len(pick)
        acc["f_soon"] += soon[pick].sum()


def report(name: str, acc: dict) -> dict:
    sec = acc["ticks"] / 60.0
    out = {"name": name, "fight_min": sec / 60, "taken_per_s": acc["taken"] / sec,
           "dealt_per_s": acc["dealt"] / sec, "rounds": int(acc["rounds"]),
           "round_win": acc["won"] / max(acc["rounds"], 1), "hits_per_min": acc["hits"] / (sec / 60),
           "committed": acc["committed"] / acc["ticks"], "blockstun": acc["blockstun"] / acc["ticks"],
           "react_after_commit": acc["c_soon"] / max(acc["c_starts"], 1),
           "react_after_free": acc["f_soon"] / max(acc["f_n"], 1)}
    out["reactivity"] = out["react_after_commit"] / max(out["react_after_free"], 1e-9)
    print(f"{name:28s} {out['fight_min']:7.1f} min | taken {out['taken_per_s']:.4f}/s dealt"
          f" {out['dealt_per_s']:.4f}/s | rounds {out['rounds']:4d} Cirno won {out['round_win']:.2f} |"
          f" real hits {out['hits_per_min']:5.2f}/min | committed {out['committed']:.2f} blockstun"
          f" {out['blockstun']:.3f} | opponent attacks <=20t after a commitment"
          f" {out['react_after_commit']:.3f} vs after a free tick {out['react_after_free']:.3f}"
          f" (x{out['reactivity']:.2f})", flush=True)
    return out


def capture_files(dirs, bank, captures, opponent: int, n: int, other: bool,
                  rng) -> list[tuple[str, int]]:
    """-> [(capture, the profiled side)]: eval capture dirs (Cirno = P1), then a sample of n human
    replays against `opponent` from the bank. `rng`'s first draw picks the replays, so a fresh
    generator with the same seed gives the same sample in every script that calls this."""
    files: list[tuple[str, int]] = []
    for pat in dirs:
        for d in glob.glob(str(Path(pat).expanduser())):
            files += [(f, int(other)) for f in glob.glob(f"{d}/out*/*/inputs.csv")]
    if bank:
        reps = json.loads((bank / "replays.json").read_text())
        where = {p.split("/")[-2]: p for p in glob.glob(str(captures / "w*" / "*" / "inputs.csv.gz"))}
        pool = [r for r in reps if r["chars"][1 - r["side"]] == opponent and r["dir"] in where]
        for k in rng.choice(len(pool), size=min(n, len(pool)), replace=False):
            side = pool[k]["side"]
            files.append((where[pool[k]["dir"]], 1 - side if other else side))
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--dirs", nargs="*", default=[], help="eval capture dirs (Cirno = P1); globs ok")
    ap.add_argument("--bank", type=Path, default=None, help="human replays: the Cirno bank's replays.json")
    ap.add_argument("--captures", type=Path, default=None, help="human replay captures (statecap)")
    ap.add_argument("--opponent", type=int, default=7)
    ap.add_argument("--profile-other", action="store_true",
                    help="profile the OTHER chair (Cirno's opponent: P2 in --dirs, the non-Cirno "
                    "side in replays), e.g. to compare a cloned Yuyuko with human Yuyuko players")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    acc: dict = defaultdict(float)
    files = capture_files(a.dirs, a.bank, a.captures, a.opponent, a.n, a.profile_other, rng)
    for f, me in files:
        tally(read(f, me), acc, rng)
    out = report(a.name, acc)
    out["files"] = len(files)
    if a.json:
        a.json.write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
