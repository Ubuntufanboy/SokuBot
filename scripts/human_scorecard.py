"""Discipline scorecard of one chair's play: how it presses buttons, what it blocks, how it border-escapes.

    python -m scripts.human_scorecard --bank data/bc-bank --captures data/statecap-soku \
        --per-league 700 --per-player 20 --workers 8 --json scorecard-human.json
    python -m scripts.human_scorecard --files cap1/inputs.csv.gz:0 cap2/inputs.csv:1       # side after the colon
    python -m scripts.human_scorecard --botlog ~/sokubot-ratings/clip-1022-actions.jsonl --bot-side 2

Written for a Cirno pro's tips (2026-10-22): "you press way too much", "blocking should be your default",
"BE command normals". One definition for human captures and the bot's `play_vs_bot --actions` logs:

  FIGHT ticks   rows of a round (battle_frame resets split rounds) while both players are alive.
  PRESS         a rising edge of a, b, c, d, change or spell. HOLD = consecutive ticks one button stays down.
  CONTACT       on the 5-tick decision grid (action id sampled every 5th fight tick, as the bot's log does),
                a new entry into hitstun (ids 50-149) or blockstun (150-166) from a non-stun action.
  INPUT-IDLE    a run of ticks with none of the ten inputs held. FREE RUN: decisions with action id < 50.
  BORDER ESCAPE per blockstun episode (a run of ticks with action id 150-166): the D rising edges over the
                episode plus the first non-block tick (the cancel row carries its own input). ATTEMPT = >= 2.
                "right" = the capture's `guarding` flag at the episode's first tick (a right-block; BE only
                works there), "wrong" = `wrongblock`. The action id after an attempt and the spirit change
                (spirit / max_spirit, from the tick before the episode to 6 ticks after it) are tallied against
                episodes with no D at all, so the BE action id and its orb cost show up as the difference.

Everything is summed into one flat {key: float} dict per league so workers can add them.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np

BUTTONS = ("up", "down", "left", "right", "a", "b", "c", "d", "change", "spell")
ACT = ("a", "b", "c", "d", "change", "spell")
HIT_LO, HIT_HI, BLK_LO, BLK_HI = 50, 150, 150, 167
HOLD_CAP = 60


def parse(path: str) -> tuple[dict, np.ndarray]:
    """inputs.csv(.gz) -> ({column: index}, float32 [rows, cols]), rows deduplicated on battle_frame."""
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt") as fh:
        header = fh.readline().strip().split(",")
        body = fh.read()
    vals = np.fromstring(body.replace("\n", ","), dtype=np.float32, sep=",")
    n = len(vals) // len(header)
    arr = vals[:n * len(header)].reshape(n, len(header))
    col = {c: i for i, c in enumerate(header)}
    if n:
        arr = arr[np.r_[True, arr[1:, col["battle_frame"]] != arr[:-1, col["battle_frame"]]]]
    return col, arr


def _runs(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Starts and ends (exclusive) of the runs of True in a bool vector."""
    d = np.diff(np.r_[0, x.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _round(add, B: dict, act, guard, wrong, sp, x_me, x_opp):
    """Everything for one round's fight ticks; B maps each button to its bool vector over those ticks."""
    n = len(act)
    add("ticks", n)
    add("rounds", 1)
    # --- presses and holds ---
    for b in ACT:
        s, e = _runs(B[b])
        add(f"edge:{b}", len(s))
        add("edges", len(s))
        for length in np.minimum(e - s, HOLD_CAP):
            add(f"hold:{int(length)}", 1)
    # --- input-idle runs ---
    s, e = _runs(~np.any([B[b] for b in BUTTONS], axis=0))
    for length in e - s:
        for sec in (1, 2, 3):
            if length >= 60 * sec:
                add(f"idle_ge{sec}s", 1)
    # --- contacts and free runs on the 5-tick grid ---
    ids = act[5::5]
    add("dec", len(ids))
    add("id_ticks", n)
    cls = np.where((ids >= HIT_LO) & (ids < HIT_HI), 1, np.where((ids >= BLK_LO) & (ids < BLK_HI), 2, 0))
    stun = cls > 0
    entry = stun & ~np.r_[True, stun[:-1]]
    add("hit", int((entry & (cls == 1)).sum()))
    add("block", int((entry & (cls == 2)).sum()))
    s, e = _runs(ids < 50)
    for length in e - s:
        for sec in (2, 3):
            if length >= 12 * sec:
                add(f"free_ge{sec}s", 1)
    # --- border escapes ---
    d = B["d"]
    rise = d & ~np.r_[False, d[:-1]]
    s, e = _runs((act >= BLK_LO) & (act < BLK_HI))
    for a, z in zip(s, e):
        kind = "right" if guard[a] > 0.5 else "wrong" if wrong[a] > 0.5 else "other"
        w_end = min(z, n - 1)                              # the first non-block tick carries the cancel's input
        nr = int(rise[a:w_end + 1].sum())
        nxt = int(act[z]) if z < n else -1
        dsp = float(sp[min(z + 6, n - 1)] - sp[max(a - 1, 0)])
        bin_ = f"{round(np.clip(dsp, -1, 1) / 0.05) * 0.05:.2f}"
        add(f"ep:{kind}", 1)
        add(f"ep_len_sum:{kind}", z - a)
        if nr >= 1:
            add(f"ep_d1:{kind}", 1)
        if kind != "right":
            continue
        if nr >= 2:
            add("att", 1)
            add(f"att_next:{nxt}", 1)
            add(f"att_sp:{bin_}", 1)
            t = a + int(np.flatnonzero(rise[a:w_end + 1])[-1])         # the press that triggers it
            away = 1.0 if x_me[t] >= x_opp[t] else -1.0                # +1: away is to the right
            held = []
            if B["left"][t] or B["right"][t]:
                held.append("bk" if (B["right"][t] if away > 0 else B["left"][t]) else "fw")
            if B["up"][t]:
                held.append("up")
            if B["down"][t]:
                held.append("dn")
            add(f"att_dir:{'+'.join(held) or 'none'}", 1)
        elif nr == 0:
            add(f"ctl_next:{nxt}", 1)
            add(f"ctl_sp:{bin_}", 1)


def scorecard_capture(job: tuple) -> tuple[str, dict]:
    """One raw capture, one chair (`me`: 0 = P1) -> (label, summed keys). A bad file is counted and skipped."""
    path, me, label = job
    agg: dict = collections.defaultdict(float)
    add = lambda k, v=1: agg.__setitem__(k, agg[k] + v)
    try:
        col, arr = parse(path)
        m, t = f"p{me + 1}_", f"p{2 - me}_"
        c = lambda name: arr[:, col[name]].astype(np.float64)
        bf, hp, hp2 = c("battle_frame"), c(m + "hp"), c(t + "hp")
        act = c(m + "action").astype(np.int64)
        btn = {b: c(m + b) > 0.5 for b in BUTTONS}
        sp = c(m + "spirit") / np.maximum(c(m + "max_spirit"), 1.0)
        guard, wrong = c(m + "guarding"), c(m + "wrongblock")
        x_me, x_opp = c(m + "x"), c(t + "x")
        rnd = np.r_[0, np.cumsum(bf[1:] < bf[:-1])]
        alive = (hp > 0) & (hp2 > 0)
        for k in np.unique(rnd):
            ix = np.flatnonzero((rnd == k) & alive)
            if len(ix) >= 60:
                _round(add, {b: v[ix] for b, v in btn.items()}, act[ix], guard[ix], wrong[ix], sp[ix],
                       x_me[ix], x_opp[ix])
        add("files", 1)
    except Exception as e:                                 # noqa: BLE001 -- one bad capture, one skip
        add(f"skip:{type(e).__name__}", 1)
    return label, dict(agg)


def scorecard_botlog(path: Path, side: int) -> dict:
    """A play_vs_bot --actions log: decisions are [dist, P1 5 words, P2 5 words, P1 id, P2 id]; side 1 or 2.
    Presses, holds and idle runs use every round; contacts and free runs need the action ids (newer logs)."""
    agg: dict = collections.defaultdict(float)
    add = lambda k, v=1: agg.__setitem__(k, agg[k] + v)
    for ln in Path(path).read_text().splitlines():
        r = json.loads(ln)
        dec = r["dec"]
        words = np.array([d[side] for d in dec], dtype=np.int64).reshape(-1)
        B = {b: ((words >> i) & 1).astype(bool) for i, b in enumerate(BUTTONS)}
        have_ids = len(dec[0]) >= 5
        ids = np.array([d[2 + side] for d in dec]) if have_ids else None
        n = len(words)
        add("ticks", n)
        add("rounds", 1)
        for b in ACT:
            s, e = _runs(B[b])
            add(f"edge:{b}", len(s))
            add("edges", len(s))
            for length in np.minimum(e - s, HOLD_CAP):
                add(f"hold:{int(length)}", 1)
        s, e = _runs(~np.any([B[b] for b in BUTTONS], axis=0))
        for length in e - s:
            for sec in (1, 2, 3):
                if length >= 60 * sec:
                    add(f"idle_ge{sec}s", 1)
        if have_ids:
            add("dec", len(ids) - 1)
            add("id_ticks", n)
            cls = np.where((ids >= HIT_LO) & (ids < HIT_HI), 1, np.where((ids >= BLK_LO) & (ids < BLK_HI), 2, 0))
            stun = cls > 0
            entry = stun[1:] & ~stun[:-1]
            add("hit", int((entry & (cls[1:] == 1)).sum()))
            add("block", int((entry & (cls[1:] == 2)).sum()))
            s, e = _runs(ids < 50)
            for length in e - s:
                for sec in (2, 3):
                    if length >= 12 * sec:
                        add(f"free_ge{sec}s", 1)
    add("files", 1)
    return dict(agg)


# ------------------------------------------------------------------------------------------ report
def report(label: str, g: dict) -> None:
    ticks = g.get("ticks", 0)
    if not ticks:
        print(f"{label}: no fight ticks"); return
    mins = ticks / 3600
    holds = np.array([g.get(f"hold:{i}", 0) for i in range(1, HOLD_CAP + 1)])
    n_h = holds.sum()
    med = int(np.searchsorted(np.cumsum(holds), n_h / 2) + 1) if n_h else 0
    print(f"\n== {label}: {int(g.get('files', 0))} captures, {int(g.get('rounds', 0))} rounds, {mins:.1f} fight minutes")
    print(f"   presses/s {g['edges'] / (ticks / 60):.2f}  (" + " ".join(
        f"{b} {g.get(f'edge:{b}', 0) / (ticks / 60):.2f}" for b in ACT) + ")")
    if n_h:
        print(f"   holds: median {med} ticks, {100 * holds[:2].sum() / n_h:.0f}% last <= 2 ticks, "
              f"{100 * holds[9:].sum() / n_h:.0f}% last >= 10 ticks")
    if g.get("dec"):
        tot = g.get("hit", 0) + g.get("block", 0)
        im = g.get("id_ticks", ticks) / 3600            # a bot log's early rounds carry no action ids
        print(f"   contacts {tot / im:.1f}/min: hit {int(g.get('hit', 0))}, blocked {int(g.get('block', 0))} "
              f"-> blocked {100 * g.get('block', 0) / max(tot, 1):.0f}% of contacts  ({im:.1f} min with ids)")
        print(f"   per 10 min: free runs >= 2 s {10 * g.get('free_ge2s', 0) / im:.1f}, >= 3 s "
              f"{10 * g.get('free_ge3s', 0) / im:.1f}")
    print(f"   per 10 min: input-idle runs >= 1 s {10 * g.get('idle_ge1s', 0) / mins:.1f}, >= 2 s "
          f"{10 * g.get('idle_ge2s', 0) / mins:.1f}, >= 3 s {10 * g.get('idle_ge3s', 0) / mins:.1f}")
    ep = {k: g.get(f"ep:{k}", 0) for k in ("right", "wrong", "other")}
    if sum(ep.values()):
        print(f"   blockstun episodes: right {int(ep['right'])}, wrong {int(ep['wrong'])}, other {int(ep['other'])}"
              f" | with >=1 D tap: right {int(g.get('ep_d1:right', 0))}")
    if ep["right"]:
        att = g.get("att", 0)
        print(f"   BORDER ESCAPE attempts (>= 2 D taps in a right-block episode): {int(att)} = "
              f"{100 * att / ep['right']:.1f}% of right-block episodes ({att / mins:.2f}/min)")
        top = lambda p: sorted(((k[len(p):], v) for k, v in g.items() if k.startswith(p)),
                               key=lambda kv: -kv[1])[:6]
        for name, p in (("action id after an attempt", "att_next:"), ("action id after a plain block", "ctl_next:"),
                        ("spirit change, attempts (bin: n)", "att_sp:"), ("spirit change, plain blocks", "ctl_sp:"),
                        ("direction held on the triggering tap", "att_dir:")):
            print(f"      {name}: " + ", ".join(f"{k}: {int(v)}" for k, v in top(p)))


def sample_files(bank: Path, captures: Path, per_league: int, per_player: int, seed: int) -> list:
    reps = json.loads((bank / "replays.json").read_text())
    where = {p.split("/")[-2]: p for p in __import__("glob").glob(str(captures / "w*" / "*" / "inputs.csv.gz"))}
    rng = random.Random(seed)
    by_league: dict = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in reps:
        if r["dir"] in where:
            by_league[r.get("league", "?")][r.get("player", -1)].append(r)
    jobs = []
    for league, players in sorted(by_league.items()):
        pool = []
        for plist in players.values():
            rng.shuffle(plist)
            pool += plist[:per_player]                        # a cap per player: no one player is the league
        rng.shuffle(pool)
        jobs += [(where[r["dir"]], r["side"], league) for r in pool[:per_league]]
        print(f"{league}: {len(players)} players, {sum(len(v) for v in players.values())} replays, "
              f"sampled {min(len(pool), per_league)}", flush=True)
    return jobs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", type=Path)
    ap.add_argument("--captures", type=Path)
    ap.add_argument("--per-league", type=int, default=700)
    ap.add_argument("--per-player", type=int, default=20)
    ap.add_argument("--files", nargs="*", default=[], help="PATH:SIDE captures (side 0 = P1)")
    ap.add_argument("--botlog", type=Path)
    ap.add_argument("--bot-side", type=int, default=2, help="1 = P1 (you), 2 = P2 (the bot)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    out: dict = {}
    if a.botlog:
        out["botlog"] = scorecard_botlog(a.botlog, a.bot_side)
    jobs = [(p, int(s), "files") for p, s in (f.rsplit(":", 1) for f in a.files)]
    if a.bank:
        jobs += sample_files(a.bank, a.captures, a.per_league, a.per_player, a.seed)
    if jobs:
        agg: dict = collections.defaultdict(lambda: collections.defaultdict(float))
        with Pool(a.workers) as pool:
            for k, (label, d) in enumerate(pool.imap_unordered(scorecard_capture, jobs, chunksize=4), 1):
                for key, v in d.items():
                    agg[label][key] += v
                    agg["ALL"][key] += v
                if k % 200 == 0:
                    print(f"  {k}/{len(jobs)} captures", flush=True)
        out.update({k: dict(v) for k, v in agg.items()})
    for label, g in out.items():
        report(label, g)
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
