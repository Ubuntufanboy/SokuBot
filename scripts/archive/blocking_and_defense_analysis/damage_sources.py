"""Where does Cirno's HP go? Damage split into bullets at range vs close combat, bot vs humans.

    python -m scripts.archive.blocking_and_defense_analysis.damage_sources --captures /scratch/$USER/matchup-diag-bc \
        --bank /scratch/$USER/bc-bank [--replays 300]

Every drop in Cirno's HP is attributed by the situation just before it:
    bullet at range   an opponent live-hitbox object within 0.12 stage widths of Cirno, and the
                      opponent itself 0.3 stage widths away or more
    close combat      the opponent within 0.3 stage widths
    other             neither (beams and effects the object walk does not report, long-range hits)
For the BOT: its recorded vs-COM games (scripts/vscom_play --capture, P1 = the bot), judged at
5-tick steps -- the BC bank's granularity -- so they compare with the HUMANS: Cirno players in the
bank's replays against the same characters. HP is a fraction of a full bar, per round.

Asked 2026-10-07: how much of what the bot loses to zoners is bullets fired from range?
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from sokubot.data.state import CH, PROJ_FEATURES, RowParser

PF = {f: i for i, f in enumerate(PROJ_FEATURES)}
NAMES = ["Reimu", "Marisa", "Sakuya", "Alice", "Patchouli", "Youmu", "Remilia", "Yuyuko",
         "Yukari", "Suika", "Reisen", "Aya", "Komachi", "Iku", "Tenshi", "Sanae", "Cirno",
         "Meiling", "Utsuho", "Suwako"]
STEP = 5


def attribute(S: np.ndarray, P: np.ndarray, me: int, round_id: np.ndarray) -> dict:
    """S [T, 2, C], P [T, 2, K, F] at one step per row; -> HP lost per category and round count."""
    them = 1 - me
    hp = S[:, me, CH["hp"]]
    drop = np.zeros(len(hp))
    same = round_id[1:] == round_id[:-1]
    drop[:-1] = np.where(same, np.clip(hp[:-1] - hp[1:], 0, None), 0.0)
    d_char = np.abs(S[:, me, CH["dx"]])
    po = P[:, them]
    live = (po[..., PF["present"]] > 0) & (po[..., PF["hb"]] > 0)
    dist = np.sqrt(po[..., PF["dx"]] ** 2 + po[..., PF["dy"]] ** 2)
    d_b = np.where(live, dist, 99.0).min(-1)
    cat = np.where(d_char < 0.3, "close combat",
                   np.where(d_b < 0.12, "bullet at range", "other"))
    res = {c: float(drop[cat == c].sum()) for c in ("bullet at range", "close combat", "other")}
    res["rounds"] = int(len(np.unique(round_id)))
    return res


def bot_capture(path: Path):
    lines = path.read_text().splitlines()
    rp = RowParser(lines[0])
    col = {c: i for i, c in enumerate(lines[0].split(","))}
    S, P, bf = [], [], []
    for k, ln in enumerate(lines[1:]):
        if k % STEP:
            continue
        s, p, _ = rp.parse_full(ln)
        S.append(s), P.append(p), bf.append(float(ln.split(",")[col["battle_frame"]]))
    S, P, bf = np.stack(S), np.stack(P), np.array(bf)
    round_id = np.concatenate([[0], np.cumsum(bf[1:] < bf[:-1])])
    return S, P, round_id


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--captures", type=Path, required=True)
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--replays", type=int, default=300, help="human replays per opponent")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    bot: dict[int, dict] = defaultdict(lambda: defaultdict(float))
    for d in sorted(a.captures.iterdir()):
        if not d.is_dir() or "_c" not in d.name:
            continue
        opp = int(d.name.rsplit("_c", 1)[1])
        for f in d.glob("out0/*/inputs.csv"):
            S, P, rid = bot_capture(f)
            for k, v in attribute(S, P, 0, rid).items():
                bot[opp][k] += v
    reps = json.loads((a.bank / "replays.json").read_text())
    Sb = np.load(a.bank / "S.npy", mmap_mode="r")
    Pb = np.load(a.bank / "P.npy", mmap_mode="r")
    R0 = np.load(a.bank / "R0.npy", mmap_mode="r")
    human: dict[int, dict] = defaultdict(lambda: defaultdict(float))
    for opp in bot:
        pool = [r for r in reps if r["chars"][1 - r["side"]] == opp]
        for r in rng.choice(pool, size=min(a.replays, len(pool)), replace=False):
            o, n = r["offset"], r["decisions"]
            S = np.asarray(Sb[o:o + n], dtype=np.float32)
            P = np.asarray(Pb[o:o + n], dtype=np.float32)
            for k, v in attribute(S, P, r["side"], np.asarray(R0[o:o + n])).items():
                human[opp][k] += v
    out = {}
    print(f"{'opponent':10s} {'who':6s} {'rounds':>6s} {'HP lost/round':>13s} {'bullets at range':>17s} "
          f"{'close combat':>13s} {'other':>7s}")
    for opp in sorted(bot):
        for who, tab in (("bot", bot[opp]), ("human", human[opp])):
            tot = tab["bullet at range"] + tab["close combat"] + tab["other"]
            rounds = max(1, tab["rounds"])
            row = {"rounds": int(tab["rounds"]), "hp_per_round": tot / rounds,
                   **{k: tab[k] / max(tot, 1e-9) for k in ("bullet at range", "close combat", "other")}}
            out.setdefault(NAMES[opp], {})[who] = row
            print(f"{NAMES[opp]:10s} {who:6s} {row['rounds']:>6d} {row['hp_per_round']:>13.2f} "
                  f"{100 * row['bullet at range']:>16.0f}% {100 * row['close combat']:>12.0f}% "
                  f"{100 * row['other']:>6.0f}%")
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
