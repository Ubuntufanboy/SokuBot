"""How often does the opponent have more live bullets than the policy can see?

    python -m scripts.archive.blocking_and_defense_analysis.proj_visibility --bank data/bc-bank [--slots 8]

The policy gets each player's first 8 projectile slots, ordered danger-first: bullets with a live
hitbox, nearest the player they fly at, then the rest. When the opponent has more than 8 live
bullets, the others reach the policy only as a count (the `proj_hb` channel), with no position.

Per opponent character, over Cirno's decisions in the BC bank (human diamond/platinum/gold
replays, so human zoning, not the COM's): the share of decisions where the opponent's live bullets
exceed the slots, and the 50/90/99th percentiles of that count. The bank caps the count at the
capture's 24 recorded objects.

Asked 2026-10-06: is the bot's weakness against zoners (Patchouli, Yuyuko, Reisen, Yukari) a
reward problem, or does it simply not see the bullets?
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sokubot.data.state import CH, COUNT_SCALE

NAMES = ["Reimu", "Marisa", "Sakuya", "Alice", "Patchouli", "Youmu", "Remilia", "Yuyuko",
         "Yukari", "Suika", "Reisen", "Aya", "Komachi", "Iku", "Tenshi", "Sanae", "Cirno",
         "Meiling", "Utsuho", "Suwako"]


def counts(S: np.ndarray, replays: list[dict], channel: str,
           own: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """-> (the opponent's count, or Cirno's with `own`; the opponent's character), per decision."""
    c = CH[channel]
    n = sum(r["decisions"] for r in replays)
    opp_n = np.empty(n, np.int16)
    opp_c = np.empty(n, np.int8)
    for r in replays:
        a, d = r["offset"], r["decisions"]
        q = 1 - r["side"]                          # S is player-major, p1 then p2
        who = r["side"] if own else q
        opp_n[a:a + d] = np.rint(S[a:a + d, who, c].astype(np.float32) * COUNT_SCALE)
        opp_c[a:a + d] = r["chars"][q]
    return opp_n, opp_c


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None, help="also write the table as JSON")
    a = ap.parse_args(argv)
    replays = json.loads((a.bank / "replays.json").read_text())
    S = np.load(a.bank / "S.npy", mmap_mode="r")
    hb, ch = counts(S, replays, "proj_hb")
    tot, _ = counts(S, replays, "proj_n")
    # A self-check on the side indexing: Cirno's own count should be about the same against every
    # opponent while the opponent's varies by character. Flat-vs-varying the other way round means
    # the sides are swapped.
    mine, _ = counts(S, replays, "proj_hb", own=True)
    rows = []
    for c in range(20):
        m = ch == c
        if not m.any():
            continue
        h = hb[m]
        rows.append({"char": NAMES[c], "decisions": int(m.sum()),
                     "over_slots": float((h > a.slots).mean()),
                     "hb_p50": float(np.percentile(h, 50)), "hb_p90": float(np.percentile(h, 90)),
                     "hb_p99": float(np.percentile(h, 99)), "hb_mean": float(h.mean()),
                     "objects_mean": float(tot[m].mean()),
                     "cirno_hb_mean": float(mine[m].mean())})
    rows.sort(key=lambda r: -r["over_slots"])
    print(f"opponent's live bullets vs the policy's {a.slots} slots, over Cirno's decisions "
          f"({len(replays)} replays, {len(hb):,} decisions)")
    print(f"{'opponent':10s} {'decisions':>10s} {'> slots':>8s} {'p50':>5s} {'p90':>5s} "
          f"{'p99':>5s} {'mean':>6s} {'objects':>8s} {'Cirno own':>10s}")
    for r in rows:
        print(f"{r['char']:10s} {r['decisions']:>10,} {100 * r['over_slots']:>7.2f}% "
              f"{r['hb_p50']:>5.0f} {r['hb_p90']:>5.0f} {r['hb_p99']:>5.0f} {r['hb_mean']:>6.2f} "
              f"{r['objects_mean']:>8.2f} {r['cirno_hb_mean']:>10.2f}")
    if a.out:
        a.out.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
