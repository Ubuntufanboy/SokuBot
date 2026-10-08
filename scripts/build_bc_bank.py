"""Behaviour-cloning data for Cirno, from captured sokureplays replays.

    python -m scripts.build_bc_bank --captures /scratch/ajt270/statecap-soku \
        --selection ~/sokureplays/selection.jsonl --meta ~/sokureplays/meta_sel.json \
        --out /scratch/ajt270/bc-bank --workers 60 [--limit 500]

`--char 7` (2026-10-08) clones the OTHER chair instead: the side playing that character, in the
replays that have it (every replay is a Cirno game, so its opponents are what there is). Replays
then weigh equally: the selection's weights describe the Cirno player's league mix, not theirs.
The arrays are the same; replays.json's `side` is the cloned side, and `char` names it.

One array set at DECISION rate (every 5 game ticks), Cirno's side only, written as .npy files so
the trainer can memory-map them:

    S   float16 [N, 2, C]          per-player state (data/state.py channels, player-major)
    P   float16 [N, 2, K, F]       per-player projectile slots (the policy's first K)
    H   int16   [N, 2, 14]         raw card hands (data/state.HAND_COLUMNS)
    A   uint8   [N, 5, 10]         Cirno's buttons on the 5 ticks AFTER the state
    R0  int32   [N]                global index of this decision's round's first decision
    RID int32   [N]                replay row in replays.json
    ROW int32   [N]                the capture row the decision's state is from
  + replays.json: per replay its id, Cirno's side, both characters, league, opponent, player,
    weight, decision count and offset.

PAIRING, MEASURED (2026-10-04)
------------------------------
A capture row's state already includes that row's input: on 42% of A-button press edges the
action id changes on the very row of the press. The live loop sends the state at the END of a
tick and applies the policy's chunk on the FOLLOWING ticks (session.cpp agentTick). So the label
of the state at row f is the input on rows f+1..f+5 -- not f..f+4, which would leak the label.

THE GRID
--------
Every row of these replay captures is one game tick (game_frame advances by exactly 1). A round
is the run of rows between `battle_frame` resets; its decisions are rows a, a+5, a+10, ... up to
the first KO, with the whole 5-tick chunk inside the round. History windows are rebuilt exactly
as the live `Window` builds them: reset each round, padded with the round's first decision -- so
the trainer gathers rows R0..i, never across a round boundary.

VERIFICATION
------------
A replay that did not play back as it was played is dropped: the KO count per side must equal the
site's round score, and every card seen in a hand must be in that player's recorded deck.
"""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

from sokubot.data.state import HAND_COLUMNS, MAX_HAND, _channels

TICKS = 5
SLOTS = 8                      # the policy's projectile slots (vscom-arms checkpoints: slots 8)
BUTTONS = ("up", "down", "left", "right", "a", "b", "c", "d", "change", "spell")
CIRNO = 16


def read_capture(path: Path) -> tuple[dict, np.ndarray]:
    """inputs.csv.gz -> ({column: index}, float32 [rows, cols]); one C-level parse of the body."""
    with gzip.open(path, "rt") as fh:
        header = fh.readline().strip().split(",")
        body = fh.read()
    vals = np.fromstring(body.replace("\n", ","), dtype=np.float32, sep=",")
    n = len(vals) // len(header)                     # a truncated last row is dropped
    return {c: i for i, c in enumerate(header)}, vals[:n * len(header)].reshape(n, len(header))


def one_replay(job: tuple) -> dict:
    path, rec, meta = job
    try:
        idx, arr = read_capture(path)
    except Exception as e:                            # noqa: BLE001 -- one bad file, one skip
        return {"skip": f"read: {type(e).__name__}: {e}"}
    n = len(arr)
    if n < 600:
        return {"skip": f"{n} rows"}
    col = lambda name: arr[:, idx[name]]
    hp1, hp2, bf = col("p1_hp"), col("p2_hp"), col("battle_frame")

    # --- did it play back as it was played? ---
    ko1 = int(((hp1[1:] <= 0) & (hp1[:-1] > 0)).sum())
    ko2 = int(((hp2[1:] <= 0) & (hp2[:-1] > 0)).sum())
    if (ko2, ko1) != (meta["serverRounds"], meta["clientRounds"]):
        return {"skip": f"rounds {(ko2, ko1)} vs site {(meta['serverRounds'], meta['clientRounds'])}"}
    if not all(f"p{i}_{c}" in idx for i in (1, 2) for c in HAND_COLUMNS):
        return {"skip": "no hand columns"}
    hand = np.stack([np.stack([col(f"p{i}_{c}") for c in HAND_COLUMNS], 1) for i in (1, 2)], 1)
    for p, deck in ((0, meta["serverCards"]), (1, meta["clientCards"])):
        seen = {int(hand[r, p, 4 + 2 * k]) for r in range(n) for k in range(int(hand[r, p, 3]))}
        if not seen <= set(deck):
            return {"skip": f"p{p + 1} cards {sorted(seen - set(deck))} not in its deck"}

    state, proj, _ = _channels(col, n, SLOTS, str(path))
    side = rec["side"]
    btn = np.stack([col(f"p{side + 1}_{b}") for b in BUTTONS], 1).astype(np.uint8)

    # --- the decision grid, per round ---
    starts = [0] + list(np.flatnonzero(bf[1:] < bf[:-1]) + 1)
    ends = starts[1:] + [n]
    rows, r0 = [], []
    for a, b in zip(starts, ends):
        dead = np.flatnonzero((hp1[a:b] <= 0) | (hp2[a:b] <= 0))
        stop = a + int(dead[0]) if len(dead) else b          # the first KO row
        f = np.arange(a, stop - TICKS, TICKS)                # chunk f+1..f+5 stays before it
        if len(f) < 8:
            continue
        first = len(rows)
        rows.extend(f.tolist())
        r0.extend([first] * len(f))
    if len(rows) < 64:
        return {"skip": f"{len(rows)} decisions"}
    rows = np.asarray(rows)
    chunk = np.stack([btn[rows + 1 + k] for k in range(TICKS)], 1)      # [d, 5, 10]
    # The game stores each axis as one signed value, so up+down / left+right cannot both be held;
    # the policy's categoricals cannot represent it either. Should a capture ever say so, neither.
    for i, j in ((0, 1), (2, 3)):
        both = (chunk[..., i] == 1) & (chunk[..., j] == 1)
        chunk[..., i][both] = 0
        chunk[..., j][both] = 0
    return {"S": state[rows].astype(np.float16), "P": proj[rows][:, :, :SLOTS].astype(np.float16),
            "H": hand[rows].astype(np.int16), "A": chunk, "R0": np.asarray(r0, np.int32),
            "ROW": rows.astype(np.int32)}


def clone_record(rec: dict, m: dict, char: int) -> dict | None:
    """The selection record to bank for character `char`: Cirno's as selected, or the side playing
    `char` (exactly one side must), weighted 1. None: this replay has no such player."""
    if char == CIRNO:
        return rec
    sides = [k for k, c in enumerate((m["serverCharacter"], m["clientCharacter"])) if c == char]
    if len(sides) != 1:
        return None
    return {**rec, "side": sides[0], "weight": 1.0, "char": char}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--captures", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True, help="{id: site record} for the selection")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--char", type=int, default=CIRNO,
                    help="clone the side playing this character (default Cirno, the selection's side)")
    a = ap.parse_args(argv)
    sel = {int(json.loads(l)["id"]): json.loads(l) for l in a.selection.open() if l.strip()}
    meta = {int(k): v for k, v in json.loads(a.meta.read_text()).items()}
    paths = sorted(a.captures.glob("w*/*/inputs.csv.gz"))
    jobs = []
    for p in paths:
        rid = int(p.parent.name.split("-")[0])
        if rid not in sel or rid not in meta:
            continue
        rec = clone_record(sel[rid], meta[rid], a.char)
        if rec is not None:
            jobs.append((p, rec, meta[rid]))
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(paths)} captures, {len(jobs)} in the selection", flush=True)
    t0 = time.time()
    out: dict[str, list] = {k: [] for k in ("S", "P", "H", "A", "R0", "RID", "ROW")}
    replays, skips, total = [], {}, 0
    with mp.Pool(a.workers) as pool:
        for k, ((path, rec, m), r) in enumerate(zip(jobs, pool.imap(one_replay, jobs, chunksize=4))):
            if "skip" in r:
                skips[path.parent.name] = r["skip"]
                continue
            d = len(r["A"])
            for key in ("S", "P", "H", "A", "ROW"):
                out[key].append(r[key])
            out["R0"].append(r["R0"] + total)
            out["RID"].append(np.full(d, len(replays), np.int32))
            replays.append({**rec, "chars": [m["serverCharacter"], m["clientCharacter"]],
                            "decisions": d, "offset": total, "dir": path.parent.name})
            total += d
            if (k + 1) % 1000 == 0:
                print(f"  {k + 1}/{len(jobs)}: {len(replays)} kept, {len(skips)} skipped, "
                      f"{total:,} decisions, {time.time() - t0:.0f}s", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    for key, parts in out.items():
        np.save(a.out / f"{key}.npy", np.concatenate(parts))
    (a.out / "replays.json").write_text(json.dumps(replays))
    (a.out / "skipped.json").write_text(json.dumps(skips, indent=1))
    (a.out / "meta.json").write_text(json.dumps({
        "ticks": TICKS, "slots": SLOTS, "pairing": "state row f -> inputs rows f+1..f+5",
        "hand_columns": list(HAND_COLUMNS), "max_hand": MAX_HAND, "decisions": total,
        "replays": len(replays), "skipped": len(skips)}, indent=1))
    reasons: dict[str, int] = {}
    for v in skips.values():
        reasons[v.split(":")[0].split(" ")[0]] = reasons.get(v.split(":")[0].split(" ")[0], 0) + 1
    print(f"done: {len(replays)} replays, {total:,} decisions, {len(skips)} skipped {reasons}, "
          f"{time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
