"""Merge the per-replay compact files (scripts/hitq_convert.py) into training shards.

    python -m scripts.hitq_merge --compact ~/sfe-vast-work/compact --order ~/sfe-vast-work/order.jsonl \
        --meta ~/sokureplays/meta.jsonl --out ~/sfe-vast-work/shards --per-shard 1000

Each shard is one `np.savez_compressed` file with the concatenated decision-rate arrays of up to
`--per-shard` replays (S float32, P float16, B uint8, ACT int16, BF int32) and per-decision `R` (index of the
replay in `replays.json`) -- not per-replay files, because a training job wants a handful of large reads.

PLAYBACK CHECK (the BC bank's rule): a replay that did not play back as it was played is dropped. Per side the
KO count must equal the site's round score -- `(ko[P2], ko[P1]) == (serverRounds, clientRounds)` -- because the
server is P1: P2's hp reaching 0 is a round P1 (the server) won. `replays.json` keeps every replay with its
verdict so a drop is auditable. Replays are NOT dropped for anything else here.

`replays.json` carries what a split needs: the site id, `rank` (the weighted-random processing order, so any
prefix is a representative sample), the replay's player and league, and the opponent character. Hold out BY
PLAYER (`group`), not by replay: one player's replays share habits and a replay-level split leaks them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import hitq_convert as hc


def assign_splits(table: list[dict], val_share: float, test_share: float, seed: int = 20261111) -> None:
    """Train / val / test BY PLAYER, balanced on decisions. The most prolific player stays in train: one person
    holding 25% of the data would otherwise make a held-out fold a single player's habits."""
    import random
    kept = [t for t in table if t["playback_ok"]]
    dec = {}
    for t in kept:
        dec[t["player"]] = dec.get(t["player"], 0) + t["n"]
    total = sum(dec.values())
    top = max(dec, key=dec.get)
    players = [p for p in dec if p != top]
    random.Random(seed).shuffle(players)
    where, acc = {top: "train"}, {"val": 0, "test": 0}
    for p in players:
        for name, share in (("val", val_share), ("test", test_share)):
            if acc[name] < share * total:
                where[p] = name; acc[name] += dec[p]; break
        else:
            where[p] = "train"
    for t in table:
        t["split"] = where.get(t.get("player"), "train") if t["playback_ok"] else None


def pin_splits(table: list[dict], old_table: list[dict]) -> dict:
    """Keep an earlier merge's val/test EXACTLY, for a corpus that grew (2026-11-11).

    `assign_splits` reshuffles every player over whatever is kept, so on a bigger corpus it would move earlier test
    players into train and make every old number incomparable. Here: a replay that was in the earlier table keeps its
    split; a replay of an earlier val/test player that is NOT in it would be neither train (leaks the player) nor
    eval (changes the eval sample), so it is an error (the capture list must not contain one); every other replay is
    train. The trainer draws its 300 eval rounds with a seeded `choice(len(segs), 300)`, so identical val/test
    replays in the same relative order give the identical eval rounds as before.
    """
    old_split = {r["id"]: r["split"] for r in old_table if r.get("playback_ok")}
    held = {r["player"]: r["split"] for r in old_table
            if r.get("playback_ok") and r["split"] in ("val", "test")}
    stray = []
    for t in table:
        if not t["playback_ok"]:
            t["split"] = None
        elif t["id"] in old_split:
            t["split"] = old_split[t["id"]]
        elif t.get("player") in held:
            stray.append(t["id"])
            t["split"] = None
        else:
            t["split"] = "train"
    if stray:
        raise SystemExit(f"{len(stray)} new replays belong to earlier val/test players (e.g. {stray[:5]}): "
                         f"they cannot be train or eval; drop them from the capture list")
    # the guarantee the comparison rests on: the same replays are val / test as before, no more, no fewer
    for name in ("val", "test"):
        before = sorted(i for i, s in old_split.items() if s == name)
        after = sorted(t["id"] for t in table if t["playback_ok"] and t["split"] == name)
        missing = sorted(set(before) - set(after))
        if missing:
            raise SystemExit(f"{len(missing)} earlier {name} replays are missing from this merge (e.g. {missing[:5]}): "
                             f"an earlier {name} set must be reproduced exactly")
        assert after == before, f"{name} set changed"
    return {"pinned": len(old_split), "held_out_players": len(held)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compact", required=True)
    ap.add_argument("--order", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-shard", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val-share", type=float, default=0.15)
    ap.add_argument("--test-share", type=float, default=0.15)
    ap.add_argument("--keep-splits", default="",
                    help="an earlier merge's replays.json: its val/test replays stay val/test exactly, all new players "
                         "go to train (see pin_splits)")
    a = ap.parse_args()

    order = {}
    for line in open(Path(a.order).expanduser()):
        r = json.loads(line); order[r["id"]] = r
    site, chars, decks = {}, {}, {}
    for line in open(Path(a.meta).expanduser()):
        r = json.loads(line)
        if r["id"] in order:
            site[r["id"]] = (int(r["serverRounds"]), int(r["clientRounds"]))
            chars[r["id"]] = [int(r["serverCharacter"]), int(r["clientCharacter"])]      # seat 0 = server = P1
            decks[r["id"]] = [set(r["serverCards"]), set(r["clientCards"])]
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)

    files = sorted(f for f in Path(a.compact).expanduser().glob("R*.npz") if ".tmp." not in f.name)
    if a.limit:
        files = files[:a.limit]
    table, buf, shard_i = [], [], 0

    def flush():
        nonlocal buf, shard_i
        if not buf:
            return
        cat = lambda k: np.concatenate([b[k] for b in buf])
        np.savez_compressed(out / f"shard_{shard_i:03d}.npz", S=cat("S"), P=cat("P"), B=cat("B"),
                            ACT=cat("ACT"), BF=cat("BF"), R=cat("R"), H=cat("H"), PA=cat("PA"))
        print(f"  shard {shard_i}: {len(buf)} replays, {sum(len(b['S']) for b in buf)} decisions", flush=True)
        buf, shard_i = [], shard_i + 1

    dropped = {"playback": 0, "unreadable": 0}
    for f in files:
        rank, rid = (int(x) for x in f.stem[1:].split("_"))
        z = np.load(f, allow_pickle=False)
        ko = [int(x) for x in z["ko"]]
        want = site.get(rid)
        ok = want is not None and (ko[1], ko[0]) == want
        has_hand = "H" in z.files
        deck_ok = True
        if has_hand and rid in decks:      # the BC bank's second playback rule: every card seen is in that seat's deck
            for seat in (0, 1):
                hn = z["H"][:, seat, 3]
                ids = z["H"][:, seat, 4::2]
                seen = {int(ids[r, k]) for r in range(len(hn)) for k in range(int(hn[r]))}
                deck_ok &= seen <= decks[rid][seat]
        ok = ok and deck_ok
        rec = {**order.get(rid, {"id": rid, "rank": rank}), "ko": ko, "site_rounds": list(want) if want else None,
               "chars": chars.get(rid), "has_hand": bool(has_hand), "deck_ok": bool(deck_ok),
               "playback_ok": bool(ok), "n": int(len(z["S"]))}
        if not ok:
            dropped["playback"] += 1
            rec["shard"] = None
            table.append(rec)
            continue
        rec["index"] = len(table)
        rec["shard"] = shard_i
        n = len(z["S"])
        buf.append({"S": z["S"], "P": z["P"], "B": z["B"], "ACT": z["ACT"], "BF": z["BF"],
                    "H": z["H"] if has_hand else np.zeros((n, 2, 14), np.int16),
                    "PA": z["PA"] if "PA" in z.files else np.zeros((n, 2, z["P"].shape[2]), np.int16),
                    "R": np.full(n, rec["index"], np.int32)})
        table.append(rec)
        if len(buf) >= a.per_shard:
            flush()
    flush()
    if a.keep_splits:
        print("pinned splits:", pin_splits(table, json.loads(Path(a.keep_splits).expanduser().read_text())), flush=True)
    else:
        assign_splits(table, a.val_share, a.test_share)
    (out / "replays.json").write_text(json.dumps(table))
    kept = [t for t in table if t["playback_ok"]]
    from collections import Counter
    sp = Counter(); hh = Counter()
    for t in kept:
        sp[t["split"]] += t["n"]; hh[(t["split"], t["has_hand"])] += 1
    print(f"{len(files)} compact files -> {len(kept)} kept ({sum(t['n'] for t in kept)} decisions), "
          f"dropped {dropped} (deck check failures: {sum(1 for t in table if not t['deck_ok'])}); "
          f"{len(set(t.get('player') for t in kept))} players")
    print("decisions per split:", dict(sp), "| replays (split, has_hand):", dict(hh))


if __name__ == "__main__":
    main()
