"""Turn finished replay captures into compact per-replay files for the hit-race value net, as they land.

    # one file (what the tests and the laptop use):
    python -m scripts.hitq_convert one CAPTURE/inputs.csv.gz OUT.npz [--meta '{"id": 123}']

    # a daemon on a capture box: watch worker output dirs, convert, DELETE the raw capture
    python -m scripts.hitq_convert loop --root /root/out --compact /root/compact --workers 3

Why this exists (2026-11-10): a rented box with 76 cents of credit can die (credit, host). Raw sidecars are
~3 MB gzipped each and ~25 GB per 8,000 replays; the value net needs ~0.35 MB of each. Converting as each
capture finishes and deleting the raw file keeps the disk small and makes every finished replay a durable,
self-describing unit that a pull can fetch while capture continues.

The compact file is what `sokubot.planning.hitq_data.load_capture` would build from the same sidecar
(decision rate, BC pairing: state row f -> inputs f+1..f+5), plus what that path drops and a later filter
needs: `BF` battle_frame per decision (exact round boundaries), per-side KO counts (the BC bank's playback
check: they must equal the site's round score), and the tick count. `P` is stored float16 (positions are
clamped to +-4 stage widths); `S` stays float32 because hp falls of 1e-4 matter to the event labels.

The parse is `scripts/build_bc_bank.read_capture` (one C-level parse of the body, ~10x the csv module)
feeding the same `_channels` the corpus uses. A capture the fast parse cannot read (a Windows "-nan(ind)"
cell) falls back to `read_state`, which also fails on it: such a replay is skipped and logged, never
silently zeroed.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from sokubot.data.state import CH, HAND_COLUMNS, _channels, n_proj_slots
from sokubot.planning import hitq_data as hd

BUTTONS = ("up", "down", "left", "right", "a", "b", "c", "d", "change", "spell")
MIN_TICKS = 2 * hd.CAP * hd.SKIP + hd.SKIP        # shorter than this cannot hold one labelled window


def read_capture(path: Path) -> tuple[dict, np.ndarray]:
    """inputs.csv[.gz] -> ({column: index}, float32 [rows, cols]); a truncated last row is dropped."""
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as fh:
        header = fh.readline().strip().split(",")
        body = fh.read()
    vals = np.fromstring(body.replace("\n", ","), dtype=np.float32, sep=",")
    n = len(vals) // len(header)
    return {c: i for i, c in enumerate(header)}, vals[:n * len(header)].reshape(n, len(header))


def convert_arrays(path: Path) -> dict:
    """The compact arrays for one capture, or {"skip": reason}."""
    try:
        idx, arr = read_capture(path)
    except Exception as e:                                          # noqa: BLE001 -- one bad file, one skip
        return {"skip": f"read: {type(e).__name__}: {str(e)[:80]}"}
    n = len(arr)
    if n < MIN_TICKS:
        return {"skip": f"{n} ticks"}
    need = [f"p{i}_{c}" for i in (1, 2) for c in BUTTONS] + ["p1_hp", "p2_hp"]
    miss = [c for c in need if c not in idx]
    if miss:
        return {"skip": f"missing columns {miss[:3]}"}
    col = lambda name: arr[:, idx[name]]
    try:
        S, P, act = _channels(col, n, n_proj_slots(list(idx)), str(path))
    except Exception as e:                                          # noqa: BLE001
        return {"skip": f"channels: {type(e).__name__}: {str(e)[:80]}"}
    btn = np.stack([col(f"p{p}_{b}") for p in (1, 2) for b in BUTTONS], 1).astype(np.uint8)   # [T, 20]
    nd = (n - 1) // hd.SKIP
    rows = np.arange(nd) * hd.SKIP
    hp1, hp2 = col("p1_hp"), col("p2_hp")
    ko = [int(((hp1[1:] <= 0) & (hp1[:-1] > 0)).sum()), int(((hp2[1:] <= 0) & (hp2[:-1] > 0)).sum())]
    bf = col("battle_frame")[rows].astype(np.int32) if "battle_frame" in idx else np.full(nd, -1, np.int32)
    out = {"S": S[rows], "P": P[rows][:, :, :hd.N_SLOTS].astype(np.float16),
           "B": hd._chunks_from_ticks(btn, nd), "ACT": act[rows].astype(np.int16), "BF": bf,
           "ko": np.array(ko, np.int32), "nticks": np.int64(n)}
    # RAW extras (added 2026-11-11, replays converted from then on): the card hand and the projectile TYPE ids.
    # Kept raw so the representation stays a later choice. NEVER a reason to skip: a capture without these
    # columns is written without the keys, and the loader treats the replay as "no hand".
    hand_cols = [f"p{i}_{c}" for i in (1, 2) for c in HAND_COLUMNS]
    if all(c in idx for c in hand_cols):
        H = np.stack([np.stack([col(f"p{i}_{c}") for c in HAND_COLUMNS], 1) for i in (1, 2)], 1)[rows]   # [nd, 2, 14]
        out["H"] = np.clip(np.nan_to_num(H), -32768, 32767).astype(np.int16)
    pa_cols = [f"p{i}_pr{k}_act" for i in (1, 2) for k in range(hd.N_SLOTS)]
    if all(c in idx for c in pa_cols):
        PA = np.stack([np.stack([col(f"p{i}_pr{k}_act") for k in range(hd.N_SLOTS)], 1) for i in (1, 2)], 1)[rows]  # [nd, 2, 4]
        out["PA"] = np.clip(np.nan_to_num(PA), -32768, 32767).astype(np.int16)
    return out


def convert(path: Path, out: Path, meta: dict | None = None) -> dict:
    """Write one compact file (atomically). Returns {"ok": decisions} or {"skip": reason}."""
    d = convert_arrays(Path(path))
    if "skip" in d:
        return d
    tmp = out.with_name(f"{out.stem}.{os.getpid()}.tmp.npz")      # per-process: two daemons never share a temp file
    np.savez_compressed(tmp, meta=json.dumps(meta or {}), **d)
    tmp.replace(out)
    try:                                                          # the raw capture is only deleted after this passes
        z = np.load(out, allow_pickle=False)
        assert len(z["S"]) == len(d["S"]) and z["B"].shape == d["B"].shape
    except Exception as e:                                        # noqa: BLE001
        out.unlink(missing_ok=True)
        return {"skip": f"verify: {type(e).__name__}: {str(e)[:80]}"}
    return {"ok": len(d["S"]), "extras": [k for k in ("H", "PA") if k in d]}


def load_compact(path: Path, eid: int = 0) -> tuple[hd.Game | None, dict]:
    """A compact file -> (Game, meta); Game is None when it is too short to label."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    meta.update(ko=[int(x) for x in z["ko"]], nticks=int(z["nticks"]))
    n = len(z["S"])
    S = z["S"]
    g = hd.Game(S=S, P=z["P"].astype(np.float32), B=z["B"], E=np.full(n, eid, np.int32),
                seg=np.zeros(n, np.int32), names=[Path(path).name], ACT=z["ACT"])
    g.seg = hd.segment(g.S, g.E, np.ones(n, bool))
    return g, meta


# --------------------------------------------------------------------------------------------------
# the daemon
# --------------------------------------------------------------------------------------------------

def _job(args):
    cap, out, meta = args
    t = time.time()
    r = convert(cap, out, meta)
    r["sec"] = round(time.time() - t, 2)
    return cap, out, r


def find_done(root: Path, min_age: float = 20.0) -> list[Path]:
    """Finished captures: `inputs.csv.gz` exists only after the runner validated the capture.

    Never a half-written one: the uncompressed `inputs.csv` must be gone and the file must have sat
    unchanged for `min_age` seconds (a skip is final and deletes the capture, so reading a torn file
    would lose the replay). The final drain, with the workers already killed, passes 0.
    """
    now = time.time()
    return sorted(p for p in root.glob("w*/*/inputs.csv.gz")
                  if not (p.parent / "inputs.csv").exists() and now - p.stat().st_mtime >= min_age)


def loop(root: Path, compact: Path, workers: int, once: bool, ranks: dict | None = None) -> None:
    compact.mkdir(parents=True, exist_ok=True)
    log = open(compact / "convert.log", "a")
    n_ok = n_skip = 0
    with Pool(workers) as pool:
        while True:
            jobs = []
            for cap in find_done(root, 0.0 if once else 20.0):
                stem = cap.parent.name.rsplit("-", 1)[0]               # "<rank>_<id>-<hash>" -> "<rank>_<id>"
                out = compact / f"{stem}.npz"
                if out.exists():
                    shutil.rmtree(cap.parent, ignore_errors=True)       # converted earlier, raw left behind
                    continue
                rid = stem.split("_", 1)[-1]
                jobs.append((cap, out, {"stem": stem, "id": int(rid) if rid.isdigit() else rid}))
            for cap, out, r in pool.imap_unordered(_job, jobs[:64]):
                if "ok" in r:
                    n_ok += 1
                    shutil.rmtree(cap.parent, ignore_errors=True)
                else:
                    n_skip += 1
                    (compact / f"{out.stem}.skip").write_text(json.dumps(r))
                    failed = compact.parent / "failed"                  # never delete a capture we could not convert
                    failed.mkdir(exist_ok=True)
                    if cap.parent.exists():
                        shutil.move(str(cap.parent), str(failed / cap.parent.name))
                log.write(json.dumps({"t": time.strftime("%H:%M:%S"), "stem": out.stem, **r}) + "\n")
                log.flush()
            if once and not jobs:
                break
            if (compact / "DONE").exists():                             # the box's end-of-run marker
                break
            if not jobs:
                time.sleep(10)
    print(f"converted {n_ok}, skipped {n_skip}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("one"); o.add_argument("capture"); o.add_argument("out"); o.add_argument("--meta", default="{}")
    l = sub.add_parser("loop")
    l.add_argument("--root", required=True); l.add_argument("--compact", required=True)
    l.add_argument("--workers", type=int, default=3); l.add_argument("--once", action="store_true")
    a = ap.parse_args()
    if a.cmd == "one":
        print(convert(Path(a.capture), Path(a.out), json.loads(a.meta)))
    else:
        loop(Path(a.root), Path(a.compact), a.workers, a.once)


if __name__ == "__main__":
    main()
