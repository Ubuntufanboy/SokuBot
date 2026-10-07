"""The SokuBot Livestream: record the newest policy playing one Lunatic COM match at a time.

    python -m scripts.broadcast --runs bcppo-s0-sq,bcppo-s0-sqloose,bcppo-s1 --fallback bcppo-s0
    python -m scripts.broadcast --once --char 7        # one match against Yuyuko, then exit

Each round of the loop takes the newest policy snapshot of the next run in --runs (the --fallback
run's while none has one), picks the opponent whose last recording is oldest, plays ONE match with
the game recording video (vscom_play --video), transcodes it to a browser-friendly MP4 and writes
<out>/games/<stamp>_c<char>.{mp4,json}. scripts/dash_sync.py uploads the newest per character to
the SokuBot Live page. Only the newest KEEP per character are kept here.

The game runs with its frame limiter off, as in training, but the video holds every frame the game
drew at 60 fps, so it plays back at the game's own speed. Each recording also carries the capture's
frame count, to check that claim.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

KEEP = 2
MAX_BYTES = 14_000_000          # the page's asset uploads cap at 15 MB


def newest_snapshot(run_dir: Path) -> Path | None:
    snaps = sorted(run_dir.glob("policy_v*.pt"))
    return snaps[-1] if snaps else None


def last_recorded(games: Path) -> dict[int, float]:
    out: dict[int, float] = {}
    for f in games.glob("*.json"):
        try:
            g = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        out[int(g["char"])] = max(out.get(int(g["char"]), 0.0), g["recorded_at"])
    return out


def ffmpeg(rootfs: Path, workdir: Path, args: list[str]) -> subprocess.CompletedProcess:
    """The sandbox rootfs's ffmpeg/ffprobe (the host has none), with `workdir` at /tmp/w (the rootfs
    is read-only, so a new top-level mount point cannot be made)."""
    return subprocess.run(["bwrap", "--ro-bind", str(rootfs), "/", "--proc", "/proc", "--dev", "/dev",
                           "--tmpfs", "/tmp", "--bind", str(workdir), "/tmp/w", *args],
                          capture_output=True, text=True, timeout=1800)


def probe(rootfs: Path, w: Path, name: str) -> dict:
    p = ffmpeg(rootfs, w, ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                           "-show_entries", "stream=nb_read_packets,r_frame_rate,width,height:"
                           "format=duration", "-of", "json", f"/tmp/w/{name}"])
    info = json.loads(p.stdout or "{}")
    st = (info.get("streams") or [{}])[0]
    return {"duration_s": float(info.get("format", {}).get("duration", 0) or 0),
            "frames": int(st.get("nb_read_packets", 0) or 0), "fps": st.get("r_frame_rate"),
            "width": st.get("width"), "height": st.get("height")}


# SFE's capture frames are stored BOTTOM-UP (OpenGL readback) and squeezed from the game's 640x480
# to 480x480: flip them, and tag the pixels 4:3 so players show 640x480 without storing more.
# 30 fps keeps the game's speed at half the bits. The animated stages compress poorly (a 5-minute
# match was 23 MB at crf 33), so the bitrate is set from the match's length to fit MAX_BYTES, in two
# passes for the best quality at that size.
VF = "vflip,fps=30,setsar=4/3"


def transcode(rootfs: Path, src: Path, dst: Path) -> dict:
    """SFE's capture video (libx264rgb, fragmented, flipped) -> browser H.264 under MAX_BYTES."""
    w = dst.parent
    shutil.copy2(src, w / "in.mp4")
    source = probe(rootfs, w, "in.mp4")
    secs = source["duration_s"] or source["frames"] / 60 or 300
    kbps = min(1500, int(0.92 * MAX_BYTES * 8 / secs / 1000))
    for _ in range(3):
        common = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", "/tmp/w/in.mp4",
                  "-an", "-vf", VF, "-c:v", "libx264", "-preset", "slow", "-b:v", f"{kbps}k",
                  "-pix_fmt", "yuv420p", "-passlogfile", "/tmp/w/x264"]
        for args in (common + ["-pass", "1", "-f", "mp4", "/dev/null"],
                     common + ["-pass", "2", "-movflags", "+faststart", "/tmp/w/out.mp4"]):
            r = ffmpeg(rootfs, w, args)
            if r.returncode != 0 and not (w / "out.mp4").exists() and "-pass" in args \
                    and args[args.index("-pass") + 1] == "2":
                raise RuntimeError(f"ffmpeg: {r.stderr.strip()[-400:]}")
        if (w / "out.mp4").exists() and (w / "out.mp4").stat().st_size <= MAX_BYTES:
            break
        kbps = int(kbps * 0.85)
    if not (w / "out.mp4").exists():
        raise RuntimeError("ffmpeg wrote no output")
    out = probe(rootfs, w, "out.mp4")
    shutil.move(w / "out.mp4", dst)
    for f in w.glob("in.mp4"):
        f.unlink()
    for f in w.glob("x264*"):
        f.unlink()
    return {"duration_s": out["duration_s"], "video_frames": out["frames"], "fps": out["fps"],
            "source_frames": source["frames"], "width": 640, "height": 480,
            "bytes": dst.stat().st_size, "kbps": kbps}


def capture_frames(cap_dir: Path) -> int:
    """Battle ticks the capture saw (rows with a running battle_frame)."""
    f = next(iter(glob.glob(str(cap_dir / "inputs.csv*"))), None)
    if not f:
        return 0
    op = gzip.open if f.endswith(".gz") else open
    with op(f, "rt") as fh:
        head = fh.readline().strip().split(",")
        i = head.index("battle_frame") if "battle_frame" in head else None
        n = 0
        for line in fh:
            if i is None or line.split(",")[i] not in ("", "0"):
                n += 1
    return n


def one_match(a, run: str, snap: Path, char: int) -> dict:
    import torch
    meta = torch.load(snap, map_location="cpu", weights_only=False)
    work = a.work / "play"
    shutil.rmtree(work, ignore_errors=True)
    res = a.work / "result.json"
    res.unlink(missing_ok=True)
    cmd = [sys.executable, "-m", "scripts.vscom_play", "--agent", "policy", "--policy", str(snap),
           "--level", "3", "--p2-char", str(char), "--games", "1", "--matches", "1", "--video",
           "--cpus-per-game", str(a.cpus_per_game), "--game-base", str(a.game_base),
           "--work", str(work), "--out", str(res)]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=a.match_timeout,
                       cwd=Path(__file__).resolve().parents[1])
    summary = json.loads(res.read_text()) if res.exists() else {}
    if p.returncode != 0 or not summary.get("matches"):
        raise RuntimeError(f"vscom_play exit {p.returncode}: {p.stdout[-300:]} {p.stderr[-300:]}")
    vids = sorted(glob.glob(str(work / "out0" / "*" / "video.mp4")), key=os.path.getmtime)
    if not vids:
        raise RuntimeError("no video.mp4 recorded")
    rounds = [json.loads(l) for l in res.with_suffix(".rounds.jsonl").read_text().splitlines()
              if l.strip()]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}_c{char}.mp4"
    tmp = a.work / "enc"
    tmp.mkdir(parents=True, exist_ok=True)
    info = transcode(a.rootfs, Path(vids[-1]), tmp / name)
    a.games.mkdir(parents=True, exist_ok=True)
    shutil.move(tmp / name, a.games / name)
    score = rounds[-1]["score"] if rounds else [0, 0]
    rec = {"char": char, "video": name, "recorded_at": int(time.time() * 1000), "run": run,
           "policy": str(snap), "version": meta.get("version"), "decisions": meta.get("decisions"),
           "won": bool(summary.get("match_wins")), "score": score,
           "rounds": [{"won": r["won"], "p1_hp": round(r["p1_hp"], 3), "p2_hp": round(r["p2_hp"], 3),
                       "decisions": r["decisions"]} for r in rounds],
           "capture_frames": capture_frames(Path(vids[-1]).parent), "wall_s": round(time.time() - t0),
           **info}
    (a.games / f"{stamp}_c{char}.json").write_text(json.dumps(rec))
    shutil.rmtree(work, ignore_errors=True)
    return rec


def prune(games: Path) -> None:
    by: dict[int, list[Path]] = {}
    for f in games.glob("*.json"):
        try:
            by.setdefault(int(json.loads(f.read_text())["char"]), []).append(f)
        except (OSError, ValueError, KeyError):
            continue
    for files in by.values():
        for f in sorted(files)[:-KEEP]:
            f.with_suffix(".mp4").unlink(missing_ok=True)
            f.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="bcppo-s0-sq,bcppo-s0-sqloose,bcppo-s1")
    ap.add_argument("--fallback", default="bcppo-s0")
    ap.add_argument("--root", type=Path, default=Path("~/sokubot-runs").expanduser())
    ap.add_argument("--out", type=Path, default=Path("~/sokubot-runs/dashboard").expanduser())
    ap.add_argument("--work", type=Path, default=Path(f"/scratch/{os.environ.get('USER')}/broadcast"))
    ap.add_argument("--game-base", type=Path,
                    default=Path(f"/scratch/{os.environ.get('USER')}/sfe-game-base"))
    ap.add_argument("--rootfs", type=Path, default=Path("~/sfe-rootfs").expanduser())
    ap.add_argument("--cpus-per-game", type=int, default=4)
    ap.add_argument("--match-timeout", type=float, default=1800)
    ap.add_argument("--char", type=int, default=None, help="always this opponent")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=float, default=600,
                    help="seconds between match starts: fewer slots and less asset churn")
    a = ap.parse_args(argv)
    a.games = a.out / "games"
    a.games.mkdir(parents=True, exist_ok=True)
    a.work.mkdir(parents=True, exist_ok=True)
    runs = [r for r in a.runs.split(",") if r]
    k, fails = 0, 0
    while True:
        t_start = time.time()
        cands = [(r, newest_snapshot(a.root / f"vscom-{r}")) for r in runs]
        cands = [(r, s) for r, s in cands if s is not None]
        run, snap = cands[k % len(cands)] if cands else (a.fallback,
                                                          newest_snapshot(a.root / f"vscom-{a.fallback}"))
        k += 1
        last = last_recorded(a.games)
        char = a.char if a.char is not None else min(range(20), key=lambda c: last.get(c, 0.0))
        print(f"[{time.strftime('%H:%M:%S')}] {run} {snap.name} vs char {char}", flush=True)
        try:
            rec = one_match(a, run, snap, char)
            fails = 0
            print(f"  {'WIN' if rec['won'] else 'loss'} {rec['score']} | {rec['duration_s']:.0f} s of "
                  f"video, {rec['source_frames']} source frames vs {rec['capture_frames']} capture rows, "
                  f"{rec['bytes'] / 1e6:.1f} MB at {rec['kbps']} kb/s, {rec['wall_s']} s wall", flush=True)
        except Exception as e:                     # noqa: BLE001 -- one bad match, keep going
            fails += 1
            print(f"  failed ({fails}): {type(e).__name__}: {e}", flush=True)
            if fails >= 5:
                return 1
            time.sleep(30)
        prune(a.games)
        if a.once:
            return 0 if fails == 0 else 1
        time.sleep(max(0.0, a.interval - (time.time() - t_start)))


if __name__ == "__main__":
    raise SystemExit(main())
