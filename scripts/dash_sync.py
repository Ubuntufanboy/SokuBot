"""Feed the SokuBot Live page: pull training curves (and recorded games) from Amarel, build the
page's database documents as JSON files, and track which game videos are uploaded.

    python -m scripts.dash_sync pull                  # -> docs to write, videos to upload
    python -m scripts.dash_sync record --uploads U    # after uploading: game docs + stale assets

The page (an Artifact) reads one collection, `dash`:
    status          synced_at (ms), the runs' progress
    curve-<run>     per 1M-decision bin: rounds won / played against each of the 20 COMs
    game-<char>     the newest recorded game against that character: video url, result, policy

Claude Code runs this on a schedule and writes the files with ArtifactData (the page cannot reach
Amarel itself). If Amarel is unreachable nothing is written, so the page's "updated N min ago"
tells the truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HOST = "amarel"
RUNS = "bcppo-s0,bcppo-s1,bcppo-s0-sq,bcppo-s0-sqloose"
REMOTE_EXPORT = ("cd ~/sokubot-dash && PYTHONPATH=~/SokuBot nice ~/venvs/sokubot/bin/python "
                 "dash_export.py --runs {runs}")
REMOTE_GAMES = "~/sokubot-runs/dashboard/games"


def ssh(cmd: str, timeout: float = 120) -> str:
    r = subprocess.run(["ssh", "-o", "ConnectTimeout=15", "-o", "BatchMode=yes", HOST, cmd],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[-300:] or f"ssh exit {r.returncode}")
    return r.stdout


def load_state(out: Path) -> dict:
    p = out / "state.json"
    return json.loads(p.read_text()) if p.exists() else {"hashes": {}, "uploads": {}}


def save_state(out: Path, st: dict) -> None:
    (out / "state.json").write_text(json.dumps(st, indent=1))


def write_doc(out: Path, st: dict, doc_id: str, body: dict, force: bool = False) -> bool:
    """Write docs/<doc_id>.json; True when its content changed since the last write."""
    blob = json.dumps(body, sort_keys=True, separators=(",", ":"))
    h = hashlib.sha1(blob.encode()).hexdigest()
    if not force and st["hashes"].get(doc_id) == h:
        return False
    (out / "docs").mkdir(parents=True, exist_ok=True)
    (out / "docs" / f"{doc_id}.json").write_text(blob)
    st["hashes"][doc_id] = h
    return True


def pull(a) -> int:
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    st = load_state(out)
    try:
        exp = json.loads(ssh(REMOTE_EXPORT.format(runs=a.runs)))
        # No games directory yet (no broadcast has run) is an empty list, not a failure.
        games_raw = ssh(f"if cd {REMOTE_GAMES} 2>/dev/null; then for f in $(ls -t *.json "
                        f"2>/dev/null | head -200); do cat $f; echo; done; fi; true")
    except Exception as e:                       # noqa: BLE001 -- unreachable: write nothing
        print(json.dumps({"ok": False, "error": str(e)[:300]}))
        return 1
    for f in (out / "docs").glob("*.json") if (out / "docs").exists() else []:
        f.unlink()
    changed = []
    runs = []
    for r in exp["runs"]:
        runs.append({k: r.get(k) for k in ("run", "state", "decisions", "budget", "rate", "parent",
                                           "version", "log_age_s", "rounds_total", "error")})
        if r.get("bins") and write_doc(out, st, f"curve-{r['run']}",
                                       {"run": r["run"], "bins": r["bins"]}):
            changed.append(f"curve-{r['run']}")
    # Newest game per character (the broadcast job's metadata files, newest first).
    games = [json.loads(l) for l in games_raw.splitlines() if l.strip().startswith("{")]
    newest: dict[int, dict] = {}
    for g in games:
        c = int(g["char"])
        if c not in newest or g["recorded_at"] > newest[c]["recorded_at"]:
            newest[c] = g
    upload = []
    for c, g in sorted(newest.items()):
        name = g["video"]
        if name in st["uploads"]:
            continue
        local = a.videos / name
        local.parent.mkdir(parents=True, exist_ok=True)
        if not local.exists():
            r = subprocess.run(["scp", "-q", "-o", "ConnectTimeout=15",
                                f"{HOST}:{REMOTE_GAMES}/{name}", str(local)],
                               capture_output=True, text=True, timeout=600)
            if r.returncode != 0:
                continue
        upload.append(str(local))
    (out / "newest_games.json").write_text(json.dumps({str(c): g for c, g in newest.items()}))
    write_doc(out, st, "status", {"synced_at": int(time.time() * 1000), "amarel": "ok",
                                  "runs": runs}, force=True)
    changed.append("status")
    save_state(out, st)
    print(json.dumps({"ok": True, "docs_dir": str(out / "docs"), "write": changed,
                      "upload": upload}))
    return 0


def record(a) -> int:
    """After the videos in `pull`'s upload list went up: remember them, write game docs for every
    character whose newest game is uploaded, and name assets no game doc points at any more."""
    out = a.out
    st = load_state(out)
    ups = json.loads(a.uploads) if a.uploads else {}
    for path, info in ups.items():
        st["uploads"][Path(path).name] = {"id": info["id"], "url": info["url"]}
    newest = {int(k): v for k, v in json.loads((out / "newest_games.json").read_text()).items()}
    (out / "docs").mkdir(parents=True, exist_ok=True)
    for f in (out / "docs").glob("game-*.json"):
        f.unlink()
    changed, live = [], set()
    for c, g in sorted(newest.items()):
        up = st["uploads"].get(g["video"])
        if not up:
            continue
        live.add(g["video"])
        body = {"char": c, "url": up["url"], "asset_id": up["id"], **{k: g.get(k) for k in (
            "recorded_at", "run", "version", "decisions", "won", "score", "rounds", "duration_s")}}
        if write_doc(out, st, f"game-{c}", body):
            changed.append(f"game-{c}")
    stale = [{"file": n, "id": u["id"]} for n, u in st["uploads"].items() if n not in live]
    save_state(out, st)
    print(json.dumps({"write": changed, "docs_dir": str(out / "docs"), "delete_assets": stale}))
    return 0


def forget(a) -> int:
    """Drop deleted assets from the upload record."""
    st = load_state(a.out)
    for n in a.files.split(","):
        st["uploads"].pop(n.strip(), None)
        (a.videos / n.strip()).unlink(missing_ok=True)
    save_state(a.out, st)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("pull", "record", "forget"))
    ap.add_argument("--out", type=Path, default=Path("~/sokubot-dash").expanduser())
    ap.add_argument("--runs", default=RUNS)
    ap.add_argument("--videos", type=Path, default=None,
                    help="where downloaded videos wait for upload (default <out>/videos); a folder the "
                         "uploading session may read lets one call upload them all")
    ap.add_argument("--uploads", default="", help="record: JSON {local path: {id, url}}")
    ap.add_argument("--files", default="", help="forget: comma-separated video file names")
    a = ap.parse_args(argv)
    a.videos = a.videos or a.out / "videos"
    return {"pull": pull, "record": record, "forget": forget}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
