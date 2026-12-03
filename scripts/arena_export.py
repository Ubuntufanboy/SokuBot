"""One compact JSON for the monitor page: the PPO-vs-CPU stage and the self-play arena.

    python -m scripts.arena_export [--arena ~/sokubot-runs/arena] [--sp ~/sokubot-runs/arena/sp]

Reads only logs and the coordinator's dashboard.json; safe on the login node. Prints to stdout.
Every table is a list of flat rows (a monitor page draws them as they come).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

NAMES = ("reimu", "marisa", "sakuya", "alice", "patchouli", "youmu", "remilia", "yuyuko", "yukari", "suika",
         "reisen", "aya", "komachi", "iku", "tenshi", "sanae", "cirno", "meiling", "utsuho", "suwako")
PPO_BUDGET = 5_000_000


def rows_of(path: Path) -> list[dict]:
    out = []
    try:
        with open(path) as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def thin(xs: list, n: int) -> list:
    """At most n of xs, evenly spaced, always keeping the last."""
    if len(xs) <= n:
        return xs
    step = (len(xs) - 1) / (n - 1)
    return [xs[round(i * step)] for i in range(n)]


def ppo_stage(arena: Path) -> tuple[list[dict], list[dict]]:
    table, curve = [], []
    now = time.time()
    for name in NAMES:
        if name == "cirno":
            continue
        run = arena / f"ppo-{name}"
        log = rows_of(run / "log.jsonl")
        if not log:
            continue
        last = log[-1]
        recent = last.get("recent") or {}
        rates = [r.get("decisions_per_s", 0) for r in log[-20:]]
        dps = sum(rates) / len(rates)
        done = (run / "DONE").exists()
        left = max(0.0, PPO_BUDGET - last["decisions"])
        table.append({"char": name, "mdec": round(last["decisions"] / 1e6, 3), "done": done,
                      "round_win": recent.get("round_win"), "match_win": recent.get("match_win"),
                      "dec_per_s": round(dps), "eta_min": None if done or dps <= 0 else round(left / dps / 60),
                      "log_age_s": round(now - os.path.getmtime(run / "log.jsonl")),
                      "actors": last.get("actors")})
        pts = [{"char": name, "mdec": round(r["decisions"] / 1e6, 3), "round_win": round(r["recent"]["round_win"], 4)}
               for r in log if (r.get("recent") or {}).get("rounds", 0) >= 100 and r["recent"].get("round_win") is not None]
        curve += thin(pts, 40)
    return table, curve


def arena_stage(sp: Path) -> dict:
    try:
        d = json.loads((sp / "dashboard.json").read_text())
    except (OSError, ValueError):
        return {}
    t0 = d.get("clock_start") or d["ts"]
    chars = []
    for r in d["chars"]:
        lr = r.get("learner") or {}
        # In catch-up the 300-match window is not fed (the rule judges catch-up blocks), so its rate is
        # frozen at the flagging check: show the latest finished catch-up block's rate instead.
        shown = r.get("last_check_rate") if r["state"] == "catchup" and r.get("last_check_rate") is not None else r["rate"]
        chars.append({"char": r["name"], "state": r["state"], "win_rate": shown, "window_n": r["window_n"],
                      "catch_n": r["catch_n"], "catch_rate": r["catch_rate"], "failed_checks": r["failed_checks"],
                      "times_behind": r["times_behind"], "mu": round(r["mu"], 2), "sigma": round(r["sigma"], 2),
                      "matches": r["matches"], "mdec": round(r["decisions"] / 1e6, 2),
                      "version": lr.get("version"), "log_age_s": None if lr.get("age_s") is None else round(lr["age_s"]),
                      "update_s": lr.get("update_s"), "entropy": lr.get("entropy"), "kl": lr.get("kl")})
    history = []
    for h in thin(d.get("history") or [], 120):
        for i, name in enumerate(NAMES):
            if h["rate"][i] is not None:
                history.append({"char": name, "min": round((h["t"] - t0) / 60, 1), "win_rate": round(h["rate"][i], 4),
                                "mu": h["mu"][i], "behind": h["state"][i]})
    snaps = [s for s in d.get("cirno") or [] if s.get("elo") is not None]
    ladder = [{"label": s["label"], "cirno_matches": s["matches"], "min": None if not s.get("ts") else round((s["ts"] - t0) / 60, 1),
               "elo": round(s["elo"]), "sd": round(s["sd"]), "smooth": round(s["smooth"]), "n": s["n"]}
              for s in thin(snaps, 250)]
    best = sorted((s for s in snaps if s["n"] >= 12), key=lambda s: -s["smooth"])[:1]
    fixed = [{"label": k, "elo": round(v["elo"]), "sd": round(v["elo_sd"]), "n": v["n"]}
             for k, v in (d.get("fixed") or {}).items() if v]
    events = [{"min": round((e["ts"] - t0) / 60, 1), "char": e["name"], "event": e["type"], "rate": round(e["rate"], 3)}
              for e in (d.get("events") or [])[-40:]]
    status = {"phase": d["phase"], "coordinator_age_s": round(time.time() - d["ts"]), "clock_start": d.get("clock_start"),
              "stop_at": d.get("stop_at"), "hours": d.get("hours"), "matches_normal": d["matches"].get("normal", 0),
              "matches_catchup": d["matches"].get("catchup", 0), "matches_eval": d["matches"].get("eval", 0),
              "cirno_matches": d.get("cirno_matches"), "snapshots": len(d.get("cirno") or []),
              "matches_per_min": round(d.get("matches_per_min") or 0, 1), "decisions_per_s": round(d.get("decisions_per_s") or 0),
              "actors": d.get("actors"), "aborts": d.get("aborts"), "waiting_for": ",".join(d.get("waiting_for") or []),
              "best_snapshot": best[0]["label"] if best else None, "best_smooth_elo": round(best[0]["smooth"]) if best else None,
              "latest_smooth_elo": ladder[-1]["smooth"] if ladder else None}
    playoff = [{"label": k, "matches": v["n"], "win_rate": round(v["win"], 3)} for k, v in (d.get("playoff") or {}).items()]
    return {"status": status, "chars": chars, "history": history, "ladder": ladder, "fixed": fixed,
            "events": events, "playoff": playoff}


def finite(x):
    """NaN and inf (a diverged statistic in some log line) -> None: a page cannot parse them."""
    if isinstance(x, float):
        return x if x == x and abs(x) != float("inf") else None
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [finite(v) for v in x]
    return x


def export(arena: Path, sp: Path) -> dict:
    ppo, curve = ppo_stage(arena)
    sa = arena_stage(sp)
    stage = "selfplay" if sa else "ppo"
    head = {"exported_at": time.time(), "stage": stage, "ppo_done": sum(r["done"] for r in ppo), "ppo_runs": len(ppo),
            "ppo_mdec": round(sum(r["mdec"] for r in ppo), 2), "ppo_dec_per_s": sum(r["dec_per_s"] for r in ppo if not r["done"]),
            "ppo_eta_min": max([r["eta_min"] for r in ppo if r["eta_min"] is not None], default=None)}
    status = {**head, **sa.pop("status", {})}
    try:                                            # the playoff's verdict, once the arena is done
        final = json.loads((sp / "FINAL.json").read_text())
        wins = {t["label"]: t["playoff_win"] for t in final["finalists"]}
        status.update(final_best=final["best"], final_best_win=wins.get(final["best"]),
                      final_start_win=wins.get("cirno@g000000"))
    except (OSError, ValueError, KeyError):
        pass
    return {"status": [status], "ppo": ppo, "ppo_curve": curve,
            **{k: sa.get(k, []) for k in ("chars", "history", "ladder", "fixed", "events", "playoff")}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arena", type=Path, default=Path.home() / "sokubot-runs/arena")
    ap.add_argument("--sp", type=Path, default=None)
    a = ap.parse_args(argv)
    arena = a.arena.expanduser()
    json.dump(finite(export(arena, (a.sp or arena / "sp").expanduser())), sys.stdout, separators=(",", ":"),
              allow_nan=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
