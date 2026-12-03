"""The 20-character arena's coordinator: matchmaking, the catch-up rule, Cirno snapshots, ratings.

    python -m scripts.arena_server --run-dir ~/sokubot-runs/arena/sp --hours 12

`<run-dir>/arena.json` names the 20 learners' run dirs, the fixed Cirno anchors and the frozen cast
(scripts/arena_setup.py writes it). Actors (scripts/arena_actor.py) find this process through
`<run-dir>/arena.addr` and ask for matches; the 20 learners are plain train_vscom_ppo runs and know
nothing of the arena.

PHASES   waiting   until every learner is serving; then the clock starts.
         training  `--hours` of self-play.
         stopping  STOP in every learner's run dir; wait for their DONE; snapshot the final Cirno.
         playoff   the final Cirno and the best earlier snapshots against one fixed field.
         done      FINAL.json, final/cirno-best.pt; actors are told to leave.

RESUMABLE. results.jsonl is the record: on start it is replayed into a fresh Scheduler, which
rebuilds every window, catch-up state, counter and rating. state.json holds only the clock and
phase; the snapshots are the files in cirno_ckpts/.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import signal
import socket
import threading
import time
from collections import deque
from pathlib import Path

from sokubot.arena import PROTOCOL, ratings, roster
from sokubot.arena.scheduler import CATCHUP, EVAL, NORMAL, ArenaConfig, Scheduler
from sokubot.rl.real_ppo import recv_msg, send_msg

HISTORY_EVERY = 240.0


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":")))
    os.replace(tmp, path)


def tail_json(path: Path) -> dict | None:
    """The last complete JSON line of a log, read from its end."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 65536))
            lines = fh.read().split(b"\n")
    except OSError:
        return None
    for line in reversed(lines):
        if line.strip():
            try:
                return json.loads(line)
            except ValueError:
                continue
    return None


class Coordinator:
    def __init__(self, run_dir: Path, hours: float, playoff_matches: int = 176,
                 playoff_minutes: float = 60.0, cirno_weights=None):
        """`cirno_weights()` -> a load_agent-format dict of the current Cirno, or None while it is
        not available (main() wires it to a LearnerClient; tests pass a stub)."""
        self.dir = run_dir
        self.spec = json.loads((run_dir / "arena.json").read_text())
        self.hours, self.playoff_matches, self.playoff_minutes = hours, playoff_matches, playoff_minutes
        self.cirno_weights = cirno_weights
        self.learners = {c: Path(self.spec["learners"][roster.NAMES[c]]).expanduser() for c in range(roster.N)}
        cfg = ArenaConfig(**self.spec.get("config", {}))
        self.sched = Scheduler(cfg, self.spec.get("anchors"), self.spec.get("cast"))
        self.online = ratings.Online(list(roster.NAMES))
        self.ladder_games: list[tuple[str, str, bool]] = []
        self.ladder: dict[str, dict] = {}
        self.ckpts = run_dir / "cirno_ckpts"
        self.ckpts.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.recent: deque = deque(maxlen=20000)        # (ts, decisions) of finished matches
        self.actors: dict[str, float] = {}
        self.events: list[dict] = []
        self.history: list[dict] = []
        self.playoff_results: dict[str, list[float]] = {}
        self.snapshot_meta: dict[str, dict] = {}
        self.errors = 0
        st_path = run_dir / "state.json"
        self.state = json.loads(st_path.read_text()) if st_path.exists() else {
            "phase": "waiting", "clock_start": None, "stop_at": None, "playoff_start": None,
            "finalists": None}
        self._restore()
        self.results = open(run_dir / "results.jsonl", "a")

    # ---- persistence ----------------------------------------------------------------------------
    def snapshot_spec(self, label: str, path: Path) -> dict:
        return {"char": roster.CIRNO, "src": "frozen", "label": label, "path": str(path), "decoder": "rated"}

    def _restore(self) -> None:
        for p in sorted(self.ckpts.glob("cirno_g*.pt")) + sorted(self.ckpts.glob("cirno_final.pt")):
            label = "cirno@final" if p.stem == "cirno_final" else "cirno@" + p.stem[len("cirno_"):]
            self.sched.add_snapshot(label, self.snapshot_spec(label, p))
            m = p.with_suffix(".json")
            self.snapshot_meta[label] = json.loads(m.read_text()) if m.exists() else {}
        log = self.dir / "results.jsonl"
        n = 0
        if log.exists():
            for line in open(log):
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue                          # a line cut by a kill
                self._account(rec)
                n += 1
        self.sched.snapshots_requested = self.sched.cirno_matches // self.sched.cfg.snapshot_every
        hist = self.dir / "history.jsonl"
        if hist.exists():
            for line in open(hist):
                try:
                    self.history.append(json.loads(line))
                except ValueError:
                    continue
        if self.state.get("finalists"):
            self.sched.start_playoff(self.state["finalists"])
        if n:
            print(f"restored {n} results, {len(self.sched.snapshots)} snapshots, phase {self.state['phase']}",
                  flush=True)

    def save_state(self) -> None:
        write_json(self.dir / "state.json", self.state)

    def _account(self, rec: dict) -> list[dict]:
        events = self.sched.apply(rec)
        a, b = rec["chairs"][0], rec["chairs"][1]
        if rec["kind"] in (NORMAL, CATCHUP):
            if a["char"] != b["char"] and rec["winner"] is not None:
                self.online.update(roster.NAMES[a["char"]], roster.NAMES[b["char"]], rec["winner"] == 0)
        elif rec["winner"] is not None and a["label"] != b["label"]:
            self.ladder_games.append((a["label"], b["label"], rec["winner"] == 0))
            if rec.get("playoff"):
                s = rec["snapshot"]
                me = 0 if a["label"] == s else 1
                self.playoff_results.setdefault(s, []).append(float(rec["winner"] == me))
        self.recent.append((rec["ts"], int(rec.get("decisions", [0])[0])))
        self.events.extend(events)
        for e in events:
            e["name"] = roster.NAMES[e["char"]]
        return events

    # ---- requests -------------------------------------------------------------------------------
    def welcome(self) -> dict:
        return {"type": "welcome", "protocol": PROTOCOL,
                "learners": {c: str(p) for c, p in self.learners.items()},
                "train_temp_rule": self.spec.get("train_temp_rule", "else:0.3:0.6"),
                "rated_temp_rule": self.spec.get("rated_temp_rule", "else:0.3:0.6"),
                "decks": {c: roster.DECKS[c] for c in range(roster.N)}}

    def next_assignment(self) -> dict:
        with self.lock:
            phase = self.state["phase"]
            if phase == "done":
                return {"type": "done"}
            if phase not in ("training", "playoff"):
                return {"type": "wait", "seconds": 15}
            a = self.sched.assign()
            return {"type": "match", "playoff": phase == "playoff", **a}

    def result(self, rec: dict) -> None:
        with self.lock:
            rec["ts"] = time.time()
            events = self._account(rec)
            self.results.write(json.dumps(rec, separators=(",", ":")) + "\n")
            self.results.flush()
        for e in events:
            print(f"EVENT {e['type']}: {e['name']} at {e['rate']:.3f} after {e['matches']} matches", flush=True)

    def abort(self, assignment: dict, played: int, why: str) -> None:
        """A game died mid-block: give back what was not played."""
        left = max(0, assignment["block"] - played)
        with self.lock:
            self.errors += 1
            if assignment["kind"] == EVAL and assignment.get("snapshot"):
                s = assignment["snapshot"]
                self.sched.eval_out[s] = max(0, self.sched.eval_out.get(s, 0) - left)
            if assignment["kind"] == CATCHUP and assignment.get("behind") is not None:
                st = self.sched.chars[assignment["behind"]]
                st.catch_assigned = max(0, st.catch_assigned - left)
        print(f"abort ({assignment['kind']}, {left} unplayed): {why}", flush=True)

    # ---- Cirno ------------------------------------------------------------------------------------
    def take_snapshot(self, label_stem: str, ck: dict) -> str:
        import torch
        path = self.ckpts / f"{label_stem}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save(ck, tmp)
        os.replace(tmp, path)
        label = "cirno@final" if label_stem == "cirno_final" else "cirno@" + label_stem[len("cirno_"):]
        meta = {"cirno_matches": self.sched.cirno_matches, "version": int(ck.get("version", -1)),
                "decisions": int(ck.get("decisions", 0) or 0), "ts": time.time()}
        write_json(path.with_suffix(".json"), meta)
        with self.lock:
            self.snapshot_meta[label] = meta
            self.sched.add_snapshot(label, self.snapshot_spec(label, path))
        return label

    def maybe_snapshot(self) -> str | None:
        with self.lock:
            first = not self.sched.snapshots
            due = self.sched.snapshot_due()
            n = self.sched.cirno_matches
        if not (first or due) or self.cirno_weights is None:
            return None
        ck = self.cirno_weights()
        if ck is None:
            return None
        info = tail_json(self.learners[roster.CIRNO] / "log.jsonl") or {}
        ck["decisions"] = info.get("decisions", 0)
        label = self.take_snapshot(f"cirno_g{n:06d}", ck)
        with self.lock:
            self.sched.snapshot_taken()
        return label

    # ---- phases -----------------------------------------------------------------------------------
    def all_learners_up(self) -> list[str]:
        """Characters whose learner has not published an address yet."""
        return [roster.NAMES[c] for c, p in self.learners.items() if not (p / "learner.addr").exists()]

    def learners_done(self) -> list[str]:
        return [roster.NAMES[c] for c, p in self.learners.items() if (p / "DONE").exists()]

    def tick(self) -> None:
        now, st = time.time(), self.state
        if st["phase"] == "waiting":
            if not self.all_learners_up() and (self.sched.snapshots or self.maybe_snapshot()):
                st.update(phase="training", clock_start=now, stop_at=now + self.hours * 3600)
                print(f"all 20 learners up: training until {time.ctime(st['stop_at'])}", flush=True)
                self.save_state()
        elif st["phase"] == "training":
            self.maybe_snapshot()
            if now >= st["stop_at"]:
                for p in self.learners.values():
                    (p / "STOP").write_text("arena: training time is up\n")
                st.update(phase="stopping", stopping_since=now)
                print("training time is up: STOP written to every learner", flush=True)
                self.save_state()
        elif st["phase"] == "stopping":
            done = self.learners_done()
            cirno_done = (self.learners[roster.CIRNO] / "DONE").exists()
            if (len(done) == roster.N or now - st["stopping_since"] > 900) and cirno_done:
                self.start_playoff()
        elif st["phase"] == "playoff":
            need = [f for f in st["finalists"] if len(self.playoff_results.get(f, [])) < self.playoff_matches]
            if not need or now - st["playoff_start"] > self.playoff_minutes * 60:
                self.finish()

    def start_playoff(self) -> None:
        import torch
        final = "cirno@final"
        if final not in self.sched.snapshot_spec:
            run = self.learners[roster.CIRNO]
            snaps = sorted(run.glob("policy_v*.pt"), key=lambda p: p.name)
            if not snaps:
                raise RuntimeError(f"no final policy snapshot in {run}")
            ck = torch.load(snaps[-1], map_location="cpu", weights_only=False)
            self.take_snapshot("cirno_final", ck)
        with self.lock:
            self.ladder = ratings.ladder_fit(self.ladder_games)
            order = [s for s in self.sched.snapshots if s != final]
            finalists = ratings.pick_finalists(order, self.ladder, final)
            self.sched.start_playoff(finalists)
            self.state.update(phase="playoff", playoff_start=time.time(), finalists=finalists)
        self.save_state()
        print(f"playoff: {finalists}", flush=True)

    def finish(self) -> None:
        with self.lock:
            self.ladder = ratings.ladder_fit(self.ladder_games, orders=10)
            table = []
            for f in self.state["finalists"]:
                r = self.playoff_results.get(f, [])
                v = self.ladder.get(f, {})
                table.append({"label": f, "path": self.sched.snapshot_spec[f]["path"],
                              "playoff_matches": len(r), "playoff_win": sum(r) / len(r) if r else None,
                              "elo": v.get("elo"), "elo_sd": v.get("elo_sd"), "mu": v.get("mu"),
                              "meta": self.snapshot_meta.get(f, {})})
        best = max((t for t in table if t["mu"] is not None), key=lambda t: t["mu"])
        final_dir = self.dir / "final"
        final_dir.mkdir(exist_ok=True)
        shutil.copy2(best["path"], final_dir / "cirno-best.pt")
        last = next(t for t in table if t["label"] == "cirno@final")
        shutil.copy2(last["path"], final_dir / "cirno-last.pt")
        write_json(self.dir / "FINAL.json", {"best": best["label"], "finalists": table,
                                             "anchors": {a: self.ladder.get(a) for a in self.sched.anchors}})
        self.state["phase"] = "done"
        self.save_state()
        (self.dir / "DONE").write_text(best["label"] + "\n")
        print(f"done. best finalist: {best['label']} (Elo {best['elo']:+.0f} vs the BC clone)", flush=True)

    # ---- the dashboard ------------------------------------------------------------------------
    def refit(self) -> None:
        with self.lock:
            games = list(self.ladder_games)
        fit = ratings.ladder_fit(games)
        with self.lock:
            self.ladder = fit

    def dashboard(self) -> dict:
        now = time.time()
        with self.lock:
            chars = self.sched.table()
            online = self.online.table()
            span = 300.0
            rec = [d for t, d in self.recent if now - t <= span]
            snaps = [s for s in self.sched.snapshots]
            ladder = self.ladder
            sm_in = [s for s in snaps if s in ladder]
            sm = dict(zip(sm_in, ratings.smooth([ladder[s]["elo"] for s in sm_in],
                                                [ladder[s]["n"] for s in sm_in])))
            cirno = [{"label": s, "matches": self.snapshot_meta.get(s, {}).get("cirno_matches"),
                      "ts": self.snapshot_meta.get(s, {}).get("ts"),
                      "elo": ladder.get(s, {}).get("elo"), "sd": ladder.get(s, {}).get("elo_sd"),
                      "smooth": sm.get(s), "n": ladder.get(s, {}).get("n", 0)} for s in snaps]
            fixed = {a: ladder.get(a) for a in list(self.sched.anchors) + list(self.sched.cast)}
            out = {"ts": now, **{k: self.state.get(k) for k in ("phase", "clock_start", "stop_at",
                                                                 "playoff_start", "finalists")},
                   "hours": self.hours, "matches": dict(self.sched.matches),
                   "cirno_matches": self.sched.cirno_matches,
                   "matches_per_min": len(rec) / (span / 60), "decisions_per_s": sum(rec) / span,
                   "actors": sum(now - t < 180 for t in self.actors.values()),
                   "shares": self.sched.shares(), "aborts": self.errors,
                   "waiting_for": self.all_learners_up() if self.state["phase"] == "waiting" else [],
                   "cirno": cirno, "fixed": fixed, "events": self.events[-60:],
                   "playoff": {f: {"n": len(r), "win": sum(r) / len(r)} for f, r in self.playoff_results.items() if r}}
        for row in chars:
            row["mu"], row["sigma"] = online[row["name"]]
            run = self.learners[row["char"]]
            info = tail_json(run / "log.jsonl")
            if info:
                row["learner"] = {k: info.get(k) for k in ("version", "decisions", "update_s", "kl", "entropy",
                                                            "v_r2", "dropped_segments", "actors")}
                try:
                    row["learner"]["age_s"] = now - (run / "log.jsonl").stat().st_mtime
                except OSError:
                    pass
        out["chars"] = chars
        return out

    def push_history(self, dash: dict) -> None:
        point = {"t": dash["ts"], "rate": [r["rate"] for r in dash["chars"]],
                 "mu": [round(r["mu"], 3) for r in dash["chars"]],
                 "state": [int(r["state"] == CATCHUP) for r in dash["chars"]],
                 "matches": [r["matches"] for r in dash["chars"]], "mpm": dash["matches_per_min"]}
        self.history.append(point)
        with open(self.dir / "history.jsonl", "a") as fh:
            fh.write(json.dumps(point) + "\n")


def serve(conn: socket.socket, peer, co: Coordinator, nonce: str) -> None:
    name = f"{peer[0]}:{peer[1]}"
    try:
        hello = recv_msg(conn)
        if hello.get("protocol") != PROTOCOL:
            send_msg(conn, {"type": "error", "why": "protocol"})
            return
        name = hello.get("actor", name)
        send_msg(conn, {**co.welcome(), "nonce": nonce})
        while True:
            msg = recv_msg(conn)
            co.actors[name] = time.time()
            if msg["type"] == "next":
                send_msg(conn, co.next_assignment())
                continue
            if msg["type"] == "result":
                co.result(msg["record"])
            elif msg["type"] == "abort":
                co.abort(msg["assignment"], msg["played"], msg.get("why", ""))
            send_msg(conn, {"type": "ack", "done": co.state["phase"] == "done"})
    except (ConnectionError, OSError, EOFError, pickle.UnpicklingError):
        pass
    finally:
        conn.close()


def listen(co: Coordinator, advertise: str = "") -> str:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", 0))
    srv.listen(1024)
    nonce = os.urandom(8).hex()
    addr = f"{advertise or socket.gethostname()} {srv.getsockname()[1]} {nonce}"
    tmp = co.dir / "arena.addr.tmp"
    tmp.write_text(addr + "\n")
    os.replace(tmp, co.dir / "arena.addr")

    def accept_loop():
        while True:
            conn, peer = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=serve, args=(conn, peer, co, nonce), daemon=True).start()
    threading.Thread(target=accept_loop, daemon=True).start()
    return addr


def cirno_source(run_dir: Path):
    """The current Cirno weights, kept fresh by a LearnerClient to its learner."""
    from scripts.vscom_actor import LearnerClient
    client = LearnerClient(run_dir, "arena-coordinator", refresh_s=3.0)
    client.start()

    def weights():
        if not client.ready.is_set() or client.current is None:
            return None
        version, pol = client.current
        m = client.meta
        return {"policy": {k: v.clone() for k, v in pol.state_dict().items()},
                "obs": {k: v.clone() for k, v in client.obs.state_dict().items()},
                "history": m["history"], "ticks": m["ticks"], "slots": m["slots"],
                "obs_extra": m.get("obs_extra", 0), "obs_spec": m.get("obs_spec"), "version": version}
    return weights


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--hours", type=float, default=12.0)
    ap.add_argument("--playoff-matches", type=int, default=176, help="per finalist (44 = one cycle of the field)")
    ap.add_argument("--playoff-minutes", type=float, default=60.0)
    ap.add_argument("--advertise-host", default="")
    ap.add_argument("--ladder-every", type=float, default=180.0)
    a = ap.parse_args(argv)
    run = a.run_dir.expanduser()
    if (run / "DONE").exists():
        print("DONE exists: this arena is finished", flush=True)
        return 0
    spec = json.loads((run / "arena.json").read_text())
    co = Coordinator(run, a.hours, a.playoff_matches, a.playoff_minutes,
                     cirno_weights=cirno_source(Path(spec["learners"]["cirno"]).expanduser()))
    stop = {"why": None}
    for s in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(s, lambda signum, _f: stop.update(why=signal.Signals(signum).name))
    print(f"arena coordinator at {listen(co, a.advertise_host)} | phase {co.state['phase']}", flush=True)
    last_dash = last_ladder = last_hist = last_print = 0.0
    refitting: threading.Thread | None = None
    while co.state["phase"] != "done":
        if stop["why"]:
            print(f"stopping ({stop['why']}): exit 99", flush=True)
            co.save_state()
            return 99
        try:
            co.tick()
            now = time.time()
            if now - last_ladder > a.ladder_every and (refitting is None or not refitting.is_alive()):
                refitting = threading.Thread(target=co.refit, daemon=True)
                refitting.start()
                last_ladder = now
            if now - last_dash > 20:
                dash = co.dashboard()
                if co.state["phase"] == "training" and now - last_hist > HISTORY_EVERY:
                    co.push_history(dash)
                    last_hist = now
                dash["history"] = co.history[-240:] if len(co.history) <= 240 else \
                    co.history[::max(1, len(co.history) // 240)] + [co.history[-1]]
                write_json(run / "dashboard.json", dash)
                last_dash = now
                if now - last_print > 120:
                    behind = [r["name"] for r in dash["chars"] if r["state"] == CATCHUP]
                    print(f"{time.strftime('%H:%M:%S')} {dash['phase']} | matches {dash['matches']} | "
                          f"{dash['matches_per_min']:.0f}/min, {dash['decisions_per_s']:.0f} dec/s | actors "
                          f"{dash['actors']} | Cirno {dash['cirno_matches']} matches, "
                          f"{len(dash['cirno'])} snapshots | behind: {behind or '-'} | aborts {dash['aborts']}"
                          + (f" | waiting for {len(dash['waiting_for'])} learners" if dash['waiting_for'] else ""),
                          flush=True)
                    last_print = now
        except Exception as e:                      # the arena must outlive one bad snapshot or file
            import traceback
            traceback.print_exc()
            print(f"coordinator loop error: {type(e).__name__}: {e}", flush=True)
        time.sleep(3)
    write_json(run / "dashboard.json", co.dashboard() | {"history": co.history[-240:]})
    time.sleep(120)                                 # let every actor hear "done"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
