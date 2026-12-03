"""The arena's game slots: versus matches between any two of the 20 policies.

    python -m scripts.arena_actor --run-dir ~/sokubot-runs/arena/sp --games 10 --cpus-per-game 2

Each slot asks the coordinator (scripts/arena_server.py) for an assignment -- two chairs, which of
them train, and a block of matches -- keeps its game running while the characters stay the same
(and relaunches it when they change), plays the block, and reports every match. Weights come from,
and training segments go to, the 20 ordinary learners (one LearnerClient each).

A LIVE chair plays the character's current policy exactly as the PPO actors do (the training
decoding rule, timing jitter), whether or not it trains: both sides of a match play under the same
conditions, so its win rate means something. P2 is trained by handing P1's code the mirrored tick
(sokubot/arena/mirror.py). A FROZEN chair is a checkpoint file under ladder conditions.
"""
from __future__ import annotations

import argparse
import copy
import os
import pickle
import shutil
import socket
import sys
import threading
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.vscom_actor import LearnerClient, _mem_gb, observe, sample, temp_for
from sokubot.arena import PROTOCOL, roster
from sokubot.arena.mirror import mirror_tick
from sokubot.env.vscom import MATCH_OVER, PolicyAgent, VsComEnv, buttons_to_words
from sokubot.rl.real_ppo import (SegmentBuilder, Window, joint_from_words, recv_msg, round_outcome,
                                 send_msg)

MAX_ROUND_DECISIONS = 12_000        # ~17 minutes of game time: a round this long is a stuck game


class CoordClient:
    """One request/reply connection to the coordinator, shared by the slots; reconnects."""

    def __init__(self, run_dir: Path, actor_id: str):
        self.run_dir, self.actor_id = run_dir, actor_id
        self.lock = threading.Lock()
        self.sock: socket.socket | None = None
        self.meta: dict | None = None
        self.done = threading.Event()

    def _connect(self) -> None:
        host, port, nonce = (self.run_dir / "arena.addr").read_text().split()
        s = socket.create_connection((host, int(port)), timeout=30)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(120)
        send_msg(s, {"type": "hello", "protocol": PROTOCOL, "actor": self.actor_id})
        w = recv_msg(s)
        if w.get("type") != "welcome" or w.get("nonce") != nonce:
            s.close()
            raise ConnectionError("not the coordinator the address file names")
        self.sock, self.meta = s, w

    def request(self, msg: dict) -> dict:
        """-> the reply. Retries until it gets one, or until the arena is DONE."""
        while not self.done.is_set():
            with self.lock:
                try:
                    if self.sock is None:
                        self._connect()
                    send_msg(self.sock, msg)
                    return recv_msg(self.sock)
                except (OSError, ConnectionError, EOFError, ValueError, pickle.UnpicklingError) as e:
                    if self.sock is not None:
                        self.sock.close()
                        self.sock = None
                    err = e
            if (self.run_dir / "DONE").exists():
                self.done.set()
                break
            print(f"coordinator not reachable ({err}); retrying", flush=True)
            time.sleep(10)
        return {"type": "done", "done": True}


class LiveChair:
    """One side of a match, played by a character's current policy."""

    def __init__(self, side: int, char: int, client: LearnerClient, train: bool, temp_rule,
                 gen: torch.Generator, kind: str):
        self.side, self.char, self.client, self.train = side, char, client, train
        self.temp_rule, self.gen, self.kind = temp_rule, gen, kind
        m = client.meta
        self.win = Window(m["history"], m["slots"], spec=client.obs.spec)
        self.builder = SegmentBuilder(m["segment"], m["reward"]) if train else None
        if self.builder:
            self.builder.tag = kind
        self.o = None
        self.pending = None
        self.version = -1
        self.sent_decisions = 0

    def view(self, t):
        return t if self.side == 0 else mirror_tick(t)

    def begin(self, t) -> None:
        self.win.reset()
        self.o = observe(self.client.obs, self.win, self.view(t))

    def act(self, t) -> np.ndarray:
        v = self.view(t)
        self.version, pol = self.client.current
        temp = temp_for(v, temp_rule=self.temp_rule)
        act, lp = sample(pol, self.o, self.client.meta["jitter_sigma"], self.gen, temp)
        self.pending = (v, act, lp, temp)
        return buttons_to_words(act)

    def record(self, t2, terminal: bool, start: tuple[int, int], n: int, stem: str) -> None:
        v, act, lp, temp = self.pending
        v2 = self.view(t2)
        out = 0.0
        o_next = self.o                     # unused when the step is terminal
        if terminal:
            my_start = start if self.side == 0 else (start[1], start[0])
            out = round_outcome(my_start, v2.score, self.client.meta["reward"])
            if self.builder:
                over = v2.match_state == MATCH_OVER
                self.builder.rounds.append({
                    "opponent": int(v2.chars[1]), "won": out > 0, "lost": out < 0,
                    "p1_hp": v2.hp_frac[0], "p2_hp": v2.hp_frac[1], "decisions": n,
                    "match_over": over, "match_won": over and v2.score[0] > v2.score[1],
                    "score": list(v2.score), "version": self.version, "level": None, "probe": False,
                    "pool": stem})
        else:
            o_next = observe(self.client.obs, self.win, v2)
        if self.builder:
            self.builder.aid = (int(v.actions[0]), int(v.actions[1]))
            self.builder.add(self.o, act, lp, v.state, v2.state, joint_from_words(v2.words), out,
                             terminal, self.version, temp)
            if self.builder.full():
                seg = self.builder.pop(o_next)
                self.sent_decisions += len(seg["reward"])
                self.client.put(seg)
        self.o = o_next


class FrozenChair:
    """A checkpoint file under ladder conditions: the rated decoding with coupled directions, or
    plain T=1 sampling."""
    train = False

    def __init__(self, side: int, spec: dict, rated_rule: str, cache: OrderedDict):
        self.side, self.char, self.version = side, spec["char"], -1
        self.sent_decisions = 0
        key = (spec["path"], spec["decoder"], side)
        agent = cache.pop(key, None)
        if agent is None:
            rated = spec["decoder"] == "rated"
            agent = PolicyAgent(Path(spec["path"]).expanduser(), side=side, couple="dir" if rated else "none")
            if rated:
                from sokubot.env.rules import TempRule
                agent = TempRule(agent, rated_rule)
        cache[key] = agent                  # most recently used last
        while len(cache) > 8:
            cache.popitem(last=False)
        self.agent = agent

    def begin(self, t) -> None:
        self.agent.reset()

    def act(self, t) -> np.ndarray:
        return np.asarray(self.agent.act(t))

    def record(self, *a) -> None:
        pass


def play_match(env: VsComEnv, chairs: list, chars: tuple[int, int], pool: str, stats: dict) -> dict:
    """One best-of-3. -> {winner: 0 | 1 | None, score, rounds, decisions}."""
    rounds, total = [], 0
    while True:
        t = env.reset()
        if tuple(t.chars) != chars:
            raise RuntimeError(f"the game plays {tuple(t.chars)}, the assignment is {chars}")
        for ch in chairs:
            ch.begin(t)
        start, n = t.score, 0
        while True:
            words = np.stack([chairs[0].act(t), chairs[1].act(t)])      # a B line: P1 then P2
            t2 = env.step(words)
            terminal = not t2.fight
            n += 1
            for ch in chairs:
                ch.record(t2, terminal, start, n, pool)
            stats["decisions"] += 1
            if terminal:
                break
            if n >= MAX_ROUND_DECISIONS:
                raise RuntimeError(f"round still running after {n} decisions")
            t = t2
        w0, w1 = t2.score[0] > start[0], t2.score[1] > start[1]
        rounds.append([0 if w0 and not w1 else 1 if w1 and not w0 else None, n,
                       round(t2.hp_frac[0], 4), round(t2.hp_frac[1], 4)])
        total += n
        stats["rounds"] += 1
        if t2.match_state == MATCH_OVER:
            break
    a, b = t2.score
    return {"winner": 0 if a > b else 1 if b > a else None, "score": [a, b], "rounds": rounds,
            "decisions": [total, total]}


def slot(k: int, coord: CoordClient, clients: dict, make_game, seed: int, stats: dict,
         actor_id: str) -> None:
    from sokubot.env.rules import parse_temp_spec
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(seed * 1000 + k)
    game, key, env, failures = None, None, None, 0
    cache: OrderedDict = OrderedDict()
    train_rule = rated_rule = None
    while not coord.done.is_set():
        asg = coord.request({"type": "next", "slot": k})
        if asg["type"] == "done":
            coord.done.set()
            break
        if asg["type"] == "wait":
            time.sleep(asg.get("seconds", 15))
            continue
        if train_rule is None:
            train_rule = parse_temp_spec(coord.meta["train_temp_rule"])
            rated_rule = coord.meta["rated_temp_rule"]
        played = 0
        try:
            specs = asg["chairs"]
            chars = (specs[0]["char"], specs[1]["char"])
            decks = coord.meta["decks"]
            for s in specs:
                if s["src"] == "live":
                    t0 = time.time()
                    while not clients[s["char"]].ready.wait(timeout=5):
                        if coord.done.is_set() or time.time() - t0 > 900:
                            raise RuntimeError(f"no learner for {roster.NAMES[s['char']]}")
            if game is None or key != chars:
                if game is not None:
                    game.close()
                    game = None
                t0 = time.time()
                game = make_game(k, chars, (decks[chars[0]], decks[chars[1]]))
                env = VsComEnv(game.start(), timeout=120.0)
                key = chars
                stats["launches"] += 1
                stats["launch_s"] += time.time() - t0
            chairs = [LiveChair(j, s["char"], clients[s["char"]], asg["train"][j], train_rule, gen, asg["kind"])
                      if s["src"] == "live" else FrozenChair(j, s, rated_rule, cache)
                      for j, s in enumerate(specs)]
            for _ in range(asg["block"]):
                if coord.done.is_set():
                    break
                t0 = time.time()
                sent = [c.sent_decisions for c in chairs]
                r = play_match(env, chairs, chars, asg["kind"], stats)
                rec = {"id": asg["id"], "kind": asg["kind"], "train": asg["train"], "behind": asg["behind"],
                       "snapshot": asg["snapshot"], "playoff": asg.get("playoff", False),
                       "chairs": [{"char": s["char"], "label": s["label"], "src": s["src"]} for s in specs],
                       **r, "versions": [c.version for c in chairs],
                       "sent": [c.sent_decisions - x for c, x in zip(chairs, sent)],
                       "actor": actor_id, "secs": round(time.time() - t0, 1)}
                if coord.request({"type": "result", "record": rec}).get("done"):
                    coord.done.set()
                played += 1
                stats["matches"] += 1
                failures = 0
        except Exception as e:                       # one dead game must not end the actor
            failures += 1
            stats["failures"] += 1
            print(f"[game {k}] {type(e).__name__}: {e} (failure {failures})", flush=True)
            if failures <= 2:
                traceback.print_exc()
            coord.request({"type": "abort", "assignment": asg, "played": played,
                           "why": f"{type(e).__name__}: {e}"[:200]})
            if game is not None:
                game.close()
            game, key = None, None
            time.sleep(min(300, 20 * failures))
    if game is not None:
        game.close()


def main(argv: list[str] | None = None) -> int:
    from scripts import vscom_play
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--cpus-per-game", type=int, default=2)
    ap.add_argument("--game-offset", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sfe", type=Path, default=Path("~/sfe").expanduser())
    ap.add_argument("--game-base", type=Path, default=Path("~/sfe-game").expanduser())
    ap.add_argument("--dll", type=Path, default=Path("~/sfe-vscom-dll-rs/SokuFrameExtractor.dll").expanduser())
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--local", type=Path, default=None)
    ap.add_argument("--refresh-s", type=float, default=20.0, help="seconds between weight fetches per character")
    a = ap.parse_args(argv)
    os.environ.setdefault("SFE_LP_NUM_THREADS", "2")     # the renderer pool cap: see vscom_actor.main
    torch.set_num_threads(1)
    host = socket.gethostname().split(".")[0]
    actor_id = f"{host}-{os.getpid()}"
    a.work = a.work or Path(f"~/sfe-vscom-work/arena/{actor_id}").expanduser()
    a.local = a.local or Path(os.environ.get("TMPDIR", "/tmp")) / f"arena-actor-{os.getpid()}"
    for d in (a.work, a.local):
        d.mkdir(parents=True, exist_ok=True)
    replays = a.local / "replays"
    replays.mkdir(exist_ok=True)
    rep = next(Path("~/sfe-replays").expanduser().glob("*.rep"))
    shutil.copy2(rep, replays / rep.name)

    coord = CoordClient(a.run_dir.expanduser(), actor_id)
    while not (a.run_dir.expanduser() / "arena.addr").exists():
        time.sleep(5)
    coord.request({"type": "ping"})                       # connects, which fills coord.meta
    if coord.done.is_set():
        return 0
    clients = {}
    for c, run in coord.meta["learners"].items():
        clients[int(c)] = LearnerClient(Path(run), actor_id, refresh_s=a.refresh_s)
        clients[int(c)].start()

    def make_game(k: int, chars: tuple[int, int], decks: tuple[str, str]):
        b = copy.copy(a)
        b.versus, b.level, b.p1_deck = True, 3, 0
        b.p1_char, b.p2_char = chars
        b.p1_deck_cards, b.p2_deck_cards = decks
        b.p2_char_weights, b.capture, b.video = "", False, False
        return vscom_play.game_for(k, b, replays)

    stats = {"decisions": 0, "rounds": 0, "matches": 0, "failures": 0, "launches": 0, "launch_s": 0.0}
    threads = []
    for k in range(a.games):
        th = threading.Thread(target=slot, args=(k, coord, clients, make_game, a.seed, stats, actor_id), daemon=True)
        th.start()
        threads.append(th)
        time.sleep(2.0)
    last = 0
    while not coord.done.is_set() and any(t.is_alive() for t in threads):
        coord.done.wait(timeout=60)
        d = stats["decisions"]
        sent, dropped = sum(c.sent for c in clients.values()), sum(c.dropped for c in clients.values())
        print(f"[{actor_id}] {d:,} decisions ({(d - last) / 60:.0f}/s), {stats['matches']} matches, "
              f"{sent} segments sent, {dropped} dropped, {stats['failures']} game failures, "
              f"{stats['launches']} launches (mean {stats['launch_s'] / max(1, stats['launches']):.0f}s), "
              f"{_mem_gb()}", flush=True)
        last = d
    for th in threads:
        th.join(timeout=60)
    for c in clients.values():
        c.stop.set()
    shutil.rmtree(a.local, ignore_errors=True)
    shutil.rmtree(a.work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    rc = main()
    # Slot threads may still be inside torch or a game; a normal interpreter exit then aborts
    # ("terminate called without an active exception", exit 134, first smoke test). Slurm reaps the games.
    sys.stdout.flush()
    os._exit(rc)
