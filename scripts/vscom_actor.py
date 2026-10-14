"""PPO on the real game against its own AI (vs COM): an actor.

    python -m scripts.vscom_actor --run-dir ~/sokubot-runs/vscom-ppo-s0 --games 8 \\
        --cpus-per-game 2 --game-offset 0 --seed 11

Plays `--games` games at once, each in its own bwrap sandbox, with a shared local copy of the
learner's policy, and ships fixed-length segments to the learner named in `<run-dir>/learner.addr`
(see sokubot/rl/real_ppo.py). New weights are fetched by a background thread and swapped in whole,
so a slow download never holds a game past the DLL's reply timeout. If the learner goes away the
games keep playing on the last weights, segments are dropped, and the client reconnects to whatever
the address file names next. A dead game is relaunched. The actor exits when the learner says the
run is done, or at --stop-after-hours.
"""
from __future__ import annotations

import argparse
import copy
import os
import queue
import shutil
import socket
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sokubot.env.vscom import MATCH_OVER, VsComEnv, buttons_to_words
from sokubot.rl.policy import SokuPolicy
from sokubot.rl.real_ppo import (PROTOCOL, SegmentBuilder, Window, joint_from_words, recv_msg,
                                 round_outcome, send_msg)
from sokubot.rl.state_arena import StateObs


class LearnerClient(threading.Thread):
    """The actor's one connection to the learner: segments out, weights in."""

    def __init__(self, run_dir: Path, actor_id: str, refresh_s: float = 5.0):
        super().__init__(daemon=True)
        self.run_dir, self.actor_id, self.refresh_s = run_dir, actor_id, refresh_s
        self.out: queue.Queue = queue.Queue(maxsize=512)
        self.ready = threading.Event()
        self.stop = threading.Event()
        self.meta: dict | None = None
        self.obs: StateObs | None = None
        self.current: tuple[int, SokuPolicy] | None = None   # (version, policy), swapped whole
        self.level: int | None = None          # the COM difficulty the learner wants played now
        self.stage = 0
        self.sent = self.dropped = 0

    def _policy(self, sd: dict) -> SokuPolicy:
        pol = SokuPolicy(self.meta["obs_dim"], self.meta["history"], self.meta["ticks"])
        pol.load_state_dict(sd)
        pol.eval()
        return pol

    def _connect(self) -> socket.socket:
        while not self.stop.is_set():
            try:
                host, port, nonce = (self.run_dir / "learner.addr").read_text().split()
                s = socket.create_connection((host, int(port)), timeout=30)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(120)
                send_msg(s, {"type": "hello", "protocol": PROTOCOL, "actor": self.actor_id})
                w = recv_msg(s)
                if w.get("type") != "welcome":
                    raise ConnectionError(str(w))
                if w["meta"].get("nonce") != nonce:
                    # A learner that is not the one the address file names: an old process that
                    # still holds its port. Feeding it would train a run nobody is watching.
                    s.close()
                    raise ConnectionError("the learner's nonce is not the address file's")
                if self.meta is None:
                    self.meta = w["meta"]
                    obs = StateObs(np.zeros(33, np.float32), np.ones(33, np.float32),
                                   np.zeros(7, np.float32), np.ones(7, np.float32),
                                   self.meta["slots"], n_extra=self.meta.get("obs_extra", 0),
                                   spec=self.meta.get("obs_spec"))
                    obs.load_state_dict(self.meta["obs"])
                    self.obs = obs.eval()
                wt = recv_msg(s)
                self.current = (wt["version"], self._policy(wt["weights"]))
                self.level = w["meta"].get("level")
                self.stage = w["meta"].get("stage", 0)
                if w.get("done"):
                    self.stop.set()
                self.ready.set()
                print(f"[{self.actor_id}] connected to {host}:{port}, weights v{wt['version']}",
                      flush=True)
                return s
            except (OSError, ConnectionError, ValueError, EOFError) as e:
                if (self.run_dir / "DONE").exists():
                    # Started after the learner finished (a queued array task): no one will ever
                    # answer. 13 bcppo-s0 tasks sat here on ~440 cores, 2026-10-06.
                    print(f"[{self.actor_id}] the run is already DONE; exiting", flush=True)
                    self.stop.set()
                    break
                print(f"[{self.actor_id}] learner not reachable ({e}); retrying", flush=True)
                time.sleep(10)
        raise ConnectionError("stopped")

    def run(self) -> None:
        last_fetch = 0.0
        while not self.stop.is_set():
            try:
                s = self._connect()
            except ConnectionError:
                return
            try:
                while not self.stop.is_set():
                    try:
                        seg = self.out.get(timeout=5.0)
                        send_msg(s, {"type": "segment", "segment": seg})
                        self.sent += 1
                    except queue.Empty:
                        send_msg(s, {"type": "ping"})
                    ack = recv_msg(s)
                    if "level" in ack:
                        self.level = ack["level"]
                        self.stage = ack.get("stage", 0)
                    if ack.get("done"):
                        print(f"[{self.actor_id}] the learner says the run is done", flush=True)
                        self.stop.set()
                        break
                    if (ack["version"] > self.current[0]
                            and time.time() - last_fetch >= self.refresh_s):
                        send_msg(s, {"type": "weights"})
                        wt = recv_msg(s)
                        self.current = (wt["version"], self._policy(wt["weights"]))
                        last_fetch = time.time()
            except (OSError, ConnectionError, EOFError) as e:
                print(f"[{self.actor_id}] lost the learner ({e}); reconnecting", flush=True)
                try:
                    s.close()
                except OSError:
                    pass
                time.sleep(5)

    def put(self, seg: dict) -> None:
        """Queue a segment; if the learner is away for long, drop the oldest (they go stale)."""
        while True:
            try:
                self.out.put_nowait(seg)
                return
            except queue.Full:
                try:
                    self.out.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass


def observe(obs: StateObs, win: Window, t) -> np.ndarray:
    """Push tick `t` into the round's window -> the policy's observation [H, dim]."""
    s, p = win.push(t)
    x = torch.from_numpy(win.features())[None] if obs.n_extra else None
    side = torch.zeros(1, dtype=torch.long)
    with torch.no_grad():
        return obs(torch.from_numpy(s)[None], torch.from_numpy(p)[None], side, x)[0].numpy()


def sample(pol: SokuPolicy, o: np.ndarray, sigma: float, gen: torch.Generator):
    """-> (executed action [ticks, 10] uint8, its log-probability under `pol`). The EXECUTED,
    jittered chunk is what is scored, exactly as the simulator arena scores it."""
    side = torch.zeros(1, dtype=torch.long)
    x = torch.from_numpy(o)[None]
    with torch.no_grad():
        act, lp = pol.act_and_score(x, side, sigma, generator=gen)
    return act[0].numpy().astype(np.uint8), float(lp[0])


def holds_back(seed: int, k: int, frac: float) -> bool:
    """Whether game slot (actor seed, k) plays one curriculum stage back: a stable hash, so about
    `frac` of slots do and the same ones always do."""
    return ((seed * 1000 + k) * 2654435761 % 2 ** 32) / 2 ** 32 < frac


class _Fixed:
    """The sampled chunk as an agent, so sokubot.env.rules can wrap it (--rules)."""
    words = None

    def reset(self) -> None:
        pass

    def act(self, t):
        return self.words


def play_game(k: int, client: LearnerClient, make_game, seed: int, stats: dict,
              probe: bool = False, rules=None) -> None:
    """One game slot: launch, play rounds into segments until told to stop, relaunch on failure.

    `make_game(k, level)` launches at a COM difficulty. Under a curriculum the learner moves the
    level; the game is relaunched at the next MATCH boundary, never mid-match. A `probe` slot stays
    at the curriculum's last level throughout, to measure the target while the rest train.
    """
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(seed * 1000 + k)
    client.ready.wait()
    meta = client.meta
    cfg = meta["reward"]
    failures = 0

    # A fixed share of slots plays one stage back (`prev_level_frac`), chosen by a stable hash of
    # the slot so the same games stay back and relaunches happen only when a stage changes.
    back = holds_back(seed, k, meta.get("prev_level_frac", 0.0))

    def wanted() -> int | None:
        if probe and meta.get("probe_level") is not None:
            return meta["probe_level"]
        if back and meta.get("levels") and client.stage > 0:
            return meta["levels"][client.stage - 1]
        return client.level

    while not client.stop.is_set():
        game = None
        relaunch = False
        try:
            level = wanted()
            game = make_game(k, level)
            env = VsComEnv(game.start(), timeout=120.0)
            builder = SegmentBuilder(meta["segment"], cfg)
            win = Window(meta["history"], meta["slots"], spec=client.obs.spec)
            fixed = _Fixed()
            ruled = rules(fixed) if rules else None     # inference-time rules layer, optional
            failures = 0
            while not client.stop.is_set():
                win.reset()
                if ruled:
                    ruled.reset()
                t = env.reset()
                start, n = t.score, 0
                o = observe(client.obs, win, t)
                while True:
                    version, pol = client.current
                    act, lp = sample(pol, o, meta["jitter_sigma"], gen)
                    words = buttons_to_words(act)
                    if ruled:      # rules override what is PLAYED; the sampled act is what is logged
                        fixed.words = words
                        words = ruled.act(t)
                    t2 = env.step(words)
                    terminal = not t2.fight
                    n += 1
                    out = 0.0
                    if terminal:
                        out = round_outcome(start, t2.score, cfg)
                        builder.rounds.append({
                            "opponent": int(t2.chars[1]), "won": out > 0, "lost": out < 0,
                            "p1_hp": t2.hp_frac[0], "p2_hp": t2.hp_frac[1], "decisions": n,
                            "match_over": t2.match_state == MATCH_OVER,
                            "match_won": t2.match_state == MATCH_OVER and t2.score[0] > t2.score[1],
                            "score": list(t2.score), "version": version,
                            "level": level, "probe": probe})
                        o_next = o                     # unused: the step is terminal
                    else:
                        o_next = observe(client.obs, win, t2)
                    builder.add(o, act, lp, t.state, t2.state, joint_from_words(t2.words),
                                out, terminal, version)
                    if builder.full():
                        client.put(builder.pop(o_next))
                    stats["decisions"] += 1
                    if terminal:
                        stats["rounds"] += 1
                        break
                    t, o = t2, o_next
                if t2.match_state == MATCH_OVER and wanted() != level:
                    relaunch = True                     # the curriculum moved: next level
                    break
        except Exception as e:                         # one dead game must not end the actor
            failures += 1
            stats["failures"] += 1
            print(f"[game {k}] {type(e).__name__}: {e} (failure {failures})", flush=True)
            if failures <= 2:
                traceback.print_exc()
        finally:
            if game is not None:
                game.close()
        if not client.stop.is_set() and not relaunch:
            time.sleep(min(300, 30 * failures))


def configure(a: argparse.Namespace, meta: dict) -> argparse.Namespace:
    """Everything `vscom_play.game_for` reads that the actor's own flags do not set, from the
    learner: the opponent schedule and weights, the level, Cirno and her deck; no recording.
    (`game_for` grew `capture`/`video` after the first actor run, and actors died on it.)"""
    a.level, a.p2_char, a.p1_char, a.p1_deck = meta["level"], meta["p2_char"], 16, 0
    a.p2_char_weights = meta.get("p2_char_weights", "")
    a.p1_deck_cards = meta.get("p1_deck_cards", "")
    a.capture = a.video = False
    return a


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--cpus-per-game", type=int, default=2)
    ap.add_argument("--game-offset", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stop-after-hours", type=float, default=0.0)
    ap.add_argument("--sfe", type=Path, default=Path("~/sfe").expanduser())
    ap.add_argument("--game-base", type=Path, default=Path("~/sfe-game").expanduser())
    ap.add_argument("--dll", type=Path,
                    default=Path("~/sfe-vscom-dll/SokuFrameExtractor.dll").expanduser())
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--local", type=Path, default=None)
    # Optional inference-time rules layer (sokubot/env/rules.py), as scripts/vscom_play.py. The
    # rules change the PLAYED chunk; the learner still trains on the sampled action (a biased,
    # "rules are part of the environment" setup). Default none.
    ap.add_argument("--rules", choices=("none", "safecommit", "holdguard", "both"), default="none")
    ap.add_argument("--rules-horizon", type=float, default=30.0)
    ap.add_argument("--rules-reach", type=float, default=0.3)
    ap.add_argument("--rules-spells", action="store_true")
    ap.add_argument("--rules-release", type=int, default=2)
    ap.add_argument("--rules-low-guard", action="store_true")
    ap.add_argument("--rules-chars", default="", help="comma-separated COM character ids")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from scripts import vscom_play
    a = parse_args(argv)
    if a.rules != "none":
        # Not safe yet: a rules override executes an action other than the sampled one, but the
        # trajectory stores the sample's logp, so PPO would credit it with the guard's outcome.
        # Needs a per-step `overridden` mask in SegmentBuilder/ppo_update (policy + KL terms
        # zeroed, value/GAE kept). Until then plain PPO only.
        raise SystemExit("--rules in PPO actors is disabled: overridden steps are not masked "
                         "out of the policy/KL losses (see comment in vscom_actor.main)")
    host = socket.gethostname().split(".")[0]
    actor_id = f"{host}-{os.getpid()}"
    a.work = a.work or Path(f"~/sfe-vscom-work/actors/{actor_id}").expanduser()
    a.local = a.local or Path(os.environ.get("TMPDIR", "/tmp")) / f"vscom-actor-{os.getpid()}"
    for d in (a.work, a.local):
        d.mkdir(parents=True, exist_ok=True)
    replays = a.local / "replays"
    replays.mkdir(exist_ok=True)
    rep = next(Path("~/sfe-replays").expanduser().glob("*.rep"))
    shutil.copy2(rep, replays / rep.name)

    client = LearnerClient(a.run_dir, actor_id)
    client.start()
    t_wait = time.time()
    while not client.ready.wait(timeout=5):
        if client.stop.is_set():
            return 0
        if time.time() - t_wait > 3600:
            print("no learner within an hour; giving up", flush=True)
            return 1
    meta = client.meta
    configure(a, meta)

    def make_game(k: int, level: int | None = None):
        b = copy.copy(a)
        if level is not None:
            b.level = level
        return vscom_play.game_for(k, b, replays)

    rules = None
    if a.rules != "none":
        from sokubot.env.rules import with_rules
        rch = tuple(int(c) for c in a.rules_chars.split(",") if c.strip())

        def rules(inner):
            return with_rules(inner, a.rules, horizon=a.rules_horizon, reach=a.rules_reach,
                              spells=a.rules_spells, release=a.rules_release,
                              low_guard=a.rules_low_guard, chars=rch)

    stats = {"decisions": 0, "rounds": 0, "failures": 0}
    threads = []
    for k in range(a.games):
        # One probe game per actor task: process 0's first game (game_offset 0, slot 0).
        th = threading.Thread(target=play_game, args=(k, client, make_game, a.seed, stats),
                              kwargs={"probe": a.game_offset + k == 0, "rules": rules}, daemon=True)
        th.start()
        threads.append(th)
        time.sleep(2.0)
    t0, last = time.time(), 0
    while not client.stop.is_set():
        time.sleep(60)
        d = stats["decisions"]
        print(f"[{actor_id}] {d:,} decisions ({(d - last) / 60:.0f}/s), {stats['rounds']} rounds, "
              f"{client.sent} segments sent, {client.dropped} dropped, "
              f"{stats['failures']} game failures, weights v{client.current[0]}", flush=True)
        last = d
        if a.stop_after_hours and time.time() - t0 > a.stop_after_hours * 3600:
            client.stop.set()
    for th in threads:
        th.join(timeout=120)
    shutil.rmtree(a.local, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
