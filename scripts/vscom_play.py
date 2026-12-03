"""Play matches against the game's own AI (vs COM) and score them the way the milestones are set.

    python -m scripts.vscom_play --agent policy --policy ~/sokubot-runs/ppo-hold-s0/policy.pt \\
        --games 8 --matches 200 --level 3 --out ~/sokubot-runs/vscom/ppo-hold-s0.json

Milestone 2: a 95% match win rate against the Lunatic COM (level 3), with at
least 20% of P1's health left at the end of at least 80% of those wins. Both numbers are reported
with Wilson 95% intervals. Telling 95% from 90% takes a few hundred matches; the interval says how
far a run of N actually gets.

Each game runs in its own bwrap sandbox (SokuFrameExtractor ops/bwrap/sfe-bwrap) from its own clone
of the game, with the vs-COM DLL copied in. Every game is one thread here; a small state policy
decides in about a millisecond on one CPU thread, so the games, not the policy, set the pace.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sokubot.env.vscom import (MATCH_OVER, GuardOverride, NeutralAgent, PolicyAgent, RandomAgent,
                               TurtleAgent, TwoChairs, VsComEnv, VsComGame)
from sokubot.env.rules import with_rules

CIRNO = 16


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def prepare_game(k: int, a) -> Path:
    """A clone of the base game with the vs-COM DLL, private to game k (clones copy everything but
    the .dat archives, so replacing the DLL cannot reach the base)."""
    g = a.work / f"game{k}"
    if g.exists():
        shutil.rmtree(g)
    a.work.mkdir(parents=True, exist_ok=True)
    # clone-game.sh HARD-LINKS the ~2 GB of .dat archives, and a hard link cannot cross filesystems:
    # with the base in home and the clone on /scratch it silently copied them instead, ~2 GB a game,
    # which put ~2 TB on a 96%-full shared filesystem before the quota stopped it (2026-10-01).
    if os.stat(a.game_base).st_dev != os.stat(a.work).st_dev:
        raise RuntimeError(f"game base {a.game_base} and work dir {a.work} are on different "
                           f"filesystems, so every clone would COPY the 2 GB of .dat archives. "
                           f"Use a base on the work dir's filesystem (e.g. "
                           f"/scratch/$USER/sfe-game-base for work on /scratch).")
    subprocess.run([str(a.sfe / "ops/bwrap/clone-game.sh"), str(a.game_base), str(g)],
                   check=True, stdout=subprocess.DEVNULL)
    shutil.copy2(a.dll, g / "modules/SokuFrameExtractor/SokuFrameExtractor.dll")
    # clone-game.sh hard-links every *.dat, the game's save files included, so all clones and the
    # base share one inode -- and the game saves with CREATE_ALWAYS, which rewrites that inode in
    # place. Unchanged after 30+ vs-COM matches (checked 2026-10-01), but config123.dat names the
    # profiles that decide P1's deck, so each game gets copies of its own.
    for name in ("config123.dat", "score123.dat", "score123Backup.dat"):
        f = g / name
        if f.exists():
            data = f.read_bytes()
            f.unlink()
            f.write_bytes(data)
    return g


def free_display(seed: int) -> int:
    """An X display number nobody on this NODE is using.

    The link needs the sandbox to share the host's network namespace, and abstract unix sockets --
    which every X server binds -- are per network namespace. So games in different jobs on one node
    collide on a display number even though each sandbox has a private /tmp, where the runner looks
    for lock files: an evaluation grid packed six jobs to a node failed 185 Xvfb starts that way.
    Test the abstract socket itself, from candidates spread by `seed` (job, slot, process).
    """
    rng = random.Random(seed)
    for _ in range(500):
        n = rng.randrange(200, 30000)
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.bind(f"\0/tmp/.X11-unix/X{n}")
        except OSError:
            continue
        finally:
            s.close()
        return n
    raise RuntimeError("no free X display found")


# Cirno's deck: profile1p.pf slot 0, the reference deck (2026-10-01). The menu-free start
# does not load it by itself; see --p1-deck-cards.
CIRNO_DECK = "0,12,13,105,105,105,105,111,111,111,203,203,204,207,207,208,213,213,213,213"


def _sha(path) -> str | None:
    if not path:
        return None
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def game_for(k: int, a, replays: Path) -> VsComGame:
    g = prepare_game(k, a)
    slot = a.game_offset + k          # node-wide: CPU block and X display must not collide
    prefix = a.local / f"prefix{k}"
    out = a.work / f"out{k}"
    for d in (prefix, out):
        d.mkdir(parents=True, exist_ok=True)
    env = {
        "SFE_GAME": str(g), "SFE_PREFIX": str(prefix), "SFE_OUT": str(out),
        "SFE_REPLAYS": str(replays), "SFE_CPU_BLOCK": str(slot),
        # The link is TCP to this process, so the sandbox shares the network namespace; each game
        # then needs its own X display block (sfe-bwrap explains the collision this avoids).
        "SFE_UNSHARE_NET": "0",
        "SFE_DISPLAY_BASE": str(free_display(
            hash((os.environ.get("SLURM_JOB_ID", ""), os.getpid(), slot, time.time_ns())))),
        "SFE_WIRE_KEYMGR": "1",
        "SFE_COM_LEVEL": str(a.level), "SFE_P1_CHAR": str(a.p1_char),
        "SFE_P2_CHAR": str(a.p2_char), "SFE_P1_DECK": str(a.p1_deck),
        # Each game its own opponent schedule when the COM's character is random (-1).
        "SFE_SEED": str(a.seed * 1000 + slot + 1),
    }
    if getattr(a, "p1_deck_cards", ""):
        # P1's 20 cards, written over the deck the menu-free start builds (which is NOT the
        # profile's slot: SFE session.cpp, overrideP1Deck).
        env["SFE_P1_DECK_CARDS"] = a.p1_deck_cards
    if getattr(a, "versus", False):
        # A real versus match (menu-free, looped), not vs COM: the agent link drives P1, and with
        # --p2-policy P2 as well (B lines). Without one, P2 reads whatever device the game has.
        env.update({"SFE_VERSUS": "1", "SFE_AGENT_SIDE": "1"})
        if a.p2_deck_cards:
            env["SFE_P2_DECK_CARDS"] = a.p2_deck_cards
    if getattr(a, "p2_char_weights", ""):
        # The opponent curriculum: still a random COM character every match, drawn by weight.
        env["SFE_P2_CHAR_WEIGHTS"] = a.p2_char_weights
    if a.capture or a.video:
        # Record the matches: the capture CSV of every tick (and the video with --video), in
        # SFE_OUT/<replay id>/ -- one file for all of this game's matches, rounds back to back.
        env["SFE_AGENT_CAPTURE"] = "1"
        env["SFE_MAX_FRAMES"] = str(10 ** 8)
        # The game is taken down by signal when the session ends, so the video must survive that:
        # a plain MP4 killed mid-write has no index and will not open.
        env["SFE_VIDEO_FRAGMENTED"] = "1"
    argv = [str(a.sfe / "ops/bwrap/sfe-bwrap"), "/app/docker/entrypoint.sh",
            "--replay-dir", "/replays", "--out", "/out", "--shard", "0/1",
            "--cpus", str(a.cpus_per_game), "--timeout", "864000", "--min-free-gb", "1",
            "--limit", "1"] + ([] if a.video else ["--no-video"])
    return VsComGame(argv, env, log_path=a.work / f"game{k}.log")


def make_agent(a, k: int):
    agent = _make_agent(a, k)
    if a.adapt_temp:      # innermost: it sets the PolicyAgent's temperature before every decision
        from sokubot.env.rules import AdaptiveTemp
        parts = a.adapt_temp.split(",")
        lo, hi, thr = (float(x) for x in parts[:3])
        agent = AdaptiveTemp(agent, t_low=lo, t_high=hi, threshold=thr,
                             feature=parts[3] if len(parts) > 3 else "proj")
    if a.temp_rule:       # innermost: a temperature program over readable situations
        from sokubot.env.rules import TempRule
        agent = TempRule(agent, a.temp_rule)
    if a.temp_bandit:     # adapts across rounds: UCB over temperature programs
        from sokubot.env.rules import TempBandit
        agent = TempBandit(agent, a.temp_bandit)
    if a.range_temp:      # innermost too: sets the temperature from the current distance
        from sokubot.env.rules import RangeTemp
        tf, tn, dist = (float(x) for x in a.range_temp.split(","))
        agent = RangeTemp(agent, t_far=tf, t_near=tn, dist=dist)
    # The rule layers wrap the bare agent; the oracle and the second chair wrap the result.
    if a.graze:           # general anti-zoning overrides: dash through bullets / border escape
        from sokubot.env.rules import Graze
        agent = Graze(agent, mode=a.graze)
    agent = with_rules(agent, a.rules, horizon=a.rules_horizon, reach=a.rules_reach,
                       spells=a.rules_spells, release=a.rules_release,
                       low_guard=a.rules_low_guard, chars=a.rules_chars)
    if a.combo:
        from sokubot.env.macro import ComboAgent
        agent = ComboAgent(agent, a.combo, reach=a.combo_reach)
    if a.guard != "none":
        agent = GuardOverride(agent, horizon=a.guard_horizon, bullets=True,
                              close=a.guard == "all", spells=a.guard == "all")
    if a.p2_policy:
        # Versus: the second chair is a policy too, observing as P2, in the same lockstep link.
        p2 = PolicyAgent(a.p2_policy, side=1, couple=a.p2_couple)
        if a.p2_temp_rule:      # decoding for the second chair (conds read P1-relative state: use `else` only)
            from sokubot.env.rules import TempRule
            p2 = TempRule(p2, a.p2_temp_rule)
        agent = TwoChairs(agent, p2)
    return agent


def _make_agent(a, k: int):
    if a.agent == "policy" and a.ensemble:
        from sokubot.env.vscom import EnsembleAgent
        return EnsembleAgent(a.policy, [Path(x) for x in a.ensemble.split(",") if x],
                             sample=not a.greedy, couple=a.couple, sticky=a.sticky,
                             temperature=a.temperature, temperature_btn=a.temperature_btn)
    if a.agent == "policy":
        return PolicyAgent(a.policy, sample=not a.greedy, couple=a.couple, sticky=a.sticky,
                           temperature=a.temperature, temperature_btn=a.temperature_btn,
                           extra_ablate=a.extra_ablate)
    if a.agent == "macro":
        from sokubot.env.macro import MacroAgent, load_macros
        spec = a.macro
        if a.macro_name:
            spec = load_macros(a.macro_file)[a.macro_name]
        return MacroAgent(spec, seed=a.seed * 1000 + k)
    if a.agent == "random":
        return RandomAgent(rate=a.random_rate, seed=a.seed * 1000 + k)
    if a.agent in ("turtle", "turtle-low"):
        return TurtleAgent(low=a.agent == "turtle-low")
    return NeutralAgent()


class Tally:
    def __init__(self, matches: int, out: Path | None, seconds: float = 0.0):
        self.lock = threading.Lock()
        self.deadline = time.monotonic() + seconds if seconds else 0.0
        self.target = matches
        self.matches: list[dict] = []
        self.rounds: list[dict] = []
        self.started = 0
        self.decisions = 0
        self.t0 = time.monotonic()
        self.fh = open(out.with_suffix(".rounds.jsonl"), "w") if out else None

    def claim_match(self) -> bool:
        with self.lock:
            if self.started >= self.target or (self.deadline and time.monotonic() > self.deadline):
                return False
            self.started += 1
            return True

    def round_done(self, rec: dict) -> None:
        with self.lock:
            self.rounds.append(rec)
            self.decisions += rec["decisions"]
            if self.fh:
                self.fh.write(json.dumps(rec) + "\n")
                self.fh.flush()

    def match_done(self, rec: dict) -> None:
        with self.lock:
            self.matches.append(rec)
            n = len(self.matches)
            w = sum(m["won"] for m in self.matches)
            dt = time.monotonic() - self.t0
            print(f"  match {n}/{self.target} vs char {rec['opponent']:>2}: "
                  f"{'WIN ' if rec['won'] else 'loss'} "
                  f"{rec['score'][0]}-{rec['score'][1]} p1 hp {rec['p1_hp']:.2f} | "
                  f"won {w}/{n} | {self.decisions / max(dt, 1e-9):.0f} decisions/s", flush=True)

    def summary(self) -> dict:
        m = self.matches
        n = len(m)
        wins = [x for x in m if x["won"]]
        healthy = sum(x["p1_hp"] >= 0.2 for x in wins)
        rw = sum(r["won"] for r in self.rounds)
        per_char: dict[int, list[int]] = {}
        for x in m:
            c = per_char.setdefault(x["opponent"], [0, 0, 0, 0])
            c[0] += x["won"]
            c[1] += 1
        for r in self.rounds:
            c = per_char.setdefault(r["opponent"], [0, 0, 0, 0])
            c[2] += r["won"]
            c[3] += 1
        return {
            "per_opponent": {str(k): {"match_wins": v[0], "matches": v[1], "round_wins": v[2],
                                      "rounds": v[3]} for k, v in sorted(per_char.items())},
            "matches": n, "match_wins": len(wins), "match_win_rate": len(wins) / n if n else None,
            "match_win_ci95": wilson(len(wins), n),
            "wins_with_20pct_hp": healthy,
            "healthy_win_frac": healthy / len(wins) if wins else None,
            "healthy_win_ci95": wilson(healthy, len(wins)),
            "rounds": len(self.rounds), "round_wins": rw,
            "round_win_ci95": wilson(rw, len(self.rounds)),
            "decisions": self.decisions,
            "decisions_per_s": self.decisions / max(time.monotonic() - self.t0, 1e-9),
            "milestone2_met": bool(n and len(wins) / n >= 0.95 and wins
                                   and healthy / len(wins) >= 0.80),
        }


def play(k: int, a, replays: Path, tally: Tally, errors: list) -> None:
    game = None
    try:
        torch.set_num_threads(1)
        game = game_for(k, a, replays)
        link = game.start()
        if link.ticks != 5 and a.agent == "policy":
            raise RuntimeError(f"game decides every {link.ticks} ticks; the policy was trained on 5")
        env = VsComEnv(link)
        agent = make_agent(a, k)
        while tally.claim_match():
            score, match_rounds = (0, 0), []
            while True:
                agent.reset()
                t = env.reset()
                start = t.score
                n, t0 = 0, time.monotonic()
                while t.fight:
                    t = env.step(agent.act(t))
                    n += 1
                won = t.score[0] > start[0]
                # winner: 1 P1, 2 the COM, 0 neither (time-out/draw); ticks = decisions x link.ticks
                winner = 1 if won else 2 if t.score[1] > start[1] else 0
                rec = {"game": k, "opponent": t.chars[1], "cards": list(link.match[3:5]),
                       "round": t.round, "won": bool(won), "p1_hp": t.hp_frac[0],
                       "p2_hp": t.hp_frac[1], "hp_raw": list(t.hp), "winner": winner,
                       "decisions": n, "ticks": n * link.ticks, "seconds": time.monotonic() - t0,
                       "match_state": t.match_state, "score": list(t.score)}
                if hasattr(agent, "round_stats"):
                    rec["agent_stats"] = agent.round_stats()
                tally.round_done(rec)
                match_rounds.append(rec)
                score = t.score
                if t.match_state == MATCH_OVER:
                    break
            tally.match_done({"game": k, "opponent": match_rounds[-1]["opponent"],
                              "won": score[0] > score[1], "score": list(score),
                              "p1_hp": match_rounds[-1]["p1_hp"],
                              "rounds": len(match_rounds)})
    except Exception as e:                       # one dead game must not end the run
        errors.append(f"game {k}: {type(e).__name__}: {e}")
        print(f"  game {k} failed: {type(e).__name__}: {e}", flush=True)
    finally:
        if game is not None:
            game.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--agent", choices=("policy", "neutral", "random", "turtle", "turtle-low", "macro"),
                    default="policy", help="turtle: hold away every tick (pure blocking); "
                    "turtle-low: hold down-away")
    ap.add_argument("--macro", default="", help="macro agent: a spec (sokubot/env/macro.py grammar)")
    ap.add_argument("--macro-file", type=Path, default=Path(__file__).resolve().parents[1] / "macros/library.txt",
                    help="macro agent: file of `name: spec` lines")
    ap.add_argument("--macro-name", default="", help="macro agent: use this named macro of --macro-file")
    ap.add_argument("--combo", default="", help="hybrid: after a confirmed hit, play this combo "
                    "(preset name bnb|short, or a macro spec) then hand back; sokubot/env/macro.py")
    ap.add_argument("--combo-reach", type=float, default=0.15,
                    help="combo: the opponent must be within this many stage widths (|dx|)")
    ap.add_argument("--policy", type=Path, help="a train_state_ppo / train_state_grpo policy.pt")
    ap.add_argument("--ensemble", default="",
                    help="comma-separated extra policy.pt files: logits of --policy and these are "
                    "averaged per decision (vscom.EnsembleAgent); temperature applies after")
    ap.add_argument("--greedy", action="store_true", help="most likely action, not a sample")
    ap.add_argument("--extra-ablate", default="", choices=("", "hands", "myhand", "ophand", "chars", "oppchar"),
                    help="a probe of how much the policy USES its matchup-v1 inputs: zero the card hands "
                    "(hands / myhand / ophand), zero the character one-hots (chars), or name a wrong opponent "
                    "character (oppchar, drawn per round)")
    ap.add_argument("--couple", choices=("none", "all", "dir", "btn"), default="none",
                    help="probe: one uniform per chunk shared by its ticks, for the directions, the "
                    "buttons or both (same per-tick marginals, no within-chunk flicker); see "
                    "SokuPolicy.forward")
    ap.add_argument("--versus", action="store_true",
                    help="a versus match instead of vs COM (needs a DLL with B lines for --p2-policy)")
    ap.add_argument("--p2-policy", type=Path, default=None,
                    help="versus: a policy for P2 (e.g. a BC Yuyuko), observing as P2")
    ap.add_argument("--p2-couple", choices=("none", "all", "dir", "btn"), default="none")
    ap.add_argument("--p2-temp-rule", default="",
                    help="versus: a temperature program for the --p2-policy chair (rules.TempRule); its "
                    "conditions read P1-relative state, so use plain 'else:T_DIR:T_BTN' for P2")
    ap.add_argument("--p2-deck-cards", default="", help="versus: P2's 20 cards, comma-separated")
    ap.add_argument("--guard", choices=("none", "bullets", "all"), default="none",
                    help="probe: the timed-block oracle (vscom.GuardOverride) around the agent: hold "
                    "away when a bullet is due within --guard-horizon ticks (bullets), or also when "
                    "the COM attacks within reach or casts a spell (all)")
    ap.add_argument("--guard-horizon", type=float, default=30.0)
    ap.add_argument("--sticky", type=float, default=0.0,
                    help="probe, with --couple all: keep the last chunk's uniforms with this "
                    "probability, so holds span 1/(1-p) chunks; see vscom.PolicyAgent")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="probe: divide the policy's logits by T (<1 sharper, >1 flatter); "
                    "SokuPolicy.temperature")
    ap.add_argument("--graze", default="", choices=("", "dash", "escape", "both"),
                    help="rules.Graze: dash through incoming bullets at range / border-escape blockstun")
    ap.add_argument("--temp-rule", default="",
                    help="cond:T_DIR:T_BTN,...,else:T_DIR:T_BTN (rules.TempRule; conds in rules._conds)")
    ap.add_argument("--temp-bandit", default="",
                    help="TempRule specs separated by | : UCB across rounds (rules.TempBandit)")
    ap.add_argument("--range-temp", default="",
                    help="T_FAR,T_NEAR,DIST: temperature T_FAR while the characters are more than DIST "
                    "stage widths apart, else T_NEAR (rules.RangeTemp)")
    ap.add_argument("--adapt-temp", default="",
                    help="T_LOW,T_HIGH,THR[,FEATURE]: play at T_LOW while the running FEATURE (proj: share of "
                    "decisions with a live opponent projectile; far: same, projectile > 0.25 away; sep: mean "
                    "character distance) exceeds THR (rules.AdaptiveTemp), else T_HIGH")
    ap.add_argument("--temperature-btn", type=float, default=None,
                    help="probe: a separate T for the button logits only (default: --temperature)")
    ap.add_argument("--rules", choices=("none", "safecommit", "holdguard", "both", "strict", "strictboth"), default="none",
                    help="inference-time rule layers (sokubot/env/rules.py): safecommit vetoes a "
                    "chunk that STARTS a commitment (attack, dash, jump, spell) under threat in "
                    "favour of a guard; holdguard keeps a guard up while the threat lasts")
    ap.add_argument("--rules-horizon", type=float, default=30.0,
                    help="rules: a bullet due within this many ticks is a threat")
    ap.add_argument("--rules-reach", type=float, default=0.3,
                    help="rules: the COM attacking within this many stage widths is a threat")
    ap.add_argument("--rules-spells", action="store_true", help="rules: a COM spell card is a threat")
    ap.add_argument("--rules-release", type=int, default=2,
                    help="rules: holdguard stays up this many threat-free decisions")
    ap.add_argument("--rules-low-guard", action="store_true",
                    help="rules: always guard crouching (down+away); default: only against known "
                    "low normals")
    ap.add_argument("--rules-chars", default="",
                    help="rules: comma-separated COM character ids to apply them to (4 Patchouli, "
                    "7 Yuyuko, 8 Yukari, 10 Reisen); empty: all")
    ap.add_argument("--random-rate", type=float, default=0.1)
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--matches", type=int, default=20)
    ap.add_argument("--level", type=int, default=3, help="COM difficulty 0-3; 3 is Lunatic")
    ap.add_argument("--p1-char", type=int, default=CIRNO)
    ap.add_argument("--p2-char", type=int, default=CIRNO,
                    help="the COM's character; -1 draws one of the 20 per match")
    ap.add_argument("--p1-deck", type=int, default=0, help="profile deck slot for P1")
    ap.add_argument("--cpus-per-game", type=int, default=4)
    ap.add_argument("--game-offset", type=int, default=0,
                    help="index of this run's first game among all runs sharing the node; each "
                         "game takes CPU block and X display block (offset + k)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p1-deck-cards", default=CIRNO_DECK,
                    help="P1's 20 card ids, comma-separated; empty: the game's own build")
    ap.add_argument("--p2-char-weights", default="",
                    help="20 comma-separated weights for the COM's character when --p2-char -1 "
                         "(the DLL's SFE_P2_CHAR_WEIGHTS); empty: uniform")
    ap.add_argument("--capture", action="store_true",
                    help="record every tick's capture row (work/out<k>/<id>/inputs.csv*)")
    ap.add_argument("--video", action="store_true", help="also record video.mp4 (implies --capture)")
    ap.add_argument("--seconds", type=float, default=0.0,
                    help="start no new match after this long (0: only --matches limits)")
    ap.add_argument("--sfe", type=Path, default=Path("~/sfe").expanduser())
    ap.add_argument("--game-base", type=Path, default=Path("~/sfe-game").expanduser())
    ap.add_argument("--dll", type=Path,
                    default=Path("~/sfe-vscom-dll/SokuFrameExtractor.dll").expanduser())
    ap.add_argument("--replay", type=Path, default=None,
                    help="any .rep: the runner insists on one; vs COM never reads it")
    ap.add_argument("--work", type=Path, default=Path("~/sfe-vscom-work/play").expanduser())
    ap.add_argument("--local", type=Path,
                    default=Path(os.environ.get("TMPDIR", "/tmp")) / f"vscom-{os.getpid()}",
                    help="node-local scratch for the Wine prefixes")
    ap.add_argument("--out", type=Path, default=None, help="summary JSON (+ .rounds.jsonl)")
    a = ap.parse_args(argv)
    a.rules_chars = tuple(int(c) for c in a.rules_chars.split(",") if c.strip())
    if a.agent == "policy" and a.policy is None:
        ap.error("--agent policy needs --policy")
    if a.combo:
        from sokubot.env.macro import COMBOS, MacroError, parse_macro
        try:
            parse_macro(COMBOS.get(a.combo, a.combo))
        except MacroError as e:
            ap.error(f"--combo: {e}")
    if a.agent == "macro":
        from sokubot.env.macro import MacroError, load_macros, parse_macro
        try:
            parse_macro(load_macros(a.macro_file)[a.macro_name] if a.macro_name else a.macro)
        except (MacroError, KeyError, OSError) as e:
            ap.error(f"--agent macro: {type(e).__name__}: {e}")
    if a.p1_deck_cards in ('""', "''", "-", "none"):     # plan files go through an unquoted shell word split
        a.p1_deck_cards = ""
    if (a.p2_policy or a.p2_deck_cards) and not a.versus:
        ap.error("--p2-policy / --p2-deck-cards are for --versus (vs COM, P2 is the COM)")
    if a.versus and a.p2_char < 0:
        ap.error("--versus needs a fixed --p2-char")
    a.work.mkdir(parents=True, exist_ok=True)
    a.local.mkdir(parents=True, exist_ok=True)
    replays = a.local / "replays"
    replays.mkdir(exist_ok=True)
    rep = a.replay or next(Path("~/sfe-replays").expanduser().glob("*.rep"))
    shutil.copy2(rep, replays / rep.name)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)

    print(f"vs COM: {a.agent}{' ' + str(a.policy) if a.policy else ''}{' ' + (a.macro_name or a.macro) if a.agent == 'macro' else ''} | level {a.level} | "
          f"P1 char {a.p1_char} vs {'P2 ' + str(a.p2_policy) if a.versus else 'COM'} char"
          f" {a.p2_char} | {a.games} games, {a.matches} matches",
          flush=True)
    tally, errors = Tally(a.matches, a.out, a.seconds), []
    threads = [threading.Thread(target=play, args=(k, a, replays, tally, errors), daemon=True)
               for k in range(a.games)]
    for t in threads:
        t.start()
        time.sleep(2.0)          # staggered: simultaneous first launches exit early more often
    for t in threads:
        t.join()
    s = tally.summary()
    s.update({"agent": a.agent, "policy": str(a.policy) if a.policy else None, "level": a.level,
              "p1_char": a.p1_char, "p2_char": a.p2_char, "errors": errors,
              "versus": a.versus, "p2_policy": str(a.p2_policy) if a.p2_policy else None,
              # provenance: what the rating code needs to name the players without a plan file
              "temp_rule": a.temp_rule, "couple": a.couple, "temperature": a.temperature,
              "p2_temp_rule": a.p2_temp_rule, "p2_couple": a.p2_couple,
              "p1_deck_cards": a.p1_deck_cards, "p2_deck_cards": a.p2_deck_cards,
              "p1_sha256": _sha(a.policy), "p2_sha256": _sha(a.p2_policy),
              "seed": a.seed, "argv": sys.argv[1:]})
    lo, hi = s["match_win_ci95"]
    print(f"\nmatches won {s['match_wins']}/{s['matches']} = "
          f"{(s['match_win_rate'] or 0):.3f} [95% CI {lo:.3f}, {hi:.3f}] | rounds won "
          f"{s['round_wins']}/{s['rounds']} | wins with >= 20% HP {s['wins_with_20pct_hp']}"
          f"/{s['match_wins']} | milestone 2 met: {s['milestone2_met']}", flush=True)
    if a.out:
        a.out.write_text(json.dumps(s, indent=1))
    shutil.rmtree(a.local, ignore_errors=True)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
