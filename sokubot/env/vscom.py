"""The real game against its own AI (vs COM), as an environment.

The game runs SokuFrameExtractor with SFE_VSCOM=1 and SFE_AGENT=host:port. The module starts a
vs-COM match with no menus (Cirno vs the COM at a chosen difficulty by default), restarts after
every match, and every `ticks` fight ticks sends P1's view of the game and waits for P1's next
`ticks` input words. Protocol: SokuFrameExtractor dll/include/sfe/agent_link.hpp.

THE OBSERVATION IS THE CORPUS'S OWN
-----------------------------------
Each state arrives as a row of the capture CSV, written by the same C++ function that writes the
sidecars (sfe/state_row.hpp), and is parsed here by the corpus's own parser
(`data.state.parse_state`). A policy trained on the corpus or in the simulator therefore sees
exactly the observation it trained on, not a re-derivation of it.

Measured on Amarel (SFE probe job 62073600): about 80-100 game ticks/s per game on 4 cpus, so
16-20 decisions/s at 5 ticks a decision; one CSV row is one tick, as in the corpus.
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from sokubot.data.soku import BUTTONS
from sokubot.data.state import CH, FULL_HP, PROJ_FEATURES, STAGE_SPAN, VEL_SCALE, RowParser

PROTOCOL = 2
# BattleManager matchState, read off the game in the probe: 0 init, 1 round intro, 2 fight,
# 3 round over, 5 match over, 6 results. Decisions are only ever asked for during 2.
FIGHT, ROUND_OVER, MATCH_OVER = 2, 3, 5


def words_to_buttons(words: np.ndarray) -> np.ndarray:
    """uint16 input words [...] -> float32 [..., 10] in BUTTONS order (bit i is BUTTONS[i])."""
    w = np.asarray(words, dtype=np.int64)[..., None]
    return ((w >> np.arange(len(BUTTONS))) & 1).astype(np.float32)


def buttons_to_words(buttons: np.ndarray) -> np.ndarray:
    """[..., 10] 0/1 -> uint16 words. The inverse of `words_to_buttons`."""
    b = (np.asarray(buttons) > 0.5).astype(np.int64)
    return (b << np.arange(len(BUTTONS))).sum(-1).astype(np.uint16)


@dataclass
class Tick:
    """One message from the game: P1's view at a decision, or at the tick a round stopped."""
    match_state: int
    round: int
    score: tuple[int, int]          # rounds won, P1 then P2
    words: np.ndarray               # [2, ticks] uint16: what P1 and P2 played, previous ticks
    state: np.ndarray               # [2, C], the corpus's state channels
    proj: np.ndarray                # [2, K, F]
    hp: tuple[int, int]             # raw HP, FULL_HP = full
    chars: tuple[int, int] = (-1, -1)   # this match's characters, P1 then the COM
    hand: np.ndarray | None = None      # [2, len(HAND_COLUMNS)] raw card hand; None: old DLL
    actions: tuple[int, int] = (-1, -1)  # SokuLib action ids, P1 then the COM (evaluation probes)

    @property
    def fight(self) -> bool:
        return self.match_state == FIGHT

    @property
    def hp_frac(self) -> tuple[float, float]:
        return self.hp[0] / FULL_HP, self.hp[1] / FULL_HP


class LinkClosed(ConnectionError):
    pass


class AgentLink:
    """The agent's end of the DLL's TCP link. It listens; the game connects to it."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((host, port))
        self._srv.listen(1)
        self.host, self.port = self._srv.getsockname()
        self._conn: socket.socket | None = None
        self._buf = b""
        self.ticks = 0
        self.hello: tuple[int, ...] = ()
        self.header = ""
        self._hp_cols: tuple[int, int] = (-1, -1)
        # The current match, from the game's M line: p1 char, COM char, level, p1 cards, COM cards.
        self.match: tuple[int, int, int, int, int] = (-1, -1, -1, -1, -1)
        self.matches_seen = 0
        # SFE_ATTACH only: which chair the agent drives, from the D line (0 = P1,
        # 1 = P2). None until a battle; the caller must not build a policy before it.
        self.side: int | None = None

    def accept(self, timeout: float, alive=lambda: True) -> None:
        """Wait for the game. `alive()` returning False (the game process died) ends the wait."""
        self._srv.settimeout(1.0)
        t0 = time.monotonic()
        while True:
            try:
                conn, _ = self._srv.accept()
                break
            except socket.timeout:
                if not alive():
                    raise LinkClosed("the game exited before it connected")
                if time.monotonic() - t0 > timeout:
                    raise TimeoutError(f"no connection within {timeout:.0f}s")
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if self._conn is not None:
            self._conn.close()
        self._conn, self._buf = conn, b""

    def _line(self, timeout: float) -> str:
        assert self._conn is not None, "not connected"
        self._conn.settimeout(timeout)
        while b"\n" not in self._buf:
            try:
                chunk = self._conn.recv(65536)
            except socket.timeout as e:
                raise TimeoutError(f"no message from the game within {timeout:.0f}s") from e
            if not chunk:
                raise LinkClosed("the game closed the link")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return line.decode()

    def handshake(self, timeout: float = 60.0) -> None:
        h = self._line(timeout).split()
        if h[0] != "H" or int(h[1]) != PROTOCOL:
            raise ConnectionError(f"expected 'H {PROTOCOL} ...', got {' '.join(h[:3])!r}")
        self.hello = tuple(int(x) for x in h[1:])          # protocol, p1, p2, level, ticks
        self.ticks = self.hello[4]
        c = self._line(timeout)
        if not c.startswith("C "):
            raise ConnectionError(f"expected the CSV header, got {c[:40]!r}")
        self.header = c[2:]
        self.parser = RowParser(self.header, "vscom")
        cols = self.header.split(",")
        self._hp_cols = (cols.index("p1_hp"), cols.index("p2_hp"))
        self._act_cols = (cols.index("p1_action"), cols.index("p2_action"))

    def recv(self, timeout: float = 60.0) -> Tick:
        line = self._line(timeout)
        # M: a new match (chars, level, cards). D: SFE_ATTACH's side announcement.
        # Neither wants a reply; both are consumed before the S line.
        while line.startswith("M ") or line.startswith("D "):
            if line.startswith("M "):
                self.match = tuple(int(x) for x in line.split()[1:6])
                self.matches_seen += 1
            else:
                self.side = int(line.split()[1])
            line = self._line(timeout)
        if not line.startswith("S "):
            raise ConnectionError(f"expected a state line, got {line[:40]!r}")
        parts = line.split(" ", 5 + 2 * self.ticks)
        ms, rnd, s1, s2 = (int(x) for x in parts[1:5])
        words = np.array(parts[5:5 + 2 * self.ticks], dtype=np.uint16).reshape(2, self.ticks)
        row = parts[5 + 2 * self.ticks]
        state, proj, hand = self.parser.parse_full(row)
        cells = row.split(",")
        hp = (int(cells[self._hp_cols[0]]), int(cells[self._hp_cols[1]]))
        act = (int(float(cells[self._act_cols[0]])), int(float(cells[self._act_cols[1]])))
        return Tick(ms, rnd, (s1, s2), words, state, proj, hp, self.match[:2], hand, act)

    def send(self, words) -> None:
        """[ticks] words for the agent's chair (an A line), or [2, ticks]: the agent's chair, then
        the other one (a B line; versus only, SFE_VERSUS=1 -- the game ignores the second half
        against the COM)."""
        assert self._conn is not None, "not connected"
        w = np.asarray(words, dtype=np.int64)
        both = w.ndim == 2
        if w.shape[-1] != self.ticks or (both and w.shape[0] != 2) or w.ndim > 2:
            raise ValueError(f"words of shape {w.shape}, expected ({self.ticks},) or (2, {self.ticks})")
        line = ("B " if both else "A ") + " ".join(str(int(x)) for x in w.reshape(-1))
        self._conn.sendall((line + "\n").encode())

    def close(self) -> None:
        for s in (self._conn, self._srv):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        self._conn = None


@dataclass
class VsComGame:
    """One game process playing vs COM, with its link.

    `argv` launches the game (on Amarel: the bwrap sandbox around the SFE runner); `env` adds the
    game's SFE_* settings. SFE_VSCOM and SFE_AGENT are set here. The game may be relaunched once by
    the runner (first launches in a fresh prefix sometimes exit before the module runs), so the
    connection wait covers both launches.
    """
    argv: list[str]
    env: dict[str, str] = field(default_factory=dict)
    log_path: Path | None = None
    connect_timeout: float = 300.0
    link: AgentLink | None = None
    proc: subprocess.Popen | None = None

    def start(self) -> AgentLink:
        self.link = AgentLink()
        env = {**os.environ, **self.env, "SFE_VSCOM": "1",
               "SFE_AGENT": f"{self.link.host}:{self.link.port}"}
        log = open(self.log_path, "ab") if self.log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(self.argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        self.link.accept(self.connect_timeout, alive=lambda: self.proc.poll() is None)
        self.link.handshake()
        return self.link

    def close(self, grace: float = 10.0) -> None:
        """Hang up and take the game down. Hanging up alone is not enough: the module exits only
        when it next reaches the title, which can be a whole match away."""
        if self.link is not None:
            self.link.close()
        if self.proc is not None and self.proc.poll() is None:
            for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 5.0)):
                try:
                    os.killpg(self.proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    self.proc.wait(timeout=wait)
                    break
                except subprocess.TimeoutExpired:
                    continue


class VsComEnv:
    """P1 (the agent) against the COM, one ROUND per episode.

    reset() -> the first decision of the next round. step(words) -> the next Tick; when its
    `fight` is False the round is over (match_state 3, or 5 if that round ended the match) and the
    Tick holds the final state, the KO included. Matches restart by themselves in the game.
    """

    def __init__(self, link: AgentLink, timeout: float = 120.0):
        self.link = link
        self.timeout = timeout
        self.ticks = link.ticks

    def _recv(self) -> Tick:
        return self.link.recv(self.timeout)

    def reset(self) -> Tick:
        while True:
            t = self._recv()
            if t.fight:
                return t
            self.link.send(np.zeros(self.ticks, np.uint16))   # ack a stray end-of-round tick

    def step(self, words) -> Tick:
        self.link.send(words)
        t = self._recv()
        if not t.fight:
            # The game waits for an answer to every state, the end-of-round one included; its
            # action is ignored. Answer now so the next reset() reads the next round.
            self.link.send(np.zeros(self.ticks, np.uint16))
        return t


# ---------------------------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------------------------
class PolicyAgent:
    """A trained state policy (train_state_grpo / train_state_ppo checkpoint) as P1.

    It keeps its own history window per round. Before a round has `history` decisions the window
    is padded by repeating its oldest state, the nearest thing to a real past the round has; the
    simulator-trained policy only ever saw full windows of real rows.
    """

    def __init__(self, path: Path, device: str = "cpu", sample: bool = True, side: int = 0,
                 couple: str = "none", sticky: float = 0.0, temperature: float = 1.0,
                 temperature_btn: float | None = None, extra_ablate: str = ""):
        """`couple`: SokuPolicy.forward's probe. `sticky` (needs couple="all"): each chunk keeps
        the previous chunk's uniform, per axis and per button, with this probability, so a hold
        lasts 1 / (1 - sticky) chunks on average instead of one; reset every round.
        `temperature`: SokuPolicy.temperature, a divisor on every logit (<1 sharper, >1 flatter)."""
        from sokubot.rl.policy_io import load_agent
        if sticky and (couple != "all" or not sample or not 0.0 < sticky < 1.0):
            raise ValueError("sticky needs couple='all', sampling, and 0 < sticky < 1")
        self.pol, self.obs, self.H, self.ticks, self.slots, self.meta = load_agent(path, device)
        if temperature != 1.0:
            if temperature <= 0 or not hasattr(type(self.pol), "temperature"):
                raise ValueError("temperature needs T > 0 and a SokuPolicy")
            self.pol.temperature = temperature
        if temperature_btn is not None:
            if temperature_btn <= 0 or not hasattr(type(self.pol), "temperature_btn"):
                raise ValueError("temperature_btn needs T > 0 and a SokuPolicy")
            self.pol.temperature_btn = temperature_btn
        self.device, self.sample, self.side, self.couple = device, sample, side, couple
        self.extra_ablate = extra_ablate         # "", or one of rl/extra.ABLATIONS (a dependence probe)
        self._wrong_char: int | None = None
        self.sticky = sticky
        self.reset()

    def reset(self) -> None:
        self._s: deque = deque(maxlen=self.H)
        self._p: deque = deque(maxlen=self.H)
        self._h: deque = deque(maxlen=self.H)
        self._u: tuple | None = None
        self._wrong_char = None          # oppchar: a character the opponent is NOT, drawn per round

    def _uniforms(self) -> tuple:
        """(u_lr, u_ud, u_btn) for this chunk: fresh, or each kept from the last with `sticky`."""
        from sokubot.rl.policy import N_FREE
        fresh = (torch.rand(1, 1), torch.rand(1, 1), torch.rand(1, 1, N_FREE))
        if self._u is not None:
            fresh = tuple(torch.where(torch.rand(f.shape) < self.sticky, old, f)
                          for old, f in zip(self._u, fresh))
        self._u = fresh
        return tuple(u.to(self.device) for u in fresh)

    def _observe(self, t: Tick):
        """Push this tick into the history window; return (obs, side tensor)."""
        self._s.append(t.state)
        self._p.append(t.proj[:, :self.slots])
        pad = self.H - len(self._s)
        s = np.stack([self._s[0]] * pad + list(self._s))
        p = np.stack([self._p[0]] * pad + list(self._p))
        sd = torch.tensor([self.side], dtype=torch.long, device=self.device)
        x = None
        if self.obs.n_extra:
            # The same block, padding and refusal as the training actors' `real_ppo.Window`.
            from sokubot.rl.extra import extra_window
            if t.hand is None:
                raise ValueError("this policy reads the card hand, and the game sends none")
            self._h.append(t.hand)
            h = np.stack([self._h[0]] * (self.H - len(self._h)) + list(self._h))
            blk = extra_window(self.obs.spec, h, t.chars, self.side, s, p)
            if self.extra_ablate:
                from sokubot.rl.extra import ablate
                if self.extra_ablate == "oppchar" and self._wrong_char is None:
                    true = int(t.chars[1 - self.side])
                    self._wrong_char = int(np.random.choice([c for c in range(20) if c != true]))
                blk = ablate(blk, self.extra_ablate, self._wrong_char)
            x = torch.from_numpy(blk)[None]
            x = x.to(self.device)
        o = self.obs(torch.from_numpy(s)[None].to(self.device),
                     torch.from_numpy(p)[None].to(self.device), sd, x)
        return o, sd

    @torch.no_grad()
    def act(self, t: Tick) -> np.ndarray:
        o, sd = self._observe(t)
        if self.sticky:
            act = self.pol.from_uniforms(o, sd, *self._uniforms())[0].cpu().numpy()
        else:
            act = self.pol(o, sd, sample=self.sample,
                           couple=self.couple).actions[0].cpu().numpy()      # [ticks, 10]
        return buttons_to_words(act)


class EnsembleAgent(PolicyAgent):
    """N policies blended per decision: the head logits (lr, ud, buttons) are AVERAGED over the
    models on the same observation, then the first model's SokuPolicy applies its temperature and
    samples as usual. Each member keeps its own history window (and obs spec). `.pol` is the first
    model's policy, so TempRule / RangeTemp keep working: temperature acts after the averaging."""

    def __init__(self, path: Path, others, **kw):
        super().__init__(path, **kw)
        self.members = [PolicyAgent(p, device=self.device, side=self.side) for p in others]
        self._obs_extra: list = []
        first_logits = type(self.pol).logits.__get__(self.pol)

        def blended(z, side):
            outs = [first_logits(z, side)] + [m.pol.logits(o, side)
                                              for m, o in zip(self.members, self._obs_extra)]
            return tuple(torch.stack(c).mean(0) for c in zip(*outs))
        self.pol.logits = blended

    def reset(self) -> None:
        super().reset()
        for m in getattr(self, "members", []):
            m.reset()

    @torch.no_grad()
    def act(self, t: Tick) -> np.ndarray:
        self._obs_extra = [m._observe(t)[0] for m in self.members]
        return super().act(t)


# ---------------------------------------------------------------------------------------------
# The timed-block override (an evaluation probe, never part of training)
# ---------------------------------------------------------------------------------------------
_PF = {f: i for i, f in enumerate(PROJ_FEATURES)}


def imminent_bullet(state: np.ndarray, proj: np.ndarray, horizon: float) -> bool:
    """state [2, C], proj [2, K, F] raw with P1 = me. True if a COM object with a live hitbox is on
    me now, or will pass within HIT_PX of my centre within `horizon` ticks. The closest approach is
    taken at its velocity RELATIVE to mine, in 2-D, with threat.py's hurtbox centre and radius,
    over every slot the game sends (not only the policy's 8)."""
    from sokubot.rl.threat import CENTRE_Y, HIT_PX
    p = np.asarray(proj[1], dtype=np.float64)
    live = (p[:, _PF["present"]] > 0) & (p[:, _PF["hb"]] > 0)
    if not live.any():
        return False
    dx = p[:, _PF["dx"]] * STAGE_SPAN
    dy = p[:, _PF["dy"]] * STAGE_SPAN - CENTRE_Y
    vx = (p[:, _PF["vx"]] - state[0, CH["vx"]]) * VEL_SCALE
    vy = (p[:, _PF["vy"]] - state[0, CH["vy"]]) * VEL_SCALE
    vv, dv = vx * vx + vy * vy, dx * vx + dy * vy
    approaching = (dv < 0) & (vv > 0.25)
    t = np.where(approaching, -dv / np.maximum(vv, 0.25), 0.0)
    miss = np.hypot(dx + vx * t, dy + vy * t)
    on_now = np.hypot(dx, dy) < HIT_PX
    return bool((live & ((approaching & (t <= horizon) & (miss < HIT_PX)) | on_now)).any())


def com_attacking_close(t: Tick, reach: float = 0.3) -> bool:
    """The COM is within `reach` stage widths (2-D) and in an attack, skill or spell action
    (SokuLib 300-699), or has a live melee hitbox."""
    sep = float(np.hypot(t.state[0, CH["dx"]], t.state[0, CH["dy"]]))
    return sep <= reach and (300 <= t.actions[1] < 700 or t.state[1, CH["hitboxes"]] > 0)


def com_spell(t: Tick) -> bool:
    """The COM is in a spell card action (SokuLib 600-699), at any range."""
    return 600 <= t.actions[1] < 700


class GuardOverride:
    """An oracle that blocks on time: wraps an agent, which still decides every chunk (its history
    stays its own), and replaces the chunk with "hold AWAY, nothing else" whenever a hit is
    imminent: a bullet due within `horizon` ticks (`bullets`), the COM attacking within reach
    (`close`), or a COM spell card (`spells`). Away is from the sign of dx, as TurtleAgent.
    It reads privileged game state, so it is a measuring instrument (what would timed blocking be
    worth?), not something to deploy. Per-round trigger counts come back through round_stats()."""

    def __init__(self, inner, horizon: float = 30.0, bullets: bool = True, close: bool = True,
                 spells: bool = True, ticks: int = 5):
        self.inner, self.horizon, self.ticks = inner, horizon, ticks
        self.bullets, self.close, self.spells = bullets, close, spells
        self._n = self._zero()

    @staticmethod
    def _zero() -> dict:
        return {k: 0 for k in ("decisions", "overridden", "overridden_free", "bullet", "close",
                               "spell")}

    def reset(self) -> None:
        self.inner.reset()
        self._n = self._zero()

    def act(self, t: Tick) -> np.ndarray:
        words = self.inner.act(t)
        b = self.bullets and imminent_bullet(t.state, t.proj, self.horizon)
        c = self.close and com_attacking_close(t)
        s = self.spells and com_spell(t)
        n = self._n
        n["decisions"] += 1
        n["bullet"] += int(b)
        n["close"] += int(c)
        n["spell"] += int(s)
        if not (b or c or s):
            return words
        n["overridden"] += 1
        n["overridden_free"] += int(0 <= t.actions[0] < 50)
        btn = np.zeros(len(BUTTONS), np.float32)
        btn[BUTTONS.index("left" if t.state[0, CH["dx"]] > 0 else "right")] = 1
        return np.repeat(buttons_to_words(btn)[None], self.ticks)

    def round_stats(self) -> dict:
        inner = self.inner.round_stats() if hasattr(self.inner, "round_stats") else {}
        return {**inner, **self._n}      # wrapped rules' counters ride along


class TwoChairs:
    """Versus: one agent for each chair, in one lockstep link. act() -> [2, ticks] words (P1's
    agent first, the one the game calls the agent's chair with SFE_AGENT_SIDE=1), which
    AgentLink.send turns into a B line. The P2 agent must observe as P2 (PolicyAgent(side=1)).
    round_stats() reports the first agent's, if it has any."""

    def __init__(self, first, second):
        self.first, self.second = first, second

    def reset(self) -> None:
        self.first.reset()
        self.second.reset()

    def act(self, t: Tick) -> np.ndarray:
        return np.stack([np.asarray(self.first.act(t)), np.asarray(self.second.act(t))])

    def __getattr__(self, name):
        if name == "round_stats" and hasattr(self.first, "round_stats"):
            return self.first.round_stats
        raise AttributeError(name)


class TurtleAgent:
    """Holds AWAY from the opponent on every tick and presses nothing else: pure blocking, the
    reference a trained policy's damage taken is read against. Away is from the sign of dx (where
    the opponent is), not from facing. `low` holds down-away instead (the crouching guard)."""

    def __init__(self, ticks: int = 5, low: bool = False):
        self.ticks, self.low = ticks, low

    def reset(self) -> None:
        pass

    def act(self, t: Tick) -> np.ndarray:
        btn = np.zeros(len(BUTTONS), np.float32)
        btn[BUTTONS.index("left" if t.state[0, CH["dx"]] > 0 else "right")] = 1
        if self.low:
            btn[BUTTONS.index("down")] = 1
        return np.repeat(buttons_to_words(btn)[None], self.ticks)


class NeutralAgent:
    """Presses nothing: the floor any trained policy has to clear."""

    def __init__(self, ticks: int = 5):
        self.ticks = ticks

    def reset(self) -> None:
        pass

    def act(self, t: Tick) -> np.ndarray:
        return np.zeros(self.ticks, np.uint16)


class RandomAgent:
    """Each button pressed independently at a fixed rate, held for a whole decision."""

    def __init__(self, ticks: int = 5, rate: float = 0.1, seed: int = 0):
        self.ticks, self.rate = ticks, rate
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def act(self, t: Tick) -> np.ndarray:
        btn = (self.rng.random(len(BUTTONS)) < self.rate).astype(np.float32)
        return np.repeat(buttons_to_words(btn)[None], self.ticks)
