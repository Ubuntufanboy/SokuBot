"""PPO on the real game against its own AI: what the learner and the actors share.

The experiment (2026-10-01): train with the SAME reward the simulator runs used, but on the
real game against the Lunatic COM, with no world model anywhere. If that fails, the reward was
flawed to begin with; if it works, what is left is the world model.

LAYOUT
------
One learner (scripts/train_vscom_ppo.py, a GPU job) and any number of actor processes
(scripts/vscom_actor.py, CPU jobs on other nodes), over TCP; cross-job connections were measured
at 0.085 ms and ~500 MB/s on Amarel. Actors play with a local copy of the policy, cut each game's
play into fixed-length segments, and ship them; the learner updates and publishes new weights,
which actors fetch in the background. A segment can therefore be a few versions behind; it carries
the BEHAVIOUR log-probability of every action, so PPO's ratio is taken against the policy that
actually acted, and segments older than a cap are dropped.

THE REWARD IS THE SIMULATOR'S
-----------------------------
Every term but the outcome is `state_reward.compute_rewards` over one transition: its damage
("step" mode), crush and combo terms are local to a step, which the tests check against the
whole-round computation. The outcome is not: `ko_persist` asks a KO to hold for two states, which
guards against a simulator's noisy health but never fires on a real round, whose KO row is its
last. The real game reports the outcome exactly, in the round score, so it is paid from that,
once, on the round's last step, with the same win/lose magnitudes.
"""
from __future__ import annotations

import dataclasses
import pickle
import socket
import struct

import numpy as np
import torch

from sokubot.data.state import CH
from sokubot.rl.extra import extra_window
from sokubot.env.vscom import Tick, words_to_buttons
from sokubot.rl.state_reward import StateRewardConfig, compute_rewards, ranged_events

PROTOCOL = 1


# ---------------------------------------------------------------------------------------------
# wire: length-prefixed pickles. Trusted peers only: both ends are this repository on one cluster.
# ---------------------------------------------------------------------------------------------
def send_msg(sock: socket.socket, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!Q", len(data)) + data)


def recv_msg(sock: socket.socket):
    def exact(n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(min(1 << 22, n - len(buf)))
            if not chunk:
                raise ConnectionError("peer closed")
            buf += chunk
        return bytes(buf)
    (n,) = struct.unpack("!Q", exact(8))
    return pickle.loads(exact(n))


# ---------------------------------------------------------------------------------------------
# reward
# ---------------------------------------------------------------------------------------------
def joint_from_words(words: np.ndarray) -> np.ndarray:
    """[2, ticks] uint16 (P1 row, P2 row) -> [ticks, 20] float32, P1's ten buttons first: the
    corpus's action layout (data/soku.ACTION_COLUMNS)."""
    b = words_to_buttons(words)                        # [2, ticks, 10]
    return np.concatenate([b[0], b[1]], axis=-1)


def round_outcome(before: tuple[int, int], after: tuple[int, int],
                  cfg: StateRewardConfig) -> float:
    """The outcome the score records for P1: a KO, a timeout and a double KO all follow it."""
    p1 = after[0] > before[0]
    p2 = after[1] > before[1]
    if p1 and not p2:
        return cfg.win
    if p2 and not p1:
        return cfg.lose
    return 0.0


def transition_rewards(s0: np.ndarray, s1: np.ndarray, joint: np.ndarray,
                       cfg: StateRewardConfig) -> np.ndarray:
    """`step_reward` for T transitions at once: s0, s1 [T, 2, C], joint [T, ticks, 20] -> [T].
    Each transition is its own two-state window, so the batch is exactly T `step_reward` calls;
    one `compute_rewards` call instead of T is what keeps it off the actor's per-decision path."""
    no_outcome = dataclasses.replace(cfg, win=0.0, lose=0.0)
    states = torch.from_numpy(np.stack([s0, s1], axis=1).astype(np.float32))      # [T, 2, 2, C]
    j = torch.from_numpy(joint.astype(np.float32))[:, None]                       # [T, 1, ticks, 20]
    total, _, _ = compute_rewards(states, j, torch.zeros(len(s0), dtype=torch.long), no_outcome)
    return total[:, 0].numpy()


def segment_stats(s0: np.ndarray, s1: np.ndarray, cfg: StateRewardConfig) -> dict[str, float]:
    """Totals over T transitions (s0, s1 [T, 2, C], P1 the agent), whatever the reward weights:
    HP lost (bars), HP lost and guard onsets with the opponent far, and the far steps themselves
    (`state_reward.ranged_events`). The learner logs them per decision, so every run reports how it
    is being hit, and a run that pays for blocks shows the rate it is paying at; divide by
    `far_steps` for the rates per decision spent at range."""
    states = torch.from_numpy(np.stack([s0, s1], axis=1).astype(np.float32))      # [T, 2, 2, C]
    hp = states[..., 0, CH["hp"]]
    lost_far, blocks_far, far = ranged_events(states, torch.zeros(len(s0), dtype=torch.long), cfg)
    return {"lost": float((hp[:, 0] - hp[:, 1]).clamp(min=0.0).sum()),
            "ranged_lost": float(lost_far.sum()), "ranged_blocks": float(blocks_far.sum()),
            "far_steps": float(far.sum())}


def step_reward(s0: np.ndarray, s1: np.ndarray, joint: np.ndarray,
                cfg: StateRewardConfig) -> tuple[float, dict[str, float]]:
    """Every term of `compute_rewards` but the outcome, for the transition s0 -> s1 under `joint`
    ([ticks, 20]); P1 is the agent (side 0). The outcome is added by the caller, from the score."""
    no_outcome = dataclasses.replace(cfg, win=0.0, lose=0.0)
    states = torch.from_numpy(np.stack([s0, s1]).astype(np.float32))[None]
    j = torch.from_numpy(joint.astype(np.float32))[None, None]
    total, _, terms = compute_rewards(states, j, torch.zeros(1, dtype=torch.long), no_outcome)
    return float(total[0, 0]), {k: float(v[0, 0]) for k, v in terms.items()}


# ---------------------------------------------------------------------------------------------
# segments
# ---------------------------------------------------------------------------------------------
class SegmentBuilder:
    """One game's play, cut into fixed-length segments of `length` decisions.

    A segment may contain a round boundary: `terminal` marks the last step of a round, which stops
    both the bootstrap and the lambda-chain in `state_critic.lambda_returns`, and the next step is
    the new round's first decision. `obs_last` is the observation AFTER the segment's last step,
    the critic's bootstrap; it is ignored when that step was terminal.
    """

    def __init__(self, length: int, cfg: StateRewardConfig | None = None):
        self.length = length
        self.cfg = cfg or StateRewardConfig()
        # Set by the actor, for the diagnostics (sokubot/rl/diagnostics.py): `gid` names the game
        # slot (its rows share rounds, so they are not independent samples); `tag` is who the
        # learner is playing right now (a pool entry's label, or "com"), read at every `add`.
        self.gid = ""
        self.tag = ""
        # (my action id, the opponent's) at the decision, read at every `add`: the game's own
        # actionability class (rules.py: <50 free, 50-199 stunned, >=200 committed). None: not logged.
        self.aid: tuple[int, int] | None = None
        self._clear()

    def _clear(self) -> None:
        self.obs, self.act, self.logp, self.terminal, self.version = [], [], [], [], []
        self.temp: list = []
        self.temp_btn: list = []
        self.tags: list = []
        self.aids: list = []
        self.s0, self.s1, self.joint, self.outcome = [], [], [], []
        self.rounds: list[dict] = []

    def add(self, obs: np.ndarray, act: np.ndarray, logp: float, s0: np.ndarray,
            s1: np.ndarray, joint: np.ndarray, outcome: float, terminal: bool,
            version: int, temp: float | tuple | None = None) -> None:
        """One decision. The reward is computed at `pop`, for the whole segment in one batch:
        every term of compute_rewards over s0 -> s1 under `joint`, plus `outcome` (from the
        score, nonzero only on a round's last step)."""
        self.obs.append(obs)
        self.act.append(act)
        self.logp.append(logp)
        self.s0.append(s0)
        self.s1.append(s1)
        self.joint.append(joint)
        self.outcome.append(outcome)
        self.terminal.append(terminal)
        self.version.append(version)
        self.tags.append(self.tag)
        self.aids.append(self.aid)
        # the sampling temperature the actor used (None: not recorded); a (t_dir, t_btn) pair or one number
        t_dir, t_btn = temp if isinstance(temp, tuple) else (temp, temp)
        self.temp.append(t_dir)
        self.temp_btn.append(t_btn)

    def full(self) -> bool:
        return len(self.obs) >= self.length

    def pop(self, obs_last: np.ndarray) -> dict:
        s0, s1 = np.stack(self.s0), np.stack(self.s1)
        reward = transition_rewards(s0, s1, np.stack(self.joint), self.cfg) + np.asarray(
            self.outcome, np.float32)
        seg = {"obs": np.stack(self.obs).astype(np.float32),          # [T, H, dim]
               "act": np.stack(self.act).astype(np.uint8),            # [T, ticks, 10]
               "logp": np.asarray(self.logp, np.float32),             # [T] behaviour log-probs
               "reward": reward.astype(np.float32),
               "terminal": np.asarray(self.terminal, np.float32),
               "version": np.asarray(self.version, np.int64),
               "obs_last": obs_last.astype(np.float32),               # [H, dim]
               "rounds": self.rounds,
               "stats": segment_stats(s0, s1, self.cfg)}
        if self.gid or any(self.tags):
            seg["gid"] = self.gid
            seg["tag"] = np.asarray(self.tags)
        if self.aids and all(a is not None for a in self.aids):
            seg["aid"] = np.asarray(self.aids, np.int16)                 # [T, 2]
        if any(t is not None for t in self.temp):
            # temperature-in-the-loop: the per-step temperature `logp` was computed under; the
            # learner must score with the same one. Absent in old segments = 1.0 everywhere.
            seg["temp"] = np.asarray([1.0 if t is None else t for t in self.temp], np.float32)
            seg["temp_btn"] = np.asarray([1.0 if t is None else t for t in self.temp_btn], np.float32)
        self._clear()
        return seg


class Window:
    """The policy's observation history for one round: the last H (state, proj) pairs, padded at a
    round's start by repeating the oldest -- exactly `env.vscom.PolicyAgent`'s rule.

    With a `spec` it also keeps the card hands and the match's characters, for a policy whose
    observation carries an extra block (`rl/extra.py`; `features()`), padded the same way.
    """

    def __init__(self, history: int, slots: int, spec: str | None = None):
        self.H, self.slots, self.spec = history, slots, spec
        self.s: list[np.ndarray] = []
        self.p: list[np.ndarray] = []
        self.h: list[np.ndarray] = []
        self.chars: tuple[int, int] = (-1, -1)

    def reset(self) -> None:
        self.s, self.p, self.h = [], [], []

    def push(self, t: Tick) -> tuple[np.ndarray, np.ndarray]:
        self.s.append(t.state)
        self.p.append(t.proj[:, :self.slots])
        self.s, self.p = self.s[-self.H:], self.p[-self.H:]
        if self.spec:
            if t.hand is None:
                raise ValueError("this policy reads the card hand, and the game sends none "
                                 "(a DLL older than the hand columns?)")
            self.h = (self.h + [t.hand])[-self.H:]
            self.chars = t.chars
        pad = self.H - len(self.s)
        return (np.stack([self.s[0]] * pad + self.s), np.stack([self.p[0]] * pad + self.p))

    def features(self, side: int = 0) -> np.ndarray:
        """-> [H, extra_dim(spec)] for the window `push` last returned."""
        pad = self.H - len(self.h)
        return extra_window(self.spec, np.stack([self.h[0]] * pad + self.h), self.chars, side,
                            np.stack([self.s[0]] * pad + self.s), np.stack([self.p[0]] * pad + self.p))


@dataclasses.dataclass
class Curriculum:
    """COM difficulty in stages, advanced on the round-win rate against one character.

    The 2026-10-01 gym run trained ~9,500 rounds against the Lunatic Yuyuko and its win rate and
    damage dealt never moved: a policy that never gets close never experiences an approach that
    works, so there is nothing for PPO to reinforce. Easier COMs make that experience reachable.

    A stage ends when the last `window` rounds against `character` (-1: everyone) at this stage's
    level were won at `rate` or better -- or after `max_decisions` regardless, so a stage that is
    out of reach costs a bounded share of the budget instead of all of it. Rounds from the Lunatic
    probe games (`probe`) are never counted: they measure the target, they do not gate it.
    """
    levels: tuple[int, ...]
    rate: float = 0.35
    window: int = 300
    max_decisions: float = 8e6
    character: int = 7
    stage: int = 0
    start_version: int = 0
    start_decisions: int = 0

    @property
    def level(self) -> int:
        return self.levels[self.stage]

    @property
    def final(self) -> bool:
        return self.stage >= len(self.levels) - 1

    def gate(self, rounds: list[dict]) -> tuple[int, float | None]:
        """-> (rounds counted, their win rate) for the current stage."""
        sel = [r for r in rounds[-50_000:]
               if r.get("level") == self.level and not r.get("probe")
               and r["version"] >= self.start_version
               and (self.character < 0 or r["opponent"] == self.character)][-self.window:]
        return len(sel), (sum(r["won"] for r in sel) / len(sel) if sel else None)

    def step(self, rounds: list[dict], version: int, decisions: int) -> str | None:
        """Advance if the stage is passed or spent -> why, else None."""
        if self.final:
            return None
        n, rate = self.gate(rounds)
        if n >= self.window and rate is not None and rate >= self.rate:
            why = f"won {rate:.0%} of the last {n} gated rounds at level {self.level}"
        elif decisions - self.start_decisions >= self.max_decisions:
            why = (f"stage cap: {decisions - self.start_decisions:,} decisions at level "
                   f"{self.level}, gate {n} rounds at {rate if rate is None else round(rate, 3)}")
        else:
            return None
        self.stage += 1
        self.start_version, self.start_decisions = version, decisions
        return why

    def state(self) -> dict:
        return dataclasses.asdict(self)
