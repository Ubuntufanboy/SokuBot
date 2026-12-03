"""Inference-time rule layers around a vs-COM agent: a commitment veto and a guard that holds.

WHY (docs/experiments/2026-10-07..09; every number is a measurement, not a hope)
* The bot loses to the zoners (Patchouli 4, Yuyuko 7, Yukari 8, Reisen 10) because it TAKES damage:
  2.5-3.2x the hits a human takes in matched threat states. It holds a guard on 4-9% of threatened
  free moments, humans on 55%. An always-guard TurtleAgent takes 0.08x a neutral agent's damage.
* Most excess hits land while the bot is COMMITTED: 38-41% of threats are met mid-jump or falling
  (humans 12%), 37-45% just after a dash (humans 16%). So the bot STARTS commitments into threats.
* vscom.GuardOverride (replace the chunk whenever a trigger fires) cut damage taken to 0.79x but
  damage dealt to 0.67x, and zoner rounds went down: a blanket override throws away the offence.
  These layers act only at the moment that matters (a commitment about to start under threat, or a
  guard already up) and leave every other chunk to the policy.

SokuLib action ids (third_party/SokuLib/src/Action.hpp, sfe/player_state.hpp; checked 2026-10-13):
  0 stand, 1-3 crouching/crouched/standing up, 4/5 walk, 6-8 jumps, 9 falling, 10 landing
  (0-49 is the free class; 11-49 holds nothing the enum names, so "< 50" is safe),
  50-149 hitstun/knockdown/grab (97, 98, 100, 143, 145 included),
  150-157 blockstun, 158 air guard, 159-166 wrong-block stun  -> 150-166 is blockstun (NOT 150-199:
  167-179 is empty, 180/181 air techs, 197-199 ground techs),
  200-299 dashes, high jumps, flight, character moves (200-204 dashes), 300-699 normals, skills,
  spells (300-399 A, 400-499 B/C, 600-699 spell cards).
The game does not say whether an attack is high or low, so `low` is read from the COM's action id
for the low NORMALS the characters share (2A 303, 3A 304, f2A 311, 2B 402, 3B 403, 2C 412); a
character's own low skills are not covered. `low_guard=True` crouches on every guard instead.

All wrappers have the agent interface (reset(), act(t) -> words, round_stats()); round_stats() merge
the wrapped agent's, keys prefixed by wrapper, so a stack reports every layer in one dict.
"""
from __future__ import annotations

import numpy as np

from sokubot.data.soku import BUTTONS
from sokubot.data.state import CH

_IDX = {b: i for i, b in enumerate(BUTTONS)}
FREE_MAX = 50                       # action ids below this: standing, crouching, walking, jumping
LANDING = 10
AIRBORNE = (6, 10)                  # 6-9: jumps and falling (half-open); up is not a commitment there
HIT_RANGE = (50, 150)
BLOCKSTUN = (150, 167)              # 150-157 right block, 158 air guard, 159-166 wrong block
LOW_ATTACKS = frozenset({303, 304, 311, 402, 403, 412})
COMMIT_BUTTONS = ("a", "b", "c", "d", "spell")      # d is the dash button


def _buttons(words) -> np.ndarray:
    w = np.asarray(words, dtype=np.int64)[..., None]
    return ((w >> np.arange(len(BUTTONS))) & 1).astype(bool)          # [..., 10]


def _words(btn) -> np.ndarray:
    return (np.asarray(btn).astype(np.int64) << np.arange(len(BUTTONS))).sum(-1).astype(np.uint16)


def guard_chunk(t, ticks: int, low: bool = False) -> np.ndarray:
    """Hold away from the COM (the sign of dx, as TurtleAgent), plus down when `low`."""
    b = np.zeros(len(BUTTONS), bool)
    b[_IDX["left" if t.state[0, CH["dx"]] > 0 else "right"]] = True
    b[_IDX["down"]] = low
    return np.repeat(_words(b)[None], ticks)


def is_guard_chunk(words, t) -> bool:
    """Only away (optionally with down) is held, on every tick: the chunk a guard would send."""
    b = _buttons(words)
    away = "left" if t.state[0, CH["dx"]] > 0 else "right"
    others = [_IDX[k] for k in BUTTONS if k not in (away, "down")]
    return bool(b[:, _IDX[away]].all() and not b[:, others].any())


def starts_commitment(words, t) -> bool:
    """Does this chunk begin a commitment? Any attack/spell/dash button; up (a jump) unless
    already airborne; or a double-tap of a direction (a dash), counting the previous chunk's last
    tick (t.words[0, -1], what we played) so a tap across the chunk boundary is seen. A backdash
    (double-tap away) is a commitment too."""
    b = _buttons(words)
    if b[:, [_IDX[k] for k in COMMIT_BUTTONS]].any():
        return True
    a0 = t.actions[0]
    if b[:, _IDX["up"]].any() and not (AIRBORNE[0] <= a0 < AIRBORNE[1]):
        return True
    prev = _buttons(t.words[0, -1:]) if getattr(t, "words", None) is not None else b[:0]
    seq = np.concatenate([prev, b]) if len(prev) else b
    for k in ("left", "right"):
        col = seq[:, _IDX[k]].astype(int)
        if (np.diff(col) == 1).sum() + (0 if len(prev) else int(col[0])) >= 2:
            return True
    return False


class Threat:
    """threat(t) -> (bool, low): a bullet due within `horizon` ticks, the COM attacking within
    `reach` stage widths, or (`spells`) any COM spell card. `low`: guard crouching. The geometry is
    vscom's (imminent_bullet / com_attacking_close / com_spell), imported on first use so this
    module needs no torch; tests pass their own `bullet`."""

    def __init__(self, horizon: float = 30.0, reach: float = 0.3, spells: bool = False,
                 low_guard: bool = False, bullet=None):
        self.horizon, self.reach, self.spells, self.low_guard = horizon, reach, spells, low_guard
        self._bullet = bullet

    def __call__(self, t) -> tuple[bool, bool]:
        if self._bullet is None:
            from sokubot.env.vscom import imminent_bullet
            self._bullet = imminent_bullet
        from_bullet = bool(self._bullet(t.state, t.proj, self.horizon))
        close = self._close(t)
        spell = self.spells and 600 <= t.actions[1] < 700
        low = self.low_guard or (close and t.actions[1] in LOW_ATTACKS)
        return from_bullet or close or spell, low

    def _close(self, t) -> bool:
        sep = float(np.hypot(t.state[0, CH["dx"]], t.state[0, CH["dy"]]))
        return sep <= self.reach and (300 <= t.actions[1] < 700 or t.state[1, CH["hitboxes"]] > 0)


def _merge(*dicts) -> dict:
    out: dict = {}
    for d in dicts:
        for k, v in d.items():
            out[k] = out.get(k, 0) + v if isinstance(v, (int, float)) and k in out else v
    return out


def _inner_stats(inner) -> dict:
    return inner.round_stats() if hasattr(inner, "round_stats") else {}


class SafeCommit:
    """The commitment veto. Under threat, in a free state (or landing), a chunk that STARTS a
    commitment (attack, spell, dash, jump, a direction double-tap) is replaced by a guard chunk.
    Pure movement, guarding and doing nothing pass; so does everything when there is no threat or
    the bot is already committed (the veto cannot undo a commitment under way). The inner agent
    decides every chunk, so its history stays its own. Counts: decisions, threatened, vetoed,
    passed (= threatened and let through)."""

    def __init__(self, inner, horizon: float = 30.0, close_reach: float = 0.3,
                 spells: bool = False, guard_ticks: int | None = None, low_guard: bool = False,
                 threat: Threat | None = None, strict: bool = False):
        self.inner, self.guard_ticks, self.strict = inner, guard_ticks, strict
        self.threat = threat or Threat(horizon, close_reach, spells, low_guard)
        self._n = self._zero()

    @staticmethod
    def _zero() -> dict:
        # passed splits into: busy (not free, cannot act), guarding (free, already a guard chunk),
        # open (free, neither a commitment nor a guard: walking/standing into the threat).
        return {k: 0 for k in ("decisions", "threatened", "vetoed", "passed", "passed_busy",
                               "passed_guarding", "passed_open")}

    def reset(self) -> None:
        self.inner.reset()
        self._n = self._zero()

    def act(self, t) -> np.ndarray:
        words = self.inner.act(t)
        n = self._n
        n["decisions"] += 1
        threatened, low = self.threat(t)
        if not threatened:
            return words
        n["threatened"] += 1
        free = 0 <= t.actions[0] < FREE_MAX
        if free and starts_commitment(words, t):
            n["vetoed"] += 1
            return guard_chunk(t, self.guard_ticks or len(words), low)
        n["passed"] += 1
        if not free:
            n["passed_busy"] += 1
        elif is_guard_chunk(words, t):
            n["passed_guarding"] += 1
        else:
            n["passed_open"] += 1
            if self.strict:     # strict: under threat a free bot guards, whatever the policy chose
                n["vetoed"] += 1
                return guard_chunk(t, self.guard_ticks or len(words), low)
        return words

    def round_stats(self) -> dict:
        return {**_inner_stats(self.inner), **{f"safecommit_{k}": v for k, v in self._n.items()}}


class HoldGuard:
    """Guard continuation. A guard goes up when the chunk about to be played is a guard chunk under
    threat (the policy's own, or SafeCommit's veto), or the bot is in blockstun (150-166). While
    held, every chunk in a free or blockstun state is replaced by the guard for as long as the
    threat lasts, and for `release` more threat-free decisions; a hit (50-149) drops it. Measured
    failure this targets: guard ONSET is human-like, CONTINUATION through pressure is not (BC
    guards 0.61 on human states, 0.35-0.39 on its own). Chunks in other states (own attack, dash,
    hitstun) pass: the guard is not available there. Counts: decisions, holding (decisions in
    which a guard was held), overridden (policy chunk replaced), started."""

    def __init__(self, inner, horizon: float = 30.0, reach: float = 0.3, spells: bool = False,
                 release: int = 2, low_guard: bool = False, guard_ticks: int | None = None,
                 threat: Threat | None = None):
        self.inner, self.release, self.guard_ticks = inner, release, guard_ticks
        self.threat = threat or Threat(horizon, reach, spells, low_guard)
        self._n = self._zero()
        self._hold, self._quiet = False, 0

    @staticmethod
    def _zero() -> dict:
        return {k: 0 for k in ("decisions", "holding", "overridden", "started")}

    def reset(self) -> None:
        self.inner.reset()
        self._n = self._zero()
        self._hold, self._quiet = False, 0

    def act(self, t) -> np.ndarray:
        words = self.inner.act(t)
        n = self._n
        n["decisions"] += 1
        a0 = t.actions[0]
        threatened, low = self.threat(t)
        stun = BLOCKSTUN[0] <= a0 < BLOCKSTUN[1]
        if HIT_RANGE[0] <= a0 < HIT_RANGE[1]:
            self._hold = False                       # hit: the guard failed or never came up
            return words
        if not self._hold:
            if stun or (threatened and is_guard_chunk(words, t)):
                self._hold, self._quiet = True, 0
                n["started"] += 1
            else:
                return words
        if threatened or stun:
            self._quiet = 0
        else:
            self._quiet += 1
            if self._quiet > self.release:
                self._hold = False
                return words
        if not (0 <= a0 < FREE_MAX or stun):
            return words                             # committed: nothing to hold with
        n["holding"] += 1
        if is_guard_chunk(words, t):
            return words
        n["overridden"] += 1
        return guard_chunk(t, self.guard_ticks or len(words), low)

    def round_stats(self) -> dict:
        return {**_inner_stats(self.inner), **{f"holdguard_{k}": v for k, v in self._n.items()}}


class Dispatch:
    """Picks the agent by the COM's character id (t.chars[1]), so rules can apply to the zoners
    only. All agents reset together; round_stats sums those of every distinct agent (the ones that
    did not act report zeros), plus dispatch_<char> decision counts."""

    def __init__(self, by_char: dict, default):
        self.by_char, self.default = dict(by_char), default
        self._n: dict = {}

    def _agents(self):
        seen, out = set(), []
        for a in [*self.by_char.values(), self.default]:
            if id(a) not in seen:
                seen.add(id(a))
                out.append(a)
        return out

    def reset(self) -> None:
        for a in self._agents():
            a.reset()
        self._n = {}

    def act(self, t) -> np.ndarray:
        c = int(t.chars[1])
        k = f"dispatch_{c if c in self.by_char else 'default'}"
        self._n[k] = self._n.get(k, 0) + 1
        return self.by_char.get(c, self.default).act(t)

    def round_stats(self) -> dict:
        return _merge(*[_inner_stats(a) for a in self._agents()], self._n)


def with_rules(inner, mode: str = "both", horizon: float = 30.0, reach: float = 0.3,
               spells: bool = False, release: int = 2, low_guard: bool = False,
               chars: tuple[int, ...] = ()):
    """`inner` wrapped by --rules mode: none, safecommit, holdguard, both, strict or strictboth
    (strict = SafeCommit that also guards a free, non-guarding chunk under threat; HoldGuard outermost,
    so it sees SafeCommit's veto as a guard chunk). With `chars`, only against those COM
    characters; the plain `inner` plays the rest."""
    if mode == "none":
        return inner
    ruled = inner
    if mode in ("safecommit", "both", "strict", "strictboth"):
        ruled = SafeCommit(ruled, horizon, reach, spells, low_guard=low_guard,
                           strict=mode.startswith("strict"))
    if mode in ("holdguard", "both", "strictboth"):
        ruled = HoldGuard(ruled, horizon, reach, spells, release, low_guard)
    if not chars:
        return ruled
    return Dispatch({int(c): ruled for c in chars}, inner)


class AdaptiveTemp:
    """Adapts the policy's sharpness to the opponent's habits, read live from memory: the share of
    decisions on which the opponent has a live projectile (an object with a hitbox). Against a
    projectile-heavy opponent the policy plays sharper (temperature `t_low`), otherwise `t_high`.
    No character id is used. The share is a running mean over everything this agent has seen
    (kept across rounds and matches against the same opponent: reset() clears only the per-round
    counters), shrunk toward `share0` by a prior of `prior` decisions. Wraps a PolicyAgent (its
    .pol carries the temperature). Measured 10-13: on the 4 zoners T 0.5 won 57% of rounds vs 24%
    at T 1.0, while on melee COMs T 0.5 looked worse."""

    FEATURES = ("proj", "far", "sep")

    def __init__(self, inner, t_low: float = 0.5, t_high: float = 1.0, threshold: float = 0.4,
                 prior: float = 100.0, share0: float = 0.0, feature: str = "proj",
                 far: float = 0.25):
        """`feature`: proj = share of decisions with any live opponent projectile; far = share
        with a live opponent projectile farther than `far` stage widths from me (ranged fire);
        sep = mean distance between the characters (stage widths). Low T above `threshold`."""
        if not hasattr(inner, "pol"):
            raise ValueError("AdaptiveTemp wraps a PolicyAgent")
        if feature not in self.FEATURES:
            raise ValueError(f"feature must be one of {self.FEATURES}")
        self.inner, self.t_low, self.t_high, self.threshold = inner, t_low, t_high, threshold
        self.prior, self.share0, self.feature, self.far = prior, share0, feature, far
        self.n = self.k = 0
        self.sums = {"proj": 0.0, "far": 0.0, "sep": 0.0}
        self._r = self._zero()

    @staticmethod
    def _zero() -> dict:
        return {"decisions": 0, "low": 0, "opp_proj": 0, "opp_far": 0, "sep_sum": 0.0}

    def reset(self) -> None:
        self.inner.reset()
        self._r = self._zero()

    def share(self) -> float:
        """The running value of the chosen feature (shrunk toward share0 by the prior)."""
        return (self.sums[self.feature] + self.prior * self.share0) / (self.n + self.prior)

    def act(self, t) -> np.ndarray:
        from sokubot.env.vscom import _PF
        p = np.asarray(t.proj[1], dtype=np.float64)
        on = (p[:, _PF["present"]] > 0) & (p[:, _PF["hb"]] > 0)
        live = bool(on.any())
        far = bool((on & (np.hypot(p[:, _PF["dx"]], p[:, _PF["dy"]]) > self.far)).any())
        sep = float(np.hypot(t.state[0, CH["dx"]], t.state[0, CH["dy"]]))
        self.n += 1; self.k += live
        self.sums["proj"] += live; self.sums["far"] += far; self.sums["sep"] += sep
        low = self.share() > self.threshold
        self.inner.pol.temperature = self.t_low if low else self.t_high
        r = self._r
        r["decisions"] += 1; r["low"] += low; r["opp_proj"] += live; r["opp_far"] += far
        r["sep_sum"] += sep
        return self.inner.act(t)

    def round_stats(self) -> dict:
        d = {f"adapt_{k}": (round(v, 3) if isinstance(v, float) else v) for k, v in self._r.items()}
        d["adapt_share"] = round(self.share(), 4)
        return _merge(_inner_stats(self.inner), d)


class RangeTemp:
    """State-dependent sharpness: temperature `t_far` while the characters are farther apart than
    `dist` stage widths (ranged neutral, where a zoner fight happens), `t_near` otherwise. Read
    from memory every decision; no opponent identity. Wraps a PolicyAgent (.pol)."""

    def __init__(self, inner, t_far: float = 0.5, t_near: float = 1.0, dist: float = 0.3):
        if not hasattr(inner, "pol"):
            raise ValueError("RangeTemp wraps a PolicyAgent")
        self.inner, self.t_far, self.t_near, self.dist = inner, t_far, t_near, dist
        self._r = {"decisions": 0, "far": 0}

    def reset(self) -> None:
        self.inner.reset()
        self._r = {"decisions": 0, "far": 0}

    def act(self, t) -> np.ndarray:
        far = float(np.hypot(t.state[0, CH["dx"]], t.state[0, CH["dy"]])) > self.dist
        self.inner.pol.temperature = self.t_far if far else self.t_near
        self._r["decisions"] += 1; self._r["far"] += far
        return self.inner.act(t)

    def round_stats(self) -> dict:
        return _merge(_inner_stats(self.inner), {f"range_{k}": v for k, v in self._r.items()})


def _conds(t) -> dict:
    """Readable situation flags for TempRule (memory reads only, no opponent identity)."""
    from sokubot.env.vscom import _PF, imminent_bullet
    s = t.state
    sep = float(np.hypot(s[0, CH["dx"]], s[0, CH["dy"]]))
    hp0, hp1 = (float(h) / 10000.0 for h in t.hp)
    p = np.asarray(t.proj[1], dtype=np.float64)
    live = bool(((p[:, _PF["present"]] > 0) & (p[:, _PF["hb"]] > 0)).any())
    a0, a1 = t.actions
    return {
        "far": sep > 0.3, "near": sep <= 0.3, "vfar": sep > 0.45, "close": sep < 0.15,
        "air": s[0, CH["airborne"]] > 0, "oppair": s[1, CH["airborne"]] > 0,
        "ahead": hp0 - hp1 > 0.15, "behind": hp1 - hp0 > 0.15, "low": hp0 < 0.3, "opplow": hp1 < 0.3,
        "threat": bool(imminent_bullet(s, t.proj, 30.0)), "oppproj": live,
        "oppatk": 300 <= a1 < 700, "oppfree": 0 <= a1 < 50, "oppstun": 50 <= a1 < 167,
        "mestun": 50 <= a0 < 167, "lowspirit": s[0, CH["spirit"]] < 0.3, "else": True,
    }


def parse_temp_spec(spec: str) -> list[tuple[str, bool, float, float]]:
    """"cond:t_dir:t_btn,...,else:t_dir:t_btn" -> [(cond, negated, t_dir, t_btn)]; an `else` closes the
    program if the spec does not."""
    rules = []
    for part in spec.split(","):
        c, td, tb = part.split(":")
        rules.append((c.lstrip("!"), c.startswith("!"), float(td), float(tb)))
    if rules[-1][0] != "else":
        rules.append(("else", False, 1.0, 1.0))
    return rules


def pick_temps(rules: list, t) -> tuple[str, float, float]:
    """The first rule of a parsed program that holds on tick `t` -> (counter key, t_dir, t_btn).
    Shared by the eval wrapper (TempRule) and the PPO actors (scripts/vscom_actor --temp-rule), so
    the temperature a policy is trained at is chosen by the code that picks it at play time."""
    cs = _conds(t)
    for name, neg, td, tb in rules:
        if cs[name] != neg:
            break
    return ("not_" if neg else "") + name, td, tb


class TempRule:
    """A temperature program: `spec` = "cond:t_dir:t_btn,cond:t_dir:t_btn,...,else:t_dir:t_btn". The first
    condition that holds this decision sets the policy's direction and button temperatures (see _conds
    for the names; a leading '!' negates). Wraps a PolicyAgent (.pol). Counts how often each rule fired."""

    def __init__(self, inner, spec: str):
        if not hasattr(inner, "pol"):
            raise ValueError("TempRule wraps a PolicyAgent")
        self.inner, self.spec = inner, spec
        self.rules = parse_temp_spec(spec)
        self._r = {}

    def reset(self) -> None:
        self.inner.reset()
        self._r = {}

    def act(self, t) -> np.ndarray:
        key, td, tb = pick_temps(self.rules, t)
        self.inner.pol.temperature, self.inner.pol.temperature_btn = td, tb
        self._r[key] = self._r.get(key, 0) + 1
        return self.inner.act(t)

    def round_stats(self) -> dict:
        return _merge(_inner_stats(self.inner), {f"trule_{k}": v for k, v in self._r.items()})


class TempBandit:
    """Adapts to the opponent across rounds: UCB1 over several TempRule programs (`specs` separated by
    '|'). Each round plays one program; the reward is the HP difference at the round's last decision
    (+1 for a clear win, -1 for a clear loss). Persists across rounds and matches of this agent."""

    def __init__(self, inner, specs: str, c: float = 0.7):
        self.inner = inner
        self.arms = [TempRule(inner, s) for s in specs.split("|")]
        self.n = [0] * len(self.arms); self.sum = [0.0] * len(self.arms)
        self.c, self.cur, self.last = c, None, None
        self._pick()

    def _pick(self) -> None:
        import math
        tot = sum(self.n) + 1
        best, arg = -1e9, 0
        for i in range(len(self.arms)):
            if self.n[i] == 0:
                arg = i; break
            u = self.sum[i] / self.n[i] + self.c * math.sqrt(math.log(tot) / self.n[i])
            if u > best:
                best, arg = u, i
        self.cur = arg

    def reset(self) -> None:
        if self.last is not None:
            hp0, hp1 = (float(h) / 10000.0 for h in self.last.hp)
            self.n[self.cur] += 1; self.sum[self.cur] += hp0 - hp1
        self.last = None
        self.inner.reset()
        self._pick()

    def act(self, t) -> np.ndarray:
        self.last = t
        return self.arms[self.cur].act(t)

    def round_stats(self) -> dict:
        d = {f"bandit_n{i}": n for i, n in enumerate(self.n)}
        d["bandit_cur"] = self.cur
        return _merge(_inner_stats(self.inner), d)


def _chunk(t, pattern, ticks: int) -> np.ndarray:
    """A chunk from per-tick button sets; 'fwd'/'back' resolve toward/away from the opponent."""
    fwd = "right" if t.state[0, CH["dx"]] > 0 else "left"
    back = "left" if fwd == "right" else "right"
    out = []
    for k in range(ticks):
        b = np.zeros(len(BUTTONS), bool)
        for name in pattern[k % len(pattern)]:
            b[_IDX[{"fwd": fwd, "back": back}.get(name, name)]] = True
        out.append(_words(b))
    return np.asarray(out, dtype=np.uint16)


class Graze:
    """General anti-zoning mechanics read from memory (sources: hisouten wiki Grazing/Controls):
    - dash: grounded, free, a bullet due within `horizon` ticks and the opponent farther than
      `min_sep` -> dash THROUGH it toward the opponent (dashes graze bullets) instead of whatever the
      policy chose (often a jump, which cannot block during its startup);
    - escape: in blockstun with spirit >= `min_spirit` while the opponent is attacking ->
      border escape (D + back, twice) instead of holding guard through the pressure.
    `mode`: dash, escape or both. Counts each override."""

    def __init__(self, inner, mode: str = "both", horizon: float = 30.0, min_sep: float = 0.25,
                 min_spirit: float = 0.3, cooldown: int = 4):
        self.inner, self.mode, self.horizon, self.min_sep = inner, mode, horizon, min_sep
        self.min_spirit, self.cooldown = min_spirit, cooldown
        self.cd = 0
        self._r = {"decisions": 0, "dash": 0, "escape": 0}
        if hasattr(inner, "pol"):
            self.pol = inner.pol

    def reset(self) -> None:
        self.inner.reset()
        self.cd = 0
        self._r = {"decisions": 0, "dash": 0, "escape": 0}

    def act(self, t) -> np.ndarray:
        from sokubot.env.vscom import imminent_bullet
        words = self.inner.act(t)
        self._r["decisions"] += 1
        if self.cd > 0:
            self.cd -= 1
            return words
        n = len(words)
        s = t.state
        a0, a1 = t.actions
        if self.mode in ("dash", "both") and 0 <= a0 < FREE_MAX and s[0, CH["airborne"]] <= 0:
            sep = float(np.hypot(s[0, CH["dx"]], s[0, CH["dy"]]))
            if sep > self.min_sep and imminent_bullet(s, t.proj, self.horizon):
                self._r["dash"] += 1; self.cd = self.cooldown
                return _chunk(t, [["fwd"], [], ["fwd"], ["fwd"], ["fwd"]], n)
        if self.mode in ("escape", "both") and 150 <= a0 <= 166 and 300 <= a1 < 700 \
                and s[0, CH["spirit"]] >= self.min_spirit:
            self._r["escape"] += 1; self.cd = self.cooldown * 2
            return _chunk(t, [["back", "d"], ["back"], ["back", "d"], ["back"], ["back"]], n)
        return words

    def round_stats(self) -> dict:
        return _merge(_inner_stats(self.inner), {f"graze_{k}": v for k, v in self._r.items()})
