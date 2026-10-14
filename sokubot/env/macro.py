"""Scripted ("macro") agent for the vs-COM harness: fixed input patterns with state conditions.

GRAMMAR
  macro   := seq | branches
  branches:= "if" cond ":" seq (";" "elif" cond ":" seq)* [";" "else" ":" seq]
  seq     := step ("," step)*          steps run in order; when the seq ends the macro is
                                       re-chosen (branches re-evaluated) and runs again, forever
  step    := [J] [digits] [buttons] [xN]   |  wait [xN] | waitland [xN] | waitfree [xN]
  digits  : numpad direction. ONE digit is held; 2+ digits is a motion/double-tap, each digit
            2 frames (66 = 6,6,5,6,6 so a repeated digit is released between). 6 = TOWARD the
            opponent, 4 = AWAY (from the sign of dx each chunk), 8/7/9 jump, 2 crouch, 5 neutral.
  buttons : A B C D(dash) E(change) S(spell), pressed together on the last motion frame.
  xN      : total length in frames. Defaults: 5 (direction only), 6 (with buttons; the buttons
            are down for the first 3 frames, then released so the next press registers).
            Without buttons the LAST direction stays held to N (66x20 = dash and keep running).
  J       : cosmetic prefix (j8, jA); the game decides air/ground from the state.
  wait    : neutral for N frames (default 5).   waitland: neutral until on the ground
            (timeout N, default 90).   waitfree: neutral until my action id < 50 (timeout 60).
cond := term (("and"|"or") term)*   ("and" binds tighter)    term := ["not"] name [op number]
  ops < <= > >= == !=.  Names (distances are |dx|/1200 as rules.py: stage widths):
  dist dx(signed) dy(opp minus me; y is up) adx ady x(my pos) hp ohp spirit ospirit
  opp_attacking(300-699 or live hitbox) opp_spell(600-699) opp_air opp_stun(50-166) opp_free(<50)
  opp_recovered(just left an attack this decision) bullet(a hit-capable object due <=30 ticks)
  me_free me_air me_block(150-166) me_hit(50-149) me_attack(300-699) rand (uniform 0-1, per eval)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from sokubot.data.soku import BUTTONS
from sokubot.data.state import CH

_I = {b: i for i, b in enumerate(BUTTONS)}
BTN_LETTER = {"A": "a", "B": "b", "C": "c", "D": "d", "E": "change", "S": "spell"}
# numpad digit -> (vertical, horizontal) with horizontal +1 toward the opponent, -1 away
_DIR = {"1": (-1, -1), "2": (-1, 0), "3": (-1, 1), "4": (0, -1), "5": (0, 0), "6": (0, 1),
        "7": (1, -1), "8": (1, 0), "9": (1, 1)}
PRESS = 3            # frames a button stays down in a token
MOTION_FRAMES = 2


@dataclass
class Frame:
    vert: int = 0
    horiz: int = 0               # +1 toward the opponent, -1 away
    buttons: tuple = ()


@dataclass
class Wait:                      # dynamic: neutral until `kind` holds, or timeout frames pass
    kind: str
    timeout: int


class MacroError(ValueError):
    pass


_TOK = re.compile(r"^(J)?([1-9]*)([ABCDES]*)(?:X(\d+))?$")


def parse_step(tok: str) -> list:
    s = re.sub(r"\s+", "", tok).upper()
    if not s:
        raise MacroError("empty step")
    m = re.match(r"^(WAITLAND|WAITFREE|WAIT)(?:X(\d+))?$", s)
    if m:
        n = int(m.group(2)) if m.group(2) else None
        if m.group(1) == "WAIT":
            return [Frame()] * (n if n is not None else 5)
        return [Wait(m.group(1)[4:].lower(), n if n is not None else (90 if m.group(1) == "WAITLAND" else 60))]
    m = _TOK.match(s)
    if not m or not (m.group(2) or m.group(3)):
        raise MacroError(f"cannot parse step {tok!r}")
    digits, letters = m.group(2), m.group(3)
    n = int(m.group(4)) if m.group(4) else None
    if n is not None and n < 1:
        raise MacroError(f"{tok!r}: length must be >= 1")
    btn = tuple(BTN_LETTER[c] for c in dict.fromkeys(letters))
    if len(digits) <= 1:
        v, h = _DIR[digits or "5"]
        total = n if n is not None else (6 if btn else 5)
        k = min(PRESS, total) if btn else 0
        return [Frame(v, h, btn if i < k else ()) for i in range(total)]
    frames: list[Frame] = []
    prev = None
    for d in digits:
        if d == prev:                       # same direction twice: release between (a double-tap)
            frames.append(Frame())
        v, h = _DIR[d]
        frames += [Frame(v, h)] * MOTION_FRAMES
        prev = d
    last = frames[-1]
    if btn:
        frames[-1:] = [Frame(last.vert, last.horiz, btn)] * PRESS
        frames += [Frame()] * 3
    if n is not None:
        frames = frames[:n] + [Frame(last.vert, last.horiz)] * max(0, n - len(frames))
    return frames


def parse_seq(text: str) -> list:
    steps = [s for s in text.split(",")]
    out: list = []
    for s in steps:
        out += parse_step(s)
    if not out:
        raise MacroError("empty sequence")
    return out


# ------------------------------------------------------------------------------------------
# Conditions
# ------------------------------------------------------------------------------------------
_CMP = re.compile(r"^(not\s+)?([a-z_]+)\s*(?:(<=|>=|==|!=|<|>)\s*(-?[0-9.]+))?$")
_OPS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
        ">=": lambda a, b: a >= b, "==": lambda a, b: a == b, "!=": lambda a, b: a != b}


class View:
    """The named quantities a condition can read, from one Tick (plus the previous decision)."""

    def __init__(self, t, prev_opp_action: int, rng, bullet=None):
        self.t, self.prev, self.rng, self._bullet = t, prev_opp_action, rng, bullet

    def get(self, name: str) -> float:
        t, s = self.t, self.t.state
        a0, a1 = t.actions
        if name == "dist":
            return abs(float(s[0, CH["dx"]]))
        if name == "adx":
            return abs(float(s[0, CH["dx"]]))
        if name == "dx":
            return float(s[0, CH["dx"]])
        if name == "dy":
            return float(s[0, CH["dy"]])
        if name == "ady":
            return abs(float(s[0, CH["dy"]]))
        if name == "x":
            return float(s[0, CH["x"]])
        if name == "hp":
            return float(s[0, CH["hp"]])
        if name == "ohp":
            return float(s[1, CH["hp"]])
        if name == "spirit":
            return float(s[0, CH["spirit"]])
        if name == "ospirit":
            return float(s[1, CH["spirit"]])
        if name == "opp_attacking":
            return float(300 <= a1 < 700 or s[1, CH["hitboxes"]] > 0)
        if name == "opp_spell":
            return float(600 <= a1 < 700)
        if name == "opp_air":
            return float(s[1, CH["airborne"]] > 0)
        if name == "opp_stun":
            return float(50 <= a1 < 167)
        if name == "opp_free":
            return float(0 <= a1 < 50)
        if name == "opp_recovered":
            return float(300 <= self.prev < 700 and not 300 <= a1 < 700)
        if name == "bullet":
            if self._bullet is None:
                from sokubot.env.vscom import imminent_bullet
                self._bullet = imminent_bullet
            return float(self._bullet(t.state, t.proj, 30.0))
        if name == "me_free":
            return float(0 <= a0 < 50)
        if name == "me_air":
            return float(s[0, CH["airborne"]] > 0)
        if name == "me_block":
            return float(150 <= a0 < 167)
        if name == "me_hit":
            return float(50 <= a0 < 150)
        if name == "me_attack":
            return float(300 <= a0 < 700)
        if name == "rand":
            return float(self.rng.random())
        raise MacroError(f"unknown condition name {name!r}")


NAMES = ("dist dx dy adx ady x hp ohp spirit ospirit opp_attacking opp_spell opp_air opp_stun "
         "opp_free opp_recovered bullet me_free me_air me_block me_hit me_attack rand").split()


def parse_cond(text: str):
    """-> f(View) -> bool."""
    ors = []
    for chunk in re.split(r"\s+or\s+", text.strip()):
        ands = []
        for term in re.split(r"\s+and\s+", chunk.strip()):
            m = _CMP.match(term.strip())
            if not m:
                raise MacroError(f"cannot parse condition {term!r}")
            neg, name, op, num = m.groups()
            if name not in NAMES:
                raise MacroError(f"unknown condition name {name!r}")
            ands.append((bool(neg), name, op, float(num) if num is not None else None))
        ors.append(ands)

    def ev(v: View) -> bool:
        def term(neg, name, op, num):
            val = v.get(name)
            r = _OPS[op](val, num) if op else val > 0
            return (not r) if neg else r
        return any(all(term(*x) for x in ands) for ands in ors)
    return ev


@dataclass
class Macro:
    spec: str
    branches: list                   # [(cond fn | None, frames)]; None = unconditional/else

    def choose(self, view: View):
        for i, (c, frames) in enumerate(self.branches):
            if c is None or c(view):
                return i, frames
        return -1, [Frame()] * 5


def parse_macro(spec: str) -> Macro:
    spec = spec.strip()
    if not spec:
        raise MacroError("empty macro")
    if not re.match(r"^if\s", spec, re.I):
        return Macro(spec, [(None, parse_seq(spec))])
    out = []
    for i, part in enumerate(p.strip() for p in spec.split(";") if p.strip()):
        m = re.match(r"^(if|elif)\s+(.*?)\s*:\s*(.+)$", part, re.I)
        if m:
            if (m.group(1).lower() == "if") != (i == 0):
                raise MacroError(f"'if' must be first and only first: {part!r}")
            out.append((parse_cond(m.group(2)), parse_seq(m.group(3))))
            continue
        m = re.match(r"^else\s*:\s*(.+)$", part, re.I)
        if m and i > 0:
            out.append((None, parse_seq(m.group(1))))
            continue
        raise MacroError(f"cannot parse branch {part!r}")
    return Macro(spec, out)


def load_macros(path) -> dict:
    """File of `name: spec` lines; `#` comments; a spec continues on lines starting with space."""
    macros, name, buf = {}, None, []
    def flush():
        if name is not None:
            macros[name] = " ".join(buf).strip()
    for line in open(path):
        line = line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if line[0] in " \t" and name is not None:
            buf.append(line.strip())
            continue
        m = re.match(r"^([\w.\-]+)\s*:\s*(.*)$", line)
        if not m:
            raise MacroError(f"bad macro line {line!r}")
        flush()
        name, buf = m.group(1), [m.group(2)]
    flush()
    return macros


# ------------------------------------------------------------------------------------------
class MacroAgent:
    """Plays a Macro as P1. Frames are queued and consumed `ticks` at a time; each chunk's
    toward/away is resolved from the sign of dx at the chunk's start."""

    def __init__(self, spec: str, ticks: int = 5, seed: int = 0, bullet=None, cycle: bool = True):
        """`cycle=False`: run the macro once (begin(t) then act(t) per chunk, neutral after the
        end; `finished` says the queue is empty)."""
        self.macro = parse_macro(spec)
        self.cycle = cycle
        self.ticks, self.rng, self._bullet = ticks, np.random.default_rng(seed), bullet
        self.reset()

    def reset(self) -> None:
        self.queue: list = []
        self.prev_opp = -1
        self.counts: dict = {}
        self.decisions = 0

    def _fill(self, view: View) -> None:
        i, frames = self.macro.choose(view)
        self.counts[i] = self.counts.get(i, 0) + 1
        self.queue = list(frames)

    @property
    def finished(self) -> bool:
        return not self.queue

    def begin(self, t) -> None:
        """Choose a branch now and queue it (once-mode; also discards anything queued)."""
        self.queue = []
        self._fill(View(t, self.prev_opp, self.rng, self._bullet))

    def act(self, t) -> np.ndarray:
        view = View(t, self.prev_opp, self.rng, self._bullet)
        self.prev_opp = t.actions[1]
        self.decisions += 1
        toward_right = float(t.state[0, CH["dx"]]) > 0        # opponent on my right: toward is right
        out, guard = [], 0
        while len(out) < self.ticks:
            if not self.queue:
                if not self.cycle:
                    out.append(Frame())
                    continue
                self._fill(view)
            head = self.queue[0]
            if isinstance(head, Wait):
                s = t.state
                done = (not s[0, CH["airborne"]] > 0) if head.kind == "land" else (0 <= t.actions[0] < 50)
                guard += 1
                if done or head.timeout <= 0:
                    self.queue.pop(0)
                    if guard > 8 and not out:
                        out.append(Frame())
                    continue
                n = self.ticks - len(out)
                head.timeout -= n
                out += [Frame()] * n
                continue
            out.append(self.queue.pop(0))
        return np.array([self._word(f, toward_right) for f in out], np.uint16)

    @staticmethod
    def _word(f: Frame, toward_right: bool) -> int:
        w = 0
        if f.vert > 0:
            w |= 1 << _I["up"]
        elif f.vert < 0:
            w |= 1 << _I["down"]
        if f.horiz:
            right = toward_right if f.horiz > 0 else not toward_right
            w |= 1 << _I["right" if right else "left"]
        for b in f.buttons:
            w |= 1 << _I[b]
        return w

    def round_stats(self) -> dict:
        return {"macro_decisions": self.decisions,
                **{f"macro_branch_{k}": v for k, v in sorted(self.counts.items())}}


# ------------------------------------------------------------------------------------------
# Hybrid: a policy that plays normally, and hands over to a combo after a confirmed hit
# ------------------------------------------------------------------------------------------
# Cirno's bread and butter from "A Cirno Guide" / combos.md ("f5a/5aaa 5c"): the chain 5A 5A 5A 5C.
# A step is 8 frames (buttons down 3, up 5), inside the A-normals' cancel window. Mid-chain
# (my action is already an A normal, 300-399) the first 5A is already out, so it is skipped.
COMBOS = {
    "bnb": "if me_attack: 5Ax8,5Ax8,5C,wait x20 ; else: 5Ax8,5Ax8,5Ax8,5C,wait x20",
    "short": "if me_attack: 5Ax8,5C,wait x20 ; else: 5Ax8,5Ax8,5C,wait x20",
}


class ComboAgent:
    """Wraps an agent (the BC policy). The inner agent decides every chunk, so its history stays
    its own. A combo STARTS when a hit is confirmed: the opponent is in hitstun (action 50-149,
    not knocked down), within `reach` stage widths, and I am free (action < 50) or in an A-type
    normal (300-399). It then plays `spec` (the macro DSL, run once) and hands control back when
    it ends -- or ABORTS at once if I am hit or blocking, or the opponent has been out of hitstun
    for two decisions (the string dropped / was blocked). `cooldown` decisions after any combo
    before the next. round_stats: combo_triggered / combo_completed / combo_aborted."""

    def __init__(self, inner, spec: str, reach: float = 0.15, cooldown: int = 6, ticks: int = 5):
        self.inner = inner
        self.agent = MacroAgent(COMBOS.get(spec, spec), ticks=ticks, cycle=False)
        self.reach, self.cooldown = reach, cooldown
        self.reset()

    def reset(self) -> None:
        self.inner.reset()
        self.agent.reset()
        self.active, self.cool, self.miss = False, 0, 0
        self.n = {"triggered": 0, "completed": 0, "aborted": 0, "decisions": 0}

    def _confirmed(self, t) -> bool:
        a0, a1 = t.actions
        s = t.state
        return (50 <= a1 < 150 and not s[1, CH["knockdown"]] > 0
                and abs(float(s[0, CH["dx"]])) <= self.reach and abs(float(s[0, CH["dy"]])) <= 0.25
                and (0 <= a0 < 50 or 300 <= a0 < 400))

    def act(self, t) -> np.ndarray:
        words = self.inner.act(t)
        a0, a1 = t.actions
        self.n["decisions"] += 1
        if self.active:
            self.miss = self.miss + 1 if not 50 <= a1 < 150 else 0
            if 50 <= a0 < 167 or self.miss >= 2:
                self.active, self.cool = False, self.cooldown
                self.n["aborted"] += 1
                self.agent.queue = []
                return words
            out = self.agent.act(t)
            if self.agent.finished:
                self.active, self.cool = False, self.cooldown
                self.n["completed"] += 1
            return out
        if self.cool > 0:
            self.cool -= 1
            return words
        if self._confirmed(t):
            self.agent.begin(t)
            self.active, self.miss = True, 0
            self.n["triggered"] += 1
            out = self.agent.act(t)
            if self.agent.finished:
                self.active, self.cool = False, self.cooldown
                self.n["completed"] += 1
            return out
        return words

    def round_stats(self) -> dict:
        inner = self.inner.round_stats() if hasattr(self.inner, "round_stats") else {}
        return {**inner, **{f"combo_{k}": v for k, v in self.n.items()}}
