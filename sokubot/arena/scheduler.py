"""Who plays whom in the 20-character arena, and who is falling behind. Pure logic, no I/O.

Every state change comes from a finished match (`apply`), so replaying the coordinator's
results.jsonl rebuilds the exact state after a restart. `assign` only draws.

THE RULE (2026-11-27; replaces the earlier "freeze everyone else" rule)
--------------------------------------------------------------------------------------
Nobody is frozen globally: a frozen policy's side of every game is training data thrown away, and
the 10-25 diagnosis showed progress here is limited by decisions per policy.

normal   random pairs, never by rating; BOTH chairs train. Cirno -- the product -- is in
         `cirno_share` of these matches.
behind   judged every `check_every` of a character's own non-mirror normal matches, on its last
         `window`: a win rate (against an evenly mixed field, see `balanced_rate`) of `floor` or
         less. Over 100 matches an equal character is flagged 2.8% of the time, 44% for some one of
         20; over 300 it is 0.6%, and a true 35% is still caught 97% of the time.
catch-up "fixing time", run locally and in parallel: a behind character gets extra
         matches against a uniformly random other character, and ONLY the behind chair trains --
         the opponent cannot learn to farm it. After `catchup_games` of them, more than `floor` of
         them won ends it; otherwise another `catchup_games` start. At most `catchup_cap` of all
         matches, so a structurally weak character can never stall the others.
eval     Cirno snapshots (every `snapshot_every` matches Cirno trains in) against earlier
         snapshots, fixed Cirno anchors and the frozen start-of-self-play cast. Nobody trains.

Mirror matches train both chairs but count toward no win rate and no rating (50% by construction).
"""
from __future__ import annotations

import dataclasses
import random
from collections import deque

from sokubot.arena import roster

NORMAL, CATCHUP, EVAL = "normal", "catchup", "eval"


@dataclasses.dataclass
class ArenaConfig:
    cirno_share: float = 1 / 3          # share of NORMAL matches with Cirno in them (uniform: 0.0975)
    catchup_per_char: float = 0.125     # share of all matches per behind character
    catchup_cap: float = 0.25
    eval_share: float = 0.07
    block: int = 4                      # matches per assignment (one game launch: ~30 s of relaunch)
    window: int = 300
    check_every: int = 100
    floor: float = 0.40
    catchup_games: int = 100
    snapshot_every: int = 100           # matches Cirno trains in, between Cirno checkpoints
    eval_target: int = 24               # eval matches wanted per snapshot
    seed: int = 0


def cirno_forced_share(share: float) -> float:
    """The probability of forcing Cirno into a normal pair so that she is in `share` of them: the
    rest are drawn uniformly over 20 x 20, which includes her with probability 1 - (19/20)^2."""
    u = 1.0 - (1.0 - 1.0 / roster.N) ** 2
    return max(0.0, min(1.0, (share - u) / (1.0 - u)))


def live(char: int) -> dict:
    return {"char": char, "src": "live", "label": roster.NAMES[char]}


@dataclasses.dataclass
class CharState:
    state: str = NORMAL
    window: deque = dataclasses.field(default_factory=deque)     # (opponent char, won in {0, .5, 1})
    since_check: int = 0
    catch: list = dataclasses.field(default_factory=list)        # results of the current catch-up block
    failed_checks: int = 0              # catch-up blocks in a row that did not clear the floor
    times_behind: int = 0
    matches: int = 0                    # matches this character TRAINED in
    decisions: int = 0                  # decisions it was sent to train on
    last_rate: float | None = None      # the rate at its last check
    catch_assigned: int = 0


class Scheduler:
    def __init__(self, cfg: ArenaConfig, anchors: dict[str, dict] | None = None,
                 cast: dict[str, dict] | None = None):
        """`anchors`: label -> frozen chair spec of a fixed Cirno; `cast`: label -> frozen chair spec
        of another character's start-of-self-play policy. Both are eval opponents only."""
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.chars = [CharState(window=deque(maxlen=cfg.window)) for _ in range(roster.N)]
        self.anchors, self.cast = dict(anchors or {}), dict(cast or {})
        self.snapshots: list[str] = []                  # labels, oldest first
        self.snapshot_spec: dict[str, dict] = {}
        self.eval_done: dict[str, int] = {}             # eval matches finished per snapshot
        self.eval_out: dict[str, int] = {}              # assigned, not yet reported
        self.cirno_matches = 0
        self.snapshots_requested = 0
        self.matches = {NORMAL: 0, CATCHUP: 0, EVAL: 0}
        self.next_id = 0
        self.events: list[dict] = []
        self.playoff: list[str] | None = None           # finalists, once training has ended
        self._playoff_k: dict[str, int] = {}

    # ---- allocation -----------------------------------------------------------------------------
    def behind(self) -> list[int]:
        return [c for c, s in enumerate(self.chars) if s.state == CATCHUP]

    def shares(self) -> dict[str, float]:
        ev = self.cfg.eval_share if self.snapshots else 0.0
        cu = min(self.cfg.catchup_cap, self.cfg.catchup_per_char * len(self.behind()))
        return {EVAL: ev, CATCHUP: cu, NORMAL: 1.0 - ev - cu}

    def assign(self) -> dict:
        """The next block of matches for a game slot."""
        if self.playoff is not None:
            return self._wrap(*self._playoff_pair())
        s = self.shares()
        u = self.rng.random()
        if u < s[EVAL]:
            return self._wrap(*self._eval_pair())
        if u < s[EVAL] + s[CATCHUP]:
            return self._wrap(*self._catchup_pair())
        return self._wrap(*self._normal_pair())

    def _wrap(self, kind: str, chairs: list[dict], train: list[bool], behind: int | None = None,
              snapshot: str | None = None) -> dict:
        self.next_id += 1
        return {"id": self.next_id, "kind": kind, "chairs": chairs, "train": train,
                "behind": behind, "snapshot": snapshot, "block": self.cfg.block}

    def _chairs_swapped(self, a: dict, b: dict, ta: bool, tb: bool):
        return ([b, a], [tb, ta]) if self.rng.random() < 0.5 else ([a, b], [ta, tb])

    def _normal_pair(self):
        if self.rng.random() < cirno_forced_share(self.cfg.cirno_share):
            a, b = roster.CIRNO, self.rng.randrange(roster.N)
        else:
            a, b = self.rng.randrange(roster.N), self.rng.randrange(roster.N)
        chairs, train = self._chairs_swapped(live(a), live(b), True, True)
        return NORMAL, chairs, train

    def _catchup_pair(self):
        c = min(self.behind(), key=lambda k: (self.chars[k].catch_assigned, self.rng.random()))
        self.chars[c].catch_assigned += self.cfg.block
        opp = self.rng.choice([k for k in range(roster.N) if k != c])
        chairs, train = self._chairs_swapped(live(c), live(opp), True, False)
        return CATCHUP, chairs, train, c

    # ---- the Cirno ladder -----------------------------------------------------------------------
    def add_snapshot(self, label: str, spec: dict) -> None:
        if label not in self.snapshot_spec:
            self.snapshots.append(label)
            self.snapshot_spec[label] = spec
            self.eval_done.setdefault(label, 0)

    def snapshot_due(self) -> bool:
        return self.cirno_matches // self.cfg.snapshot_every > self.snapshots_requested

    def snapshot_taken(self) -> None:
        self.snapshots_requested = self.cirno_matches // self.cfg.snapshot_every

    def _pending(self, label: str) -> int:
        return self.eval_done.get(label, 0) + self.eval_out.get(label, 0)

    def _eval_candidate(self) -> str:
        wanting = [s for s in self.snapshots[-5:] if self._pending(s) < self.cfg.eval_target]
        if wanting:
            return wanting[-1]
        return min(self.snapshots, key=lambda s: (self._pending(s), self.rng.random()))

    def _eval_opponent(self, cand: str) -> dict:
        prev = self.snapshots[:self.snapshots.index(cand)]
        u = self.rng.random()
        if prev and u < 0.45:
            pool = prev[-3:] if self.rng.random() < 0.5 else prev
            return self.snapshot_spec[self.rng.choice(pool)]
        if self.anchors and (u < 0.60 or not self.cast):
            return self.anchors[self.rng.choice(sorted(self.anchors))]
        if self.cast:
            return self.cast[self.rng.choice(sorted(self.cast))]
        return self.snapshot_spec[self.rng.choice(self.snapshots)]

    def _eval_pair(self):
        cand = self._eval_candidate()
        self.eval_out[cand] = self.eval_out.get(cand, 0) + self.cfg.block
        chairs, train = self._chairs_swapped(self.snapshot_spec[cand], self._eval_opponent(cand), False, False)
        return EVAL, chairs, train, None, cand

    def start_playoff(self, finalists: list[str]) -> None:
        """Training is over: every further assignment is a finalist against the SAME cycle of fixed
        opponents (anchors, then the cast), chairs alternating by cycle -- a paired comparison."""
        self.playoff = [f for f in finalists if f in self.snapshot_spec]
        self._playoff_k = {f: 0 for f in self.playoff}

    def _playoff_pair(self):
        cand = min(self.playoff, key=lambda f: (self._playoff_k[f], f))
        k = self._playoff_k[cand]
        self._playoff_k[cand] = k + 1
        field = [self.anchors[a] for a in sorted(self.anchors)] + [self.cast[c] for c in sorted(self.cast)]
        opp = field[k % len(field)]
        me = self.snapshot_spec[cand]
        swap = (k // len(field)) % 2 == 1
        return EVAL, ([opp, me] if swap else [me, opp]), [False, False], None, cand

    # ---- results ----------------------------------------------------------------------------------
    def balanced_rate(self, c: int, games=None) -> float | None:
        """c's win rate as if its opponents were drawn evenly from the other 19. Normal matches are
        not: Cirno is in a third of them, so a strong Cirno would push every other character toward
        the floor. Games vs Cirno are weighted back to 1/19 of the whole."""
        games = list(self.chars[c].window if games is None else games)
        if not games:
            return None
        vs_c = [w for o, w in games if o == roster.CIRNO]
        rest = [w for o, w in games if o != roster.CIRNO]
        if c == roster.CIRNO or not vs_c or not rest:
            return sum(w for _, w in games) / len(games)
        return (sum(rest) / len(rest)) * 18 / 19 + (sum(vs_c) / len(vs_c)) / 19

    def apply(self, rec: dict) -> list[dict]:
        """One finished match: {kind, chairs, train, behind, snapshot, winner: 0 | 1 | None,
        decisions: [per chair], ts}. -> the events it caused."""
        kind, chairs, winner = rec["kind"], rec["chairs"], rec["winner"]
        ts, out = rec.get("ts", 0.0), []
        self.matches[kind] += 1
        a, b = chairs[0]["char"], chairs[1]["char"]
        if kind == EVAL:
            s = rec.get("snapshot")
            if s in self.eval_done:
                self.eval_done[s] += 1
                self.eval_out[s] = max(0, self.eval_out.get(s, 0) - 1)
            return out
        trained = {chairs[j]["char"] for j in (0, 1) if rec["train"][j]}
        for c in trained:
            self.chars[c].matches += 1
        for j in (0, 1):
            if rec["train"][j]:
                self.chars[chairs[j]["char"]].decisions += int(rec.get("decisions", (0, 0))[j])
        if roster.CIRNO in trained:
            self.cirno_matches += 1
        if a == b:
            return out
        won = [0.5, 0.5] if winner is None else [float(winner == 0), float(winner == 1)]
        if kind == NORMAL:
            for j, c, opp in ((0, a, b), (1, b, a)):
                st = self.chars[c]
                if st.state != NORMAL:
                    continue
                st.window.append((opp, won[j]))
                st.since_check += 1
                if st.since_check >= self.cfg.check_every and len(st.window) >= self.cfg.window:
                    st.since_check = 0
                    st.last_rate = self.balanced_rate(c)
                    if st.last_rate <= self.cfg.floor + 1e-9:
                        st.state, st.catch, st.catch_assigned = CATCHUP, [], 0
                        st.failed_checks = 0
                        st.times_behind += 1
                        out.append({"ts": ts, "type": "behind", "char": c, "rate": st.last_rate,
                                    "matches": st.matches})
        elif kind == CATCHUP:
            c = rec["behind"]
            st = self.chars[c]
            if st.state == CATCHUP:                        # a late result after recovery is ignored
                st.catch.append(won[0] if a == c else won[1])
                if len(st.catch) >= self.cfg.catchup_games:
                    wins = sum(st.catch)
                    st.last_rate = wins / len(st.catch)
                    if wins > self.cfg.floor * len(st.catch) + 1e-9:
                        st.state, st.since_check = NORMAL, 0
                        st.window.clear()
                        out.append({"ts": ts, "type": "recovered", "char": c, "rate": st.last_rate,
                                    "matches": st.matches})
                    else:
                        st.failed_checks += 1
                        out.append({"ts": ts, "type": "still_behind", "char": c, "rate": st.last_rate,
                                    "matches": st.matches})
                    st.catch = []
        self.events.extend(out)
        return out

    def table(self) -> list[dict]:
        out = []
        for c, s in enumerate(self.chars):
            recent = list(s.window)
            out.append({"char": c, "name": roster.NAMES[c], "state": s.state,
                        "rate": self.balanced_rate(c), "window_n": len(recent), "matches": s.matches,
                        "decisions": s.decisions, "catch_n": len(s.catch),
                        "catch_rate": (sum(s.catch) / len(s.catch)) if s.catch else None,
                        "failed_checks": s.failed_checks, "times_behind": s.times_behind,
                        "last_check_rate": s.last_rate})
        return out
