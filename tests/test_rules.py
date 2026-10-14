"""sokubot/env/rules.py on synthetic ticks: no game, no torch (the bullet test is injected)."""
from __future__ import annotations

import types

import numpy as np

from sokubot.data.soku import BUTTONS
from sokubot.data.state import CH
from sokubot.env import rules

B = {b: i for i, b in enumerate(BUTTONS)}


def w(*names, ticks=5):
    b = np.zeros(len(BUTTONS), bool)
    for n in names:
        b[B[n]] = True
    return np.repeat(rules._words(b)[None], ticks)


class Fixed:
    def __init__(self, words):
        self.words, self.resets = words, 0

    def reset(self):
        self.resets += 1

    def act(self, t):
        return self.words


def tick(action=0, com_action=0, dx=0.2, dy=0.0):
    st = np.zeros((2, len(CH)), np.float32)
    st[0, CH["dx"]], st[0, CH["dy"]] = dx, dy
    return types.SimpleNamespace(state=st, proj=None, actions=(action, com_action), chars=(16, 7),
                                 words=np.zeros((2, 5), np.uint16))


def threat(on):
    return rules.Threat(bullet=lambda s, p, h: on)


def test_veto_jump_under_bullet():
    sc = rules.SafeCommit(Fixed(w("up")), threat=threat(True))
    out = sc.act(tick())
    assert (out == w("left")).all()                      # COM is to the right (dx > 0): hold left
    assert sc.round_stats()["safecommit_vetoed"] == 1


def test_no_threat_passthrough():
    sc = rules.SafeCommit(Fixed(w("a", "up")), threat=threat(False))
    assert (sc.act(tick()) == w("a", "up")).all()
    s = sc.round_stats()
    assert s["safecommit_decisions"] == 1 and s["safecommit_vetoed"] == 0


def test_pure_away_passes_and_committed_state_passes():
    sc = rules.SafeCommit(Fixed(w("left", "down")), threat=threat(True))
    assert (sc.act(tick()) == w("left", "down")).all()
    assert sc.round_stats()["safecommit_passed"] == 1
    sc = rules.SafeCommit(Fixed(w("a")), threat=threat(True))
    assert (sc.act(tick(action=300)) == w("a")).all()    # mid-attack: nothing to veto


def test_double_tap_is_a_commitment_and_low_attack_crouches():
    tap = np.array([w("right", ticks=1)[0], 0, w("right", ticks=1)[0], 0, 0], np.uint16)
    sc = rules.SafeCommit(Fixed(tap), threat=threat(True))
    assert (sc.act(tick()) == w("left")).all()
    t = tick(com_action=303, dx=0.1)
    sc = rules.SafeCommit(Fixed(w("b")), threat=rules.Threat(bullet=lambda *a: False))
    assert (sc.act(t) == w("left", "down")).all()


def test_holdguard_continues_then_releases():
    th = {"on": True}
    inner = Fixed(w("left"))
    hg = rules.HoldGuard(inner, release=1, threat=rules.Threat(bullet=lambda *a: th["on"]))
    hg.act(tick())                                       # guard chunk under threat: hold starts
    inner.words = w("a")
    assert (hg.act(tick()) == w("left")).all()           # the policy wants to attack: kept guarding
    th["on"] = False
    assert (hg.act(tick()) == w("left")).all()           # one threat-free decision still held
    assert (hg.act(tick()) == w("a")).all()              # then released
    assert (hg.act(tick(action=151)) == w("left")).all() # blockstun starts a hold by itself
    assert (hg.act(tick(action=60)) == w("a")).all()     # hit: drops it


def test_dispatch_by_char():
    a, b = Fixed(w("a")), Fixed(w("b"))
    d = rules.Dispatch({7: a}, b)
    assert (d.act(tick()) == w("a")).all()               # chars[1] == 7
    t = tick()
    t.chars = (16, 3)
    assert (d.act(t) == w("b")).all()
    d.reset()
    assert a.resets == b.resets == 1
