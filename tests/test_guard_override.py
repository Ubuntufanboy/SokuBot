"""The timed-block oracle (vscom.GuardOverride): when it fires, and that it hands back the
wrapped agent's chunk untouched otherwise."""
from __future__ import annotations

import numpy as np

from sokubot.data.soku import BUTTONS
from sokubot.data.state import CH, PROJ_FEATURES, STAGE_SPAN, STATE_CHANNELS, VEL_SCALE
from sokubot.env.vscom import (GuardOverride, Tick, buttons_to_words, com_attacking_close,
                               com_spell, imminent_bullet, words_to_buttons)
from sokubot.rl.threat import CENTRE_Y

PF = {f: i for i, f in enumerate(PROJ_FEATURES)}
K = 24


def tick(bullet=None, com_dx=0.6, com_action=0, com_hitbox=0.0, my_action=0):
    """bullet: (dx px, dy px from my centre, vx px/tick, vy px/tick, hb) of one COM object."""
    s = np.zeros((2, len(STATE_CHANNELS)), np.float32)
    s[0, CH["dx"]], s[1, CH["dx"]] = com_dx, -com_dx
    s[1, CH["hitboxes"]] = com_hitbox
    p = np.zeros((2, K, len(PROJ_FEATURES)), np.float32)
    if bullet is not None:
        dx, dy, vx, vy, hb = bullet
        p[1, 0, PF["present"]], p[1, 0, PF["hb"]] = 1, hb
        p[1, 0, PF["dx"]], p[1, 0, PF["dy"]] = dx / STAGE_SPAN, (dy + CENTRE_Y) / STAGE_SPAN
        p[1, 0, PF["vx"]], p[1, 0, PF["vy"]] = vx / VEL_SCALE, vy / VEL_SCALE
    return Tick(2, 1, (0, 0), np.zeros((2, 5), np.uint16), s, p, (10000, 10000), (16, 4), None,
                (my_action, com_action))


def test_a_bullet_due_inside_the_horizon_is_imminent_and_one_outside_is_not():
    t = tick(bullet=(200, 0, -10, 0, 1))                       # arrives in 20 ticks, dead on
    assert imminent_bullet(t.state, t.proj, 30) and not imminent_bullet(t.state, t.proj, 10)


def test_bullets_that_miss_leave_or_cannot_hurt_are_not_imminent():
    for b in ((200, 200, -10, 0, 1),        # passes 200 px above my centre
              (200, 0, 10, 0, 1),           # moving away
              (200, 0, -10, 0, 0)):         # no live hitbox: decoration
        t = tick(bullet=b)
        assert not imminent_bullet(t.state, t.proj, 60), b
    assert imminent_bullet(*(lambda t: (t.state, t.proj))(tick(bullet=(30, 10, 0, 0, 1))), 1)


def test_close_attacks_and_spells():
    assert com_attacking_close(tick(com_dx=0.1, com_action=300))
    assert com_attacking_close(tick(com_dx=0.1, com_hitbox=0.5))
    assert not com_attacking_close(tick(com_dx=0.6, com_action=300))      # attacking from range
    assert not com_attacking_close(tick(com_dx=0.1, com_action=0))        # close but idle
    assert com_spell(tick(com_dx=0.9, com_action=610)) and not com_spell(tick(com_action=310))


class Fixed:
    """An inner agent that always presses A and right."""
    def __init__(self):
        self.calls = 0
        b = np.zeros(len(BUTTONS), np.float32)
        b[BUTTONS.index("a")] = b[BUTTONS.index("right")] = 1
        self.words = np.repeat(buttons_to_words(b)[None], 5)

    def reset(self):
        pass

    def act(self, t):
        self.calls += 1
        return self.words


def test_the_override_holds_away_only_when_a_hit_is_imminent_and_counts_why():
    inner = Fixed()
    g = GuardOverride(inner, horizon=30)
    g.reset()
    calm = g.act(tick(com_dx=0.6))
    assert (calm == inner.words).all()
    for t, why in ((tick(bullet=(200, 0, -10, 0, 1), com_dx=0.6), "bullet"),
                   (tick(com_dx=-0.1, com_action=305), "close"),
                   (tick(com_dx=0.9, com_action=620), "spell")):
        held = words_to_buttons(g.act(t))
        away = "left" if t.state[0, CH["dx"]] > 0 else "right"
        assert all({BUTTONS[i] for i in np.nonzero(row)[0]} == {away} for row in held), why
    st = g.round_stats()
    assert inner.calls == 4                                    # the policy still saw every tick
    assert st["decisions"] == 4 and st["overridden"] == 3 and st["overridden_free"] == 3
    assert st["bullet"] == 1 and st["close"] == 1 and st["spell"] == 1
    off = GuardOverride(Fixed(), horizon=30, close=False, spells=False)
    off.reset()
    assert (off.act(tick(com_dx=-0.1, com_action=305)) == inner.words).all()   # bullets only
    g.reset()
    assert g.round_stats()["decisions"] == 0


def test_two_chairs_answers_with_both_chunks_and_the_link_sends_a_B_line():
    from sokubot.env.vscom import AgentLink, TwoChairs
    a, b = Fixed(), Fixed()
    b.words = b.words * 0 + 3
    tc = TwoChairs(a, b)
    tc.reset()
    w = tc.act(tick())
    assert w.shape == (2, 5) and (w[0] == a.words).all() and (w[1] == 3).all()

    class Conn:
        sent = b""

        def sendall(self, data):
            Conn.sent += data
    link = object.__new__(AgentLink)
    link._conn, link.ticks = Conn(), 5
    link.send(a.words)
    link.send(w)
    lines = Conn.sent.decode().splitlines()
    assert lines[0].startswith("A ") and len(lines[0].split()) == 6
    assert lines[1].startswith("B ") and lines[1].split()[6:] == ["3"] * 5
    import pytest
    with pytest.raises(ValueError):
        link.send(np.zeros((3, 5)))
