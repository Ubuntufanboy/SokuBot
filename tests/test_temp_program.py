"""The temperature program shared by TempRule (eval) and the PPO actors (--temp-rule): synthetic ticks, no game."""
from __future__ import annotations

import types

import numpy as np
import pytest

from sokubot.data.state import CH
from sokubot.env import rules
from sokubot.env.vscom import _PF

D1 = "air:0.5:0.5,vfar:0.4:0.4,far:0.6:0.6,else:1:1"


def tick(sep=0.2, airborne=False, hp=(8000, 8000)):
    st = np.zeros((2, len(CH)), np.float32)
    st[0, CH["dx"]] = sep
    st[0, CH["airborne"]] = 1.0 if airborne else 0.0
    proj = np.zeros((2, 4, len(_PF)), np.float32)
    return types.SimpleNamespace(state=st, proj=proj, actions=(0, 0), hp=hp)


def test_parse_closes_with_else():
    r = rules.parse_temp_spec("air:0.5:0.5")
    assert r[-1] == ("else", False, 1.0, 1.0) and r[0] == ("air", False, 0.5, 0.5)
    assert rules.parse_temp_spec("!air:0.7:0.9,else:1:1")[0] == ("air", True, 0.7, 0.9)


@pytest.mark.parametrize("kw,expect", [
    (dict(sep=0.2), ("else", 1.0)),                           # near, grounded
    (dict(sep=0.35), ("far", 0.6)),                           # 0.3 < sep <= 0.45
    (dict(sep=0.6), ("vfar", 0.4)),
    (dict(sep=0.6, airborne=True), ("air", 0.5)),             # air wins over distance (listed first)
    (dict(sep=0.1, airborne=True), ("air", 0.5)),
])
def test_pick_temps_first_match_wins(kw, expect):
    key, td, tb = rules.pick_temps(rules.parse_temp_spec(D1), tick(**kw))
    assert (key, td) == expect and td == tb


def test_temprule_wrapper_agrees_with_pick_temps():
    class Pol:
        temperature = 1.0
        temperature_btn = None

    class Inner:
        pol = Pol()

        def reset(self):
            pass

        def act(self, t):
            return None

    tr = rules.TempRule(Inner(), D1)
    for kw in (dict(sep=0.2), dict(sep=0.35), dict(sep=0.6), dict(sep=0.6, airborne=True)):
        t = tick(**kw)
        tr.act(t)
        _, td, tb = rules.pick_temps(tr.rules, t)
        assert (Inner.pol.temperature, Inner.pol.temperature_btn) == (td, tb)
    assert sum(tr.round_stats()[f"trule_{k}"] for k in ("else", "far", "vfar", "air")) == 4


def test_actor_temp_for():
    from scripts.vscom_actor import temp_for
    prog = rules.parse_temp_spec(D1)
    assert temp_for(tick(sep=0.6), None, prog) == (0.4, 0.4)
    assert temp_for(tick(sep=0.6), (0.5, 1.0, 0.3), None) == (0.5, 0.5)    # range-temp alone
    assert temp_for(tick(sep=0.6), (0.9, 1.0, 0.3), prog) == (0.4, 0.4)    # the program wins
    assert temp_for(tick(), None, None) is None
    split = rules.parse_temp_spec("air:0.3:0.6,else:1:1")                  # separate head temperatures
    assert temp_for(tick(airborne=True), None, split) == (0.3, 0.6)
