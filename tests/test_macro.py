import numpy as np
from contextlib import contextmanager
from types import SimpleNamespace as NS

from sokubot.data.soku import BUTTONS
from sokubot.data.state import CH
from sokubot.env.macro import (ComboAgent, MacroAgent, MacroError, parse_cond, parse_macro,
                               parse_step, View)

@contextmanager
def raises(exc):
    try:
        yield
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


I = {b: i for i, b in enumerate(BUTTONS)}


def tick(dx=0.5, a0=0, a1=0, **kw):
    s = np.zeros((2, len(CH)), np.float32)
    s[0, CH["dx"]] = dx
    for k, v in kw.items():
        s[1, CH[k]] = v
    return NS(state=s, proj=np.zeros((2, 1, 7), np.float32), actions=(a0, a1))


def test_steps():
    assert len(parse_step("4x20")) == 20
    f = parse_step("6A")
    assert len(f) == 6 and f[0].buttons == ("a",) and f[3].buttons == () and f[0].horiz == 1
    assert [x.horiz for x in parse_step("66")] == [1, 1, 0, 1, 1]
    assert len(parse_step("wait x7")) == 7
    assert parse_step("waitland")[0].timeout == 90
    assert parse_step("236B")[-4].buttons == ("b",)
    with raises(MacroError):
        parse_step("6Q")


def test_cond():
    v = View(tick(dx=-0.2, a1=310), 0, np.random.default_rng(0))
    assert parse_cond("dist<0.25 and opp_attacking")(v)
    assert not parse_cond("dist>0.25 or not opp_attacking")(v)
    with raises(MacroError):
        parse_cond("nonsense")


def test_branches_and_facing():
    ag = MacroAgent("if dist<0.25: 6x5 ; else: 4x5")
    right = ag.act(tick(dx=0.1))                 # opponent on my right, close: toward = right
    assert right[0] == 1 << I["right"]
    ag.reset()
    away = ag.act(tick(dx=0.5))                  # far: 4 = away = left
    assert away[0] == 1 << I["left"]
    ag.reset()
    assert ag.act(tick(dx=-0.5))[0] == 1 << I["right"]   # opponent on the left: away = right


def test_combo_trigger_and_abort():
    c = ComboAgent(MacroAgent("5x1"), "bnb")
    assert c.act(tick(dx=0.1, a1=60, a0=0))[0] == 1 << I["a"]
    assert c.n["triggered"] == 1
    c.act(tick(dx=0.1, a1=60, a0=300))
    c.act(tick(dx=0.1, a1=0, a0=300))
    c.act(tick(dx=0.1, a1=0, a0=300))             # two decisions out of hitstun: abort
    assert c.n["aborted"] == 1
    d = ComboAgent(MacroAgent("5x1"), "bnb")
    d.act(tick(dx=0.9, a1=60))                    # too far
    assert d.n["triggered"] == 0


if __name__ == "__main__":          # run without pytest: python -m tests.test_macro
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
