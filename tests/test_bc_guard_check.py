"""scripts/bc_guard_check.py: the opponent's action runs and the decision subsets, on the planted
capture of test_contact_decomp."""
from __future__ import annotations

import numpy as np

from scripts import bc_guard_check as bg
from scripts import contact_decomp as cd
from tests.test_contact_decomp import capture


def test_opp_run():
    a2 = np.array([0, 0, 300, 300, 300, 0, 0])
    hb2 = np.array([0, 0, 0, 1, 0, 0, 0])
    age, seen = bg.opp_run(a2, hb2)
    assert age.tolist() == [0, 1, 0, 1, 2, 0, 1]
    assert seen.tolist() == [False, False, False, True, True, False, False]


def test_decision_subsets(tmp_path):
    f, _, _ = capture(tmp_path)
    d = cd.read(str(f), 0, dedup=False)
    rows = np.arange(0, 190, 5)
    out = bg.decision_subsets(d, rows, 1000, np.random.default_rng(0))
    sub = dict(zip((out["dec"] - 1000) * 5, out["sub"]))
    assert sub[40] == 1          # attacking within reach, no hitbox yet: startup
    assert sub[45] == 0          # live hitbox within reach: visible
    assert 50 not in sub         # Cirno in hitstun: not free
    assert 55 not in sub         # attack whose hitbox has been seen: recovery, in no subset
    assert sub[60] == 2          # a free-class action begun 4 ticks ago within reach: decoy
    assert set(sub.values()) <= {0, 1, 2, 3}
    i = list(out["dec"] - 1000).index(19)                  # row 95: startup, away held on 96..99
    assert out["human"][i].tolist() == [True, True, True, True, False]
    assert out["left"][i].all()
