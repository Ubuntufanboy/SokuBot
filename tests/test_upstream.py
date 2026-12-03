"""scripts/upstream.py: threat onsets, calm windows and postures on the planted capture."""
from __future__ import annotations

import numpy as np

from scripts import contact_decomp as cd
from scripts import upstream as up
from tests.test_contact_decomp import capture


def test_postures():
    a = np.array([0, 3, 4, 5, 6, 9, 10, 49, 50, 166, 167, 200, 300, 400, 600, 700])
    want = ["idle/crouch", "idle/crouch", "walk-forward", "walk-back", "air-free", "air-free", "landing",
            "air-free", "stun", "stun", "other", "dash/flight", "attack", "skill/spell", "skill/spell", "other"]
    assert [up.POSTURES[i] for i in up.posture(a)] == want


def test_windows(tmp_path):
    f, _, _ = capture(tmp_path)
    d = cd.read(str(f), 0)
    ra = up.round_arrays(d, np.arange(len(d["bf"])))
    t0, t1 = up.windows(ra, np.random.default_rng(0))
    # live opponent hitboxes on 44..51 and 100..102, nothing visible before either for 10 ticks
    assert t0.tolist() == [44, 100]
    # calm ends: nothing visible in [t1 - 30, t1 + 10); one per onset where available
    assert len(t1) == 2
    vis = ra["vis"]
    for t in t1:
        assert not vis[t - up.L:t + up.CALM_AFTER].any()
    # inputs: away held 95..99 (left, the opponent is to the right)
    assert ra["inp"][95:100, 3].all() and not ra["inp"][95:100, 2].any()
