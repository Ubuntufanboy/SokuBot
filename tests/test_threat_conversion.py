"""scripts/threat_conversion.py: counts on the planted capture, and the decomposition's algebra."""
from __future__ import annotations

import numpy as np

from scripts import contact_decomp as cd
from scripts import threat_conversion as tc
from tests.test_contact_decomp import capture


def test_tally_round(tmp_path):
    f, _, _ = capture(tmp_path)
    d = cd.read(str(f), 0)
    r = tc.tally_round(d, np.arange(len(d["bf"])))
    st, hits = np.array(r["st_ticks"]), np.array(r["st_hits"])
    # Live melee hitbox 44..51 at separation 200/1200 = 0.167 -> "melee sep0.1-0.2" (13); the hit
    # lands at 50, so ticks 45..49 see it within 5. Cirno is free on 44..49, in hitstun on 50-51.
    assert st[13, 0] == 6 and hits[13, 0] == 5
    # 50, 51 (hitstun) and 100..102 (blockstun) are "other"; nothing hits from there.
    assert st[13, 2] == 5 and hits[13, 2] == 0
    assert np.array(r["st_blocks"])[13, 2] == 0
    assert st.sum() == 11
    beh, bh = np.array(r["beh_ticks"]).sum(1), np.array(r["beh_hits"]).sum(1)
    # 44..48: free, no away held -> "other" (hit within 5 for 45..48); 49: its next tick is the
    # hit itself, nothing could be done -> "contact next" (before the fix this inflated "other")
    assert beh[4] == 5 and bh[4] == 4
    assert beh[5] == 1 and bh[5] == 1


def _p(ticks, hits):
    z = np.zeros((tc.N_STRATA, 3), int)
    t, h = z.copy(), z.copy()
    for s, (n, k) in enumerate(zip(ticks, hits)):
        t[s, 0], h[s, 0] = n, k
    return {"st_ticks": t, "st_hits": h}


def test_decompose_within_only():
    h = _p([1000, 1000, 1000], [10, 50, 100])
    b = _p([1000, 1000, 1000], [20, 100, 200])                # twice the hazard, same mix
    sp = tc.decompose(h, b)
    assert np.allclose(sp[:3], [np.log(2), np.log(2), 0.0])


def test_decompose_composition_only():
    h = _p([1000, 1000, 1000], [10, 50, 100])
    b = _p([100, 100, 2800], [1, 5, 280])                     # the human hazards, a harsher mix
    sp = tc.decompose(h, b)
    assert abs(sp[1]) < 1e-9 and sp[2] > 0.5 and np.isclose(sp[0], sp[1] + sp[2])
