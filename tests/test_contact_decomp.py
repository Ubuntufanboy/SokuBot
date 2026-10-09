"""scripts/contact_decomp.py on a planted capture: one contact of each category, and the slots."""
from __future__ import annotations

import numpy as np

from scripts import contact_decomp as cd

K = 10
PER = ("x", "y", "vx", "vy", "dir", "action", "hitboxes", "hp", "left", "right", "up", "down", "d", "spirit",
       "max_spirit", "crushed", "proj_n")
SLOT = ("x", "y", "vx", "vy", "dir", "act", "hb")


def capture(tmp_path, rows: int = 200):
    cols = ["battle_frame"] + [f"p{p}_{c}" for p in (1, 2) for c in PER] \
        + [f"p{p}_pr{k}_{q}" for p in (1, 2) for k in range(K) for q in SLOT]
    a = {c: np.zeros(rows) for c in cols}
    a["battle_frame"] = np.arange(rows, dtype=float)
    for p in (1, 2):
        a[f"p{p}_hp"][:] = 10000
        a[f"p{p}_dir"][:] = 1 if p == 1 else -1
    a["p1_x"][:], a["p2_x"][:] = 400, 600                  # the opponent is to Cirno's right
    # A: visible melee. Opponent hitbox live from 44, contact (hit) at 50.
    a["p2_action"][40:56] = 300
    a["p2_hitboxes"][44:52] = 1
    a["p1_action"][50:60] = 50
    # B: hidden. Opponent attacking from 90, no hitbox until 100; Cirno blocks at 100, away held.
    a["p2_action"][90:106] = 300
    a["p2_hitboxes"][100:103] = 1
    a["p1_action"][100:110] = 150
    a["p1_left"][95:100] = 1
    # C: unseeable. Opponent starts attacking at 148, contact (hit) at 150.
    a["p2_action"][148:160] = 400
    a["p1_action"][150:158] = 60
    f = tmp_path / "inputs.csv"
    with open(f, "w") as fh:
        fh.write(",".join(cols) + "\n")
        np.savetxt(fh, np.stack([a[c] for c in cols], 1), fmt="%g", delimiter=",")
    return f, a, cols


def test_categories(tmp_path):
    f, _, _ = capture(tmp_path)
    d = cd.read(str(f), 0)
    assert d["K"] == K
    r = cd.tally_round(d, np.arange(len(d["bf"])))
    c = np.array(r["counts"])
    assert c.sum() == 3
    assert c[0, 0, 0] == 1            # visible, free, hit
    assert c[1, 0, 1] == 1            # hidden, free, block
    assert c[2, 0, 0] == 1            # unseeable, free, hit
    held = np.array(r["held"])
    assert held[1, 0, 1] == 1 and held.sum() == 1      # away held before the block only


def test_bullet_beyond_the_policy_slots(tmp_path):
    f, a, cols = capture(tmp_path)
    d = cd.read(str(f), 0)
    # One live opponent bullet 200 px to Cirno's right at her centre height, flying left at 10/tick
    # (raw vx +10 with dir -1): on her in 20 ticks.
    t = np.array([10])
    for slot, want8 in ((0, True), (9, False)):
        for q in ("pr_x", "pr_y", "pr_vx", "pr_dir", "pr_hb"):
            d[q][:] = 0
        d["pn2"][:] = slot + 1
        d["pr_x"][:, slot], d["pr_y"][:, slot] = 600, cd.CENTRE_Y
        d["pr_vx"][:, slot], d["pr_dir"][:, slot], d["pr_hb"][:, slot] = 10, -1, 1
        assert cd.threat(d, t, cd.POLICY_SLOTS)[0] == want8
        assert cd.threat(d, t, K)[0]
        assert not cd.threat(d, t, K, horizon=15)[0]       # 20 ticks away
        assert not cd.near(d, t)[0]
    d["pr_vx"][:, 9] = -10                                  # flying away: no threat
    assert not cd.threat(d, t, K)[0]


def test_verdict_runs(tmp_path, capsys):
    f, _, _ = capture(tmp_path)
    d = cd.read(str(f), 0)
    rec = {"file": 0, **cd.tally_round(d, np.arange(len(d["bf"])))}
    import json
    h, b = tmp_path / "h.json", tmp_path / "b.json"
    h.write_text(json.dumps({"name": "human", "rounds": [rec, rec]}))
    b.write_text(json.dumps({"name": "bot", "rounds": [rec, rec, rec]}))
    assert cd.main(["verdict", "--human", str(h), "--bots", str(b), "--boot", "20"]) == 0
    assert "READING" in capsys.readouterr().out


def test_exposure_split_is_exact(tmp_path, capsys):
    f, _, _ = capture(tmp_path)
    d = cd.read(str(f), 0)
    rec = cd.tally_round(d, np.arange(len(d["bf"])))
    assert sum(rec["time_st"]) == rec["ticks"]
    assert rec["exposure"][0] > 0                       # the live hitbox at 44..51 while Cirno is free
    h = cd.summarise(cd.pack([rec]))
    b = cd.summarise(cd.pack([rec, rec]))
    b["hits"] = b["hits"] * 3                           # 3x the hits at the same exposure: all conversion
    sp = cd.exposure_split(h, b)
    assert np.allclose(sp[0], [np.log(3), 0, np.log(3)])
    import json
    hp, bp = tmp_path / "h.json", tmp_path / "b.json"
    hp.write_text(json.dumps({"name": "human", "rounds": [rec, rec]}))
    bp.write_text(json.dumps({"name": "bot", "rounds": [rec, rec, rec]}))
    assert cd.main(["exposure", "--human", str(hp), "--bots", str(bp), "--boot", "10"]) == 0
    assert "SPLIT" in capsys.readouterr().out
