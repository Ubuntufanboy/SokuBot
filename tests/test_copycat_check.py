"""scripts/copycat_check.py: the observation edits on a planted capture, and the null edit."""
from __future__ import annotations

import numpy as np
import torch

from scripts import contact_decomp as cd
from scripts import copycat_check as cc
from scripts import guard_shift as gs
from sokubot.data.state import _PER_PLAYER, _PROJ_COUNTS, _PROJ_FIELDS, HAND_COLUMNS, _channels
from sokubot.rl.extra import extra_dim
from sokubot.rl.policy import SokuPolicy
from sokubot.rl.state_arena import StateObs

K = 10
INPUTS = ("left", "right", "up", "down", "d")
R = 60                                              # the scored tick


def capture(rows: int = 120):
    """(col, arr): Cirno (P1) at x 400 retreating left at 2/tick until R, the opponent at 600 facing
    left. At every row the opponent has three live objects: slot 0 flying away (off course), slot 1
    flying at Cirno's centre (on course), slot 2 high above (off course); and a live hitbox."""
    cols = ["battle_frame"] + [f"p{p}_{c}" for p in (1, 2) for c in (*_PER_PLAYER, *_PROJ_COUNTS, *INPUTS)] \
        + [f"p{p}_{h}" for p in (1, 2) for h in HAND_COLUMNS] \
        + [f"p{p}_pr{k}_{q}" for p in (1, 2) for k in range(K) for q in _PROJ_FIELDS]
    col = {c: i for i, c in enumerate(cols)}
    a = np.zeros((rows, len(cols)), np.float32)
    s = lambda name, v, sl=slice(None): a.__setitem__((sl, col[name]), v)
    s("battle_frame", np.arange(rows))
    for p in (1, 2):
        s(f"p{p}_hp", 10000)
        s(f"p{p}_max_spirit", 10000)
        s(f"p{p}_spirit", 5000)
        s(f"p{p}_hand_n", 2)
        s(f"p{p}_hand0_id", 101)
        s(f"p{p}_hand1_id", 201)
    s("p1_dir", 1)
    s("p2_dir", -1)
    s("p1_x", 400 - 2.0 * np.minimum(np.arange(rows), R) + 2.0 * R)  # retreating until R, then at 400
    s("p1_vx", -2.0, slice(0, R))                       # facing right, moving left
    s("p1_ay", 0.5)
    s("p1_left", 1, slice(0, R))
    s("p2_x", 600)
    s("p2_hitboxes", 1)
    s("p2_proj_n", 3)
    s("p2_proj_hb", 3)
    for k, (x, y, vx, dr) in enumerate(((700, cd.CENTRE_Y, 10, 1), (600, cd.CENTRE_Y, 10, -1), (500, 900, 0, 1))):
        s(f"p2_pr{k}_x", x)
        s(f"p2_pr{k}_y", y)
        s(f"p2_pr{k}_vx", vx)
        s(f"p2_pr{k}_dir", dr)
        s(f"p2_pr{k}_hb", 1)
        s(f"p2_pr{k}_act", 10 + k)
    return col, a


def rows_at(r=R, H=8):
    return gs.window_rows(np.arange(120), np.array([r]), H)


def test_parts():
    assert cc.parts("E0") == (None, None)
    assert cc.parts("MTc") == ("M", "Tc") and cc.parts("M2Ta") == ("M2", "Ta") and cc.parts("M2") == ("M2", None)
    assert cc.parts("V") == ("V", None) and cc.parts("Tc") == (None, "Tc")


def test_null_edit_is_the_rows():
    col, a = capture()
    rows = rows_at()
    assert np.array_equal(cc.edit_rows(col, a, rows, 0, "E0"), a[rows.reshape(-1)])


def test_threat_on_course_removed_and_compacted():
    col, a = capture()
    rows = rows_at()
    d = cd.columns(col, a, 0)
    hit, _ = cd.threat_objects(d, rows.reshape(-1), K)
    assert hit[:, 1].all() and not hit[:, [0, 2]].any()          # the planted geometry
    A = cc.edit_rows(col, a, rows, 0, "Tc")
    g = lambda n: A[:, col[n]]
    assert (g("p2_proj_n") == 2).all() and (g("p2_proj_hb") == 2).all() and (g("p2_hitboxes") == 0).all()
    assert (g("p2_pr0_x") == 700).all() and (g("p2_pr1_y") == 900).all() and (g("p2_pr1_act") == 12).all()
    assert np.array_equal(g("p1_x"), a[rows.reshape(-1), col["p1_x"]])       # Cirno untouched
    assert cc.violations(col, A, 1, 0, "Tc") == 0
    assert cc.violations(col, cc.edit_rows(col, a, rows, 0, "E0"), 1, 0, "Tc") > 0


def test_every_threat_input_removed():
    col, a = capture()
    A = cc.edit_rows(col, a, rows_at(), 0, "Ta")
    for q in ("p2_proj_n", "p2_proj_hb", "p2_hitboxes"):
        assert (A[:, col[q]] == 0).all()
    assert cc.violations(col, A, 1, 0, "Ta") == 0


def test_motion_frozen_at_r():
    col, a = capture()
    rows = gs.window_rows(np.arange(120), np.array([R, 20]), 8)
    A = cc.edit_rows(col, a, rows, 0, "M")
    x = A[:, col["p1_x"]].reshape(2, 8)
    assert (x == a[rows[:, -1], col["p1_x"]][:, None]).all()
    for q in cc.OWN_VEL:
        assert (A[:, col[f"p1_{q}"]] == 0).all()
    assert np.array_equal(A[:, col["p2_x"]], a[rows.reshape(-1), col["p2_x"]])   # opponent untouched
    assert cc.violations(col, A, 2, 0, "M") == 0
    assert cc.violations(col, cc.edit_rows(col, a, rows, 0, "E0"), 2, 0, "M") > 0
    A2 = cc.edit_rows(col, a, rows, 0, "M2")                                     # the fallback keeps ax, ay
    assert (A2[:, col["p1_ay"]] == 0.5).all() and (A2[:, col["p1_vx"]] == 0).all()
    V = cc.edit_rows(col, a, rows, 0, "V").reshape(2, 8, -1)
    assert (V[:, -1, col["p1_vx"]] == 0).all() and (V[:, -1, col["p1_ay"]] == 0).all()
    assert (V[0, :-1, col["p1_vx"]] == -2).all() and (V[:, :-1, col["p1_ay"]] == 0.5).all()


def test_motion_then_threat_judges_course_at_rest():
    col, a = capture()
    rows = rows_at()
    A = cc.edit_rows(col, a, rows, 0, "MTc")
    assert (A[:, col["p2_proj_n"]] == 2).all()
    assert cc.violations(col, A, 1, 0, "MTc") == 0


def test_still_and_units():
    col, a = capture()
    d = cd.columns(col, a, 0)
    assert not cc.still(d, rows_at(R))[0]                    # retreating over r-35..r
    assert cc.still(d, rows_at(R + 40))[0]                   # at 400 since R, vx 0
    a[:, col["p2_proj_n"]] = 0
    a[:, col["p2_hitboxes"]] = 0
    a[100:103, col["p2_hitboxes"]] = 1                       # one visible threat, rows 100..102
    d = cd.columns(col, a, 0)
    groups, _ = cc.units(d, np.arange(120), 8)
    assert groups["threat-ground"].tolist() == [100, 101, 102]
    calm = groups["calm-ground"]
    assert len(calm) and all(t % cc.CALM_EVERY == 0 and not (100 <= t <= 137) for t in calm)


def test_heads_null_edit_matches_guard_shift():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    spec = "matchup-v1"
    obs = StateObs(rng.normal(size=33).astype(np.float32), np.ones(33, np.float32) * 2,
                   np.zeros(7, np.float32), np.ones(7, np.float32), 8, n_extra=extra_dim(spec), spec=spec)
    pol = SokuPolicy(obs.dim, 8, 5)
    torch.nn.init.normal_(pol.head.weight, std=0.5)
    model = (pol, obs, 8)
    col, a = capture()
    state, proj, _ = _channels(lambda n: a[:, col[n]], len(a), cc.SLOTS, "t")
    hand = np.stack([np.stack([a[:, col[f"p{i}_{h}"]] for h in HAND_COLUMNS], 1) for i in (1, 2)], 1)
    rows = gs.window_rows(np.arange(120), np.array([R, 20, 90]), 8)
    chars = (cc.CIRNO, cc.YUYUKO)
    ref = gs._lr(model, state, proj, hand, chars, 0, rows)
    plr, pud, pb = cc.heads(model, cc.edit_rows(col, a, rows, 0, "E0"), 3, col, "t", hand[rows], chars, 0)
    assert np.abs(plr - ref).max() < 1e-6
    assert pud.shape == (3, 5, 3) and pb.shape == (3, 5, 6)
    moved, _, _ = cc.heads(model, cc.edit_rows(col, a, rows, 0, "MTa"), 3, col, "t", hand[rows], chars, 0)
    assert np.abs(moved - ref).max() > 1e-4                   # the edits reach the policy


def _fake(path, copycat: bool, n=400, seed=0):
    """Profile output where the BC's P(away) follows the motion (copycat) or the threat."""
    rng = np.random.default_rng(seed)
    z = {"null_max": 0.0, "overflow": 0, "wall": 1.0, "captures": 4,
         **{f"viol_{e}": 0 for e in cc.EDITS}}
    for g in cc.GROUPS:
        cl = np.array([f"rep{i % 8}" for i in range(n)])
        moving = rng.random(n) < (0.6 if g == "threat-ground" else 0.2)
        threat = g != "calm-ground"
        z[f"{g}|cluster"] = cl
        z[f"{g}|F7"] = np.where(moving, 1, 2)
        z[f"{g}|walkback"] = moving.astype(int)
        z[f"{g}|still"] = (~moving).astype(int)
        z[f"{g}|kind"] = rng.integers(0, 3, n) if threat else np.full(n, -1)
        z[f"{g}|opp_cls"] = rng.integers(0, 9, n)
        z[f"{g}|sep"] = rng.integers(0, 4, n)
        z[f"{g}|stun_hist"] = rng.integers(0, 2, n)
        for e in cc.EDITS:
            motion, thr = cc.parts(e)
            mv = moving & (motion not in ("M", "M2"))
            th = threat and thr is None
            pa = 0.15 + (0.7 * mv if copycat else 0.5 * th + 0.2 * mv)
            z[f"{g}|pa_{e}"] = np.clip(pa + rng.normal(0, 0.02, n), 0, 1)
            z[f"{g}|pu_{e}"] = np.full(n, 0.1)
            z[f"{g}|pb_{e}"] = np.full((n, 6), 0.2)
    np.savez(path, **z)


def test_report_calls(tmp_path, capsys):
    for copycat, want in ((True, "PRIMARY: COPYCAT"), (False, "PRIMARY: THREAT-READING")):
        f = tmp_path / f"H{copycat}.npz"
        _fake(f, copycat)
        assert cc.main(["report", "--human", str(f), "--bots", str(f), "--boot", "50"]) == 0
        out = capsys.readouterr().out
        assert want in out and "GATE FAILED" not in out and "DISAGREES" not in out


def test_part0(tmp_path, capsys):
    rng = np.random.default_rng(0)
    n = 600
    prev = rng.random(n) < 0.7
    pt0 = np.where(prev, 0.75, 0.18)
    np.savez(tmp_path / "gs.npz", cluster=np.array([f"rep{i % 9}" for i in range(n)]),
             grid=(np.arange(n) % 5 == 0).astype(int), prev_away=prev.astype(int), pt0=pt0, p0=pt0,
             emp5=np.clip(pt0 + np.where(prev, 0, 0.2) + rng.normal(0, 0.05, n), 0, 1),
             emp=np.clip(pt0 + rng.normal(0, 0.05, n), 0, 1))
    assert cc.main(["part0", "--human", str(tmp_path / "gs.npz"), "--boot", "50"]) == 0
    assert "COPYCAT-DEFICIT SIGNATURE" in capsys.readouterr().out


def test_posthoc_runs(tmp_path, capsys):
    f = tmp_path / "H.npz"
    _fake(f, True)
    assert cc.main(["posthoc", "--human", str(f), "--bots", str(f), "--boot", "20"]) == 0
    out = capsys.readouterr().out
    assert "CLEAN: projectile only" in out and "separation" in out


def test_compare_calls(tmp_path, capsys):
    _fake(tmp_path / "ctl.npz", True)                     # bullets do not matter
    _fake(tmp_path / "thr_blind.npz", True, seed=0)
    _fake(tmp_path / "thr_reads.npz", False, seed=0)      # same ticks (seed 0), threat drives P(away)
    for f, want in (("thr_blind.npz", "BLIND"), ("thr_reads.npz", "READS")):
        assert cc.main(["compare", "--label", "pair", "--threat", str(tmp_path / f), "--control",
                        str(tmp_path / "ctl.npz"), "--bots-threat", str(tmp_path / f), "--bots-control",
                        str(tmp_path / "ctl.npz"), "--boot", "50"]) == 0
        assert f"pair: {want}" in capsys.readouterr().out


def test_threat_block_follows_the_edits():
    """The threat-v1 columns are rebuilt from the EDITED rows: removing the on-course bullet changes
    them, so a policy that read them could respond."""
    from sokubot.rl.extra import THREAT, extra_torch
    col, a = capture()
    rows = rows_at()
    hand = np.stack([np.stack([a[:, col[f"p{i}_{h}"]] for h in HAND_COLUMNS], 1) for i in (1, 2)], 1)
    blocks = {}
    for e in ("E0", "Tc", "Ta"):
        A = cc.edit_rows(col, a, rows, 0, e)
        st, pr, _ = _channels(lambda n: A[:, col[n]], len(A), cc.SLOTS, "t")
        n = len(A)
        x = extra_torch(THREAT, torch.from_numpy(hand[rows].reshape(n, 2, -1).astype(np.float32)),
                        torch.tensor([(cc.CIRNO, cc.YUYUKO)] * n), torch.zeros(n, dtype=torch.long),
                        torch.from_numpy(st), torch.from_numpy(pr))
        blocks[e] = x[:, -38:].numpy()
    assert np.abs(blocks["E0"] - blocks["Tc"]).max() > 0.05
    assert np.abs(blocks["E0"] - blocks["Ta"]).max() > 0.05
