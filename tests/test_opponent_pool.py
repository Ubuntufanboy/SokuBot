"""The self-play opponent pool: snapshot thinning, prioritised sampling, and the bookkeeping. No game."""
from collections import Counter
from pathlib import Path

import pytest
import torch

pytest.importorskip("numpy")
from scripts.vscom_actor import Opponent, OpponentPool  # noqa: E402


def snaps(tmp_path, n):
    ps = []
    for v in range(1, n + 1):
        p = tmp_path / f"policy_v{v:06d}.pt"
        p.write_bytes(b"x")
        ps.append(p)
    return ps


def test_pick_snapshots_keeps_the_newest_and_spreads_the_rest(tmp_path):
    ps = snaps(tmp_path, 30)
    kept = OpponentPool.pick_snapshots(ps, 8)
    assert len(kept) == 8 and kept[-3:] == ps[-3:] and kept[0] == ps[0]
    assert kept == sorted(kept)
    assert OpponentPool.pick_snapshots(ps[:5], 8) == ps[:5]


def test_entries_include_fixed_and_snapshots_with_the_decoder(tmp_path):
    snaps(tmp_path, 3)
    champ = Opponent("/m/ppos0.pt|16|else:0.3:0.6")
    pool = OpponentPool(tmp_path, [(champ, 1.0, "")], self_temp_rule="else:0.3:0.6", refresh_s=0)
    labels = [lab for lab, _, _ in pool.entries()]
    assert labels == ["ppos0", "self_v000001", "self_v000002", "self_v000003"]
    ents = pool.entries()
    assert ents[-1][2] == 2.0 and ents[1][2] == 1.0                      # the newest counts double
    assert ents[-1][1].temp_rule == "else:0.3:0.6" and ents[-1][1].char == 16


def test_pick_favours_the_opponent_the_learner_loses_to(tmp_path):
    a, b = Opponent("/m/easy.pt|16"), Opponent("/m/hard.pt|16")
    pool = OpponentPool(tmp_path, [(a, 1.0, ""), (b, 1.0, "")], snapshots=False)
    for _ in range(200):
        pool.record("easy", True)
        pool.record("hard", False)
    gen = torch.Generator().manual_seed(0)
    c = Counter(pool.pick(gen)[0] for _ in range(2000))
    assert c["hard"] > 6 * c["easy"]          # weights ~ (0.1 + 0.97) vs (0.1 + 0.03)
    assert c["easy"] > 0                      # never zero: the floor keeps old opponents in play


def test_prior_keeps_fresh_entries_even_and_summary_reports(tmp_path):
    a, b = Opponent("/m/a.pt|16"), Opponent("/m/b.pt|16")
    pool = OpponentPool(tmp_path, [(a, 1.0, ""), (b, 1.0, "")], snapshots=False)
    gen = torch.Generator().manual_seed(1)
    c = Counter(pool.pick(gen)[0] for _ in range(2000))
    assert abs(c["a"] - c["b"]) < 250
    pool.record("a", True)
    pool.record("a", False)
    assert pool.summary() == "a=0.50/2"
