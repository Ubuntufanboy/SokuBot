"""The ranged terms of the state reward (state_reward: ranged_taken, ranged_block, ranged_events)
and the per-segment counts the vs-COM learner logs (real_ppo.segment_stats)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sokubot.data.state import CH, STATE_CHANNELS
from sokubot.rl.real_ppo import segment_stats
from sokubot.rl.state_reward import StateRewardConfig, compute_rewards

C = len(STATE_CHANNELS)
TICKS = 5
CFG = StateRewardConfig(ranged_taken=-0.5, ranged_block=0.01)


def step(sep=(0.5, 0.5), hp=(1.0, 0.9), guard=(0.0, 0.0), me=0, vertical=False):
    """One transition, `me` the agent: the opponent `sep` stage widths away at each end (along y
    if `vertical`), my health and my guard flag at each end. -> states [1, 2, 2, C]."""
    s = np.zeros((1, 2, 2, C), np.float32)
    s[0, :, :, CH["hp"]] = 1.0
    for t in range(2):
        ch = CH["dy"] if vertical else CH["dx"]
        s[0, t, me, ch], s[0, t, 1 - me, ch] = sep[t], -sep[t]
        s[0, t, me, CH["hp"]] = hp[t]
        s[0, t, me, CH["guarding"]] = guard[t]
    return torch.from_numpy(s)


def terms(states, cfg=CFG, me=0):
    joint = torch.zeros(1, 1, TICKS, 20)
    total, _, t = compute_rewards(states, joint, torch.full((1,), me, dtype=torch.long), cfg)
    return float(total[0, 0]), {k: float(v[0, 0]) for k, v in t.items()}


def test_a_hit_from_range_costs_half_again():
    total, t = terms(step())
    assert t["taken"] == pytest.approx(-0.1) and t["ranged"] == pytest.approx(-0.05)
    assert total == pytest.approx(-0.15)


def test_a_hit_up_close_or_while_they_dash_in_is_not_ranged():
    assert terms(step(sep=(0.1, 0.1)))[1]["ranged"] == 0.0
    assert terms(step(sep=(0.5, 0.1)))[1]["ranged"] == 0.0           # closed in during the step
    assert terms(step(sep=(0.1, 0.5)))[1]["ranged"] == 0.0           # hit, then knocked away


def test_far_is_two_dimensional():
    assert terms(step(vertical=True))[1]["ranged"] == pytest.approx(-0.05)


def test_a_block_from_range_is_paid_once_per_onset():
    hp = (1.0, 1.0)
    assert terms(step(hp=hp, guard=(0.0, 1.0)))[1]["rblock"] == pytest.approx(0.01)
    assert terms(step(hp=hp, guard=(1.0, 1.0)))[1]["rblock"] == 0.0  # held through a stream
    assert terms(step(sep=(0.1, 0.1), hp=hp, guard=(0.0, 1.0)))[1]["rblock"] == 0.0


def test_either_chair_reads_the_same():
    for kw in ({}, {"hp": (1.0, 1.0), "guard": (0.0, 1.0)}):
        assert terms(step(me=0, **kw), me=0) == terms(step(me=1, **kw), me=1)


def test_zero_weights_leave_the_reward_as_it_was():
    g = np.random.default_rng(0)
    s = torch.from_numpy(g.random((4, 9, 2, C)).astype(np.float32))
    s[..., CH["hp"]] = torch.from_numpy(1.0 - np.cumsum(g.random((4, 9, 2)) * 0.03, 1)
                                        ).float()
    s[..., CH["guarding"]] = (s[..., CH["guarding"]] > 0.6).float()
    joint = torch.zeros(4, 8, TICKS, 20)
    side = torch.tensor([0, 1, 0, 1])
    base, _, t0 = compute_rewards(s, joint, side, StateRewardConfig())
    assert t0["ranged"].abs().sum() == 0 and t0["rblock"].abs().sum() == 0
    paid, _, t1 = compute_rewards(s, joint, side, CFG)
    assert t1["ranged"].abs().sum() > 0 and t1["rblock"].abs().sum() > 0   # the data has both
    assert torch.allclose(paid - base, t1["ranged"] + t1["rblock"], atol=1e-6)


def test_segment_stats_count_the_events_whatever_the_weights():
    steps = torch.cat([step(), step(sep=(0.1, 0.1)), step(hp=(1.0, 1.0), guard=(0.0, 1.0))])
    st = segment_stats(steps[:, 0].numpy(), steps[:, 1].numpy(), StateRewardConfig())
    assert st["lost"] == pytest.approx(0.2)                 # 0.1 at range + 0.1 up close
    assert st["ranged_lost"] == pytest.approx(0.1) and st["ranged_blocks"] == 1.0
    assert st["far_steps"] == 2.0                            # the hit at range and the block
