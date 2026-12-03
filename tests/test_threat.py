"""The bullet threat inputs (rl/threat.py) and the extra-block specs that carry them (rl/extra.py)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sokubot.data.state import CH, COUNT_SCALE, PROJ_FEATURES, STAGE_SPAN, STATE_CHANNELS, VEL_SCALE
from sokubot.env.vscom import Tick
from sokubot.rl import threat
from sokubot.rl.extra import DEFAULT, THREAT, extra_dim, extra_torch, extra_window, resolve
from sokubot.rl.matchup import N_EXTRA
from sokubot.rl.real_ppo import Window
from sokubot.rl.state_arena import StateObs

PF = {f: i for i, f in enumerate(PROJ_FEATURES)}
K = threat.SLOTS
SOON, MISSY, MISSR, HIT = 0, K, 2 * K, 3 * K
MAX_HIT, MAX_SOON, COUNTS, OVERFLOW = 4 * K, 4 * K + 1, 4 * K + 2, 4 * K + 5


def scene(bullets=(), me_v=(0.0, 0.0), me=0, n_hb=None):
    """One step: `me` at the origin with velocity me_v (px/tick); the opponent owns `bullets`,
    each (dx, dy, vx, vy) in px and px/tick relative to my POSITION, live. -> (S [1,2,C], P [1,2,K,F])."""
    S = np.zeros((1, 2, len(STATE_CHANNELS)), np.float32)
    P = np.zeros((1, 2, K, len(PROJ_FEATURES)), np.float32)
    S[0, me, CH["vx"]], S[0, me, CH["vy"]] = me_v[0] / VEL_SCALE, me_v[1] / VEL_SCALE
    S[0, 1 - me, CH["proj_hb"]] = (len(bullets) if n_hb is None else n_hb) / COUNT_SCALE
    for k, (dx, dy, vx, vy) in enumerate(bullets):
        P[0, 1 - me, k] = 0
        P[0, 1 - me, k, PF["present"]] = P[0, 1 - me, k, PF["hb"]] = 1
        P[0, 1 - me, k, PF["dx"]], P[0, 1 - me, k, PF["dy"]] = dx / STAGE_SPAN, dy / STAGE_SPAN
        P[0, 1 - me, k, PF["vx"]], P[0, 1 - me, k, PF["vy"]] = vx / VEL_SCALE, vy / VEL_SCALE
    return S, P


def feats(*a, side=0, **kw):
    S, P = scene(*a, me=side, **kw)
    return threat.threat_features(S, P, side)[0]


C = threat.CENTRE_Y


def test_a_level_bullet_arrives_when_distance_over_speed_says():
    f = feats([(190.0, C, -10.0, 0.0)])                     # 190 px away at 10 px/tick: 19 ticks
    assert f[SOON] == pytest.approx(math.exp(-19 / threat.TTI_SCALE), rel=1e-4)
    assert f[MISSY] == pytest.approx(0.0, abs=1e-4) and f[MISSR] == pytest.approx(0.0, abs=1e-4)
    assert f[HIT] == pytest.approx(f[SOON], rel=1e-4) and f[MAX_HIT] == f[HIT]
    assert list(f[COUNTS:COUNTS + 3]) == [0.0, 0.25, 0.25]  # within 20 and 40 ticks, not 10
    assert f[OVERFLOW] == 0.0


def test_moving_it_across_the_screen_changes_the_answer():
    near, far = feats([(100.0, C, -10.0, 0.0)]), feats([(800.0, C, -10.0, 0.0)])
    assert near[HIT] > 0.5 > 0.05 > far[HIT]


def test_a_bullet_flying_away_is_no_threat():
    f = feats([(190.0, C, +10.0, 0.0)])
    assert f[SOON] == f[HIT] == f[MISSR] == 0.0 and f[COUNTS:COUNTS + 3].sum() == 0.0


def test_rain_from_directly_above_counts():
    """The horizontal-only version scored this ~0 until it was already level with me."""
    f = feats([(0.0, C + 300.0, 0.0, -15.0)])               # 300 px above my centre, falling
    assert f[SOON] == pytest.approx(math.exp(-20 / threat.TTI_SCALE), rel=1e-4)
    assert f[HIT] == pytest.approx(f[SOON], rel=1e-4)


def test_a_diagonal_shot_and_a_near_miss():
    hit = feats([(200.0, C + 200.0, -10.0, -10.0)])         # straight at me, 20 ticks
    miss = feats([(200.0, C + 200.0, -10.0, 0.0)])          # level flight 200 px above
    assert hit[HIT] == pytest.approx(math.exp(-1), rel=1e-3)
    assert miss[MISSY] == pytest.approx(200.0 / threat.MISS_SCALE, rel=1e-4)
    assert miss[HIT] < 0.01 * hit[HIT]


def test_closing_is_relative_to_my_own_motion():
    """A still bullet I am running into is coming; one I run from at its own speed is not."""
    into = feats([(200.0, C, 0.0, 0.0)], me_v=(10.0, 0.0))
    away = feats([(200.0, C, 10.0, 0.0)], me_v=(10.0, 0.0))
    assert into[SOON] == pytest.approx(math.exp(-1), rel=1e-4)
    assert away[SOON] == 0.0


def test_a_bullet_on_me_now_is_the_most_urgent():
    f = feats([(20.0, C, 0.0, 0.0)])
    assert f[SOON] == 1.0 and f[HIT] > 0.9 and f[COUNTS] == 0.25


def test_dead_and_absent_slots_are_zero():
    S, P = scene([(100.0, C, -10.0, 0.0)])
    P[0, 1, 0, PF["hb"]] = 0                                # no live hitbox: cannot hurt
    assert np.all(threat.threat_features(S, P, 0)[0][:OVERFLOW] == 0)


def test_bullets_beyond_the_slots_are_counted():
    f = feats([(500.0, C, -1.0, 0.0)] * K, n_hb=12)
    assert f[OVERFLOW] == pytest.approx((12 - K) / 8)


def test_the_same_scene_from_either_chair_reads_the_same():
    b = [(190.0, C, -10.0, 0.0), (-300.0, C + 50, 12.0, 1.0), (40.0, C - 20, 0.0, 3.0)]
    assert np.allclose(feats(b, side=0), feats(b, side=1))


def test_only_the_opponents_objects_count():
    S, P = scene([(190.0, C, -10.0, 0.0)])
    P[0, 0] = P[0, 1]                                       # my own bullets: never a threat
    P[0, 1] = 0
    assert np.all(threat.threat_features(S, P, 0)[0] == 0)


def test_batched_rows_equal_one_at_a_time():
    rng = np.random.default_rng(0)
    S = rng.normal(size=(64, 2, len(STATE_CHANNELS))).astype(np.float32) * 0.3
    P = rng.normal(size=(64, 2, K, len(PROJ_FEATURES))).astype(np.float32) * 0.3
    side = rng.integers(0, 2, 64)
    batch = threat.threat_features_torch(torch.from_numpy(S), torch.from_numpy(P),
                                         torch.from_numpy(side)).numpy()
    assert np.isfinite(batch).all()
    for i in range(0, 64, 7):
        one = threat.threat_features(S[i:i + 1], P[i:i + 1], int(side[i]))
        assert np.allclose(one, batch[i:i + 1], atol=1e-6)


def test_specs_widths_and_refusals():
    assert extra_dim(DEFAULT) == N_EXTRA
    assert extra_dim(THREAT) == N_EXTRA + threat.N_THREAT
    assert resolve(None, N_EXTRA) == DEFAULT                 # every policy before 2026-10-07
    assert resolve(None, 0) is None
    with pytest.raises(ValueError):
        resolve(THREAT, N_EXTRA)                             # a checkpoint and its spec disagree
    with pytest.raises(ValueError):
        extra_dim("threat-v9")


def test_the_live_window_pads_threat_inputs_like_the_training_windows():
    """`Window` (the actors; PolicyAgent pads the same way) against the batched builder on windows
    padded by repeating the round's first decision -- `train_bc_state.window_index`'s rule."""
    from sokubot.data.state import HAND_COLUMNS
    rng = np.random.default_rng(1)
    H, T = 8, 3                                              # a round 3 decisions old
    S = (rng.normal(size=(T, 2, len(STATE_CHANNELS))) * 0.3).astype(np.float32)
    P = (rng.normal(size=(T, 2, K, len(PROJ_FEATURES))) * 0.3).astype(np.float32)
    P[..., PF["present"]] = P[..., PF["hb"]] = 1
    hand = np.zeros((T, 2, len(HAND_COLUMNS)), np.int16)
    hand[:, :, 1] = 1
    for side in (0, 1):
        w = Window(H, K, spec=THREAT)
        for t in range(T):
            w.push(Tick(2, 0, (0, 0), np.zeros((2, 5), np.uint16), S[t], P[t], (1, 1), (16, 7),
                        hand[t]))
        live = w.features(side)
        idx = [0] * (H - T) + list(range(T))
        want = extra_torch(THREAT, torch.from_numpy(hand[idx]), torch.tensor([[16, 7]] * H),
                           torch.full((H,), side), torch.from_numpy(S[idx]),
                           torch.from_numpy(P[idx])).numpy()
        assert live.shape == (H, extra_dim(THREAT))
        assert np.allclose(live, want, atol=1e-6)
        assert np.allclose(live, extra_window(THREAT, hand[idx], (16, 7), side, S[idx], P[idx]))


def test_widening_a_matchup_policy_to_threat_inputs_changes_nothing():
    from scripts.widen_policy import widen
    from sokubot.rl.policy import SokuPolicy
    torch.manual_seed(0)
    obs = StateObs(np.zeros(33, np.float32), np.ones(33, np.float32), np.zeros(7, np.float32),
                   np.ones(7, np.float32), K, n_extra=N_EXTRA)
    assert obs.spec == DEFAULT
    pol = SokuPolicy(obs.dim, 4, 5).eval()
    wide, wobs = widen(pol, obs, THREAT)
    assert wobs.spec == THREAT and wobs.dim == obs.dim + threat.N_THREAT
    s, p = torch.randn(6, 4, 2, 33), torch.randn(6, 4, 2, K, 7)
    side = torch.tensor([0, 1, 0, 1, 0, 1])
    x = torch.randn(6, 4, N_EXTRA)
    a = pol.logits(obs(s, p, side, x), side)
    b = wide.logits(wobs(s, p, side, torch.cat([x, torch.randn(6, 4, threat.N_THREAT) * 3], -1)),
                    side)
    for u, v in zip(a, b):
        assert (u - v).abs().max() < 1e-5
    with pytest.raises(ValueError):
        widen(wide, wobs, DEFAULT)                           # never narrower
