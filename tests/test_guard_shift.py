"""scripts/guard_shift.py builds the policy's observation exactly as BC training does (bc_obs)."""
from __future__ import annotations

import numpy as np
import torch

from scripts import guard_shift as gs
from scripts.train_bc_state import bc_obs
from sokubot.rl.extra import extra_dim
from sokubot.rl.policy import SokuPolicy
from sokubot.rl.state_arena import StateObs


def test_p_away_matches_bc_obs():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    spec = "matchup-v1"
    obs = StateObs(rng.normal(size=33).astype(np.float32), np.ones(33, np.float32) * 2,
                   np.zeros(7, np.float32), np.ones(7, np.float32), 8, n_extra=extra_dim(spec), spec=spec)
    pol = SokuPolicy(obs.dim, 8, 5)
    torch.nn.init.normal_(pol.head.weight, std=0.5)
    n = 60
    state = rng.normal(size=(n, 2, 33)).astype(np.float32)
    proj = rng.normal(size=(n, 2, 8, 7)).astype(np.float32)
    hand = rng.integers(0, 5, size=(n, 2, 14)).astype(np.float32)
    hand[:, :, 4::2] = rng.choice([1, 101, 201], size=(n, 2, 5))
    chars, side = (16, 7), 1
    r = np.array([50, 12])
    rows = np.maximum(r[:, None] - 5 * np.arange(7, -1, -1)[None, :], 0)
    got = gs.p_away([(pol, obs, 8)], state, proj, hand, chars, side, rows, np.array([True, False]))[0]
    for b in range(2):
        bank = {"S": torch.from_numpy(state[rows[b]]), "P": torch.from_numpy(proj[rows[b]]),
                "H": torch.from_numpy(hand[rows[b]]), "R0": torch.zeros(8, dtype=torch.long),
                "side": torch.full((8,), side), "chars": torch.tensor([chars] * 8)}
        z, sd = bc_obs(obs, bank, torch.tensor([7]), 8)
        lr, _, _ = pol.logits(z, sd)
        pr = torch.softmax(lr, -1)[0].detach().numpy()
        want = (pr[:, 1] if b == 0 else pr[:, 2]).mean()
        assert np.isclose(got[b], want, atol=1e-5)
