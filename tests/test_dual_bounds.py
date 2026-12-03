"""The two Lagrange multipliers must be able to LEAVE their bounds.

Both duals are clamped to [lo, hi]. ButtonRateFloor starts exactly on `lo`. With
the clamp inside the differentiated loss, torch 2.14 (Amarel) gives a zero
gradient at the boundary, where 2.11 (the laptop) gave 1. So the spell ceiling
never engaged in any Amarel PPO run: btn_alpha_max sat at e^-4 for all 5,073
updates of the real-game run while the excess was positive in 5,065 of them.
These pass on every torch version only if the gradient is taken on the raw
multiplier and the bounds are applied after the step.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from sokubot.rl.grpo import ButtonRateFloor, EntropyFloor, GRPOConfig

FLOOR = float(torch.tensor(-4.0).exp())          # float32, as the dual stores it


def test_button_dual_rises_off_its_lower_bound():
    f = ButtonRateFloor(np.full(10, 0.01, np.float32), "cpu", min_log_alpha=-4.0)
    assert float(f.alpha.max()) == FLOOR
    rates = torch.full((10,), 0.01)
    rates[9] = 0.10                                # spell, 10x its ceiling
    f.update(rates)
    assert float(f.alpha[9]) > FLOOR
    # A button inside its ceiling is not charged, so its dual does not move.
    assert float(f.alpha[0]) == FLOOR


def test_button_dual_stays_on_its_upper_bound_while_violated():
    f = ButtonRateFloor(np.full(10, 0.01, np.float32), "cpu", max_log_alpha=2.0)
    for _ in range(200):
        f.update(torch.full((10,), 0.10))
    assert torch.allclose(f.alpha, torch.full((10,), math.exp(2.0)))


def test_entropy_dual_falls_off_its_upper_bound():
    cfg = GRPOConfig()
    e = EntropyFloor(cfg, "cpu")
    with torch.no_grad():
        e.log_alpha.fill_(cfg.max_log_alpha)
    e.set_floor_from(10.0)
    before = float(e.alpha)
    e.update(entropy=20.0)                         # well over the floor
    assert float(e.alpha) < before


def test_entropy_dual_rises_off_its_lower_bound():
    cfg = GRPOConfig()
    e = EntropyFloor(cfg, "cpu")
    with torch.no_grad():
        e.log_alpha.fill_(cfg.entropy_min_log_alpha)
    e.set_floor_from(10.0)
    before = float(e.alpha)
    e.update(entropy=1.0)                          # well under the floor
    assert float(e.alpha) > before
