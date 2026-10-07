"""The coupled-sampling probe (SokuPolicy.forward(coupled=True)) and the turtle agent (vscom).

Coupled sampling must change ONLY the dependence between a chunk's ticks: every tick's marginal
stays the policy's own, so an evaluation with and without it differs in flicker and nothing else.
"""
from __future__ import annotations

import numpy as np
import torch

from sokubot.data.soku import BUTTONS
from sokubot.data.state import CH, STATE_CHANNELS
from sokubot.env.vscom import Tick, TurtleAgent, words_to_buttons
from sokubot.rl.policy import FREE_BUTTONS, IDX_LEFT, IDX_RIGHT, SokuPolicy

TICKS = 5


def policy(seed=0):
    torch.manual_seed(seed)
    pol = SokuPolicy(latent_dim=16, history=2, ticks=TICKS, width=32, depth=2)
    with torch.no_grad():                      # spread the logits so the marginals are not ~0.5
        pol.head.weight.mul_(20.0)
    return pol


def draws(pol, z, n, coupled):
    side = torch.zeros(n, dtype=torch.long)
    with torch.no_grad():
        return pol(z.expand(n, -1, -1), side, sample=True, coupled=coupled).actions


def test_coupled_sampling_keeps_every_ticks_marginal():
    pol, n = policy(), 40000
    z = torch.randn(1, 2, 16)
    a_ind, a_cpl = draws(pol, z, n, False), draws(pol, z, n, True)
    for idx in (IDX_LEFT, IDX_RIGHT) + FREE_BUTTONS:
        m_ind, m_cpl = a_ind[..., idx].mean(0), a_cpl[..., idx].mean(0)       # [ticks]
        assert torch.allclose(m_ind, m_cpl, atol=0.015), (idx, m_ind, m_cpl)
    # and the marginals are the policy's probabilities, not just equal to each other
    d_lr, _, d_btn = pol.distributions(z, torch.zeros(1, dtype=torch.long))
    assert torch.allclose(a_cpl[..., IDX_LEFT].mean(0), d_lr.probs[0, :, 1], atol=0.015)
    assert torch.allclose(a_cpl[..., FREE_BUTTONS[0]].mean(0), d_btn.probs[0, :, 0], atol=0.015)


def test_coupled_ticks_do_not_flicker_when_the_policy_is_the_same_on_every_tick():
    pol, n = policy(), 5000
    with torch.no_grad():                      # one per-tick distribution, repeated over the chunk
        pol.head.weight.zero_()
        per_tick = torch.randn(pol.head.bias.numel() // TICKS)
        pol.head.bias.copy_(per_tick.repeat(TICKS))
    z = torch.randn(1, 2, 16)
    a_cpl, a_ind = draws(pol, z, n, True), draws(pol, z, n, False)
    assert (a_cpl == a_cpl[:, :1]).all()                                  # every tick the same
    assert not (a_ind == a_ind[:, :1]).all(1).all(1).all()                 # independent ones flicker


def test_the_turtle_holds_away_from_wherever_the_opponent_is():
    for dx, away in ((0.4, "left"), (-0.4, "right")):
        s = np.zeros((2, len(STATE_CHANNELS)), np.float32)
        s[0, CH["dx"]] = dx
        t = Tick(2, 1, (0, 0), np.zeros((2, TICKS), np.uint16), s, np.zeros((2, 8, 7)), (1, 1))
        for low in (False, True):
            b = words_to_buttons(TurtleAgent(TICKS, low=low).act(t))         # [ticks, 10]
            want = {away} | ({"down"} if low else set())
            for row in b:
                assert {BUTTONS[i] for i in np.nonzero(row)[0]} == want
