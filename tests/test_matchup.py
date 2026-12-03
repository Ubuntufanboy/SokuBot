"""The vs-COM policy's matchup + card-hand inputs: parsing, encoding, and a start with no effect."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from sokubot.data.state import HAND, HAND_COLUMNS, MAX_HAND, RowParser
from sokubot.env.vscom import Tick
from sokubot.rl.matchup import (CARD_BINS, GAUGE_FULL, N_CHARS, N_EXTRA, PLAYER_DIM, card_bin,
                                matchup_features)
from sokubot.rl.extra import DEFAULT
from sokubot.rl.real_ppo import Window
from sokubot.rl.state_arena import StateObs
from test_real_ppo import TICKS, LoopingFakeGame, make_init, row, run_actor
from test_state_loader import HEADER, SLOTS, _row

HAND_HEADER = [f"p{i}_{c}" for i in (1, 2) for c in HAND_COLUMNS]


def hand_row(gauge=0, count=0, slots=5, cards=()) -> list[int]:
    """One player's raw hand columns. `cards` is [(id, cost), ...], card 0 first."""
    out = [gauge, count, slots, len(cards)]
    for k in range(MAX_HAND):
        out += list(cards[k]) if k < len(cards) else [0, 0]
    return out


def raw(p1, p2) -> np.ndarray:
    return np.array([p1, p2], np.float32)


def test_the_parser_reads_the_hand_when_the_columns_exist_and_not_otherwise():
    r = _row(p1_x="123")
    old = ",".join(r[c] for c in HEADER)
    p_old = RowParser(",".join(HEADER))
    assert p_old.hand_idx is None and p_old.parse_full(old)[2] is None
    h1, h2 = hand_row(250, 3, 5, [(207, 2), (105, 1), (12, 0)]), hand_row(0, 1, 4, [(201, 1)])
    new = old + "," + ",".join(str(v) for v in h1 + h2)
    state, proj, hand = RowParser(",".join(HEADER + HAND_HEADER)).parse_full(new)
    assert hand.shape == (2, len(HAND_COLUMNS))
    assert hand[0, HAND["hand0_id"]] == 207 and hand[0, HAND["hand0_cost"]] == 2
    assert hand[1, HAND["card_count"]] == 1 and hand[1, HAND["hand1_id"]] == 0
    s_old, p_o = p_old.parse(old)
    assert np.array_equal(state, s_old) and np.array_equal(proj, p_o)   # state untouched


def test_card_bins_separate_system_skill_and_spell():
    b = card_bin(np.array([0, 20, 100, 119, 200, 239, 21, 999]))
    assert list(b[:6]) == [0, 20, 21, 40, 41, 80]
    assert b[6] == b[7] == CARD_BINS - 1


def test_features_are_ego_ordered_and_encode_the_card_the_button_uses():
    me = hand_row(GAUGE_FULL / 2, 3, 5, [(207, 2), (105, 1), (12, 0)])
    them = hand_row(0, 1, 4, [(213, 4)])
    h = raw(me, them)[None]                                    # one step
    x = matchup_features(h, (16, 7), side=0)
    assert x.shape == (1, N_EXTRA)
    mine, theirs, who = x[0, :PLAYER_DIM], x[0, PLAYER_DIM:2 * PLAYER_DIM], x[0, 2 * PLAYER_DIM:]
    assert mine[0] == pytest.approx(0.5) and mine[1] == pytest.approx(0.6)
    # slot 0: present, cost 2/5, a spell
    assert list(mine[3:8]) == pytest.approx([1, 0.4, 0, 0, 1])
    castable = mine[3 + MAX_HAND * 5]
    assert castable == 1.0                                     # 3 cards >= cost 2
    assert theirs[3 + MAX_HAND * 5] == 0.0                     # 1 card < cost 4
    active = mine[4 + MAX_HAND * 5:]
    assert active.sum() == 1 and active[card_bin(np.array([207]))[0]] == 1
    assert who[16] == 1 and who[N_CHARS + 7] == 1 and who.sum() == 2
    # The other chair sees the same match the other way round.
    y = matchup_features(h, (16, 7), side=1)[0]
    assert np.array_equal(y[:PLAYER_DIM], theirs) and np.array_equal(y[PLAYER_DIM:2 * PLAYER_DIM],
                                                                      mine)
    assert y[2 * PLAYER_DIM + 7] == 1 and y[2 * PLAYER_DIM + N_CHARS + 16] == 1


def test_an_empty_hand_encodes_no_cards():
    x = matchup_features(raw(hand_row(), hand_row())[None], (-1, -1))
    for b in (0, PLAYER_DIM):                                  # only slots/5 is set
        assert x[0, b + 3:b + PLAYER_DIM].sum() == 0.0 and x[0, b + 2] == 1.0
    assert x[0, 2 * PLAYER_DIM:].sum() == 0.0                  # unknown characters
    with pytest.raises(ValueError):
        matchup_features(None, (16, 7))


def tick(hand, chars=(16, 7), x=100.0) -> Tick:
    from sokubot.data.state import STATE_CHANNELS
    st = np.zeros((2, len(STATE_CHANNELS)), np.float32)
    st[0, 0] = x
    return Tick(2, 0, (0, 0), np.zeros((2, TICKS), np.uint16), st,
                np.zeros((2, SLOTS, 7), np.float32), (10000, 10000), chars, hand)


def test_a_window_pads_hands_like_states_and_refuses_a_game_without_them():
    w = Window(4, SLOTS, spec=DEFAULT)
    w.push(tick(raw(hand_row(count=1), hand_row())))
    w.push(tick(raw(hand_row(count=2), hand_row())))
    f = w.features()
    assert f.shape == (4, N_EXTRA)
    assert list(f[:, 1]) == pytest.approx([0.2, 0.2, 0.2, 0.4])  # count/5, oldest repeated
    with pytest.raises(ValueError):
        Window(4, SLOTS, spec=DEFAULT).push(tick(None))
    Window(4, SLOTS).push(tick(None))                          # a policy without the block


def test_widening_leaves_the_policy_exactly_as_it_was():
    from scripts.widen_policy import widen
    from sokubot.rl.policy import SokuPolicy
    torch.manual_seed(0)
    obs = StateObs(np.zeros(33, np.float32), np.ones(33, np.float32),
                   np.zeros(7, np.float32), np.ones(7, np.float32), SLOTS)
    pol = SokuPolicy(obs.dim, 4, TICKS).eval()
    wide, wobs = widen(pol, obs, DEFAULT)
    assert wobs.dim == obs.dim + N_EXTRA
    s = torch.randn(6, 4, 2, 33)
    p = torch.randn(6, 4, 2, SLOTS, 7)
    side = torch.tensor([0, 1, 0, 1, 0, 1])
    extra = torch.randn(6, 4, N_EXTRA) * 3                     # anything at all
    a = pol.logits(obs(s, p, side), side)
    b = wide.logits(wobs(s, p, side, extra), side)
    # Equal up to float rounding: the zero columns change nothing, but a wider matmul may sum in a
    # different order.
    for u, v in zip(a, b):
        assert (u - v).abs().max() < 1e-5
    with pytest.raises(ValueError):
        wobs(s, p, side)                                       # the block is required


class HandFakeGame(LoopingFakeGame):
    """The looping fake with the hand columns, the count cycling as if cards were drawn."""

    header = HEADER + HAND_HEADER

    def row(self, hp1: int, hp2: int, x: float) -> str:
        n = int(x) % 5
        h1 = hand_row(100 * n, n, 5, [(207, 2)] * n)
        return row(hp1, hp2, x) + "," + ",".join(str(v) for v in h1 + hand_row(0, 1, 4, [(201, 1)]))


def test_learner_and_actor_train_a_widened_policy_on_the_hand(tmp_path):
    from scripts.train_vscom_ppo import main as learner
    from scripts.widen_policy import main as widen_main
    from sokubot.rl.policy_io import load_agent
    init, rates = make_init(tmp_path)
    wide = tmp_path / "init-hand.pt"
    assert widen_main(["--init", str(init), "--out", str(wide)]) == 0
    run = tmp_path / "run"
    weights = ",".join(["0"] * 7 + ["1"] + ["0"] * 12)
    client, stats, ths = run_actor(run, game=HandFakeGame)
    assert learner(["--run-dir", str(run), "--init", str(wide), "--button-rates", str(rates),
                    "--batch", "32", "--segment", "8", "--device", "cpu", "--ckpt-every", "1",
                    "--snapshot-minutes", "0", "--done-linger", "7", "--budget", "64",
                    "--p2-char-weights", weights]) == 0
    assert client.meta["obs_extra"] == N_EXTRA and client.meta["p2_char_weights"] == weights
    assert stats["failures"] == 0 and stats["decisions"] >= 64
    snap = sorted(run.glob("policy_v*.pt"))[-1]
    pol, obs, *_ = load_agent(snap)
    assert obs.n_extra == N_EXTRA
    w = pol.state_dict()["trunk.0.weight"].view(pol.trunk[0].out_features, pol.history, -1)
    assert w[:, :, -N_EXTRA:].abs().sum() > 0               # it trained on the new inputs
    json.loads((run / "config.json").read_text())
    client.stop.wait(60)


def test_an_actor_builds_a_real_launch_from_the_learners_meta(tmp_path, monkeypatch):
    """`vscom_play.game_for` with the ACTOR's namespace -- the path the fake-game tests skip, and
    where actors died on a field (`capture`) only vscom_play's own flags set."""
    from scripts import vscom_actor, vscom_play
    monkeypatch.setattr(vscom_play, "prepare_game", lambda k, a: tmp_path / f"game{k}")
    monkeypatch.setattr(vscom_play, "free_display", lambda seed: 7)
    a = vscom_actor.parse_args(["--run-dir", str(tmp_path), "--work", str(tmp_path / "w"),
                                "--local", str(tmp_path / "l")])
    weights = ",".join(["1"] * 20)
    vscom_actor.configure(a, {"level": 3, "p2_char": -1, "p2_char_weights": weights,
                              "p1_deck_cards": vscom_play.CIRNO_DECK})
    g = vscom_play.game_for(0, a, tmp_path / "replays")
    assert g.env["SFE_P2_CHAR_WEIGHTS"] == weights
    assert g.env["SFE_P1_DECK_CARDS"] == vscom_play.CIRNO_DECK
    assert g.env["SFE_P2_CHAR"] == "-1" and g.env["SFE_COM_LEVEL"] == "3"
    assert "SFE_AGENT_CAPTURE" not in g.env


def test_the_batched_torch_features_are_the_numpy_ones():
    from sokubot.rl.matchup import matchup_features_torch
    rng = np.random.default_rng(0)
    N = 300
    hand = np.zeros((N, 2, len(HAND_COLUMNS)), np.float32)
    for i in range(N):
        for p in (0, 1):
            k = int(rng.integers(0, MAX_HAND + 1))
            ids = rng.choice([0, 12, 13, 21, 105, 111, 119, 120, 203, 213, 239, 250, 999], size=k)
            hand[i, p] = hand_row(int(rng.integers(0, 700)), int(rng.integers(0, 6)),
                                  int(rng.integers(4, 6)),
                                  [(int(c), int(rng.integers(0, 6))) for c in ids])
    chars = rng.integers(-1, N_CHARS, size=(N, 2))
    side = rng.integers(0, 2, size=N)
    want = np.stack([matchup_features(hand[i:i + 1], tuple(chars[i]), int(side[i]))[0]
                     for i in range(N)])
    got = matchup_features_torch(torch.from_numpy(hand), torch.from_numpy(chars),
                                 torch.from_numpy(side)).numpy()
    assert got.shape == want.shape and np.allclose(got, want, atol=1e-6)


def test_ablate_touches_only_the_named_inputs():
    import numpy as np
    import pytest
    from sokubot.rl import matchup
    from sokubot.rl.extra import ABLATIONS, ablate
    pd, nc = matchup.PLAYER_DIM, matchup.N_CHARS
    x = np.ones((3, matchup.N_EXTRA + 38), np.float32)           # + a threat block that must never change
    me, them = slice(0, pd), slice(pd, 2 * pd)
    for mode in ABLATIONS:
        y = ablate(x, mode, wrong_char=4)
        assert y.shape == x.shape and (x == 1).all()              # a copy
        assert (y[:, matchup.N_EXTRA:] == 1).all()                # threat columns untouched
    assert (ablate(x, "hands")[:, :2 * pd] == 0).all() and (ablate(x, "hands")[:, 2 * pd:] == 1).all()
    assert (ablate(x, "myhand")[:, me] == 0).all() and (ablate(x, "myhand")[:, them] == 1).all()
    assert (ablate(x, "ophand")[:, them] == 0).all() and (ablate(x, "ophand")[:, me] == 1).all()
    assert (ablate(x, "chars")[:, 2 * pd:2 * pd + 2 * nc] == 0).all()
    o = ablate(x, "oppchar", wrong_char=4)[:, 2 * pd:2 * pd + 2 * nc]
    assert (o[:, :nc] == 1).all() and o[:, nc:].sum(1).tolist() == [1, 1, 1] and (o[:, nc + 4] == 1).all()
    with pytest.raises(ValueError):
        ablate(x, "nonsense")
    with pytest.raises(ValueError):
        ablate(x, "oppchar")
