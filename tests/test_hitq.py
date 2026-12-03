"""HitQ: labels, pairing and the loss masks -- the places a value net goes quietly wrong."""

import numpy as np
import pytest
import torch

from sokubot.data.state import CH, STATE_CHANNELS
from sokubot.planning import hitq as hq
from sokubot.planning import hitq_data as hd

C = len(STATE_CHANNELS)


def mk(n, hp1=None, hp2=None, guard2=None):
    S = np.zeros((n, 2, C), np.float32)
    S[:, :, CH["hp"]] = 1.0
    if hp1 is not None:
        S[:, 0, CH["hp"]] = hp1
    if hp2 is not None:
        S[:, 1, CH["hp"]] = hp2
    if guard2 is not None:
        S[:, 1, CH["guarding"]] = guard2
    return S


def staircase(n, drops):
    """hp trace for one player: fall by `amt` at each (row, amt)."""
    hp = np.ones(n, np.float32)
    for r, amt in drops:
        hp[r:] -= amt
    return hp


def test_events_opening_vs_combo_and_refractory():
    n = 60
    # hit at 10, continuation at 13 (inside the refractory), a new opening at 30
    hp2 = staircase(n, [(10, .05), (13, .03), (30, .05)])
    S = mk(n, hp2=hp2)
    seg = np.zeros(n, np.int32)
    ev = hd.events(S, seg)
    assert list(np.where(ev[:, 1])[0]) == [10, 30]
    assert not ev[:, 0].any()


def test_blocked_chip_is_not_a_hit_and_does_not_open_a_refractory():
    n = 40
    hp2 = staircase(n, [(10, .01), (14, .05)])
    guard = np.zeros(n); guard[10] = 1                # the row-10 drop is a block (chip)
    S = mk(n, hp2=hp2, guard2=guard)
    ev = hd.events(S, np.zeros(n, np.int32))
    assert list(np.where(ev[:, 1])[0]) == [14]        # the real hit 4 rows later still opens


def test_events_never_cross_a_round_boundary():
    n = 40
    hp2 = staircase(n, [(19, .05)])
    hp2[20:] = 1.0                                    # new round refills the bar
    hp2[20:] -= np.where(np.arange(20, n) >= 22, .05, 0)
    seg = np.where(np.arange(n) < 20, 0, 1).astype(np.int32)
    ev = hd.events(mk(n, hp2=hp2), seg)
    assert list(np.where(ev[:, 1])[0]) == [19, 22]    # 22 is within 8 rows of 19 but a new round


def test_segment_cuts_ko_animation_and_splits_on_refill():
    n = 50
    hp2 = np.ones(n, np.float32); hp2[15:] = 0.0      # KO at row 15, animation until the refill
    hp2[40:] = 1.0                                    # next round
    S = mk(n, hp2=hp2)
    seg = hd.segment(S, np.zeros(n, np.int32), np.ones(n, bool))
    assert (seg[:16] == seg[0]).all() and seg[0] >= 0   # includes the KO row (it carries the KO hit)
    assert (seg[16:40] == -1).all()                     # the KO animation is not fighting
    assert (seg[40:] >= 0).all() and seg[40] != seg[0]


def test_segment_splits_on_replay_change_and_invalid_rows():
    S = mk(30)
    E = np.repeat([0, 1], 15).astype(np.int32)
    ok = np.ones(30, bool); ok[5] = False
    seg = hd.segment(S, E, ok)
    assert seg[5] == -1 and seg[4] != seg[6] and seg[14] != seg[15]


def test_bank_pairing_matches_tick_pairing():
    """The sim bank's chunk i is ticks 5i..5i+4; the BC / value-net chunk is ticks 5i+1..5i+5."""
    rng = np.random.default_rng(0)
    T = 5 * 12 + 1
    btn = (rng.random((T, 20)) < .3).astype(np.uint8)
    n = 11
    A = np.stack([btn[5 * i:5 * i + 5] for i in range(n + 1)])      # sim-bank layout
    E = np.zeros(n + 1, np.int32)
    bc, ok = hd.chunks_from_bank(A, E)
    want = hd._chunks_from_ticks(btn, n)
    assert ok[:n].all() and not ok[-1]
    assert (bc[:n] == want).all()


def test_bank_pairing_drops_the_last_row_of_each_replay():
    A = np.zeros((6, 5, 20), np.uint8)
    E = np.array([0, 0, 0, 1, 1, 1], np.int32)
    _, ok = hd.chunks_from_bank(A, E)
    assert list(ok) == [True, True, False, True, True, False]


def test_next_event_steps_and_seat_labels():
    n = 300
    ev = np.zeros((n, 2), bool)
    ev[20, 1] = True        # I (seat 0) land on player 1 at row 20
    ev[50, 0] = True        # player 1 lands on me at row 50
    seg = np.zeros(n, np.int32)
    k, rem = hd.next_event_steps(ev, seg)
    assert k[5, 1] == 15 and k[5, 0] == 45 and k[20, 1] == hd.BIG   # strictly after the row
    lab0 = hd.seat_labels(k, rem, 0)
    lab1 = hd.seat_labels(k, rem, 1)
    assert lab0["outcome"][5] == 0 and lab0["t_ev"][5] == 15 and lab0["survived"][5] == 14
    assert lab1["outcome"][5] == 1                                   # the seats are mirror images
    assert lab0["outcome"][30] == 1                                  # next event is theirs at 50
    assert lab0["outcome"][60] == 2                                  # nothing for 100+ rows: neither
    assert lab0["outcome"][n - 20] == -1                             # round ends first: censored
    assert lab0["survived"][n - 20] == 19


def test_simultaneous_hits_are_censored_not_assigned():
    ev = np.zeros((50, 2), bool); ev[10, 0] = ev[10, 1] = True
    k, rem = hd.next_event_steps(ev, np.zeros(50, np.int32))
    lab = hd.seat_labels(k, rem, 0)
    assert lab["outcome"][0] == -1 and lab["survived"][0] == 9


def test_outcome_probs_is_a_distribution():
    torch.manual_seed(0)
    hz, tail = torch.randn(7, 12, 3), torch.randn(7, 3)
    p = hq.outcome_probs(hz, tail)
    assert torch.allclose(p.sum(1), torch.ones(7), atol=1e-5) and (p >= 0).all()


def test_loss_masks_event_inside_chunk_and_tail():
    K = 4
    hz = torch.zeros(3, K, 3)
    tail = torch.zeros(3, 3)
    # A: I land at step 2 (in chunk); B: nothing for the whole cap (neither); C: censored at step 2
    outcome = torch.tensor([0, 2, -1])
    t_ev = torch.tensor([2, hd.CAP, 0])
    surv = torch.tensor([1, hd.CAP, 2])
    haz, tl, tm = hq.nll_terms(hz, tail, outcome, t_ev, surv)
    ln3 = float(np.log(3))
    assert haz[0].item() == pytest.approx(2 * ln3, abs=1e-5)         # step 1 'nothing', step 2 'I hit'
    assert haz[1].item() == pytest.approx(K * ln3, abs=1e-5)         # all K steps 'nothing'
    assert haz[2].item() == pytest.approx(2 * ln3, abs=1e-5)         # two known steps, then unknown
    assert list(tm.numpy()) == [False, True, False]                  # tail only where it is known
    assert tl[1].item() == pytest.approx(ln3, abs=1e-5) and tl[0] == 0 and tl[2] == 0


def test_tail_covers_events_beyond_the_chunk():
    K = 4
    hz, tail = torch.zeros(1, K, 3), torch.zeros(1, 3)
    haz, tl, tm = hq.nll_terms(hz, tail, torch.tensor([1]), torch.tensor([30]), torch.tensor([29]))
    assert bool(tm[0]) and haz[0].item() == pytest.approx(K * np.log(3), abs=1e-5)


def _game(n=400, seed=0):
    rng = np.random.default_rng(seed)
    S = rng.normal(size=(n, 2, C)).astype(np.float32) * .1
    S[:, :, CH["hp"]] = 1.0
    S[250:, 1, CH["hp"]] -= .05
    P = np.zeros((n, 2, hd.N_SLOTS, 7), np.float32)
    B = (rng.random((n, 2, hd.SKIP, hd.BUT)) < .2).astype(np.uint8)
    g = hd.Game(S=S, P=P, B=B, E=np.zeros(n, np.int32), seg=np.zeros(n, np.int32), names=["x"])
    return g


def test_features_mirror_the_seat_and_never_leak_the_current_chunk():
    g = _game()
    c = hq.Corpus(g)
    rows = np.arange(100, 110)[None, :]
    x0 = hq.build_x(g, rows, np.array([0]), c.sstart)
    x1 = hq.build_x(g, rows, np.array([1]), c.sstart)
    assert x0.shape == (1, 10, c.d_in)
    nS = 2 * C
    # seat 1 sees the players swapped
    assert np.allclose(x0[0, :, :C], np.clip(g.S[100:110, 0], -5, 5))
    assert np.allclose(x1[0, :, :C], np.clip(g.S[100:110, 1], -5, 5))
    # the own-chunk input of row t is chunk t-1, never chunk t
    own0 = x0[0, :, -hq.A_DIM:].reshape(10, hd.SKIP, hd.BUT)
    assert (own0 == g.B[99:109, 0]).all()
    # and the candidate chunk for row t starts at chunk t
    a = hq.build_actions(g, np.array([100]), np.array([1]), c.send, 3)
    assert (a[0, 0] == g.B[100, 1].reshape(-1)).all() and (a[0, 2] == g.B[102, 1].reshape(-1)).all()


def test_features_do_not_read_across_a_round_start():
    g = _game()
    g.seg[:200] = 0; g.seg[200:] = 1
    c = hq.Corpus(g)
    x = hq.build_x(g, np.array([[200]]), np.array([0]), c.sstart)
    assert (x[0, 0, -hq.A_DIM:] == 0).all()          # row 199's chunk belongs to the previous round


def test_candidates_past_the_round_end_are_zero():
    g = _game()
    c = hq.Corpus(g)
    a = hq.build_actions(g, np.array([398]), np.array([0]), c.send, 4)
    assert (a[0, 2:] == 0).all() and (a[0, :2] != 0).any()


def test_action_blind_twin_ignores_the_chunk():
    torch.manual_seed(0)
    m = hq.HitQ(30, 16, 8, 3, use_actions=False).eval()
    H = torch.randn(4, 16)
    a1, a2 = torch.rand(4, 3, hq.A_DIM), torch.rand(4, 3, hq.A_DIM)
    o1, t1 = m.head(H, a1); o2, t2 = m.head(H, a2)
    assert torch.allclose(o1, o2) and torch.allclose(t1, t2)


def test_action_conditioned_model_responds_to_the_chunk():
    torch.manual_seed(0)
    m = hq.HitQ(30, 16, 8, 3, use_actions=True).eval()
    H = torch.randn(4, 16)
    o1, _ = m.head(H, torch.zeros(4, 3, hq.A_DIM)); o2, _ = m.head(H, torch.ones(4, 3, hq.A_DIM))
    assert not torch.allclose(o1, o2)


def test_refine_never_returns_worse_than_the_best_proposal():
    torch.manual_seed(0)
    m = hq.HitQ(30, 16, 8, 3).eval()
    H = torch.randn(16)
    cand = (torch.rand(32, 3, hq.A_DIM) < .2).float()
    best0 = hq.score_candidates(m, H, cand).max()
    _, v = hq.refine(m, H, cand, rounds=2, keep=4)
    assert v >= best0 - 1e-6


def test_trainer_overfits_a_tiny_corpus():
    """End to end: windows -> loss -> backward; the loss must fall on a fixed batch."""
    g = _game(500)
    c = hq.Corpus(g, K=4)
    s = hq.Sampler(c, np.ones(len(g), bool), W=40, burn=10, npos=4, seed=0)
    m = hq.HitQ(c.d_in, 16, 8, 4)
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    b = s.batch(8)
    l0 = hq.train_loss(m, b)[0].item()
    for _ in range(60):
        loss = hq.train_loss(m, b)[0]
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < l0 * 0.8


def test_other_round_control_cannot_see_this_rounds_future():
    """The control must not read this round's chunks; the real mode must."""
    g = _game(600)
    g.seg[:300] = 0; g.seg[300:] = 1
    g.B[:300] = 1; g.B[300:] = 0           # round 0 presses everything, round 1 nothing
    c = hq.Corpus(g, K=3)
    seen = {}

    class Spy(hq.HitQ):
        def head(self, H, acts, j=None):
            seen["m"] = float(acts.mean())
            return super().head(H, acts, j)

    m = Spy(c.d_in, 8, 8, 3).eval()
    segs = [(0, 300), (300, 600)]
    hq.predict_rounds(m, c, segs[:1] + segs[1:], mode="real")
    real_last = seen["m"]
    hq.predict_rounds(m, c, [segs[0], segs[1]], mode="other_round")
    assert real_last == 0.0                 # round 1 is processed last in "real": all zeros
    assert seen["m"] > 0.95                 # ...but in "other_round" round 1 reads round 0 chunks (end-padding aside)


def test_load_any_reads_the_sim_cache_layout(tmp_path):
    """The real cache: float32 buttons, no V key, 8 projectile slots."""
    n = 120
    S = mk(n).astype(np.float32)
    S[:, 1, CH["hp"]] = staircase(n, [(40, .05)])
    P = np.zeros((n, 2, 8, 7), np.float32)
    A = (np.random.default_rng(0).random((n, 5, 20)) < .3).astype(np.float32)
    E = np.zeros(n, np.int32)
    np.savez(tmp_path / "bank.npz", S=S, P=P, A=A, E=E)
    g = hd.load_any(bank=str(tmp_path / "bank.npz"))
    assert g.P.shape[2] == hd.N_SLOTS and g.B.dtype == np.uint8 and g.B.shape == (n, 2, 5, 10)
    assert hd.events(g.S, g.seg)[:, 1].sum() == 1
    assert (g.seg >= 0).sum() == n - 1          # the last row has no successor chunk


def test_prefix_masking_hides_later_chunks():
    """With j given chunks the output must not depend on chunks j+1..K (they are the leaky ones)."""
    torch.manual_seed(0)
    m = hq.HitQ(30, 16, 8, 5, use_actions=True).eval()
    H = torch.randn(6, 16)
    a1 = torch.rand(6, 5, hq.A_DIM)
    a2 = a1.clone(); a2[:, 2:] = torch.rand(6, 3, hq.A_DIM)          # change chunks 3..5 only
    o1, t1 = m.head(H, a1, 2); o2, t2 = m.head(H, a2, 2)
    assert torch.allclose(o1, o2) and torch.allclose(t1, t2)          # j = 2: invisible
    o3, _ = m.head(H, a2, 3)
    o4, _ = m.head(H, a1, 3)
    assert not torch.allclose(o3, o4)                                 # j = 3: visible
    # and chunk 1 itself is visible at j = 1
    b = a1.clone(); b[:, 0] = 1 - b[:, 0]
    assert not torch.allclose(m.head(H, a1, 1)[0], m.head(H, b, 1)[0])


def test_training_samples_every_prefix_length():
    g = _game(500)
    c = hq.Corpus(g, K=4)
    s = hq.Sampler(c, np.ones(len(g), bool), W=40, burn=10, npos=30, seed=0)
    j = s.batch(8)[-1]
    assert set(j.numpy().tolist()) == {1, 2, 3, 4}


def test_action_ids_are_an_input_and_follow_the_seat():
    g = _game(300)
    g.ACT = np.stack([np.full(300, 11), np.full(300, 22)], 1).astype(np.int16)
    c = hq.Corpus(g, K=3, with_act=True)
    rows = np.arange(100, 105)[None, :]
    x0 = hq.build_x(g, rows, np.array([0]), c.sstart, True)
    x1 = hq.build_x(g, rows, np.array([1]), c.sstart, True)
    assert x0.shape[2] == c.d_in == hq.feature_dim(g) + 2
    assert (x0[0, :, -2:] == [11, 22]).all() and (x1[0, :, -2:] == [22, 11]).all()
    m = hq.HitQ(c.d_in, 16, 8, 3, act_ids=True).eval()
    H, _ = m.encode(torch.from_numpy(x0))
    assert H.shape == (1, 5, 16)
    x_other = x0.copy(); x_other[..., -2] = 500
    H2, _ = m.encode(torch.from_numpy(x_other))
    assert not torch.allclose(H, H2)                                   # the id changes the context


def test_trainer_overfits_with_prefix_masking_and_ids():
    g = _game(500)
    g.ACT = (np.arange(500)[:, None] % 7 + np.array([0, 3])).astype(np.int16)
    c = hq.Corpus(g, K=4, with_act=True)
    s = hq.Sampler(c, np.ones(len(g), bool), W=40, burn=10, npos=4, seed=0)
    m = hq.HitQ(c.d_in, 16, 8, 4, act_ids=True)
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    b = s.batch(8)
    l0 = hq.train_loss(m, b)[0].item()
    for _ in range(60):
        loss = hq.train_loss(m, b)[0]
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < l0 * 0.85


# ---------------------------------------------------------------------------------------------------------
# characters, opponent buttons, the card hand (2026-11-11)
# ---------------------------------------------------------------------------------------------------------

def _game2(n=300, hand=True):
    g = _game(n)
    rng = np.random.default_rng(1)
    g.B = (rng.random((n, 2, hd.SKIP, hd.BUT)) < .5).astype(np.uint8)
    g.CHR = np.tile(np.array([16, 7], np.int16), (n, 1))
    g.PA = rng.integers(800, 820, (n, 2, hd.N_SLOTS)).astype(np.int16)
    g.ACT = rng.integers(0, 700, (n, 2)).astype(np.int16)
    H = np.zeros((n, 2, 14), np.int16)
    H[:, :, 0] = 250; H[:, :, 1] = 3; H[:, :, 2] = 5; H[:, 0, 3] = 2; H[:, 1, 3] = 3
    H[:, 0, 4], H[:, 0, 5], H[:, 0, 6], H[:, 0, 7] = 104, 2, 202, 4          # seat 0: two cards
    H[:, 1, 4], H[:, 1, 6], H[:, 1, 8] = 0, 100, 211                         # seat 1: three, one of them id 0
    g.H = H
    g.HAS_HAND = np.full(n, hand, bool)
    return g


def test_feat_parse_and_dimensions():
    f = hq.Feat.parse("chars,act,hand")
    assert f.chars and f.act and f.hand and not f.opp_prev and not f.proj and f.own_prev
    assert hq.Feat.parse("all") == hq.Feat(True, True, True, True, True, True)
    assert hq.Feat.parse("") == hq.Feat()
    with pytest.raises(ValueError):
        hq.Feat.parse("chars,nonsense")
    g = _game2()
    assert hq.feature_dim(g, hq.Feat()) == 172
    assert hq.feature_dim(g, hq.Feat.parse("all")) == 172 + 50 + (2 * hq.HAND_NUM + 1) + 2 + 2 + 10 + 8
    assert hq.feature_dim(g, True) == 174                                   # legacy bool = action ids


def test_opp_prev_is_the_other_seats_PREVIOUS_chunk_and_flips_with_me():
    g = _game2()
    c = hq.Corpus(g, K=3, feat=hq.Feat(opp_prev=True))
    rows = np.arange(100, 104)[None, :]
    x0 = hq.build_x(g, rows, np.array([0]), c.sstart, hq.Feat(opp_prev=True))
    x1 = hq.build_x(g, rows, np.array([1]), c.sstart, hq.Feat(opp_prev=True))
    opp0 = x0[0, :, -50:].reshape(4, hd.SKIP, hd.BUT)
    opp1 = x1[0, :, -50:].reshape(4, hd.SKIP, hd.BUT)
    assert (opp0 == g.B[99:103, 1]).all()          # seat 0's opponent is seat 1, chunk t-1
    assert (opp1 == g.B[99:103, 0]).all()
    assert not (opp0 == g.B[100:104, 1]).all()     # never the current chunk (that is what the candidate is)
    # own block precedes it
    own0 = x0[0, :, -100:-50].reshape(4, hd.SKIP, hd.BUT)
    assert (own0 == g.B[99:103, 0]).all()


def test_opp_prev_does_not_read_across_a_round_start():
    g = _game2()
    g.seg[:200] = 0; g.seg[200:] = 1
    c = hq.Corpus(g, K=3, feat=hq.Feat(opp_prev=True))
    x = hq.build_x(g, np.array([[200]]), np.array([0]), c.sstart, hq.Feat(opp_prev=True))
    assert (x[0, 0, -100:] == 0).all()


def test_characters_follow_the_seat():
    g = _game2()
    c = hq.Corpus(g, K=3, feat=hq.Feat(chars=True))
    rows = np.arange(50, 53)[None, :]
    x0 = hq.build_x(g, rows, np.array([0]), c.sstart, hq.Feat(chars=True))
    x1 = hq.build_x(g, rows, np.array([1]), c.sstart, hq.Feat(chars=True))
    assert (x0[0, :, -2:] == [16, 7]).all() and (x1[0, :, -2:] == [7, 16]).all()
    assert c.cirno[0].tolist() == [True, False]                              # the Cirno seat is flagged per row


def test_hand_numerics_ids_and_the_unknown_flag():
    g = _game2(hand=True)
    f = hq.Feat(hand=True)
    c = hq.Corpus(g, K=3, feat=f)
    rows = np.arange(60, 62)[None, :]
    x = hq.build_x(g, rows, np.array([0]), c.sstart, f)
    nc = hq.n_cont(g, f)
    num = x[0, 0, 66 + 56 + 50: nc]
    me, opp, known = num[:hq.HAND_NUM], num[hq.HAND_NUM:2 * hq.HAND_NUM], num[-1]
    assert known == 1.0
    assert me[0] == pytest.approx(0.5) and me[1] == pytest.approx(0.6) and me[2] == pytest.approx(0.4)   # gauge/500, count/5, n/5
    assert me[3] == 1 and me[4] == pytest.approx(0.4)             # slot 0 present, cost 2/5
    assert me[5:8].tolist() == [0, 1, 0]                          # card 104 is class 1
    assert me[8] == 1 and me[9] == pytest.approx(0.8) and me[10:13].tolist() == [0, 0, 1]   # card 202: class 2
    assert me[13] == 0                                            # slot 2 absent
    ids = x[0, 0, nc:].astype(int)                                # card ids: 5 mine, 5 theirs (+1; 0 = none)
    assert ids.tolist() == [105, 203, 0, 0, 0, 1, 101, 212, 0, 0]    # their id-0 card is 1, not padding
    flipped = hq.build_x(g, rows, np.array([1]), c.sstart, f)[0, 0, nc:].astype(int)
    assert flipped.tolist() == [1, 101, 212, 0, 0, 105, 203, 0, 0, 0]
    g2 = _game2(hand=False)
    xu = hq.build_x(g2, rows, np.array([0]), c.sstart, f)
    assert (xu[0, 0, 66 + 56 + 50:] == 0).all()                   # unknown hand: every numeric, the flag and the ids are 0


def test_projectile_type_ids_flip_with_the_owner():
    g = _game2()
    f = hq.Feat(proj=True)
    c = hq.Corpus(g, K=3, feat=f)
    rows = np.arange(20, 22)[None, :]
    a = hq.build_x(g, rows, np.array([0]), c.sstart, f)[0, 0, -8:].astype(int)
    b = hq.build_x(g, rows, np.array([1]), c.sstart, f)[0, 0, -8:].astype(int)
    assert a.tolist() == g.PA[20, 0].tolist() + g.PA[20, 1].tolist()
    assert b.tolist() == g.PA[20, 1].tolist() + g.PA[20, 0].tolist()


def test_model_embeds_every_table_and_card_padding_is_inert():
    g = _game2()
    f = hq.Feat.parse("all")
    c = hq.Corpus(g, K=3, feat=f)
    m = hq.HitQ(c.d_in, 24, 16, 3, ints=hq.int_spec(f)).eval()
    rows = np.arange(10, 16)[None, :]
    x = torch.from_numpy(hq.build_x(g, rows, np.array([0]), c.sstart, f))
    H, _ = m.encode(x)
    assert H.shape == (1, 6, 24) and torch.isfinite(H).all()
    assert m.emb["card"].weight[0].abs().sum() == 0 and m.emb["proj"].weight[0].abs().sum() == 0   # padding row stays zero
    x2 = x.clone(); x2[..., hq.n_cont(g, f) + 2 + 2] = 130.0                   # change one card-id column
    assert not torch.allclose(m.encode(x2)[0], H)


def test_parameter_budget_of_the_200k_arm():
    g = _game2()
    f = hq.Feat.parse("all")
    m = hq.HitQ(hq.feature_dim(g, f), 112, 56, hq.K_DEFAULT, ints=hq.int_spec(f))
    n = sum(p.numel() for p in m.parameters())
    assert 185_000 < n < 205_000, n


def test_merge_then_load_shards_carries_hand_characters_splits_and_drops_bad_decks(tmp_path, monkeypatch):
    import json, sys
    from scripts import hitq_merge

    def compact(name, n, ko, hand=True, bad_card=False):
        S = np.zeros((n, 2, C), np.float32); S[:, :, CH["hp"]] = 1.0
        d = dict(S=S, P=np.zeros((n, 2, hd.N_SLOTS, 7), np.float16), B=np.zeros((n, 2, 5, 10), np.uint8),
                 ACT=np.zeros((n, 2), np.int16), BF=np.zeros(n, np.int32), ko=np.array(ko, np.int32),
                 nticks=np.int64(n * 5), meta=json.dumps({}))
        if hand:
            H = np.zeros((n, 2, 14), np.int16); H[:, 0, 3] = 1; H[:, 0, 4] = 999 if bad_card else 104
            d["H"] = H
        np.savez_compressed(tmp_path / "compact" / name, **d)

    (tmp_path / "compact").mkdir()
    compact("R00000_10.npz", 300, [0, 2])                                    # player A, has hand
    compact("R00001_11.npz", 300, [0, 2], hand=False)                        # player B, older capture: no hand
    compact("R00002_12.npz", 300, [0, 2], bad_card=True)                     # a card not in its deck: dropped
    (tmp_path / "compact" / "R00003_13.tmp.npz").write_bytes(b"torn")        # a half-written file must be ignored
    order = [{"id": 10 + i, "rank": i, "side": 0, "league": "diamond", "opp": 7, "elo": 1.0, "player": 100 + i, "weight": 1.0}
             for i in range(3)]
    meta = [{"id": 10 + i, "serverRounds": 2, "clientRounds": 0, "serverCharacter": 16, "clientCharacter": 7,
             "serverCards": [104, 1], "clientCards": [1]} for i in range(3)]
    (tmp_path / "order.jsonl").write_text("\n".join(json.dumps(o) for o in order))
    (tmp_path / "meta.jsonl").write_text("\n".join(json.dumps(m) for m in meta))
    monkeypatch.setattr(sys, "argv", ["hitq_merge", "--compact", str(tmp_path / "compact"), "--order", str(tmp_path / "order.jsonl"),
                                      "--meta", str(tmp_path / "meta.jsonl"), "--out", str(tmp_path / "shards"),
                                      "--per-shard", "10", "--val-share", "0.4", "--test-share", "0.0"])
    hitq_merge.main()
    table = json.loads((tmp_path / "shards" / "replays.json").read_text())
    assert [t["playback_ok"] for t in table] == [True, True, False]          # the bad deck is dropped
    assert [t["has_hand"] for t in table][:2] == [True, False]
    g = hd.load_shards(tmp_path / "shards")
    assert len(g) == 600 and set(g.E.tolist()) == {0, 1}
    assert g.CHR[0].tolist() == [16, 7] and g.HAS_HAND[0] and not g.HAS_HAND[-1]
    assert g.H.shape == (600, 2, 14) and g.PA.shape == (600, 2, hd.N_SLOTS)
    assert set(g.SPLIT.tolist()) <= {0, 1, 2}


def test_next_event_steps_is_correct_far_beyond_a_million_rows():
    """Regression: global row indices past the BIG sentinel (1e6) made every later event read as 'none'."""
    n = 1_300_000
    ev = np.zeros((n, 2), bool)
    ev[1_250_020, 1] = True
    seg = np.zeros(n, np.int32)
    k, rem = hd.next_event_steps(ev, seg)
    assert k[1_250_000, 1] == 20 and k[1_249_990, 1] == 30            # found, with the right distance
    assert k[1_250_030, 1] == hd.BIG and rem[n - 1] == 0 and rem[0] == n - 1
    lab = hd.seat_labels(k, rem, 0)
    assert lab["outcome"][1_250_000] == 0 and lab["t_ev"][1_250_000] == 20    # seat 0 lands on player 1
    # and a second round placed far into the array still labels correctly
    seg2 = np.where(np.arange(n) < 1_200_000, 0, 1).astype(np.int32)
    k2, _ = hd.next_event_steps(ev, seg2)
    assert k2[1_250_000, 1] == 20


def test_gate2_builds_the_models_whole_feature_layout():
    """Regression: gate2 passed `corp.with_act` (one bit of the Feat) to build_x, so every arm with chars / hand /
    opp_prev / proj crashed with a width mismatch AFTER gate 1 had run and BEFORE gates.json was written."""
    from scripts import hitq_gates as hg
    g = _game2(400)
    f = hq.Feat.parse("all")
    c = hq.Corpus(g, K=3, feat=f)
    m = hq.HitQ(c.d_in, 24, 16, 3, ints=hq.int_spec(f)).eval()
    out = hg.gate2(c, c.segments(None, min_len=40), m, n_within=2)
    assert out["n_arrivals"] > 0, "the synthetic game has no arrivals: the test would be vacuous"
    assert np.isfinite(out["model_forced"]["mean_abs_change"])


def test_gate1_reports_an_arrival_subset_with_the_full_feature_model():
    from scripts import hitq_gates as hg
    g = _game2(400)
    f = hq.Feat.parse("all")
    c = hq.Corpus(g, K=3, feat=f)
    q = hq.HitQ(c.d_in, 24, 16, 3, ints=hq.int_spec(f)).eval()
    v = hq.HitQ(c.d_in, 24, 16, 3, use_actions=False, ints=hq.int_spec(f)).eval()
    segs = c.segments(None, min_len=40)
    tr = np.concatenate([c.lab[m]["outcome"] for m in (0, 1)])
    out = hg.gate1(c, segs, q, v, tr)
    assert out["j=1"]["arrival"]["n"] > 0 and len(out["j=1"]["arrival"]["V_minus_Q"][1]) == 2
    arr = hg.arrival_mask(c, segs)
    assert arr.shape == (2, len(g)) and arr.any()


def test_label_share_guard_catches_the_sentinel_bug_shape():
    """The 10**6 sentinel made `neither` jump from 6% to 88% past row 1M and nothing crashed."""
    from scripts import hitq_labels as hl
    rng = np.random.default_rng(0)
    n = 200_000
    out = rng.choice([0, 1, 2, -1], n, p=[.45, .45, .06, .04]).astype(np.int8)
    valid = np.ones(n, bool)
    ok = hl.shares_by_bin(out, valid)
    assert ok["max_abs_dev"] < 0.02 and hl.verdict(ok) == []
    bad = out.copy(); bad[n // 2:] = 2                                    # everything past the middle becomes `neither`
    rep = hl.shares_by_bin(bad, valid)
    assert rep["max_abs_dev"] > 0.3 and hl.verdict(rep)
    odd = hl.shares_by_bin(np.full(n, 2, np.int8), valid)                 # no drift, but an implausible overall share
    assert hl.verdict(odd)
