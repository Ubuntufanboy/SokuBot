"""The 20-character arena: the P2 mirror, the matchmaking and catch-up rule, the coordinator's phases
and restart, and a whole match through the actor's chairs on a scripted game."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pytest
import torch

from sokubot.arena import roster
from sokubot.arena.mirror import mirror_tick
from sokubot.arena.scheduler import CATCHUP, EVAL, NORMAL, ArenaConfig, Scheduler, cirno_forced_share
from sokubot.data.state import CH, HAND, HAND_COLUMNS, PROJ_FEATURES, STATE_CHANNELS
from sokubot.env.vscom import FIGHT, MATCH_OVER, ROUND_OVER, Tick
from sokubot.rl.extra import DEFAULT, extra_dim, extra_window
from sokubot.rl.policy import SokuPolicy
from sokubot.rl.real_ppo import joint_from_words, transition_rewards
from sokubot.rl.state_arena import StateObs
from sokubot.rl.state_reward import StateRewardConfig, compute_rewards

K, C, F = 8, len(STATE_CHANNELS), len(PROJ_FEATURES)


def random_tick(rng, chars=(3, 16), hp=(0.8, 0.6), match_state=FIGHT, score=(0, 0)) -> Tick:
    state = rng.random((2, C)).astype(np.float32)
    state[:, CH["hp"]] = hp
    hand = np.zeros((2, len(HAND_COLUMNS)), np.float32)
    for p in (0, 1):
        hand[p, HAND["hand_n"]] = 2
        hand[p, HAND["card_count"]] = rng.integers(0, 4)
        hand[p, HAND["hand0_id"]], hand[p, HAND["hand1_id"]] = rng.integers(200, 210), rng.integers(0, 12)
        hand[p, HAND["hand0_cost"]] = 2
        hand[p, HAND["card_gauge"]] = rng.integers(0, 500)
    return Tick(match_state, 0, score, rng.integers(0, 1024, (2, 5)).astype(np.uint16), state,
                rng.random((2, K, F)).astype(np.float32), (int(hp[0] * 10000), int(hp[1] * 10000)),
                chars, hand, (int(rng.integers(0, 700)), int(rng.integers(0, 700))))


def make_obs(rng) -> StateObs:
    return StateObs(rng.random(C), rng.random(C) + 0.5, rng.random(F), rng.random(F) + 0.5, K,
                    n_extra=extra_dim(DEFAULT), spec=DEFAULT)


# ---- the mirror ----------------------------------------------------------------------------------
def test_mirrored_observation_equals_the_side_1_observation():
    rng = np.random.default_rng(0)
    obs = make_obs(rng)
    ticks = [random_tick(rng, chars=(7, 16)) for _ in range(8)]
    S = np.stack([t.state for t in ticks])
    P = np.stack([t.proj for t in ticks])
    H = np.stack([t.hand for t in ticks])
    x = torch.from_numpy(extra_window(DEFAULT, H, (7, 16), 1, S, P))[None]
    as_side_1 = obs(torch.from_numpy(S)[None], torch.from_numpy(P)[None], torch.tensor([1]), x)
    m = [mirror_tick(t) for t in ticks]
    Sm, Pm, Hm = (np.stack([getattr(t, k) for t in m]) for k in ("state", "proj", "hand"))
    assert m[0].chars == (16, 7)
    xm = torch.from_numpy(extra_window(DEFAULT, Hm, m[0].chars, 0, Sm, Pm))[None]
    mirrored = obs(torch.from_numpy(Sm)[None], torch.from_numpy(Pm)[None], torch.tensor([0]), xm)
    assert torch.equal(as_side_1, mirrored)


def test_mirrored_reward_equals_the_side_1_reward():
    """transition_rewards only knows side 0; on mirrored data it must equal compute_rewards(side=1)."""
    rng = np.random.default_rng(1)
    cfg = StateRewardConfig()
    n = 64
    s0, s1, joint, m0, m1, mj = [], [], [], [], [], []
    for _ in range(n):
        a, b = random_tick(rng), random_tick(rng)
        hp = rng.random(2) * 0.9 + 0.05
        a.state[:, CH["hp"]] = hp
        b.state[:, CH["hp"]] = np.clip(hp - rng.random(2) * 0.3 * (rng.random(2) < 0.5), 0.02, 1)
        for t in (a, b):
            t.state[:, CH["crushed"]] = rng.random(2) < 0.3
            t.state[:, CH["combo_damage"]] = rng.random(2) * 0.2
        s0.append(a.state), s1.append(b.state), joint.append(joint_from_words(b.words))
        m0.append(mirror_tick(a).state), m1.append(mirror_tick(b).state)
        mj.append(joint_from_words(mirror_tick(b).words))
    got = transition_rewards(np.stack(m0), np.stack(m1), np.stack(mj), cfg)
    import dataclasses
    states = torch.from_numpy(np.stack([np.stack(s0), np.stack(s1)], 1))
    total, _, _ = compute_rewards(states, torch.from_numpy(np.stack(joint))[:, None],
                                  torch.ones(n, dtype=torch.long), dataclasses.replace(cfg, win=0.0, lose=0.0))
    np.testing.assert_allclose(got, total[:, 0].numpy(), rtol=0, atol=1e-6)
    p1 = transition_rewards(np.stack(s0), np.stack(s1), np.stack(joint), cfg)
    assert np.abs(got - p1).max() > 1e-3                # the two chairs really are paid differently


# ---- the scheduler ---------------------------------------------------------------------------------
def result(a, kind=None, winner=0, ts=0.0):
    kind = kind or a["kind"]
    return {"kind": kind, "chairs": [{"char": c["char"], "label": c["label"]} for c in a["chairs"]],
            "train": a["train"], "behind": a.get("behind"), "snapshot": a.get("snapshot"), "winner": winner,
            "decisions": [1000, 1000], "ts": ts}


def test_cirno_is_in_a_third_of_normal_matches_and_opponents_are_uniform():
    s = Scheduler(ArenaConfig(seed=3))
    pairs = [s.assign() for _ in range(40000)]
    assert all(p["kind"] == NORMAL and p["train"] == [True, True] for p in pairs)
    has = [roster.CIRNO in (p["chairs"][0]["char"], p["chairs"][1]["char"]) for p in pairs]
    assert abs(np.mean(has) - 1 / 3) < 0.01
    assert 0.25 < cirno_forced_share(1 / 3) < 0.27
    opp = Counter(p["chairs"][1 - j]["char"] for p in pairs for j in (0, 1)
                  if p["chairs"][j]["char"] == roster.CIRNO)
    counts = np.array([opp[c] for c in range(20) if c != roster.CIRNO])
    assert counts.min() > 0.85 * counts.mean() and counts.max() < 1.15 * counts.mean()
    chair0 = np.mean([p["chairs"][0]["char"] == roster.CIRNO for p in pairs])
    assert abs(chair0 - np.mean([p["chairs"][1]["char"] == roster.CIRNO for p in pairs])) < 0.01


def play(s: Scheduler, n: int, strength: dict, rng, log=None):
    for _ in range(n):
        a = s.assign()
        x, y = (c["char"] for c in a["chairs"])
        p = 1 / (1 + np.exp(-(strength.get(x, 0.0) - strength.get(y, 0.0))))
        r = result(a, winner=0 if rng.random() < p else 1)
        if a["kind"] == EVAL:
            r["train"] = [False, False]
        s.apply(r)
        if log is not None:
            log.append((a, r))


def test_a_weak_character_is_flagged_gets_catch_up_and_only_it_trains_there():
    rng = np.random.default_rng(0)
    s = Scheduler(ArenaConfig(window=60, check_every=20, catchup_games=30, seed=1))
    weak, log = 3, []
    play(s, 4000, {weak: -2.0}, rng, log)
    assert s.chars[weak].state == CATCHUP and s.chars[weak].times_behind >= 1
    catch = [a for a, _ in log if a["kind"] == CATCHUP]
    assert catch
    for a in catch:
        j = [c["char"] for c in a["chairs"]].index(a["behind"])
        assert a["train"][j] and not a["train"][1 - j] and a["chairs"][1 - j]["char"] != a["behind"]
    others = [c for c in range(20) if c != weak]
    assert sum(s.chars[c].state == CATCHUP for c in others) <= 2
    share = sum(a["kind"] == CATCHUP for a, _ in log[-1000:]) / 1000
    assert share <= s.cfg.catchup_cap + 0.04
    play(s, 6000, {weak: 0.6}, rng)                    # it improves: catch-up ends
    assert s.chars[weak].state == NORMAL
    assert any(e["type"] == "recovered" and e["char"] == weak for e in s.events)


def test_a_dominant_cirno_does_not_push_equal_characters_under_the_floor():
    rng = np.random.default_rng(2)
    s = Scheduler(ArenaConfig(seed=2))
    play(s, 20000, {roster.CIRNO: 3.0}, rng)            # Cirno wins ~95% against everyone
    flagged = [e for e in s.events if e["type"] == "behind"]
    # an equal character's rate against an evenly mixed field is ~0.476 when Cirno wins everything, so
    # a chance flag among ~300 checks happens; the raw rate (~0.41) would flag about a third of them
    assert len(flagged) <= 3, flagged
    others = [s.balanced_rate(c) for c in range(20) if c != roster.CIRNO]
    assert np.mean(others) > 0.455
    raw = [np.mean([w for _, w in s.chars[c].window]) for c in range(20) if c != roster.CIRNO]
    assert np.mean(raw) < np.mean(others)               # the reweighting is doing the work


def test_mirrors_count_for_no_rate_but_do_train_and_count_cirno_matches():
    s = Scheduler(ArenaConfig())
    a = {"kind": NORMAL, "chairs": [{"char": 16, "label": "cirno"}, {"char": 16, "label": "cirno"}],
         "train": [True, True]}
    s.apply(result(a))
    assert s.cirno_matches == 1 and s.chars[16].matches == 1 and len(s.chars[16].window) == 0
    assert s.chars[16].decisions == 2000


def test_snapshots_eval_pairs_and_the_paired_playoff():
    anchors = {x: {"char": 16, "src": "frozen", "label": x, "path": x, "decoder": "rated"}
               for x in ("bc-cirno", "ppos0", "sp1-3M")}
    cast = {f"start-{n}": {"char": i, "src": "frozen", "label": f"start-{n}", "path": n, "decoder": "rated"}
            for i, n in enumerate(roster.NAMES) if i != 16}
    s = Scheduler(ArenaConfig(snapshot_every=10, eval_share=0.2, seed=5), anchors, cast)
    assert s.shares()[EVAL] == 0.0
    for k in range(6):
        s.add_snapshot(f"cirno@g{k:06d}", {"char": 16, "src": "frozen", "label": f"cirno@g{k:06d}",
                                           "path": str(k), "decoder": "rated"})
    ev = [a for a in (s.assign() for _ in range(3000)) if a["kind"] == EVAL]
    assert 0.15 < len(ev) / 3000 < 0.25
    for a in ev:
        labels = [c["label"] for c in a["chairs"]]
        assert a["snapshot"] in labels and a["train"] == [False, False]
        assert all(c["src"] == "frozen" for c in a["chairs"])
    for _ in range(25):
        s.apply({**result({"kind": NORMAL, "chairs": [{"char": 16, "label": "cirno"},
                                                       {"char": 2, "label": "sakuya"}], "train": [True, True]})})
    assert s.snapshot_due()
    s.snapshot_taken()
    assert not s.snapshot_due()
    s.start_playoff(["cirno@g000005", "cirno@g000001"])
    field = 3 + 19
    seen = {f: [] for f in s.playoff}
    for _ in range(2 * 2 * field):
        a = s.assign()
        j = [c["label"] for c in a["chairs"]].index(a["snapshot"])
        seen[a["snapshot"]].append((a["chairs"][1 - j]["label"], j))
    x, y = seen.values()
    assert x == y and len(set(x)) == 2 * field          # the same field, both chairs, for each finalist


# ---- the coordinator -------------------------------------------------------------------------------
def make_arena(tmp_path, cfg):
    learners = {}
    for n in roster.NAMES:
        (tmp_path / f"L-{n}").mkdir()
        learners[n] = str(tmp_path / f"L-{n}")
    pol = tmp_path / "frozen.pt"
    pol.write_bytes(b"x")
    anchors = {x: {"char": 16, "src": "frozen", "label": x, "path": str(pol), "decoder": "rated"}
               for x in ("bc-cirno", "ppos0", "sp1-3M")}
    cast = {f"start-{n}": {"char": i, "src": "frozen", "label": f"start-{n}", "path": str(pol),
                           "decoder": "rated"} for i, n in enumerate(roster.NAMES) if i != 16}
    (tmp_path / "arena.json").write_text(json.dumps(
        {"learners": learners, "anchors": anchors, "cast": cast, "config": cfg}))
    return tmp_path


def drive(co, n, rng):
    for _ in range(n):
        a = co.next_assignment()
        assert a["type"] == "match", a
        r = result(a, winner=int(rng.random() < 0.5))
        r.update(id=a["id"], playoff=a["playoff"], train=a["train"])
        co.result(r)


def test_coordinator_runs_every_phase_and_resumes_from_its_log(tmp_path, monkeypatch):
    pytest.importorskip("trueskill")
    from scripts.arena_server import Coordinator
    rng = np.random.default_rng(0)
    run = make_arena(tmp_path, {"window": 10, "check_every": 5, "floor": 0.55, "catchup_games": 5,
                                "snapshot_every": 8, "eval_target": 4, "eval_share": 0.2, "block": 2})
    weights = lambda: {"policy": {}, "version": 3}
    co = Coordinator(run, hours=1.0, playoff_matches=12, cirno_weights=weights)
    co.tick()
    assert co.state["phase"] == "waiting" and co.next_assignment()["type"] == "wait"
    for n in roster.NAMES:
        (run / f"L-{n}" / "learner.addr").write_text("h 1 n\n")
    co.tick()
    assert co.state["phase"] == "training" and co.sched.snapshots == ["cirno@g000000"]
    for _ in range(30):
        drive(co, 40, rng)
        co.tick()
    assert len(co.sched.snapshots) > 5 and co.sched.matches[EVAL] > 0
    assert any(e["type"] == "behind" for e in co.events)
    co.refit()
    dash = co.dashboard()
    assert len(dash["chars"]) == 20 and dash["cirno"] and json.dumps(dash)

    # ---- a restart mid-run rebuilds the same state ----
    before = (co.sched.table(), co.sched.cirno_matches, len(co.ladder_games), co.online.table(),
              list(co.sched.snapshots), co.sched.eval_done)
    co.results.close()
    co = Coordinator(run, hours=1.0, playoff_matches=12, cirno_weights=weights)
    after = (co.sched.table(), co.sched.cirno_matches, len(co.ladder_games), co.online.table(),
             list(co.sched.snapshots), co.sched.eval_done)
    assert before == after and co.state["phase"] == "training"

    co.state["stop_at"] = 0
    co.tick()
    assert co.state["phase"] == "stopping" and (run / "L-reimu" / "STOP").exists()
    assert co.next_assignment()["type"] == "wait"
    for n in roster.NAMES:
        (run / f"L-{n}" / "DONE").write_text("x")
    torch.save({"policy": {}, "version": 9}, run / "L-cirno" / "policy_v000009.pt")
    co.tick()
    assert co.state["phase"] == "playoff" and co.state["finalists"][0] == "cirno@final"
    assert "cirno@g000000" in co.state["finalists"]
    for _ in range(40):
        if co.state["phase"] != "playoff":
            break
        drive(co, 6, rng)
        co.tick()
    assert co.state["phase"] == "done", co.playoff_results
    final = json.loads((run / "FINAL.json").read_text())
    assert (run / "final" / "cirno-best.pt").exists() and (run / "final" / "cirno-last.pt").exists()
    assert final["best"] in co.state["finalists"] and (run / "DONE").exists()
    assert co.next_assignment()["type"] == "done"


# ---- a whole match through the actor's chairs ------------------------------------------------------
class ScriptedEnv:
    """Two rounds of `length` decisions; chair 1 (P2) wins both."""

    def __init__(self, rng, chars, length=70):
        self.rng, self.chars, self.length = rng, chars, length
        self.score, self.n, self.sent = (0, 0), 0, []

    def reset(self):
        self.n = 0
        return random_tick(self.rng, self.chars, score=self.score)

    def step(self, words):
        assert np.asarray(words).shape == (2, 5)
        self.sent.append(np.asarray(words).copy())
        self.n += 1
        if self.n < self.length:
            return random_tick(self.rng, self.chars, score=self.score)
        self.score = (self.score[0], self.score[1] + 1)
        t = random_tick(self.rng, self.chars, hp=(0.0, 0.5),
                        match_state=MATCH_OVER if self.score[1] == 2 else ROUND_OVER, score=self.score)
        return t


class FakeClient:
    def __init__(self, rng, seed):
        torch.manual_seed(seed)
        self.obs = make_obs(rng).eval()
        self.meta = {"history": 8, "slots": K, "ticks": 5, "segment": 64, "jitter_sigma": 1.0,
                     "reward": StateRewardConfig()}
        self.current = (7, SokuPolicy(self.obs.dim, 8, 5).eval())
        self.out = []

    def put(self, seg):
        self.out.append(seg)


@pytest.mark.parametrize("train", [(True, True), (False, True)])
def test_a_match_trains_the_right_chairs_from_their_own_point_of_view(train):
    from scripts.arena_actor import LiveChair, play_match
    from sokubot.env.rules import parse_temp_spec
    rng = np.random.default_rng(4)
    clients = (FakeClient(rng, 1), FakeClient(rng, 2))
    chars = (7, 16)
    gen = torch.Generator().manual_seed(0)
    rule = parse_temp_spec("else:0.3:0.6")
    chairs = [LiveChair(j, chars[j], clients[j], train[j], rule, gen, "normal") for j in (0, 1)]
    env = ScriptedEnv(rng, chars)
    r = play_match(env, chairs, chars, "normal", {"decisions": 0, "rounds": 0})
    assert r["winner"] == 1 and r["score"] == [0, 2] and r["decisions"] == [140, 140]
    for j in (0, 1):
        segs = clients[j].out
        assert len(segs) == (2 if train[j] else 0)          # 140 decisions -> two full segments of 64
        if not train[j]:
            continue
        s = segs[0]
        assert s["obs"].shape == (64, 8, clients[j].obs.dim) and s["act"].shape == (64, 5, 10)
        assert np.all(s["temp"] == np.float32(0.3)) and np.all(s["temp_btn"] == np.float32(0.6))
        assert s["version"].min() == 7 and s["terminal"].sum() == 0
        ends = segs[1]
        k = int(np.flatnonzero(ends["terminal"])[0])
        assert k == 5                                        # decision 70 is row 5 of the second segment
        rounds = ends["rounds"]
        assert rounds and rounds[0]["opponent"] == chars[1 - j] and rounds[0]["won"] == (j == 1)
        # the log-probability the learner will recompute is the one the actor recorded
        pol = clients[j].current[1]
        pol.temperature, pol.temperature_btn = 0.3, 0.6
        with torch.no_grad():
            lp, _ = pol.log_prob_of(torch.from_numpy(s["obs"]), torch.zeros(64, dtype=torch.long),
                                    torch.from_numpy(s["act"]).float())
        pol.temperature, pol.temperature_btn = 1.0, None
        np.testing.assert_allclose(lp.numpy(), s["logp"], atol=1e-4)
    assert (clients[1].out[1]["reward"][5] > clients[0].out[1]["reward"][5]) if train[0] else True


def test_the_wrong_characters_abort_the_match():
    from scripts.arena_actor import play_match
    rng = np.random.default_rng(0)
    with pytest.raises(RuntimeError, match="the game plays"):
        play_match(ScriptedEnv(rng, (1, 2)), [], (3, 4), "normal", {"decisions": 0, "rounds": 0})


def test_the_actor_and_the_actors_slurm_need_no_trueskill():
    """Only the coordinator's job has trueskill on its path; an actor that imports it dies at start."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    code = "import sys; sys.modules['trueskill'] = None; import scripts.arena_actor; import sokubot.arena.scheduler"
    r = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]


def test_the_starting_cirno_is_always_a_finalist_even_when_she_rates_worst():
    from sokubot.arena import ratings
    snaps = [f"cirno@g{k:06d}" for k in range(0, 3000, 100)]
    fit = {s: {"mu": 20.0 + i, "n": 30} for i, s in enumerate(snaps)}        # the start rates worst
    fit[snaps[0]]["n"] = 2                                                  # and has few games
    got = ratings.pick_finalists(snaps, fit, "cirno@final")
    assert got[0] == "cirno@final" and "cirno@g000000" in got and snaps[-1] in got
    assert len(got) == len(set(got)) <= 8
