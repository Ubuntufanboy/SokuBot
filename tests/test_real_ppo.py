"""PPO on the real game: the reward, the segments, and the learner-actor loop end to end.

The end-to-end test runs the real learner and the real actor code against fake games that speak
the DLL's protocol over sockets, so everything but the game itself is exercised.
"""
from __future__ import annotations

import json
import math
import socket
import threading
import time

import numpy as np
import pytest
import torch

from sokubot.data.state import CH, STATE_CHANNELS
from sokubot.env.vscom import AgentLink
from sokubot.rl.policy import SokuPolicy
from sokubot.rl.ppo import PPOConfig, ppo_update
from sokubot.rl.real_ppo import (SegmentBuilder, Window, joint_from_words, round_outcome,
                                 step_reward)
from sokubot.rl.state_arena import StateObs
from sokubot.rl.state_critic import StateCritic
from sokubot.rl.state_reward import StateRewardConfig, compute_rewards
from test_state_loader import HEADER, SLOTS, _row

C = len(STATE_CHANNELS)
TICKS = 5


def round_states(n: int, seed: int = 0) -> np.ndarray:
    """[n+1, 2, C]: health falling unevenly on both sides, the odd crush and combo."""
    g = np.random.default_rng(seed)
    s = g.random((n + 1, 2, C)).astype(np.float32) * 0.1 + 0.4
    s[:, :, CH["hp"]] = 1.0 - np.cumsum(g.random((n + 1, 2)) * 0.05, 0)
    s[:, :, CH["crushed"]] = (g.random((n + 1, 2)) < 0.2).astype(np.float32)
    return s


def test_per_step_rewards_are_the_whole_round_computation_minus_the_outcome():
    cfg = StateRewardConfig(combo=0.3)
    s = round_states(12)
    joint = (np.random.default_rng(1).random((12, TICKS, 20)) < 0.2).astype(np.float32)
    whole, _, terms = compute_rewards(torch.from_numpy(s)[None], torch.from_numpy(joint)[None],
                                      torch.zeros(1, dtype=torch.long),
                                      StateRewardConfig(combo=0.3, win=0.0, lose=0.0))
    steps = [step_reward(s[t], s[t + 1], joint[t], cfg)[0] for t in range(12)]
    assert np.allclose(steps, whole[0].numpy(), atol=1e-6)
    assert abs(sum(steps)) > 1e-3                        # it is not all zeros


def test_the_outcome_follows_the_score():
    cfg = StateRewardConfig()
    assert round_outcome((0, 0), (1, 0), cfg) == cfg.win
    assert round_outcome((1, 1), (1, 2), cfg) == cfg.lose
    assert round_outcome((0, 0), (1, 1), cfg) == 0.0      # double KO: a draw


def test_joint_puts_p1s_ten_buttons_first():
    j = joint_from_words(np.array([[1, 0, 0, 0, 0], [0x200, 0, 0, 0, 0]], np.uint16))
    assert j.shape == (TICKS, 20)
    assert j[0, 0] == 1 and j[0, 19] == 1 and j[0].sum() == 2     # p1 up, p2 spell


def test_segments_cut_at_their_length_keep_round_ends_and_pay_the_outcome_once():
    cfg = StateRewardConfig()
    s = round_states(3)
    joint = np.zeros((TICKS, 20), np.float32)
    b = SegmentBuilder(3, cfg)
    for i in range(3):
        out = cfg.lose if i == 1 else 0.0
        b.add(np.full((2, 4), i, np.float32), np.zeros((TICKS, 10)), -1.0, s[i], s[i + 1], joint,
              out, i == 1, 7)
    assert b.full()
    seg = b.pop(np.zeros((2, 4), np.float32))
    assert seg["obs"].shape == (3, 2, 4) and seg["terminal"].tolist() == [0, 1, 0]
    want = [step_reward(s[i], s[i + 1], joint, cfg)[0] + (cfg.lose if i == 1 else 0.0)
            for i in range(3)]
    assert np.allclose(seg["reward"], want, atol=1e-6)
    assert not b.full() and b.obs == []


def test_batched_transition_rewards_are_the_per_step_ones():
    from sokubot.rl.real_ppo import transition_rewards
    cfg = StateRewardConfig(combo=0.3)
    s = round_states(20, seed=3)
    joint = (np.random.default_rng(2).random((20, TICKS, 20)) < 0.3).astype(np.float32)
    batch = transition_rewards(s[:-1], s[1:], joint, cfg)
    one = [step_reward(s[t], s[t + 1], joint[t], cfg)[0] for t in range(20)]
    assert np.allclose(batch, one, atol=1e-6)


def test_one_pass_sampling_scores_exactly_what_log_prob_of_would():
    torch.manual_seed(0)
    pol = SokuPolicy(16, 2, TICKS)
    z = torch.randn(32, 2, 16)
    side = torch.zeros(32, dtype=torch.long)
    with torch.no_grad():
        act, lp = pol.act_and_score(z, side, 1.0, generator=torch.Generator().manual_seed(1))
        ref, _ = pol.log_prob_of(z, side, act)
    assert act.shape == (32, TICKS, 10)
    assert torch.allclose(lp, ref)


def test_a_window_pads_a_rounds_start_with_its_first_state():
    class T:
        def __init__(self, v):
            self.state = np.full((2, C), v, np.float32)
            self.proj = np.full((2, 8, 7), v, np.float32)
    w = Window(4, 3)
    s, p = w.push(T(1.0))
    assert s.shape == (4, 2, C) and p.shape == (4, 2, 3, 7) and (s == 1.0).all()
    w.push(T(2.0)); w.push(T(3.0)); w.push(T(4.0))
    s, _ = w.push(T(5.0))
    assert s[:, 0, 0].tolist() == [2.0, 3.0, 4.0, 5.0]


def test_ppo_update_takes_the_behaviour_log_probs_when_given():
    torch.manual_seed(0)
    H, dim = 2, 16
    pol = SokuPolicy(dim, H, TICKS)
    obs = torch.randn(64, H, dim)
    side = torch.zeros(64, dtype=torch.long)
    with torch.no_grad():
        act = pol(obs, side, sample=True).actions
        lp, _ = pol.log_prob_of(obs, side, act)
    base = {"obs": obs, "act": act, "side": side, "adv": torch.randn(64), "ret": torch.randn(64),
            "value": torch.zeros(64)}
    cfg = PPOConfig(epochs=1, minibatches=1)
    stats = {}
    for name, extra in (("on", {}), ("stale", {"logp_old": lp - 1.0})):
        p = SokuPolicy(dim, H, TICKS); p.load_state_dict(pol.state_dict())
        ref = SokuPolicy(dim, H, TICKS); ref.load_state_dict(pol.state_dict())
        c = StateCritic(dim, H)
        stats[name] = ppo_update(p, c, torch.optim.SGD(p.parameters(), lr=0.0),
                                 torch.optim.SGD(c.parameters(), lr=0.0), {**base, **extra},
                                 cfg, ref, np.random.default_rng(0))
    # Behaviour log-probs one nat below the current policy's: every ratio is e and clipped.
    assert stats["on"]["clip_frac"] == pytest.approx(0.0, abs=1e-6)
    assert stats["stale"]["clip_frac"] > 0.9



def test_a_critic_warmup_update_moves_the_critic_and_not_the_policy():
    torch.manual_seed(0)
    H, dim = 2, 16
    pol = SokuPolicy(dim, H, TICKS)
    obs = torch.randn(64, H, dim)
    side = torch.zeros(64, dtype=torch.long)
    with torch.no_grad():
        act = pol(obs, side, sample=True).actions
    batch = {"obs": obs, "act": act, "side": side, "adv": torch.randn(64), "ret": torch.randn(64),
             "value": torch.zeros(64)}
    ref = SokuPolicy(dim, H, TICKS); ref.load_state_dict(pol.state_dict())
    before = {k: v.clone() for k, v in pol.state_dict().items()}
    c = StateCritic(dim, H)
    c_before = {k: v.clone() for k, v in c.state_dict().items()}
    ppo_update(pol, c, torch.optim.SGD(pol.parameters(), lr=0.1),
               torch.optim.SGD(c.parameters(), lr=0.1), batch, PPOConfig(epochs=1, minibatches=1),
               ref, np.random.default_rng(0), update_actor=False)
    assert all(torch.equal(v, before[k]) for k, v in pol.state_dict().items())
    assert any(not torch.equal(v, c_before[k]) for k, v in c.state_dict().items())


# ---- end to end ---------------------------------------------------------------------------------
def row(hp1: int, hp2: int, x: float) -> str:
    r = _row(p1_hp=str(hp1), p2_hp=str(hp2), p1_x=f"{x:.3f}")
    return ",".join(r[c] for c in HEADER)


LAUNCHES: list[tuple[int, int | None]] = []     # every (slot, level) a fake game was launched at


class LoopingFakeGame:
    """A game that plays forever: matches of two rounds, each round 7 decisions then a KO."""

    header = HEADER

    def row(self, hp1: int, hp2: int, x: float) -> str:
        return row(hp1, hp2, x)

    def __init__(self, k: int, level: int | None = None):
        self.k, self.level = k, level
        self.stop = threading.Event()
        LAUNCHES.append((k, level))

    def start(self) -> AgentLink:
        link = AgentLink()
        self.thread = threading.Thread(target=self._play, args=(link.port,), daemon=True)
        self.thread.start()
        link.accept(10.0)
        link.handshake(10.0)
        self.link = link
        return link

    def _play(self, port: int) -> None:
        try:
            s = socket.create_connection(("127.0.0.1", port))
            f = s.makefile("r")
            send = lambda line: s.sendall((line + "\n").encode())
            send(f"H 2 16 -1 3 {TICKS}")
            send("C " + ",".join(self.header))
            words = " ".join(["1"] * TICKS + ["16"] * TICKS)
            match = 0
            while not self.stop.is_set():
                match += 1
                send(f"M 16 {match % 20} 3 20 20")
                score = [0, 0]
                for rnd in range(2):
                    for i in range(7):
                        send(f"S 2 {rnd} {score[0]} {score[1]} {words} "
                             + self.row(10000 - 1000 * i, 10000 - 500 * i, 100.0 + i))
                        if not f.readline():
                            return
                    winner = (match + rnd) % 2
                    score[winner] += 1
                    ms = 5 if rnd == 1 else 3
                    hp = (0, 4000) if winner == 1 else (4000, 0)
                    send(f"S {ms} {rnd} {score[0]} {score[1]} {words} " + self.row(*hp, 150.0))
                    if not f.readline():
                        return
        except OSError:
            return

    def close(self) -> None:
        self.stop.set()
        self.link.close()


def make_init(tmp_path) -> tuple:
    H = 4
    obs = StateObs(np.zeros(33, np.float32), np.ones(33, np.float32),
                   np.zeros(7, np.float32), np.ones(7, np.float32), SLOTS)
    pol = SokuPolicy(obs.dim, H, TICKS)
    init = tmp_path / "init.pt"
    torch.save({"policy": pol.state_dict(), "obs": obs.state_dict(), "history": H,
                "ticks": TICKS, "slots": SLOTS}, init)
    rates = tmp_path / "rates.json"
    rates.write_text(json.dumps([0.05] * 10))
    return init, rates


def run_actor(run_dir, games=2, game=None):
    from scripts.vscom_actor import LearnerClient, play_game
    client = LearnerClient(run_dir, "test-actor", refresh_s=0.0)
    client.start()
    stats = {"decisions": 0, "rounds": 0, "failures": 0}
    ths = [threading.Thread(target=play_game,
                            args=(k, client, game or LoopingFakeGame, 0, stats),
                            daemon=True) for k in range(games)]
    for t in ths:
        t.start()
    return client, stats, ths


def test_learner_and_actor_train_to_the_budget_and_resume(tmp_path):
    from scripts.train_vscom_ppo import main as learner
    init, rates = make_init(tmp_path)
    run = tmp_path / "run"
    args = ["--run-dir", str(run), "--init", str(init), "--button-rates", str(rates),
            "--batch", "32", "--segment", "8", "--device", "cpu", "--ckpt-every", "1",
            "--snapshot-minutes", "0", "--done-linger", "7"]
    client, stats, ths = run_actor(run)
    assert learner(args + ["--budget", "64"]) == 0
    assert (run / "DONE").exists() and (run / "latest.pt").exists()
    ck = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
    assert ck["version"] >= 2 and ck["decisions"] >= 64
    assert any(r["won"] for r in ck["rounds"]) and any(r["lost"] for r in ck["rounds"])
    assert any(r["match_over"] for r in ck["rounds"])
    lines = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
    assert lines[-1]["version"] == ck["version"]
    assert all(l["samples"] >= 32 for l in lines)          # every update is a full fresh batch
    client.stop.wait(60)                                   # told `done` on the next ack
    assert client.stop.is_set()
    snaps = list(run.glob("policy_v*.pt"))
    assert snaps                                           # load_agent-format snapshots
    from sokubot.rl.policy_io import load_agent
    load_agent(snaps[0])

    # Resume: a bigger budget continues from the checkpoint, not from scratch. The new actor waits
    # for the new learner's address -- the first learner still listens inside this process, and the
    # nonce check is what would refuse it if the actor got there first.
    (run / "DONE").unlink()
    old = (run / "learner.addr").read_text()
    started = {}

    def actor_when_address_changes():
        while (run / "learner.addr").read_text() == old:
            time.sleep(0.2)
        started["client"] = run_actor(run)[0]
    threading.Thread(target=actor_when_address_changes, daemon=True).start()
    assert learner(args + ["--budget", "128"]) == 0
    ck2 = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
    assert ck2["version"] > ck["version"] and ck2["decisions"] >= 128
    started["client"].stop.wait(60)


def test_an_actor_that_starts_after_the_run_is_done_exits(tmp_path):
    """A queued array task that starts after the learner finished must not retry a dead address
    (13 bcppo-s0 tasks did, on ~440 cores, 2026-10-06)."""
    from scripts.vscom_actor import LearnerClient
    with socket.socket() as s:                    # a port nobody listens on
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    (tmp_path / "learner.addr").write_text(f"127.0.0.1 {port} abc")
    (tmp_path / "DONE").write_text("64 decisions, version 2")
    client = LearnerClient(tmp_path, "late-actor", refresh_s=0.0)
    t0 = time.time()
    client.start()
    assert client.stop.wait(5)
    assert time.time() - t0 < 5 and not client.ready.is_set()


def test_continue_from_starts_a_new_run_with_a_fresh_schedule(tmp_path):
    """--continue-from: a new run dir that carries on from another run's checkpoint (policy, BC
    reference, decision count, duals) but with a fresh lr schedule and its own round history."""
    from scripts.train_vscom_ppo import main as learner
    init, rates = make_init(tmp_path)
    common = ["--init", str(init), "--button-rates", str(rates), "--batch", "32", "--segment", "8",
              "--device", "cpu", "--ckpt-every", "1", "--snapshot-minutes", "0",
              "--done-linger", "7", "--target-kl", "1000"]     # every epoch runs: exact schedules
    src = tmp_path / "src"
    client = run_actor(src)[0]
    assert learner(["--run-dir", str(src), *common, "--budget", "64"]) == 0
    client.stop.wait(60)
    ck = torch.load(src / "latest.pt", map_location="cpu", weights_only=False)
    src_log = [json.loads(l) for l in (src / "log.jsonl").read_text().splitlines()]
    assert src_log[-1]["lr"] < 1e-5                          # the source's schedule ran out
    ck["btn_floor"]["log_alpha"].fill_(1.5)                  # a dual that had wound up, as s0's did
    torch.save(ck, src / "latest.pt")

    for name, extra in (("new", []), ("loose", ["--button-tolerance", "4", "--fresh-button-dual"])):
        new = tmp_path / name
        client = run_actor(new)[0]
        assert learner(["--run-dir", str(new), *common, "--budget", "160",
                        "--continue-from", str(src / "latest.pt"), *extra]) == 0
        client.stop.wait(60)
        ck2 = torch.load(new / "latest.pt", map_location="cpu", weights_only=False)
        assert ck2["version"] > ck["version"] and ck2["decisions"] >= 160
        assert ck2["rounds"] and all(r["version"] >= ck["version"] for r in ck2["rounds"])
        assert all(torch.equal(v, ck["reference"][k]) for k, v in ck2["reference"].items())
        assert ck2["sched"]["T_max"] == (160 - 64) // 32 * 4 * 4     # over the rest of the budget
        log = [json.loads(l) for l in (new / "log.jsonl").read_text().splitlines()]
        # One update into a fresh 48-step cosine from 1e-4: 7.6e-5. Stepping on from the source's
        # decayed lr instead would stay below 1e-5.
        assert log[0]["version"] == ck["version"] + 1 and log[0]["lr"] > 7e-5
        assert json.loads((new / "config.json").read_text())["init"] == ck["init"]
        dual = float(ck2["btn_floor"]["log_alpha"].max())
        assert (dual < -3.0) if extra else (dual > 1.0)
    assert len(src_log) == len((src / "log.jsonl").read_text().splitlines())  # source untouched


# ---- a continuation onto the bullet threat inputs (2026-10-07) ----------------------------------
def _hand_header(slots: int = 8) -> list[str]:
    """The capture row as the vs-COM DLL writes it now: the policy's 8 projectile slots (what the
    threat inputs read) and both card hands (what the matchup inputs read)."""
    from sokubot.data.state import HAND_COLUMNS
    from test_state_loader import _BASE_COLS, _PROJ_FIELDS, _STATE_COLS
    proj = [c for p in (1, 2) for c in ([f"p{p}_proj_n", f"p{p}_proj_hb", f"p{p}_proj_raw"]
                                        + [f"p{p}_pr{k}_{f}" for k in range(slots)
                                           for f in _PROJ_FIELDS])]
    return (_BASE_COLS + _STATE_COLS + ["battle_frame"] + proj
            + [f"p{i}_{c}" for i in (1, 2) for c in HAND_COLUMNS])


class HandFakeGame(LoopingFakeGame):
    """LoopingFakeGame with hands and 8 slots, an opponent bullet on P1 every other decision (the
    threat inputs read it), and P1's guard turning on the decisions in between (ranged blocks:
    the opponent stands ~0.6 stage widths away)."""

    header = _hand_header()

    def row(self, hp1: int, hp2: int, x: float) -> str:
        r = {c: "0" for c in self.header}
        r.update({k: v for k, v in _row(p1_hp=str(hp1), p2_hp=str(hp2),
                                          p1_x=f"{x:.3f}").items() if k in r})
        if round(x) % 2:
            r.update({"p2_proj_n": "1", "p2_proj_hb": "1", "p2_pr0_x": f"{x + 20:.3f}",
                      "p2_pr0_y": "60", "p2_pr0_hb": "1"})
        else:
            r["p1_guarding"] = "1"
        return ",".join(r[c] for c in self.header)


def test_a_learner_checkpoint_widened_to_threat_inputs_continues_exactly(tmp_path):
    """widen_policy --learner, then --continue-from: the same actions, KL and values at the start,
    Adam moments that fit, actors that build the 300-wide observation, a schedule that follows
    --schedule-budget, and the ranged reward and its counts."""
    from scripts.train_vscom_ppo import main as learner
    from scripts.widen_policy import main as widen_main
    from sokubot.rl import threat
    from sokubot.rl.extra import DEFAULT, THREAT, extra_dim
    from sokubot.rl.matchup import N_EXTRA
    from sokubot.rl.policy_io import load_agent
    H = 4
    obs = StateObs(np.zeros(33, np.float32), np.ones(33, np.float32), np.zeros(7, np.float32),
                   np.ones(7, np.float32), 8, n_extra=N_EXTRA)
    init = tmp_path / "init.pt"
    torch.save({"policy": SokuPolicy(obs.dim, H, TICKS).state_dict(), "obs": obs.state_dict(),
                "history": H, "ticks": TICKS, "slots": 8, "obs_extra": N_EXTRA,
                "obs_spec": DEFAULT}, init)
    rates = tmp_path / "rates.json"
    rates.write_text(json.dumps([0.05] * 10))
    common = ["--button-rates", str(rates), "--batch", "32", "--segment", "8", "--device", "cpu",
              "--ckpt-every", "1", "--snapshot-minutes", "0", "--done-linger", "7",
              "--target-kl", "1000"]
    src = tmp_path / "src"
    client = run_actor(src, game=HandFakeGame)[0]
    assert learner(["--run-dir", str(src), "--init", str(init), *common, "--budget", "64"]) == 0
    client.stop.wait(60)
    ck = torch.load(src / "latest.pt", map_location="cpu", weights_only=False)

    wide_path, wide_init = tmp_path / "wide.pt", tmp_path / "init-threat.pt"
    assert widen_main(["--learner", "--init", str(src / "latest.pt"), "--out", str(wide_path),
                       "--init-out", str(wide_init), "--spec", THREAT]) == 0
    wide = torch.load(wide_path, map_location="cpu", weights_only=False)
    old, new = obs.dim, obs.dim + threat.N_THREAT
    assert wide["init"] == str(wide_init) and load_agent(wide_init)[1].spec == THREAT

    # The same function, whatever the threat inputs say.
    torch.manual_seed(1)
    x = torch.randn(16, H, old)
    xw = torch.cat([x, torch.rand(16, H, threat.N_THREAT) * 2], -1)
    side = torch.zeros(16, dtype=torch.long)
    for key in ("policy", "reference"):
        a, b = SokuPolicy(old, H, TICKS), SokuPolicy(new, H, TICKS)
        a.load_state_dict(ck[key]), b.load_state_dict(wide[key])
        for u, v in zip(a.logits(x, side), b.logits(xw, side)):
            assert (u - v).abs().max() < 1e-5
    ca, cb = StateCritic(old, H), StateCritic(new, H)
    ca.load_state_dict(ck["critic"]), cb.load_state_dict(wide["critic"])
    assert torch.allclose(ca.value(x), cb.value(xw), atol=1e-5)

    new_cols = lambda sd: sd["trunk.0.weight"].view(-1, H, new)[:, :, old:]
    assert new_cols(wide["policy"]).abs().sum() == 0

    run = tmp_path / "threat"
    client = run_actor(run, game=HandFakeGame)[0]
    assert learner(["--run-dir", str(run), *common, "--budget", "160", "--schedule-budget", "224",
                    "--continue-from", str(wide_path), "--ranged-taken", "-0.5",
                    "--ranged-block", "0.01"]) == 0
    client.stop.wait(60)
    paid = client.meta["reward"]                                 # what the actors scored with
    assert (paid.ranged_taken, paid.ranged_block) == (-0.5, 0.01)
    assert client.obs.spec == THREAT
    ck2 = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
    assert ck2["decisions"] >= 160 and ck2["init"] == str(wide_init)
    assert ck2["sched"]["T_max"] == (224 - 64) // 32 * 4 * 4     # the longer run's lr curve
    assert new_cols(ck2["policy"]).abs().sum() > 0               # the threat inputs reached it
    assert all(torch.equal(v, wide["reference"][k]) for k, v in ck2["reference"].items())
    snap = load_agent(sorted(run.glob("policy_v*.pt"))[-1])
    assert snap[1].spec == THREAT and snap[1].n_extra == extra_dim(THREAT)
    log = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
    assert all(l["ranged_lost_per_dec"] > 0 and l["ranged_blocks_per_dec"] > 0 for l in log)
    assert all(l["far_steps_per_dec"] == pytest.approx(1.0) for l in log)   # P2 stands at 800
    cfg = json.loads((run / "config.json").read_text())["args"]
    assert cfg["ranged_taken"] == -0.5 and cfg["ranged_block"] == 0.01


# --- temperature in the loop: PPO scores what the actors SAMPLED (sharpened by a per-step T) ---------
def _tempered_batch(pol, temps, seed=0):
    torch.manual_seed(seed)
    n = len(temps)
    obs = torch.randn(n, 2, 16)
    side = torch.zeros(n, dtype=torch.long)
    with torch.no_grad():
        # each row sampled exactly as an actor does: one row, its own temperature, behaviour log-prob
        acts, lps = [], []
        for i, t in enumerate(temps):
            a, lp = pol.act_and_score(obs[i:i + 1], side[i:i + 1], 0.0,
                                      generator=torch.Generator().manual_seed(seed * 100 + i), temp=float(t))
            acts.append(a[0]); lps.append(lp[0])
    return obs, side, torch.stack(acts), torch.stack(lps)


def test_actor_logp_under_temp_equals_learner_logp_with_the_temperature_set():
    """The ratio is 1 at the behaviour weights only if the learner re-scores under the same T."""
    pol = SokuPolicy(16, 2, TICKS)
    temps = np.array([1.0, 0.5, 0.4, 0.6, 0.5, 1.0, 0.4, 0.5])
    obs, side, act, lp_actor = _tempered_batch(pol, temps)
    with torch.no_grad():
        pol.temperature = torch.tensor(temps, dtype=torch.float32)[:, None, None]
        lp_learner, _ = pol.log_prob_of(obs, side, act)
        pol.temperature = 1.0
        lp_plain, _ = pol.log_prob_of(obs, side, act)
    assert torch.allclose(lp_actor, lp_learner, atol=1e-5)
    assert not torch.allclose(lp_actor[temps != 1.0], lp_plain[temps != 1.0], atol=1e-3)   # T matters


def test_ppo_update_with_temps_has_unit_ratios_and_restores_the_policys_temperature():
    pol = SokuPolicy(16, 2, TICKS)
    temps = np.array([0.5, 0.4, 0.6, 1.0] * 16)
    obs, side, act, lp = _tempered_batch(pol, temps)
    base = {"obs": obs, "act": act, "side": side, "adv": torch.randn(len(temps)),
            "ret": torch.randn(len(temps)), "value": torch.zeros(len(temps)), "logp_old": lp}
    cfg = PPOConfig(epochs=1, minibatches=1)
    out = {}
    for name, extra in (("tempered", {"temp": torch.tensor(temps, dtype=torch.float32)}), ("plain", {})):
        p = SokuPolicy(16, 2, TICKS); p.load_state_dict(pol.state_dict())
        ref = SokuPolicy(16, 2, TICKS); ref.load_state_dict(pol.state_dict())
        c = StateCritic(16, 2)
        out[name] = ppo_update(p, c, torch.optim.SGD(p.parameters(), lr=0.0),
                               torch.optim.SGD(c.parameters(), lr=0.0), {**base, **extra}, cfg, ref,
                               np.random.default_rng(0))
        assert p.temperature == 1.0 and ref.temperature == 1.0       # nothing leaks into the next call
    # Scored at the temperature it was sampled at, the behaviour ratio is 1 and nothing is clipped;
    # scored as plain T=1 it is off by the sharpening on the rows that were sharpened.
    assert out["tempered"]["clip_frac"] == pytest.approx(0.0, abs=1e-6)
    assert out["tempered"]["kl"] == pytest.approx(0.0, abs=1e-5)
    assert out["plain"]["kl"] > out["tempered"]["kl"] + 1e-4


def test_segments_carry_the_sampling_temperature():
    cfg = StateRewardConfig()
    b = SegmentBuilder(2, cfg)
    s = round_states(3)
    for i, t in enumerate((0.5, None)):
        b.add(np.zeros((2, 16), np.float32), np.zeros((TICKS, 10), np.uint8), -1.0, s[i], s[i + 1],
              np.zeros((2, 10)), 0.0, False, 3, t)
    seg = b.pop(np.zeros((2, 16), np.float32))
    assert seg["temp"].tolist() == [0.5, 1.0]
    b2 = SegmentBuilder(1, cfg)
    b2.add(np.zeros((2, 16), np.float32), np.zeros((TICKS, 10), np.uint8), -1.0, s[0], s[1],
           np.zeros((2, 10)), 0.0, False, 3)
    assert "temp" not in b2.pop(np.zeros((2, 16), np.float32))        # old actors: no key at all


def test_separate_direction_and_button_temperatures_round_trip_through_ppo():
    """A (t_dir, t_btn) pair: the actor's log-prob equals the learner's re-score, ratios are 1, and the
    pair really changes the distribution (direction and button temperatures are not interchangeable)."""
    torch.manual_seed(0)
    pol = SokuPolicy(16, 2, TICKS)
    n = 48
    td = np.array([0.3, 0.5, 1.0, 0.3] * 12, np.float32)
    tb = np.array([0.6, 0.6, 0.5, 1.0] * 12, np.float32)
    obs = torch.randn(n, 2, 16)
    side = torch.zeros(n, dtype=torch.long)
    acts, lps = [], []
    with torch.no_grad():
        for i in range(n):
            a, lp = pol.act_and_score(obs[i:i + 1], side[i:i + 1], 0.0,
                                      generator=torch.Generator().manual_seed(i), temp=(float(td[i]), float(tb[i])))
            acts.append(a[0]); lps.append(lp[0])
    act, lp = torch.stack(acts), torch.stack(lps)
    base = {"obs": obs, "act": act, "side": side, "adv": torch.randn(n), "ret": torch.randn(n),
            "value": torch.zeros(n), "logp_old": lp,
            "temp": torch.from_numpy(td), "temp_btn": torch.from_numpy(tb)}
    out = {}
    for name, b in (("pair", base), ("dir_only", {k: v for k, v in base.items() if k != "temp_btn"})):
        p = SokuPolicy(16, 2, TICKS); p.load_state_dict(pol.state_dict())
        ref = SokuPolicy(16, 2, TICKS); ref.load_state_dict(pol.state_dict())
        c = StateCritic(16, 2)
        out[name] = ppo_update(p, c, torch.optim.SGD(p.parameters(), lr=0.0),
                               torch.optim.SGD(c.parameters(), lr=0.0), b, PPOConfig(epochs=1, minibatches=1),
                               ref, np.random.default_rng(0))
        assert p.temperature == 1.0 and p.temperature_btn is None and ref.temperature_btn is None
    assert out["pair"]["kl"] == pytest.approx(0.0, abs=1e-5) and out["pair"]["clip_frac"] == pytest.approx(0.0, abs=1e-6)
    assert out["dir_only"]["kl"] > 1e-4        # without temp_btn the buttons are scored at the direction temperature


def test_segment_builder_records_a_temperature_pair():
    cfg = StateRewardConfig()
    b = SegmentBuilder(2, cfg)
    s = round_states(3)
    for i, t in enumerate(((0.3, 0.6), 0.5)):
        b.add(np.zeros((2, 16), np.float32), np.zeros((TICKS, 10), np.uint8), -1.0, s[i], s[i + 1],
              np.zeros((2, 10)), 0.0, False, 3, t)
    seg = b.pop(np.zeros((2, 16), np.float32))
    assert seg["temp"].tolist() == pytest.approx([0.3, 0.5]) and seg["temp_btn"].tolist() == pytest.approx([0.6, 0.5])


class VersusFakeGame(LoopingFakeGame):
    """The same loop, but it counts the lines the agent sent: a versus slot must answer with B lines
    (both chairs), a COM slot with A lines."""
    replies: list = []

    def __init__(self, k, level=None, opp_char=None):
        super().__init__(k, level)
        self.opp_char = opp_char

    def _play(self, port: int) -> None:
        try:
            s = socket.create_connection(("127.0.0.1", port))
            f = s.makefile("r")
            send = lambda line: s.sendall((line + "\n").encode())       # noqa: E731
            send(f"H 2 16 -1 3 {TICKS}")
            send("C " + ",".join(self.header))
            words = " ".join(["1"] * TICKS + ["16"] * TICKS)
            match = 0
            while not self.stop.is_set():
                match += 1
                send(f"M 16 {match % 20} 3 20 20")
                score = [0, 0]
                for rnd in range(2):
                    for i in range(7):
                        send(f"S 2 {rnd} {score[0]} {score[1]} {words} "
                             + self.row(10000 - 1000 * i, 10000 - 500 * i, 100.0 + i))
                        line = f.readline()
                        if not line:
                            return
                        VersusFakeGame.replies.append(line.split()[0])
                    winner = (match + rnd) % 2
                    score[winner] += 1
                    hp = (0, 4000) if winner == 1 else (4000, 0)
                    send(f"S {5 if rnd == 1 else 3} {rnd} {score[0]} {score[1]} {words} " + self.row(*hp, 150.0))
                    if not f.readline():
                        return
        except OSError:
            return


class StubOpp:
    """Stands in for scripts.vscom_actor.Opponent: the agent of the second chair."""
    char = 7

    class _Agent:
        resets = 0

        def reset(self):
            StubOpp._Agent.resets += 1

        def act(self, t):
            return np.full(TICKS, 3, np.uint16)

    def make_agent(self):
        return self._Agent()


def test_a_versus_slot_answers_with_both_chairs_and_resets_the_opponent_each_round(tmp_path):
    from scripts.train_vscom_ppo import main as learner
    from scripts.vscom_actor import LearnerClient, play_game
    init, rates = make_init(tmp_path)
    run = tmp_path / "run"
    VersusFakeGame.replies = []
    client = LearnerClient(run, "versus-actor", refresh_s=0.0)
    client.start()
    stats = {"decisions": 0, "rounds": 0, "failures": 0, "temp_steps": 0, "temp_far": 0}
    th = threading.Thread(target=play_game, args=(0, client, VersusFakeGame, 0, stats),
                          kwargs={"opp": StubOpp()}, daemon=True)
    th.start()
    args = ["--run-dir", str(run), "--init", str(init), "--button-rates", str(rates),
            "--batch", "32", "--segment", "8", "--device", "cpu", "--ckpt-every", "1",
            "--snapshot-minutes", "0", "--done-linger", "7", "--budget", "64"]
    assert learner(args) == 0
    assert stats["decisions"] >= 64 and stats["rounds"] >= 4
    assert VersusFakeGame.replies and set(VersusFakeGame.replies) == {"B"}
    assert StubOpp._Agent.resets >= stats["rounds"]            # one reset per round start
    client.stop.wait(60)


def test_opponent_spec_parsing():
    from scripts.vscom_actor import Opponent
    o = Opponent("~/x/bc-yuyuko-s0.pt|7|else:0.2:0.6")
    assert o.char == 7 and o.temp_rule == "else:0.2:0.6" and o.path.name == "bc-yuyuko-s0.pt"
    assert Opponent("a.pt|16").temp_rule == ""
    with pytest.raises(ValueError):
        Opponent("only-a-path.pt")
