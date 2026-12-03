"""The COM difficulty curriculum: when a stage advances, and the learner/actor loop that obeys it."""
from __future__ import annotations

import json

from sokubot.rl.real_ppo import Curriculum
import test_real_ppo
from test_real_ppo import make_init, run_actor


def rounds(n, won_every, level, opponent=7, version=10, probe=False):
    return [{"won": i % won_every == 0, "opponent": opponent, "level": level, "version": version,
             "probe": probe} for i in range(n)]


def test_a_stage_needs_a_full_window_at_the_rate():
    c = Curriculum((0, 1, 2, 3), rate=0.5, window=10, max_decisions=1e9)
    assert c.step(rounds(9, 1, 0), 20, 100) is None          # 9 < window
    assert c.step(rounds(10, 3, 0), 20, 100) is None         # 4/10 < 0.5
    why = c.step(rounds(10, 2, 0), 20, 100)                  # 5/10
    assert why and c.level == 1 and c.start_version == 20 and c.start_decisions == 100


def test_only_this_stages_character_level_and_training_games_count():
    c = Curriculum((0, 3), rate=0.5, window=10, max_decisions=1e9, character=7, start_version=10)
    noise = (rounds(50, 1, 0, opponent=4)                     # another character
             + rounds(50, 1, 3)                               # another level
             + rounds(50, 1, 0, probe=True)                   # the probe game
             + rounds(50, 1, 0, version=9))                   # before this stage began
    assert c.gate(noise) == (0, None) and c.step(noise, 30, 0) is None
    c_any = Curriculum((0, 3), rate=0.5, window=10, max_decisions=1e9, character=-1)
    assert c_any.gate(rounds(10, 1, 0, opponent=4))[0] == 10


def test_a_stage_out_of_reach_ends_at_its_cap_and_the_last_stage_never_ends():
    c = Curriculum((0, 3), rate=0.9, window=10, max_decisions=1000)
    assert c.step(rounds(10, 5, 0), 5, 999) is None
    assert "cap" in c.step(rounds(10, 5, 0), 6, 1000) and c.level == 3 and c.final
    assert c.step(rounds(100, 1, 3, version=7), 8, 10 ** 9) is None


def test_the_learner_moves_the_level_and_actors_relaunch_at_a_match_boundary(tmp_path):
    from scripts.train_vscom_ppo import main as learner
    init, rates = make_init(tmp_path)
    run = tmp_path / "run"
    test_real_ppo.LAUNCHES.clear()
    client, stats, ths = run_actor(run)
    # The fake game's P1 wins half its rounds against every opponent: a 0.3 gate on 16 rounds of
    # any character passes at once, so level 0 must give way to 3 within the budget.
    assert learner(["--run-dir", str(run), "--init", str(init), "--button-rates", str(rates),
                    "--batch", "32", "--segment", "8", "--device", "cpu", "--ckpt-every", "1",
                    "--snapshot-minutes", "0", "--done-linger", "7", "--budget", "512",
                    "--level-schedule", "0,3", "--advance-rate", "0.3", "--advance-window", "16",
                    "--curriculum-char", "-1", "--prev-level-frac", "0",
                    "--snapshot-at", "0.0001e6"]) == 0
    assert (run / "policy_at_0.0001M.pt").exists()          # the first update that crosses 100
    lines = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
    # How many rounds are buffered before the first update depends on the machine, so the stage
    # can pass at update 1: what is guaranteed is that play STARTS at level 0 and ends at 3.
    assert lines[-1]["level"] == 3 and lines[-1]["stage"] == 1
    launched = [lv for _, lv in test_real_ppo.LAUNCHES]
    assert launched[0] == 0 and 3 in launched                 # relaunched at the new level
    import torch
    ck = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
    assert ck["curriculum"]["stage"] == 1
    levels = {r["level"] for r in ck["rounds"]}
    assert levels == {0, 3}                                   # every round says where it was played
    client.stop.wait(60)


def test_a_share_of_slots_stays_one_stage_back():
    from scripts.vscom_actor import holds_back
    back = [holds_back(s, k, 0.25) for s in range(40 * 4) for k in range(2)]
    assert 0.18 < sum(back) / len(back) < 0.32
    assert back == [holds_back(s, k, 0.25) for s in range(40 * 4) for k in range(2)]
    assert not any(holds_back(s, k, 0.0) for s in range(160) for k in range(2))
