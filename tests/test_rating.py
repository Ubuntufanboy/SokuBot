"""Ratings: synthetic games with known skill, the TrueSkill pinning, and the Bradley-Terry fit."""
import math
import random

import pytest

pytest.importorskip("trueskill")

from sokubot.rating import records, skill
from sokubot.rating.records import Game


def synth(skills, n, seed=0, chair_elo=0.0):
    """n games per ordered pair; P(P1 wins) = logistic on the Elo gap (+ chair_elo)."""
    rng = random.Random(seed)
    games = []
    names = list(skills)
    for a in names:
        for b in names:
            if a == b:
                continue
            p = 1 / (1 + 10 ** (-(skills[a] - skills[b] + chair_elo) / 400))
            games += [Game(a, b, rng.random() < p) for _ in range(n)]
    return games


def test_trueskill_recovers_order_and_anchor_is_pinned():
    games = synth({"bc": 0, "mid": 150, "top": 400}, 120)
    r = skill.rate(games, anchors={"bc": (25.0, 0.3)}, orders=4)
    assert r["bc"]["mu"] == pytest.approx(25.0, abs=1e-6)
    assert r["bc"]["sigma"] == pytest.approx(0.3, abs=1e-6)
    assert r["bc"]["mu"] < r["mid"]["mu"] < r["top"]["mu"]
    # 400 Elo is about 0.91 win probability; TrueSkill's gap should land in that region
    assert 0.8 < skill.win_prob(r["top"], r["bc"]) <= 1.0


def test_bradley_terry_and_chair_term():
    games = synth({"a": 0, "b": 200, "c": 350}, 400, chair_elo=60)
    elo, h = skill.bradley_terry(games)
    assert elo["b"] - elo["a"] == pytest.approx(200, abs=35)
    assert elo["c"] - elo["a"] == pytest.approx(350, abs=40)
    assert h == pytest.approx(60, abs=25)


def test_chair_term_is_off_without_swapped_pairs():
    games = [Game("a", "b", True)] * 30 + [Game("a", "b", False)] * 10
    _, h = skill.bradley_terry(games)
    assert h == 0.0


def test_matches_from_rounds():
    rows = [{"game": 0, "round": 1, "score": [1, 0]}, {"game": 0, "round": 2, "score": [1, 1]},
            {"game": 0, "round": 3, "score": [1, 2]},
            {"game": 0, "round": 1, "score": [1, 0]}, {"game": 0, "round": 2, "score": [2, 0]},
            {"game": 0, "round": 1, "score": [0, 1]}]            # cut off
    assert records.matches_from_rounds(rows) == [(0, False), (0, True)]


def test_decoder_names():
    assert records.decoder_name() == "plain"
    assert records.decoder_name("else:0.3:0.6", "dir") == "T0.3/0.6+cd"
    assert records.decoder_name("else:0.5:0.5", "none") == "T0.5/0.5"


def test_parse_extra_and_labels():
    d = records.parse_extra("--temp-rule else:0.5:0.5 --couple dir --games 1 --versus --p2-policy /x/bc-cirno-s0.pt --seed 7")
    assert d["temp_rule"] == "else:0.5:0.5" and d["versus"] and d["p2_policy"].endswith("bc-cirno-s0.pt")


def test_residuals_flag_a_counter():
    games = synth({"a": 0, "b": 0, "c": 0}, 100)
    # c beats a every time though all three are 'equal' on paper
    games = [g for g in games if {g.p1, g.p2} != {"a", "c"}] + [Game("c", "a", True)] * 100 + [Game("a", "c", False)] * 100
    r = skill.rate(games, orders=2)
    top = skill.residuals(games, r)[0]
    assert {top["a"], top["b"]} == {"a", "c"} and abs(top["z"]) > 3


def test_play_log_becomes_games(tmp_path):
    import json
    reg = records.Registry(None)
    rows = [{"winner": "you", "sha256": "ab" * 32, "policy": "/x/a.pt", "temp_rule": "else:0.3:0.6", "couple": "dir",
             "p1_char": 5, "score": [1, 0], "match_over": False},
            {"winner": "bot", "sha256": "ab" * 32, "policy": "/x/a.pt", "temp_rule": "else:0.3:0.6", "couple": "dir",
             "p1_char": 5, "score": [1, 2], "match_over": True},
            {"winner": "-", "policy": "/x/a.pt", "p1_char": 5, "score": [1, 1]}]
    f = tmp_path / "play.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows))
    g = records.games_from_play_log(f, reg)
    assert [x.p1_won for x in g] == [True, False] and g[0].p1 == "human@Youmu" and g[0].p2 == "a@T0.3/0.6+cd"
    assert [x.p1_won for x in records.games_from_play_log(f, reg, "matches")] == [False]
