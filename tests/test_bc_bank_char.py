"""build_bc_bank --char: which side of a (Cirno) replay gets cloned."""
from scripts.build_bc_bank import CIRNO, clone_record

REC = {"id": 1, "side": 1, "league": "diamond", "weight": 0.003, "player": 9}


def test_cirno_is_the_selection_record_unchanged():
    m = {"serverCharacter": 7, "clientCharacter": CIRNO}
    assert clone_record(REC, m, CIRNO) is REC


def test_the_other_character_is_cloned_from_its_own_side_with_equal_weight():
    for server, client, side in ((7, CIRNO, 0), (CIRNO, 7, 1)):
        r = clone_record(REC, {"serverCharacter": server, "clientCharacter": client}, 7)
        assert r["side"] == side and r["weight"] == 1.0 and r["char"] == 7
        assert r["league"] == "diamond" and REC["side"] == 1          # the input is not mutated


def test_replays_without_that_character_are_skipped():
    assert clone_record(REC, {"serverCharacter": 4, "clientCharacter": CIRNO}, 7) is None
