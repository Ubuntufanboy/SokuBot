"""Behaviour cloning on the sokureplays bank: windows like the live Window, and a smoke run."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from sokubot.data.state import HAND_COLUMNS, STATE_CHANNELS
from scripts.train_bc_state import window_index


def test_windows_reset_at_rounds_and_pad_like_the_live_window():
    from sokubot.env.vscom import Tick
    from sokubot.rl.real_ppo import Window
    H = 4
    # Two rounds of 6 and 3 decisions; state channel 0 carries the global decision index.
    r0 = torch.tensor([0] * 6 + [6] * 3)
    want = []
    for a, b in ((0, 6), (6, 9)):
        w = Window(H, 2)
        for i in range(a, b):
            st = np.zeros((2, len(STATE_CHANNELS)), np.float32)
            st[0, 0] = i
            s, _ = w.push(Tick(2, 0, (0, 0), np.zeros((2, 5), np.uint16), st,
                               np.zeros((2, 2, 7), np.float32), (1, 1)))
            want.append(s[:, 0, 0].astype(int).tolist())
    got = window_index(torch.arange(9), r0, H).tolist()
    assert got == want


def synthetic_bank(tmp_path):
    rng = np.random.default_rng(0)
    reps, S, P, Hh, A, R0, RID, total = [], [], [], [], [], [], [], 0
    for r in range(12):
        d = 200
        S.append(rng.normal(size=(d, 2, len(STATE_CHANNELS))).astype(np.float16))
        P.append(rng.normal(size=(d, 2, 8, 7)).astype(np.float16))
        h = np.zeros((d, 2, len(HAND_COLUMNS)), np.int16)
        h[:, :, 1] = h[:, :, 3] = 1
        h[:, :, 4], h[:, :, 5] = 207, 3
        Hh.append(h)
        a = (rng.random((d, 5, 10)) < 0.1).astype(np.uint8)
        a[..., 1] &= 1 - a[..., 0]                      # up/down and left/right never together
        a[..., 3] &= 1 - a[..., 2]
        A.append(a)
        R0.append(np.repeat([total, total + 100], 100).astype(np.int32))
        RID.append(np.full(d, r, np.int32))
        reps.append({"id": r, "side": r % 2, "chars": [16, 7], "league": "diamond", "opp": 7,
                     "player": 746115 if r < 6 else r, "weight": 1 / 12, "decisions": d,
                     "offset": total})
        total += d
    for k, v in (("S", S), ("P", P), ("H", Hh), ("A", A), ("R0", R0), ("RID", RID)):
        np.save(tmp_path / f"{k}.npy", np.concatenate(v))
    (tmp_path / "replays.json").write_text(json.dumps(reps))
    (tmp_path / "meta.json").write_text(json.dumps({"ticks": 5, "slots": 8, "pairing": "test"}))
    return tmp_path


def train(bank, out, *extra):
    from scripts.train_bc_state import main
    assert main(["--bank", str(bank), "--out", str(out), "--steps", "20", "--batch", "64",
                 "--eval-every", "10", "--val-samples", "300", "--val-frac", "0.25",
                 "--device", "cpu", *extra]) == 0


def test_a_short_training_run_on_a_synthetic_bank(tmp_path):
    out = tmp_path / "bc.pt"
    train(synthetic_bank(tmp_path), out)
    from sokubot.rl.policy_io import load_agent
    pol, obs, H, ticks, slots, ck = load_agent(out)
    assert obs.n_extra > 0 and H == 8 and ticks == 5 and len(ck["button_rates"]) == 10
    assert obs.spec == "matchup-v1"


def test_fine_tuning_onto_threat_inputs_starts_exactly_where_the_checkpoint_was(tmp_path):
    from sokubot.rl.extra import DEFAULT, THREAT
    from sokubot.rl.policy_io import load_agent
    bank = synthetic_bank(tmp_path)
    base = tmp_path / "bc.pt"
    train(bank, base)
    rec = torch.load(base, weights_only=False)["bc"]
    for spec, name in ((THREAT, "threat"), (None, "control")):
        out = tmp_path / f"ft-{name}.pt"
        train(bank, out, "--init", str(base), *(["--spec", spec] if spec else []))
        # Step 0 is the checkpoint itself, scored on its own held-out sample.
        step0 = json.loads(out.with_suffix(".json").read_text())["prior"]
        assert step0["nll"] == pytest.approx(rec["val"]["nll"], abs=1e-4)
        pol, obs, *_, ck = load_agent(out)
        assert obs.spec == (spec or DEFAULT)
        assert ck["bc"]["val_replays"] == rec["val_replays"] and ck["bc"]["init"] == str(base)
