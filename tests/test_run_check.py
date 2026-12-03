"""scripts/vscom_run_check.py: the Yuyuko-share check follows the run's own --p2-char-weights."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
GYM = "1.5,1.5,7.5,1.5,7.5,1.5,1.5,41.5,7.5,1.5,7.5,1.5,1.5,1.5,7.5,1.5,1.5,1.5,1.5,1.5"
SQUARED = ("1109,1136,1624,331,3422,342,1274,3102,2172,1648,2927,734,353,686,1253,807,1183,67,"
           "1673,56")


def check(tmp_path: Path, weights: str, yuyuko_share: float) -> str:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    (run / "config.json").write_text(json.dumps({"args": {"p2_char_weights": weights}}))
    (run / "log.jsonl").write_text("".join(
        json.dumps({"version": v, "decisions": 16384 * v, "decisions_per_s": 3000.0,
                    "btn_excess": 0.0, "btn_alpha_max": 0.02}) + "\n" for v in range(1, 12)))
    n = 1000
    k = round(n * yuyuko_share)
    torch.save({"rounds": [{"opponent": 7 if i < k else 0} for i in range(n)]}, run / "latest.pt")
    out = subprocess.run([sys.executable, str(ROOT / "scripts/vscom_run_check.py"), str(run)],
                         capture_output=True, text=True, check=True).stdout.strip()
    return out


def test_the_share_check_uses_the_runs_own_weights(tmp_path):
    assert check(tmp_path, GYM, 0.42).startswith("OK")
    assert check(tmp_path, GYM, 0.12).startswith("FAIL Yuyuko share")
    # The reweighted continuation asks for 12%: OK there, where the old fixed band failed it.
    assert check(tmp_path, SQUARED, 0.12).startswith("OK")
    assert check(tmp_path, SQUARED, 0.42).startswith("FAIL Yuyuko share")
    assert check(tmp_path, "", 0.05).startswith("OK")                     # uniform
