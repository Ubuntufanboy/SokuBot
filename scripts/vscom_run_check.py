"""Staged-launch checks for one gym run: prints 'OK <info>', 'WAIT <why>' or 'FAIL <why>'.

    python -m scripts.vscom_run_check ~/sokubot-runs/vscom-gymhand-s0

Used by ops/amarel/vscom_watchdog.slurm before it scales a run out, and on every pass after.
"""
import glob
import json
import math
import re
import sys
from pathlib import Path

run = Path(sys.argv[1])
log = run / "log.jsonl"
if not log.exists():
    print("WAIT no log.jsonl yet")
    sys.exit()
recs = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
fails = 0
for f in glob.glob(str(run / "actor-*.log")):
    fails += len(re.findall(r"\(failure \d+\)", Path(f).read_text(errors="replace")))
if fails >= 4:
    print(f"FAIL {fails} actor game failures")
    sys.exit()
if len(recs) < 10:
    print(f"WAIT {len(recs)} updates, {fails} game failures")
    sys.exit()
floor = math.exp(-4.0) * 1.01
violated = [r for r in recs if r.get("btn_excess", 0) > 0]
moved = max(r.get("btn_alpha_max", 0) for r in recs)
if len(violated) >= 5 and moved <= floor:
    print(f"FAIL spell cap dead: excess>0 in {len(violated)} updates, alpha max {moved:.4f}")
    sys.exit()
try:
    import torch
    ck = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
    rounds = ck.get("rounds", [])
except Exception as e:                       # mid-write: try again next loop
    print(f"WAIT latest.pt unreadable ({type(e).__name__})")
    sys.exit()
if len(rounds) < 60:
    print(f"WAIT {len(rounds)} rounds for the mix check")
    sys.exit()
yuy = sum(r["opponent"] == 7 for r in rounds) / len(rounds)
# The share the run asked for (its --p2-char-weights), not a fixed band: the reweighted
# continuations of 2026-10-06 give Yuyuko 12%, the gym runs 41.5%, uniform 5%.
try:
    w = [float(x) for x in json.loads((run / "config.json").read_text())["args"]
         .get("p2_char_weights", "").split(",") if x.strip()]
except (OSError, ValueError, KeyError, AttributeError):
    w = []
want = w[7] / sum(w) if len(w) == 20 and sum(w) > 0 else 0.05
tol = 4 * math.sqrt(want * (1 - want) / len(rounds)) + 0.02
if abs(yuy - want) > tol:
    print(f"FAIL Yuyuko share {yuy:.2f} of {len(rounds)} rounds, configured {want:.2f} "
          f"(weights not applied?)")
    sys.exit()
last = recs[-1]
print(f"OK v{last['version']} {last['decisions']:,} decisions, {last['decisions_per_s']:.0f}/s, "
      f"Yuyuko {yuy:.2f} of {len(rounds)} rounds, spell-cap alpha max {moved:.3f}, "
      f"{fails} game failures")
