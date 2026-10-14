#!/usr/bin/env python3
"""Export eval dirs to the dashboard's push-arms schema (stdout JSON). Stdlib only.
usage: dash_arms.py META.json DIR [DIR...]
META: {"<arm>": {"name":..., "desc":..., "status":..., "order": n}, ...}; arms not in META are skipped."""
import glob, json, os, re, sys

meta = json.load(open(sys.argv[1]))
arms = {}
for d in sys.argv[2:]:
    for f in glob.glob(os.path.join(d, "*.rounds.jsonl")):
        m = re.match(r"(.+)_L(\d)_c(\d+)\.rounds\.jsonl$", os.path.basename(f))
        if not m or m.group(1) not in meta:
            continue
        arm, ch = m.group(1), m.group(3)
        a = arms.setdefault(arm, {"cells": set(), "won": 0, "played": 0, "hp20_wins": 0, "dealt": 0.0,
                                  "taken": 0.0, "per_char": {}})
        for line in open(f):
            try:
                r = json.loads(line)
            except Exception:
                continue
            a["cells"].add(ch); a["played"] += 1; a["won"] += bool(r["won"])
            a["hp20_wins"] += bool(r["won"]) and r["p1_hp"] >= 0.2
            a["dealt"] += 1 - r["p2_hp"]; a["taken"] += 1 - r["p1_hp"]
            pc = a["per_char"].setdefault(ch, [0, 0]); pc[0] += bool(r["won"]); pc[1] += 1
out = {}
for arm, a in arms.items():
    n = max(a["played"], 1)
    out[arm] = dict(meta[arm], cells=len(a["cells"]), won=a["won"], played=a["played"], hp20_wins=a["hp20_wins"],
                    dmg_dealt=round(a["dealt"] / n, 3), dmg_taken=round(a["taken"] / n, 3), per_char=a["per_char"])
print(json.dumps({"arms": out}))
