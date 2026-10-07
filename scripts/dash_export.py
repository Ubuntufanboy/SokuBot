"""Training curves for the SokuBot Live page, as one JSON document on stdout.

    python -m scripts.dash_export --runs bcppo-s0,bcppo-s1,bcppo-s0-sq,bcppo-s0-sqloose

Per run: its progress (decisions, budget, rate, done) and, per 1M-decision bin, the rounds won and
played against each of the 20 COM characters plus matches won and played. Rounds are placed on the
decision axis by the weights version they were played with (log.jsonl maps version -> decisions).
A continuation run (--continue-from) names its parent, so the page can draw it after the parent.

Cheap enough to run on the login node at every sync: one torch.load per run (checkpoints are
written atomically, so a read never sees half a file).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

BIN = 1_000_000


def run_doc(root: Path, run: str) -> dict:
    d = root / f"vscom-{run}"
    doc: dict = {"run": run, "state": "queued", "decisions": 0}
    cfg = d / "config.json"
    if cfg.exists():
        args = json.loads(cfg.read_text()).get("args", {})
        doc["budget"] = float(args.get("budget") or 0)
        cont = args.get("continue_from")
        if cont:
            doc["parent"] = Path(cont).parent.name.removeprefix("vscom-")
        doc["kl_ref_coef"] = args.get("kl_ref_coef")
        doc["button_tolerance"] = args.get("button_tolerance")
        doc["p2_char_weights"] = args.get("p2_char_weights") or ""
    log = d / "log.jsonl"
    dec: dict[int, int] = {}
    last = None
    if log.exists():
        for line in log.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                dec[rec["version"]] = rec["decisions"]
                last = rec
    if last:
        doc.update(decisions=last["decisions"], version=last["version"],
                   rate=round(last.get("decisions_per_s", 0.0)), state="running",
                   log_age_s=round(time.time() - log.stat().st_mtime))
    if (d / "DONE").exists():
        doc["state"] = "done"
    latest = d / "latest.pt"
    if not latest.exists() or not dec:
        return doc
    import torch
    ck = torch.load(latest, map_location="cpu", weights_only=False)
    first_v = min(dec)
    start = dec[first_v] - (last or {}).get("samples", 0) if first_v > 1 else 0
    bins: dict[int, list] = {}
    for r in ck.get("rounds", []):
        x = dec.get(r["version"], start if r["version"] < first_v else None)
        if x is None:                                    # a version past the last logged update
            x = last["decisions"]
        b = bins.setdefault(int(x // BIN), [[0] * 20, [0] * 20, 0, 0])
        c = int(r["opponent"])
        b[0][c] += int(r["won"])
        b[1][c] += 1
        if r.get("match_over"):
            b[3] += 1
            b[2] += int(r.get("match_won", False))
    if bins:
        lo, hi = min(bins), max(bins)
        empty = [[0] * 20, [0] * 20, 0, 0]
        rows = [bins.get(i, empty) for i in range(lo, hi + 1)]
        doc["bins"] = {"start": lo, "width": BIN,
                       "won": [r[0] for r in rows], "played": [r[1] for r in rows],
                       "matches_won": [r[2] for r in rows], "matches": [r[3] for r in rows]}
    doc["rounds_total"] = len(ck.get("rounds", []))
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", required=True, help="comma-separated run names (vscom-<name> dirs)")
    ap.add_argument("--root", type=Path, default=Path("~/sokubot-runs").expanduser())
    a = ap.parse_args(argv)
    out = {"exported_at": time.time(), "runs": []}
    for run in a.runs.split(","):
        try:
            out["runs"].append(run_doc(a.root, run.strip()))
        except Exception as e:                       # noqa: BLE001 -- one bad run, not the page
            out["runs"].append({"run": run.strip(), "state": "error", "error": f"{type(e).__name__}: {e}"})
    json.dump(out, sys.stdout, separators=(",", ":"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
