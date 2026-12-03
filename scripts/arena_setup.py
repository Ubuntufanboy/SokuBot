"""Lay out a self-play arena: starting checkpoints, the frozen cast, the fixed anchors, arena.json.

    python -m scripts.arena_setup --sp ~/sokubot-runs/arena/sp
    python -m scripts.arena_setup --sp ~/sokubot-runs/arena/smoke-sp --smoke   # PPO still running

Per character: `<sp>/start/<name>.pt`, a full training checkpoint the self-play learner continues
from (policy, critic, optimisers, BC reference, duals), and `<sp>/cast/<name>.pt`, that same policy
frozen, an eval opponent. A non-Cirno character starts from its finished PPO-vs-COM run. Cirno
starts from sp1-3M (the strongest tested): the sp1 learner's training state with the policy
weights replaced by the sp1-3M snapshot's.

--smoke takes each unfinished PPO run's latest.pt as it stands, and tiny thresholds, so the whole
arena -- catch-up, snapshots, the stop, the playoff -- runs in minutes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from sokubot.arena import roster

SMOKE_CONFIG = {"window": 8, "check_every": 4, "floor": 0.55, "catchup_games": 4, "snapshot_every": 6,
                "eval_target": 4, "block": 2}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def policy_file(ck: dict) -> dict:
    """The load_agent format of a training checkpoint's policy."""
    from sokubot.rl.policy_io import load_agent
    _, obs, H, ticks, slots, _ = load_agent(Path(ck["init"]), "cpu")
    return {"policy": {k: v.cpu() for k, v in ck["policy"].items()}, "obs": obs.state_dict(), "history": H,
            "ticks": ticks, "slots": slots, "obs_extra": obs.n_extra, "obs_spec": obs.spec,
            "version": ck["version"], "decisions": ck["decisions"], "init": ck["init"]}


def main(argv: list[str] | None = None) -> int:
    home = Path.home()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sp", type=Path, required=True)
    ap.add_argument("--arena", type=Path, default=home / "sokubot-runs/arena")
    ap.add_argument("--cirno-train", type=Path, default=home / "sokubot-runs/sp1/latest.pt")
    ap.add_argument("--cirno-policy", type=Path, default=home / "sokubot-runs/sp1/policy_at_43M.pt")
    ap.add_argument("--bc-cirno", type=Path, default=home / "sokubot-runs/bc/bc-cirno-s0.pt")
    ap.add_argument("--ppos0", type=Path, default=home / "sokubot-runs/vscom-bcppo-s0/policy_v002442.pt")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    sp = a.sp.expanduser().resolve()
    if (sp / "arena.json").exists():
        raise SystemExit(f"{sp}/arena.json exists: this arena is already laid out")
    for d in ("start", "cast"):
        (sp / d).mkdir(parents=True, exist_ok=True)
    learners, cast, record = {}, {}, {}
    for c, name in enumerate(roster.NAMES):
        if c == roster.CIRNO:
            ck = torch.load(a.cirno_train, map_location="cpu", weights_only=False)
            pol = torch.load(a.cirno_policy, map_location="cpu", weights_only=False)
            if set(ck["policy"]) != set(pol["policy"]) or ck["init"] != pol["init"]:
                raise SystemExit("--cirno-policy and --cirno-train are not the same lineage")
            ck["policy"] = pol["policy"]
            source = f"{a.cirno_train} with the policy of {a.cirno_policy} ({sha(a.cirno_policy)})"
        else:
            run = a.arena.expanduser() / f"ppo-{name}"
            if not a.smoke and not (run / "DONE").exists():
                raise SystemExit(f"{run} is not DONE")
            ck = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
            source = f"{run}/latest.pt at v{ck['version']}, {ck['decisions']:,} decisions"
        ck["rounds"] = []
        torch.save(ck, sp / "start" / f"{name}.pt")
        if c != roster.CIRNO:
            torch.save(policy_file(ck), sp / "cast" / f"{name}.pt")
            cast[f"start-{name}"] = {"char": c, "src": "frozen", "label": f"start-{name}",
                                     "path": str(sp / "cast" / f"{name}.pt"), "decoder": "rated"}
        learners[name] = str(sp / f"L-{name}")
        (sp / f"L-{name}").mkdir(exist_ok=True)
        record[name] = {"id": c, "from": source, "decisions": int(ck["decisions"])}
        print(f"{name:10s} {source}", flush=True)

    def frozen(label, path, decoder):
        if not path.exists():
            raise SystemExit(f"missing anchor {path}")
        return {"char": roster.CIRNO, "src": "frozen", "label": label, "path": str(path), "decoder": decoder}

    anchors = {"bc-cirno": frozen("bc-cirno", a.bc_cirno, "plain"),
               "ppos0": frozen("ppos0", a.ppos0, "rated"),
               "sp1-3M": frozen("sp1-3M", a.cirno_policy, "rated")}
    spec = {"learners": learners, "anchors": anchors, "cast": cast, "start": record,
            "train_temp_rule": "else:0.3:0.6", "rated_temp_rule": "else:0.3:0.6",
            "config": SMOKE_CONFIG if a.smoke else {}}
    (sp / "arena.json").write_text(json.dumps(spec, indent=1))
    print(f"wrote {sp}/arena.json{' (SMOKE thresholds)' if a.smoke else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
