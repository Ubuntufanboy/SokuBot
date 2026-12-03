"""PPO on the real game against its own AI (vs COM): the learner.

    python -m scripts.train_vscom_ppo --run-dir ~/sokubot-runs/vscom-ppo-s0 \\
        --init ~/sokubot-runs/vscom-arms/init-s0.pt --button-rates ~/sokubot-runs/button_rates.json

The game-playing actors (scripts/vscom_actor.py) run in other jobs and find this process through
`<run-dir>/learner.addr` ("host port nonce"). See sokubot/rl/real_ppo.py for the layout and the
reward.

SAME START, SAME OBJECTIVE AS THE SIMULATOR RUNS
-------------------------------------------------
`--init` is the corpus prior those runs started from (their frozen `reference`), and it stays the
KL reference here. The PPO hyperparameters, the entropy floor and the button-rate floor are
train_state_ppo's defaults. So a difference between this run and the simulator's is the
environment, not the recipe.

RESUMABLE
---------
SIGUSR1/SIGTERM (Slurm's warning before a time limit or a preemption) -> latest.pt, exit 99, and
the Slurm script requeues. A new learner process writes a new nonce; actors reconnect to whatever
the address file names. When the decision budget is spent it writes DONE and every actor's next
acknowledgement tells it to stop.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import signal
import socket
import struct
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from sokubot.rl.actclass import action_class, parse_classes
from sokubot.rl.grpo import ButtonRateFloor, EntropyFloor
from sokubot.rl.policy import SokuPolicy
from sokubot.rl.policy_io import load_agent
from sokubot.arena import roster
from sokubot.rl.ppo import PPOConfig, ppo_update
from sokubot.rl.real_ppo import PROTOCOL, Curriculum, recv_msg, send_msg
from sokubot.rl.state_critic import StateCritic, lambda_returns
from sokubot.rl.state_reward import StateRewardConfig
from scripts.train_state_ppo import atomic_save, rng_state


class Hub:
    """What the actor handlers and the update loop share."""

    def __init__(self, meta: dict):
        self.lock = threading.Condition()
        self.segments: deque = deque()
        self.steps = 0
        self.version = 0
        self.weights_blob = b""
        self.meta = meta
        self.done = False
        self.level = meta.get("level")        # the COM difficulty actors should play now
        self.stage = meta.get("stage", 0)
        self.actors: dict[str, float] = {}
        self.rounds: list[dict] = []

    def publish(self, version: int, policy: SokuPolicy) -> None:
        sd = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
        blob = pickle.dumps({"type": "weights", "version": version, "weights": sd},
                            protocol=pickle.HIGHEST_PROTOCOL)
        with self.lock:
            self.version, self.weights_blob = version, blob

    def add(self, seg: dict) -> None:
        with self.lock:
            self.segments.append(seg)
            self.steps += len(seg["reward"])
            self.rounds.extend(seg["rounds"])
            self.lock.notify_all()

    def take(self, steps: int, stop: dict) -> list[dict]:
        with self.lock:
            while self.steps < steps and not stop["why"]:
                self.lock.wait(timeout=1.0)
            out = []
            while self.segments and sum(len(s["reward"]) for s in out) < steps:
                s = self.segments.popleft()
                self.steps -= len(s["reward"])
                out.append(s)
            return out

    def drain_rounds(self) -> list[dict]:
        with self.lock:
            r, self.rounds = self.rounds, []
            return r


def send_blob(sock: socket.socket, blob: bytes) -> None:
    sock.sendall(struct.pack("!Q", len(blob)) + blob)


def serve(conn: socket.socket, peer, hub: Hub) -> None:
    name = f"{peer[0]}:{peer[1]}"
    try:
        hello = recv_msg(conn)
        if hello.get("protocol") != PROTOCOL:
            send_msg(conn, {"type": "error", "why": f"protocol {hello.get('protocol')} != {PROTOCOL}"})
            return
        name = hello.get("actor", name)
        with hub.lock:
            blob, done = hub.weights_blob, hub.done
            meta = dict(hub.meta)
        send_msg(conn, {"type": "welcome", "meta": meta, "done": done})
        send_blob(conn, blob)
        while True:
            msg = recv_msg(conn)
            hub.actors[name] = time.time()
            if msg["type"] == "segment":
                hub.add(msg["segment"])
            if msg["type"] in ("segment", "ping"):
                send_msg(conn, {"type": "ack", "version": hub.version, "done": hub.done,
                                "level": hub.level, "stage": hub.stage})
            elif msg["type"] == "weights":
                with hub.lock:
                    blob = hub.weights_blob
                send_blob(conn, blob)
    except (ConnectionError, OSError, EOFError, pickle.UnpicklingError):
        pass
    finally:
        hub.actors.pop(name, None)
        conn.close()


def listen(hub: Hub, run_dir: Path, advertise: str = "") -> str:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", 0))
    srv.listen(256)
    nonce = os.urandom(8).hex()
    hub.meta["nonce"] = nonce            # actors check it against the address file they read
    # The address actors dial. The hostname resolves to the node's Ethernet, and some GPU nodes
    # have only 1 Gb/s there (gpu015, 2026-10-01: a third of the actors' data arrived stale); the
    # job script passes the InfiniBand address instead when the node has one.
    addr = f"{advertise or socket.gethostname()} {srv.getsockname()[1]} {nonce}"
    tmp = run_dir / "learner.addr.tmp"
    tmp.write_text(addr + "\n")
    os.replace(tmp, run_dir / "learner.addr")

    def accept_loop():
        while True:
            conn, peer = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=serve, args=(conn, peer, hub), daemon=True).start()
    threading.Thread(target=accept_loop, daemon=True).start()
    return addr


def batch_from(segs: list[dict], critic: StateCritic, cfg: PPOConfig, dev: str,
               temp_in_loop: bool = False, entropy_classes: tuple[int, ...] = ()) -> dict:
    """Segments [B][T] -> flat PPO samples with GAE(lambda) and a true bootstrap."""
    obs = torch.from_numpy(np.stack([s["obs"] for s in segs])).to(dev)          # [B,T,H,dim]
    obs_last = torch.from_numpy(np.stack([s["obs_last"] for s in segs])).to(dev)
    act = torch.from_numpy(np.stack([s["act"] for s in segs])).to(dev).float()
    logp = torch.from_numpy(np.stack([s["logp"] for s in segs])).to(dev)
    temp = temp_btn = None
    if temp_in_loop:       # segments without temps (old actors) count as T = 1.0
        ones = lambda s: np.ones(len(s["reward"]), np.float32)           # noqa: E731
        temp = torch.from_numpy(np.stack([s.get("temp", ones(s)) for s in segs])
                                .astype(np.float32)).to(dev)
        temp_btn = torch.from_numpy(np.stack([s.get("temp_btn", s.get("temp", ones(s))) for s in segs])
                                    .astype(np.float32)).to(dev)
    reward = torch.from_numpy(np.stack([s["reward"] for s in segs])).to(dev)
    terminal = torch.from_numpy(np.stack([s["terminal"] for s in segs])).to(dev)
    B, T = reward.shape
    with torch.no_grad():
        v = critic.value(obs)
        vb = critic.value(obs_last)
        ret = lambda_returns(reward, torch.cat([v, vb[:, None]], 1), torch.ones_like(reward),
                             terminal, cfg.gamma, cfg.lam)
    adv_raw = (ret - v).reshape(-1)
    adv = (adv_raw - adv_raw.mean()) / adv_raw.std().clamp(min=1e-6)
    out = {"obs": obs.reshape(B * T, *obs.shape[2:]), "act": act.reshape(B * T, *act.shape[2:]),
           "side": torch.zeros(B * T, dtype=torch.long, device=dev),
           "ret": ret.reshape(-1), "adv": adv, "adv_raw": adv_raw, "value": v.reshape(-1),
           "logp_old": logp.reshape(-1)}
    if temp is not None:
        out["temp"], out["temp_btn"] = temp.reshape(-1), temp_btn.reshape(-1)
    if entropy_classes:      # the entropy bonus only where my action class is listed (unlogged: everywhere)
        cls = np.stack([action_class(s["aid"][:, 0]) if "aid" in s
                        else np.full(len(s["reward"]), -1, np.int8) for s in segs]).reshape(-1)
        keep = np.isin(cls, entropy_classes) | (cls < 0)
        out["ent_w"] = torch.from_numpy(keep.astype(np.float32)).to(dev)
    return out


def summarize(rounds: list[dict]) -> dict:
    if not rounds:
        return {}
    won = sum(r["won"] for r in rounds)
    matches = [r for r in rounds if r["match_over"]]
    mw = sum(r["match_won"] for r in matches)
    return {"rounds": len(rounds), "round_win": won / len(rounds), "matches": len(matches),
            "match_win": mw / len(matches) if matches else None,
            "match_win_hp20": (sum(r["match_won"] and r["p1_hp"] >= 0.2 for r in matches)
                               / max(1, mw)) if mw else None}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--init", type=Path, help="policy.pt-format start (needed on a fresh run)")
    ap.add_argument("--continue-from", type=Path, default=None,
                    help="another run's latest.pt: a NEW run that carries on from its policy, "
                         "critic, optimisers, duals, BC reference and decision count, with a FRESH "
                         "learning-rate schedule (from --lr, over the rest of --budget) and no round "
                         "history, so its stats reflect its own opponent mix")
    ap.add_argument("--fresh-button-dual", action="store_true",
                    help="with --continue-from: start the button-rate multipliers from their floor "
                         "instead of the source run's (for a run that loosens --button-tolerance)")
    ap.add_argument("--button-rates", type=Path, help="JSON list of the corpus's 10 press rates")
    ap.add_argument("--budget", type=float, default=82e6, help="decisions to train on")
    ap.add_argument("--schedule-budget", type=float, default=0.0,
                    help="the decision count the lr schedule runs to (default: --budget). Lets a "
                         "shorter run follow a longer run's lr curve and end early, so it compares "
                         "with that run's snapshot at its own budget")
    ap.add_argument("--batch", type=int, default=16384, help="decisions per update")
    ap.add_argument("--segment", type=int, default=64, help="decisions per actor segment")
    ap.add_argument("--max-stale", type=int, default=4, help="drop segments this many versions old")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--critic-lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--target-kl", type=float, default=0.05)
    ap.add_argument("--kl-ref-coef", type=float, default=0.05)
    ap.add_argument("--entropy-floor-frac", type=float, default=0.8,
                    help="0 turns the entropy bonus off altogether (no floor, no multiplier)")
    ap.add_argument("--entropy-min-log-alpha", type=float, default=-4.0,
                    help="the entropy multiplier's lower bound: -4 (e^-4 = 0.018) is a PERMANENT bonus; "
                         "a lower value lets it decay while entropy sits above the floor")
    ap.add_argument("--entropy-rows", default="",
                    help="restrict the entropy bonus to rows whose own action class (actclass.py) is "
                         "listed, e.g. free,committed (not stunned); empty: every row")
    ap.add_argument("--ranged-taken", type=float, default=0.0,
                    help="extra weight on HP lost with the opponent far (state_reward: ranged_taken)")
    ap.add_argument("--ranged-block", type=float, default=0.0,
                    help="paid per guard onset with the opponent far (state_reward: ranged_block)")
    ap.add_argument("--ranged-far", type=float, default=0.3,
                    help="stage widths: the opponent this far away or more counts as ranged")
    ap.add_argument("--critic-warmup", type=int, default=0,
                    help="updates that fit only the critic before the policy moves (BC starts)")
    ap.add_argument("--button-tolerance", type=float, default=2.0)
    ap.add_argument("--jitter-sigma", type=float, default=1.0,
                    help="frames of timing noise on executed actions, as in the simulator arena")
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--p2-char", type=int, default=-1, help="-1: a random COM character per match")
    ap.add_argument("--level-schedule", default="",
                    help="COM difficulty curriculum, e.g. '0,1,2,3' (Easy..Lunatic); empty: --level "
                         "throughout. One game per actor task stays at the last level (the probe)")
    ap.add_argument("--advance-rate", type=float, default=0.35,
                    help="advance a stage at this round-win rate against --curriculum-char")
    ap.add_argument("--advance-window", type=int, default=300, help="rounds the rate is taken over")
    ap.add_argument("--stage-max-decisions", type=float, default=8e6,
                    help="advance anyway after this many decisions in a stage")
    ap.add_argument("--curriculum-char", type=int, default=7, help="7: Yuyuko; -1: every opponent")
    ap.add_argument("--prev-level-frac", type=float, default=0.25,
                    help="share of game slots that stay one stage back, so a stage that starts at "
                         "0%% wins still sees wins")
    ap.add_argument("--p1-char", type=int, default=roster.CIRNO,
                    help="the character the policy plays (game id, sokubot/arena/roster.py)")
    ap.add_argument("--p1-deck-cards", default=None,
                    help="P1's 20 card ids (default: the character's arena/roster.py deck; Cirno's is "
                         "vscom_play.CIRNO_DECK); '' for the game's own")
    ap.add_argument("--p2-char-weights", default="",
                    help="with --p2-char -1: 20 comma-separated weights for the COM's character "
                         "(the opponent curriculum); empty: uniform")
    ap.add_argument("--ckpt-every", type=int, default=20, help="updates")
    ap.add_argument("--snapshot-minutes", type=float, default=30.0)
    ap.add_argument("--snapshot-at", default="",
                    help="decision counts, comma-separated, at which to also save "
                         "policy_at_<N>M.pt -- to compare runs of different budgets at equal ones")
    ap.add_argument("--stop-after-hours", type=float, default=0.0)
    ap.add_argument("--done-linger", type=float, default=30.0,
                    help="seconds to keep serving after the budget, so every actor hears `done`")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--diag-out", type=Path, default=None,
                    help="MEASUREMENT RUN: the policy and critic never update. Each batch is scored "
                         "for gradient noise (per-chunk gradients of the pg / anchor / entropy "
                         "terms, kept as Gram matrices), its raw advantages are saved, and 1024 "
                         "states are sampled; written to this directory when the budget is spent "
                         "(sokubot/rl/diagnostics.py, scripts/diag_report.py)")
    ap.add_argument("--diag-chunks", type=int, default=8, help="chunks per batch for --diag-out")
    ap.add_argument("--diag-save", type=Path, default=None,
                    help="with --diag-out: also write every batch whole to this directory "
                         "(batch_NNN.npz: obs fp16, actions, advantages, opponent tags, the game's "
                         "action ids) for offline re-measurement of row subsets")
    ap.add_argument("--diag-train", action="store_true",
                    help="with --diag-save: RECORD the training stream. The learner trains normally and every "
                         "batch is also written whole (a stream for scripts/replay_scale.py, which re-trains "
                         "from the same start at other batch sizes on the same data)")
    ap.add_argument("--diag-no-grads", action="store_true",
                    help="with --diag-out: collect only (no online gradients); pair with --diag-save")
    ap.add_argument("--advertise-host", default="",
                    help="host or IP actors connect to (default: this host's name)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temp-in-loop", action="store_true",
                    help="temperature-in-the-loop: score every step (PPO ratio, entropy, KL to the "
                         "reference, button rates) under the per-step temperature the actor sampled "
                         "it at (segment['temp'], actors' --range-temp; missing = 1.0). The entropy "
                         "floor is re-derived from the tempered policy (never carried over from a "
                         "run trained at T=1)")
    a = ap.parse_args(argv)
    ent_classes = parse_classes(a.entropy_rows)
    dev = a.device
    a.run_dir.mkdir(parents=True, exist_ok=True)
    stop = {"why": None}
    for s in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(s, lambda signum, _f: stop.update(why=signal.Signals(signum).name))

    # ---- model, from the checkpoint if there is one ------------------------------------------
    latest = a.run_dir / "latest.pt"
    src = latest if latest.exists() else a.continue_from
    ck = torch.load(src, map_location="cpu", weights_only=False) if src else None
    # A continuation is the first start of a new run from another run's checkpoint; once this run
    # has saved its own latest.pt, a requeue resumes that one like any other run.
    continuing = ck is not None and src != latest
    init_path = Path(ck["init"]) if ck else a.init
    if init_path is None:
        ap.error("--init is needed on a fresh run")
    policy, obs, H, ticks, slots, init_meta = load_agent(init_path, "cpu")
    reference = SokuPolicy(obs.dim, H, ticks)
    reference.load_state_dict(policy.state_dict())
    for p in reference.parameters():
        p.requires_grad_(False)
    critic = StateCritic(obs.dim, H)
    rates = json.loads(Path(ck["button_rates_path"] if ck else a.button_rates).read_text())
    reward_cfg = StateRewardConfig(ranged_taken=a.ranged_taken, ranged_block=a.ranged_block,
                                   ranged_far=a.ranged_far)
    cfg = PPOConfig(epochs=a.epochs, minibatches=a.minibatches, lr=a.lr, critic_lr=a.critic_lr,
                    gamma=a.gamma, lam=a.lam, clip_eps=a.clip_eps, target_kl=a.target_kl,
                    kl_ref_coef=a.kl_ref_coef, entropy_floor_frac=a.entropy_floor_frac,
                    entropy_min_log_alpha=a.entropy_min_log_alpha,
                    jitter_sigma=a.jitter_sigma, reward=reward_cfg)
    policy.to(dev).train()
    reference.to(dev).eval()
    critic.to(dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=cfg.critic_lr)
    horizon = a.schedule_budget or a.budget
    if horizon < a.budget:
        ap.error("--schedule-budget must not be smaller than --budget")
    total_updates = max(1, int((horizon - (ck["decisions"] if continuing else 0)) // a.batch))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=total_updates * cfg.epochs * cfg.minibatches, eta_min=cfg.lr * 0.05)
    ent_floor = EntropyFloor(cfg, dev) if cfg.entropy_floor_frac > 0 else None
    btn_floor = (ButtonRateFloor(np.asarray(rates, np.float32), dev, tolerance=a.button_tolerance)
                 if a.button_tolerance > 0 else None)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    version, decisions, dropped = 0, 0, 0
    all_rounds: list[dict] = []
    cur = (Curriculum(tuple(int(x) for x in a.level_schedule.split(",")), a.advance_rate,
                      a.advance_window, a.stage_max_decisions, a.curriculum_char)
           if a.level_schedule else None)
    if ck:
        policy.load_state_dict(ck["policy"])
        reference.load_state_dict(ck["reference"])
        critic.load_state_dict(ck["critic"])
        opt.load_state_dict(ck["opt"])
        critic_opt.load_state_dict(ck["critic_opt"])
        if continuing:
            # The loaded param groups carry the source run's DECAYED lr, and CosineAnnealingLR
            # steps recursively from the group's current lr: without this the new schedule would
            # start where the old one ended (5% of --lr).
            for g in opt.param_groups:
                g["lr"] = g["initial_lr"] = cfg.lr
        else:
            sched.load_state_dict(ck["sched"])
        if ent_floor is not None and ck.get("ent_floor") and not (continuing and a.temp_in_loop):
            ent_floor.log_alpha.data.copy_(ck["ent_floor"]["log_alpha"])
            ent_floor.opt.load_state_dict(ck["ent_floor"]["opt"])
            ent_floor.floor = ck["ent_floor"]["floor"]
        if btn_floor is not None and ck.get("btn_floor") and not (continuing
                                                                  and a.fresh_button_dual):
            btn_floor.log_alpha.data.copy_(ck["btn_floor"]["log_alpha"])
            btn_floor.opt.load_state_dict(ck["btn_floor"]["opt"])
        rng.bit_generator.state = ck["rng"]["numpy"]
        version, decisions, dropped = ck["version"], ck["decisions"], ck["dropped"]
        all_rounds = [] if continuing else ck["rounds"]
        if cur is not None and ck.get("curriculum"):
            cur = Curriculum(**{**ck["curriculum"], "levels": tuple(ck["curriculum"]["levels"])})
        print(f"{'continuing from' if continuing else 'resumed from'} {src} at version {version}, "
              f"{decisions:,} decisions", flush=True)
    if (a.run_dir / "DONE").exists():
        print("DONE exists: this run is finished", flush=True)
        return 0

    meta = {"history": H, "ticks": ticks, "slots": slots, "obs": obs.state_dict(),
            "obs_dim": obs.dim, "segment": a.segment, "jitter_sigma": cfg.jitter_sigma,
            "reward": reward_cfg, "level": cur.level if cur else a.level, "p2_char": a.p2_char,
            "probe_level": cur.levels[-1] if cur else None,
            "levels": list(cur.levels) if cur else None, "stage": cur.stage if cur else 0,
            "prev_level_frac": a.prev_level_frac if cur else 0.0,
            "p2_char_weights": a.p2_char_weights, "obs_extra": obs.n_extra, "obs_spec": obs.spec,
            "p1_char": a.p1_char,
            "p1_deck_cards": roster.DECKS[a.p1_char] if a.p1_deck_cards is None else a.p1_deck_cards}
    hub = Hub(meta)
    hub.publish(version, policy)
    addr = listen(hub, a.run_dir, a.advertise_host)
    cfg_rec = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    (a.run_dir / "config.json").write_text(json.dumps(
        {"args": cfg_rec, "init": str(init_path), "address": addr}, indent=1))
    print(f"learner at {addr} | init {init_path} | budget {a.budget:,.0f} decisions in batches of "
          f"{a.batch} | device {dev}", flush=True)

    log = open(a.run_dir / "log.jsonl", "a")
    diag = None
    if a.diag_out is not None:
        from sokubot.rl.diagnostics import Collector
        diag = Collector(a.diag_out, cfg, a.diag_chunks, a.segment,
                         float(ent_floor.alpha) if ent_floor else 0.0, seed=a.seed,
                         save_dir=a.diag_save, compute=not (a.diag_no_grads or a.diag_train))
        print(f"DIAGNOSTIC RUN: weights are frozen; {a.diag_chunks} chunks per batch -> {a.diag_out}",
              flush=True)
    t_start = time.time()
    last_snap = time.time()
    last_t, last_dec = time.time(), decisions

    def save(tag: str = "latest.pt") -> None:
        atomic_save({"policy": policy.state_dict(), "reference": reference.state_dict(),
                     "critic": critic.state_dict(), "opt": opt.state_dict(),
                     "critic_opt": critic_opt.state_dict(), "sched": sched.state_dict(),
                     "ent_floor": None if ent_floor is None else
                     {"log_alpha": ent_floor.log_alpha.detach().clone(),
                      "opt": ent_floor.opt.state_dict(), "floor": ent_floor.floor},
                     "btn_floor": None if btn_floor is None else
                     {"log_alpha": btn_floor.log_alpha.detach().clone(),
                      "opt": btn_floor.opt.state_dict()},
                     "rng": rng_state(rng), "version": version, "decisions": decisions,
                     "dropped": dropped, "rounds": all_rounds, "init": str(init_path),
                     "curriculum": cur.state() if cur else None,
                     "button_rates_path": str(a.button_rates or ck["button_rates_path"])},
                    a.run_dir / tag)

    def snapshot(name: str | None = None) -> None:
        atomic_save({"policy": {k: v.cpu() for k, v in policy.state_dict().items()},
                     "obs": obs.state_dict(), "history": H, "ticks": ticks, "slots": slots,
                     "obs_extra": obs.n_extra, "obs_spec": obs.spec,
                     "version": version, "decisions": decisions, "init": str(init_path)},
                    a.run_dir / (name or f"policy_v{version:06d}.pt"))

    snap_at = sorted(float(x) for x in a.snapshot_at.split(",") if x.strip())

    def watch_stop_file():
        """`<run-dir>/STOP` ends the run as a spent budget would (DONE, exit 0) -- unlike a signal,
        which checkpoints and exits 99 so Slurm requeues. The arena writes it when time is up."""
        while not (a.run_dir / "STOP").exists():
            time.sleep(5)
        stop["why"] = "stop-file"
    threading.Thread(target=watch_stop_file, daemon=True).start()

    rc = 0
    while decisions < a.budget:
        if a.stop_after_hours and time.time() - t_start > a.stop_after_hours * 3600:
            stop["why"] = "stop-after-hours"
        # A FULL batch of fresh segments, topped up across takes. Updating on whatever survived the
        # staleness filter is a spiral: small batches make updates fast, fast updates make the
        # actors' weights (refreshed every few seconds) stale, so the next batch is smaller still.
        # The gym run vscom-gymhand-s1 (2026-10-01) fell into it at scale-out and spent 2,000
        # updates on 256-2,600 samples each, dropping ~500k segments.
        fresh: list[dict] = []
        lag: list[int] = []
        need = a.batch
        while need > 0 and not stop["why"]:
            for s in hub.take(need, stop):
                age = version - int(s["version"].min())
                lag.append(age)
                if age <= a.max_stale:
                    fresh.append(s)
                    need -= len(s["reward"])
                else:
                    dropped += 1
        if stop["why"] == "stop-file":
            print(f"STOP file: finishing at version {version}, {decisions:,} decisions", flush=True)
            break
        if stop["why"]:
            for s in fresh:
                hub.add(s)
            print(f"stopping ({stop['why']}) at version {version}: checkpoint, exit 99", flush=True)
            save()
            rc = 99
            break
        t0 = time.time()
        batch = batch_from(fresh, critic, cfg, dev, a.temp_in_loop, ent_classes)
        if not a.temp_in_loop and any("temp" in s for s in fresh):
            print("WARNING: segments carry temperatures but --temp-in-loop is off: the PPO ratio "
                  "would be off-policy", flush=True)
        if diag is not None and a.diag_train:       # record the batch, then train on it as usual
            diag.add(batch, fresh, policy, reference)
        elif diag is not None:
            sc = diag.add(batch, fresh, policy, reference)
            n = int(sum(len(s["reward"]) for s in fresh))
            decisions += n
            new_rounds = hub.drain_rounds()
            all_rounds.extend(new_rounds)
            by_pool = {}
            for r in new_rounds:
                t = by_pool.setdefault(r.get("pool") or "com", [0, 0])
                t[0] += int(bool(r["won"]))
                t[1] += 1
            rec = {"diag_batch": diag.n_batches, "decisions": decisions, "samples": n,
                   "by_pool": by_pool, "lag_max": int(max(lag)), "adv_std": float(batch["adv_raw"].std()),
                   "elapsed_h": (time.time() - t_start) / 3600, **sc}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"diag batch {diag.n_batches}: {decisions:,} decisions | adv std "
                  f"{rec['adv_std']:.3f} | |log ratio| {sc.get('abs_log_ratio', float('nan')):.2e} "
                  f"| by_pool {by_pool}", flush=True)
            continue
        stats = ppo_update(policy, critic, opt, critic_opt, batch, cfg, reference, rng, sched,
                           ent_alpha=float(ent_floor.alpha) if ent_floor else 0.0,
                           button_floor=btn_floor, update_actor=version >= a.critic_warmup)
        if ent_floor is not None and "entropy" in stats:
            if ent_floor.floor is None:
                ent_floor.set_floor_from(stats["entropy"])
            stats.update({f"ent_{k}": v for k, v in ent_floor.update(stats["entropy"]).items()})
        if btn_floor is not None and stats.get("samples"):
            with torch.no_grad():
                if "temp" in batch:
                    policy.temperature = batch["temp"][:, None, None]
                    policy.temperature_btn = batch["temp_btn"][:, None, None]
                try:
                    _, _, rates_now = policy.log_prob_of(batch["obs"], batch["side"], batch["act"],
                                                         return_rates=True)
                finally:
                    policy.temperature, policy.temperature_btn = 1.0, None
            stats.update(btn_floor.update(rates_now))
        version += 1
        hub.publish(version, policy)
        n = int(sum(len(s["reward"]) for s in fresh))
        seg_stats: dict[str, float] = {}
        for s in fresh:
            for k, v in s.get("stats", {}).items():
                seg_stats[k] = seg_stats.get(k, 0.0) + v
        for at in snap_at:
            if decisions < at <= decisions + n:
                snapshot(f"policy_at_{at / 1e6:g}M.pt")
        decisions += n
        new_rounds = hub.drain_rounds()
        all_rounds.extend(new_rounds)
        # Only the tail is ever read (the status line, the curriculum's last 50k), and every save writes
        # the list: an arena learner sees hundreds of thousands of rounds.
        if len(all_rounds) > 60_000:
            del all_rounds[:-50_000]
        by_pool: dict[str, list[int]] = {}      # [learner round wins, rounds] this update, per mirror opponent
        for r in new_rounds:
            if r.get("pool"):
                t = by_pool.setdefault(r["pool"], [0, 0])
                t[0] += int(bool(r["won"]))
                t[1] += 1
        recent = summarize(all_rounds[-2000:])
        cur_rec: dict = {}
        if cur is not None:
            why = cur.step(all_rounds, version, decisions)
            if why:
                with hub.lock:
                    hub.level = hub.meta["level"] = cur.level
                    hub.stage = hub.meta["stage"] = cur.stage
                print(f"CURRICULUM v{version}: now level {cur.level} (stage {cur.stage}): {why}",
                      flush=True)
            n_g, rate_g = cur.gate(all_rounds)
            probe = [r for r in all_rounds[-20_000:] if r.get("probe")][-600:]
            probe_c = [r for r in probe if r["opponent"] == cur.character][-300:]
            cur_rec = {"level": cur.level, "stage": cur.stage, "gate_rounds": n_g,
                       "gate_rate": rate_g,
                       "probe_round_win": (sum(r["won"] for r in probe) / len(probe)
                                           if probe else None), "probe_rounds": len(probe),
                       "probe_char_win": (sum(r["won"] for r in probe_c) / len(probe_c)
                                          if probe_c else None), "probe_char_rounds": len(probe_c)}
        now = time.time()
        rec = {"version": version, "decisions": decisions, "samples": n,
               "decisions_per_s": (decisions - last_dec) / max(now - last_t, 1e-9),
               "update_s": now - t0, "dropped_segments": dropped,
               "lag_mean": float(np.mean(lag)), "lag_max": int(max(lag)),
               **({"by_pool": by_pool} if by_pool else {}),
               "actors": len(hub.actors), "reward_mean": float(batch["ret"].mean()),
               **({"temp_lt1_frac": float((batch["temp"] < 1.0).float().mean()),
                   "temp_mean": float(batch["temp"].mean())} if "temp" in batch else {}),
               "lr": opt.param_groups[0]["lr"],
               "recent": recent, "elapsed_h": (now - t_start) / 3600, **cur_rec,
               **{f"{k}_per_dec": v / max(n, 1) for k, v in seg_stats.items()},
               **{k: v for k, v in stats.items() if isinstance(v, (int, float))}}
        last_t, last_dec = now, decisions
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if version % 5 == 0 or version == 1:
            r = recent or {}
            print(f"v{version:5d} | {decisions:>11,} decisions | {rec['decisions_per_s']:6.0f}/s | "
                  f"{len(hub.actors):3d} actors | lag {rec['lag_mean']:.1f} (max {rec['lag_max']}) "
                  f"| kl {stats.get('kl', 0):.4f} clip {stats.get('clip_frac', 0):.2f} "
                  f"ent {stats.get('entropy', 0):.2f} v_r2 {stats.get('v_r2', 0):+.2f} | "
                  f"recent rounds won {r.get('round_win', 0) or 0:.3f} of {r.get('rounds', 0)}, "
                  f"matches {r.get('match_win') if r.get('match_win') is not None else '-'}"
                  + (f" | level {cur_rec['level']} gate {cur_rec['gate_rounds']} rounds at "
                     f"{cur_rec['gate_rate']} | probe {cur_rec['probe_char_win']} of "
                     f"{cur_rec['probe_char_rounds']}" if cur_rec else ""),
                  flush=True)
        if version % a.ckpt_every == 0:
            save()
        if now - last_snap > a.snapshot_minutes * 60:
            snapshot()
            last_snap = now
    if rc == 0:                              # the budget is spent, or the STOP file ended the run
        if diag is not None:
            diag.finalize({"source": str(src) if ck else None, "batch": a.batch,
                           "rounds": [{k: r[k] for k in ("won", "pool", "opponent", "decisions")
                                       if k in r} for r in all_rounds]})
            print(f"diagnostics written to {a.diag_out}", flush=True)
        save()
        snapshot()
        (a.run_dir / "DONE").write_text(f"{decisions} decisions, version {version}\n")
        with hub.lock:
            hub.done = True
        print(f"budget spent: {decisions:,} decisions, version {version}; DONE", flush=True)
        time.sleep(a.done_linger)        # let actors' next acknowledgements carry `done`
    log.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
