# Code map

What is where, and what is live. Written 2026-10-20 after the `scripts/` reorganisation; every path and
command below was checked against the tree at that commit.

**The current line of work** is a policy for the real game against its own AI ("vs COM"):
captured human replays -> behaviour-cloned state policy -> PPO on the real game (learner on a GPU node,
actors playing Wine games on CPU nodes) -> evaluation as match win rate against the Lunatic COM. The
JEPA pixel world model and GRPO-in-imagination that the README describes are the
earlier line; their scripts are in `scripts/archive/`.

## Top level

This repository ships the code, tests and notes. Cluster job scripts (`ops/`), data, checkpoints, experiment logs and hand labels are not included, so the cluster commands further down are for reference.

| path | what |
|---|---|
| `sokubot/` | the Python package (below). Checkpoints pickle module paths from here: do not move or rename modules. |
| `scripts/` | command-line entry points, run as `python -m scripts.NAME`. Only live scripts are directly here. |
| `scripts/archive/` | 102 historical scripts in six era folders; `scripts/archive/README.md` maps old paths to new. |
| `tests/` | pytest suite (516 tests, about 6 minutes on two cores): `python -m pytest -q`. |
| `docs/BUGS.md` | the world-model era's bug log. Still worth reading. |
| `future_paper/` | findings and open questions toward a write-up (`README.md`, `OPEN-QUESTIONS.md`, `findings/`). |

## `sokubot/` package

| path | what |
|---|---|
| `env/` | `vscom.py` the real game against its own AI as an environment; `rules.py` inference-time rule layers; `macro.py` scripted macro agent. |
| `rl/` | `ppo.py` and `real_ppo.py` (PPO pieces for the simulator and for the real game), `policy.py` / `policy_io.py` (policy network, loading), `matchup.py`, `threat.py`, `extra.py` (the policy's per-step extra inputs), `state_*.py` (state-space GRPO), `grpo.py` / `ac.py` / `critic.py` / `reward.py` / `ood.py` / `counterfactual.py` (latent-space RL, older). |
| `live/` | live play: window capture, virtual gamepad (`pad.py`), 15 Hz to 60 Hz scheduler, wire protocol, vision state, status channel, overlay layout, `memstate.py` (game-memory reader, the "cheating" diagnostic only). |
| `model/`, `losses/`, `planning/` | the JEPA world model, its losses (SIGReg) and the CEM / AdaJEPA planners (`README.md` describes them). `model/state_dynamics.py` is the state simulator. |
| `data/` | corpus readers: video windows, HUD pixels, state sidecars, `state_bank.py` (decision-rate arrays). |
| `proxy/` | a deterministic miniature fighting game for testing the counterfactual-data idea. |
| `util/` | small shared helpers (`npzio.load_npz_dict`, `device.default_device`), each pinned by `tests/test_util.py`. |
| `train.py`, `probe.py`, `config.py` | world-model trainer, latent probe, `Config` presets. `sokubot/tests/smoke.py` is the end-to-end smoke. |

## Live scripts (`scripts/`)

**vs-COM PPO and evaluation** (cluster entry points in `ops/amarel/` and `ops/vast/`)

| script | what |
|---|---|
| `train_vscom_ppo` | the PPO learner for the real game; actors find it through `<run-dir>/learner.addr`. |
| `vscom_actor` | an actor: several games in bwrap sandboxes, ships segments to the learner. |
| `vscom_play` | plays N matches against the COM and scores them with Wilson intervals (milestone 2: 95% match wins, 80% of wins at >=20% HP). Also the harness `vscom_eval`, `vscom_compare`, `vscom_smoke` use. |
| `vscom_eval_report` | per-arm tables from a `vscom_eval` output directory. |
| `vscom_run_check` | staged-launch check for a run: prints `OK`, `WAIT` or `FAIL` plus why (used by `vscom_watchdog.slurm`). |
| `play_vs_bot` | play the bot yourself: local Versus match, you on P1 with your pad, the bot on P2. |
| `broadcast` | the SokuBot Live recorder: newest policy vs one Lunatic COM match at a time. |
| `dash_export` | training curves as JSON for a live dashboard. |

**Behaviour cloning**

| script | what |
|---|---|
| `build_bc_bank` | BC data (observations, actions, history) from captured `sokureplays` replays. |
| `train_bc_state` | behaviour-clone the state policy from that bank. |
| `check_bc_alignment` | proves the bank's observations are the live actor's by replaying a capture through the live path. |
| `bc_guard_check` | does the BC guard where the humans it copies guard, on held-out human replays. |
| `widen_policy` | give a state policy more per-step inputs without changing what it does. |

**State simulator and PPO inside it**

| script | what |
|---|---|
| `train_state_dynamics` | train the state-space simulator and gate it on blocking. |
| `train_state_ppo` | resumable headless PPO self-play inside the frozen simulator. |
| `train_state_grpo`, `build_gyms`, `state_preflight` | GRPO on situational "gyms", the gym carver, and the five measurements that decide how to train against the simulator. `train_state_ppo` imports `train_state_grpo`, which imports `build_gyms`. |
| `eval_state_policies` | re-measure trained PPO policies with confidence intervals on common ground. |
| `make_smoke_assets`, `stamp_sim_hold`, `sim_channel_table` | synthetic simulator/bank for `smoke.slurm`; stamp a checkpoint's held channels; per-channel rollout error table. |

**Blocking / defence analysis toolkit** (the studies in `docs/experiments/` dated 2026-10-08 and 2026-10-09)

| script | what |
|---|---|
| `contact_decomp` | where the bot's hits come from, and could it have seen them coming. |
| `guard_shift` | why the BC's guard probability is low in its own threatened states. |
| `threat_conversion` | matched-threat conversion: harsher threats, or worse play against the same threats. |
| `upstream` | where the bot's trajectories split from the humans' before the threat. |
| `copycat_check` | does the BC's P(away) come from the threat or from its own ongoing motion. |
| `flicker_eval`, `matchup_profile` | the flicker-test analysis; the per-opponent yardstick the others import. |

**Live play on a real display** (the pixels-in, pad-out loop; the pixel policy line)

| script | what |
|---|---|
| `play_cheat_match` | the live match harness and launcher: the memory-reading diagnostic, or the vision client (`RemoteBrain`) against `serve_vision`. 2,159 lines; nine test files monkeypatch its module globals and cover about half of it, so it was left unsplit. |
| `play_match` | human-vs-agent match over the vision server. |
| `serve_policy`, `serve_vision`, `serve_null` | inference server for the world-model policy; pixels-to-state encoder server; a no-model server for harness tests. |
| `shakedown`, `sokubot_overlay`, `live_probe` | end-to-end harness check with a null server; the always-on-top status strip; go/no-go probes for the control loop (udev rule, profiles, drift). |
| `train_encoder`, `encoder_gate` | train the pixels-to-state encoder; its network definition, imported by `sokubot/live/visionstate.py`. |

## Archive eras (`scripts/archive/`)

| folder | scripts | era |
|---|---|---|
| `pixel_world_model` | 47 | Aug 2026: JEPA world model, PushT bootstrap, probes of the latent, GRPO/AC in imagination, corpus fetch/split |
| `banners_and_hud` | 14 | Aug 2026: KNOCK OUT banner, HUD reader, reward-probe reliability, annotation tools |
| `pixel_encoder` | 12 | Sep 2026: encoder ablations and diagnostics |
| `state_sim_grpo` | 9 | Sep 2026: GRPO/PPO in the state simulator, gym fidelity, run comparison |
| `blocking_and_defense_analysis` | 16 | Aug-Oct 2026: does blocking pay, ranged damage, bullet reaction |
| `misc` | 4 | action-information probes, density, a Slurm network probe |

## How to run things

All Amarel commands assume `ops/amarel/sync.sh` has deployed the checkout (it stamps `~/SokuBot/DEPLOYED`,
and every job prints the stamp) and are submitted from `~/sokubot-runs`. Game clones need
`/scratch/$USER/sfe-game-base` (see `ops/amarel/README.md`).

**Real-game PPO** (`ops/amarel/vscom_learner.slurm`, `vscom_actors.slurm`)

```bash
# learner (GPU; preemption-safe, resumes from latest.pt). CPU variant: vscom_learner_cpu.slurm with --device cpu
cd ~/sokubot-runs && sbatch --job-name=vscom-learner-s0 ~/SokuBot/ops/amarel/vscom_learner.slurm \
    --run-dir ~/sokubot-runs/vscom-ppo-s0 --init ~/sokubot-runs/vscom-arms/init-s0.pt \
    --button-rates ~/sokubot-runs/button_rates.json --seed 0

# actors: PROCS x GAMES games at CPG cores each per array task; cpus = PROCS*GAMES*CPG + 2
cd ~/sokubot-runs && RUN_DIR=~/sokubot-runs/vscom-ppo-s0 PROCS=2 GAMES=8 CPG=2 SEED=0 \
    sbatch --array=0-23 --cpus-per-task=34 --mem=24000 ~/SokuBot/ops/amarel/vscom_actors.slurm

python -m scripts.vscom_run_check ~/sokubot-runs/vscom-ppo-s0    # OK / WAIT / FAIL
```

On one rented box instead: `RUN_DIR=/root/ppo/run1 ACTORS=12 GAMES_PER_ACTOR=4 CPG=2 ops/vast/ppo_launch.sh`
(its header lists every variable; it detaches and writes `pids.txt`).

**vs-COM evaluation** (`ops/amarel/vscom_eval.slurm`): one array task per line of `$PLAN`, each line
`name path level char [extra vscom_play args]`.

```bash
cd ~/sokubot-runs && PLAN=~/sokubot-runs/vscom-eval/plan.txt OUT=~/sokubot-runs/vscom-eval \
    sbatch --array=1-120 ~/SokuBot/ops/amarel/vscom_eval.slurm      # MATCHES=10 per task by default
python -m scripts.vscom_eval_report ~/sokubot-runs/vscom-eval        # per-arm tables with Wilson intervals
```

A single policy outside Slurm: `python -m scripts.vscom_play --agent policy --policy POLICY.pt --games 8
--matches 200 --level 3 --out OUT.json` (needs the bwrap sandbox, the game base and the vs-COM DLL).

**Behaviour cloning** (`bc_bank.slurm`, `bc_train.slurm`, `bc_train_cpu.slurm`)

```bash
cd ~/sokubot-runs && OUT=/scratch/$USER/bc-bank sbatch ~/SokuBot/ops/amarel/bc_bank.slurm
DEPLOYED_EXPECT="$(cat ~/SokuBot/DEPLOYED)" sbatch --export=ALL ~/SokuBot/ops/amarel/bc_train.slurm \
    --bank /scratch/$USER/bc-bank --out ~/sokubot-runs/bc/bc-cirno-s0.pt --seed 0   # args go to scripts.train_bc_state
```

**Simulator and PPO in the simulator** (`sim.slurm`, `ppo.slurm`, `smoke.slurm`)

```bash
cd ~/sokubot-runs && sbatch ~/SokuBot/ops/amarel/sim.slurm --corpus /scratch/$USER/statecap --replays 0 \
    --cache ~/sokubot-runs/sim_corpus.npz --out ~/sokubot-runs/sim-h8 --proj-feedback raw --move-dim 0
sbatch ~/SokuBot/ops/amarel/ppo.slurm --sim ~/sokubot-runs/sim-full-h8-raw/sim.pt \
    --bank ~/sokubot-runs/sim_corpus_full.npz --out ~/sokubot-runs/ppo-full-s0 --seed 0 --steps 20000
```

**Analysis jobs** with their own slurm file: `contact_decomp.slurm`, `guard_shift.slurm`,
`threat_conversion.slurm`, `upstream.slurm` (each header says which array task is which arm).
`broadcast.slurm` runs the livestream recorder; `vscom_watchdog.slurm` babysits a set of runs.

**Locally**

```bash
python -m scripts.play_vs_bot --policy ~/sokubot-models/bc/bc-cirno-s0.pt   # you on P1, the bot on P2
python -m pytest -q                                                          # the whole suite
python -m sokubot.tests.smoke                                                # world-model smoke test
```

## Rules the tree depends on

* Anything named in `ops/amarel/` or `ops/vast/` (`vscom_play`, `vscom_actor`, `vscom_eval_report`,
  `vscom_run_check`, `train_vscom_ppo`, `train_state_ppo`, `train_state_dynamics`, `build_bc_bank`,
  `train_bc_state`, `contact_decomp`, `guard_shift`, `threat_conversion`, `upstream`, `bc_guard_check`,
  `broadcast`, `make_smoke_assets`) is invoked by the cluster as `python -m scripts.NAME`: do not move it.
  (`ops/gym_training.sh`, for the retired LAN box, names archived scripts by their archive paths.)
* A live script must not import from `scripts/archive/`; archive scripts may import live ones.
* `scripts/` has no `__init__.py` on purpose (it is a namespace package); `scripts/archive/` and its era
  folders do.
