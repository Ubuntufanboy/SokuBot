# scripts/archive

Finished experiments and superseded pipelines. Nothing here is on the vs-COM / PPO path; `docs/CODEMAP.md`
lists what is. Run one as `python -m scripts.archive.<era>.<name>`. Their inputs (checkpoints, banks, the
LAN box) may no longer exist, and a few are known broken at HEAD: `review_video` fails to import
(`sokubot.data.hud` no longer has `SPIRIT_ROWS`), and `blocking_outcomes`, `blocking_recovery`,
`causal_effect_truth`, `corpus_density` and `stance_probe` read `sys.argv` and run at import time.

**Old -> new paths.** `docs/experiments/*` and the comments in old commits still cite the flat layout. To
find a script they name, take `scripts/<name>.py` and insert its era:
`scripts/archive/<era>/<name>.py` (dotted: `scripts.archive.<era>.<name>`). The era of every name is in the
tables below. The reverse (what stayed in `scripts/`) is in `docs/CODEMAP.md`.


## pixel_world_model  (47 scripts)

Aug 2026. The JEPA world model on pixels and everything built on it: PushT bootstrap, corpus fetch/split, scaling study, evaluation of checkpoints, action/blocking/spatial probes of the latent, and GRPO / actor-critic policy training inside the imagined world.

| script | what it answered |
|---|---|
| `action_effect_test` | Is the imagined world's action-dependence mechanical, or state-specific noise? |
| `action_sensitivity` | Does the imagined world respond to what the agent does? |
| `aggression_test` | Does the imagined world reward attacking, in the regime GRPO plays in? |
| `baseline_quality` | How much return variance does a critic remove, against a group baseline? |
| `baselines` | Score trained checkpoints against the trivial predictors. |
| `bench_arena` | How much faster is imagination than the game it replaces? |
| `bench_speed` | Measure training throughput under each speedup, cumulatively. |
| `block_effect` | Is blocking visible in the corpus, and does the world model reproduce it? |
| `build_action_prior` | Recover the corpus button statistics the live opponent model needs. |
| `build_bank` | Encode a bank of start states for one checkpoint, and stamp it with that checkpoint's fingerprint. |
| `build_val_cache` | Materialise a fixed validation set as a tensor cache. |
| `button_sensitivity` | Which buttons can the world model actually feel? |
| `collect_pusht` | Collect offline PushT trajectories for training. |
| `eval_bc` | Is the behaviour-cloned policy actually weak, or just badly scored? |
| `eval_ckpt` | Evaluate a checkpoint with BatchNorm statistics recalibrated first. |
| `eval_policy` | Score any number of policy checkpoints on one instrument. |
| `eval_pusht` | Goal-conditioned planning evaluation on PushT: frozen model vs AdaJEPA. |
| `eval_warmstart` | Score a warm-started model at the new resolution **before** any training. |
| `fetch_corpus` | Pull the capture corpus from the Hugging Face staging repos and unpack it. |
| `final_eval` | Definitive per-checkpoint evaluation, with uncertainty. |
| `finetune_action` | Fine-tune the world model so its predictions depend on the action. |
| `finetune_predictor` | Teach the predictor to consume its own output, on cached latents. |
| `frame_rate_test` | How far ahead is a hit visible, and does 15 Hz throw that away? |
| `hit_prediction_test` | Can the representation see a hit coming? |
| `horizon_ablation` | How far can GRPO plan before the reward signal stops being trustworthy? |
| `human_baseline` | What does a real player score on the reward GRPO is optimising? |
| `integration_check` | End-to-end check before RL: does the pipeline produce a usable reward signal? |
| `latent_drift_test` | Where does an imagined rollout go, and is it anywhere the encoder would put it? |
| `make_subsets` | Turn a transferred capture pool into nested train subsets + a fixed val set. |
| `ood_calibration` | Is the OOD guard measuring drift, or measuring "this is a prediction"? |
| `pooling_test` | Is the control information in the encoder, or thrown away by [CLS] pooling? |
| `reward_sensitivity` | Can a policy actually move the reward, as opposed to the imagined state? |
| `scaling_analysis` | Read a scaling run and fit how held-out loss improves with data. |
| `scaling_run` | Data-scaling study: train the same model on 1h / 2h / 5h / 10h and compare. |
| `spatial_probe` | Does the encoder represent where the characters are, left to right? |
| `split_corpus` | Split a fetched corpus manifest into disjoint train and validation sets. |
| `subgoal_test` | Is a sparse subgoal easier to predict than an autoregressive rollout? |
| `sweep_lambda` | Bisection-style sweep over the SIGReg weight, scored by latent probing. |
| `temporal_test` | Is the missing signal motion? |
| `train_ac` | Train the Soku policy with a lambda-return actor-critic inside imagination. |
| `train_bc_policy` | Train the GRPO policy to imitate real play, as an initialisation for it. |
| `train_full` | The full-corpus training run, with periodic held-out evaluation. |
| `train_grpo` | Train the Soku policy with GRPO inside the imagined world. |
| `train_heads` | Train the pixel decoder and the behaviour-cloning policy together. |
| `train_planner` | Train the FF-JEPA latent planner and keep it as a terminal value for GRPO. |
| `train_q_policy` | Act on the one-step signal directly, instead of policy-gradient through it. |
| `what_is_encoded` | Does the latent encode the characters, or only the HUD? |
| `idm224_run2.sh` | launcher for a second inverse-dynamics run (calls `train_full`) |

## banners_and_hud  (14 scripts)

Aug 2026. Reading the round banner (KNOCK OUT) and the HUD, the reward probe's reliability, and the annotation/video tooling used to check them.

| script | what it answered |
|---|---|
| `anchored_ko_test` | Does anchoring the probe to the true HUD rescue the KO signal? |
| `banner_in_imagination` | Does the banner channel still fire once the rollout is imagined? |
| `banner_latent_probe` | Can the world model's latent see the KNOCK OUT banner? |
| `banner_video` | Verification video for spell-card detection via the name banner. |
| `build_hud_bank` | A start-state bank that carries HUD state alongside the latent. |
| `fit_banner_channel` | Append a KNOCK OUT channel to the reward probe. |
| `harvest_banners` | Harvest round-boundary banner candidates and build a labelling sheet. |
| `make_hud_annotation` | Build a blind annotation sheet to check `data/hud.py` against a human. |
| `probe_reliability` | Is the reward probe trustworthy at low health, and does its KO detector fire on noise? |
| `review_video` | Render an expert-review video: tracked HUD stats overlaid on real gameplay. |
| `score_hud_annotation` | Join human annotations against `data/hud.py` and decide what to build next. |
| `spell_video` | Expert-review video for spell-card detection: activation, cost, hit vs whiff. |
| `train_banner` | Classify the banner the game draws across the screen, from 120 hand labels. |
| `train_hud_head` | Train a HUD delta head on frozen trunk features. |

## pixel_encoder  (12 scripts)

Sep 2026. The pixels-to-state encoder that feeds the live policy: ablations, geometry/identity decompositions, zoom and compression diagnostics. (`train_encoder.py` and `encoder_gate.py` are still live in `scripts/`.)

| script | what it answered |
|---|---|
| `char_coverage` | Does the encoder's positional error track how often it saw that character? |
| `compare_encoder_arms` | Compare encoder arms with their seed spread, not against each other's best. |
| `compression_gap` | Is the encoder brittle to the one step the live path does not reproduce? |
| `encoder_ablate` | Encoder ablations: build the frames once, then vary one thing at a time. |
| `encoder_ablate_report` | Rank the encoder ablations and say what each factor bought. |
| `encoder_decomp` | Split the problem: geometry is easy, identity is one bit. |
| `encoder_proj_head` | Projectiles as a spatial map, not as regressed coordinates. |
| `eval_encoder` | Score one or more encoder checkpoints on an arbitrary capture set. |
| `hud_live_check` | Does reading the health bar directly beat asking the encoder for it? |
| `identity_eval` | Does the character head hold identity through a crossup? |
| `pool_init_probe` | Is position linearly readable off an UNTRAINED encoder, on REAL frames? |
| `zoom_error` | Is the encoder's positional error a LOCALISATION failure or a ZOOM failure? |

## state_sim_grpo  (9 scripts)

Sep 2026. GRPO and PPO inside the state-space simulator: per-gym fidelity, headroom, head-to-head play and run comparison. (`train_state_grpo.py`, `build_gyms.py`, `state_preflight.py` are still live in `scripts/`.)

| script | what it answered |
|---|---|
| `compare_skip` | Compare simulators at MATCHED REAL-TIME horizons, not matched step counts. |
| `compare_state_runs` | Put several state-GRPO runs side by side, per gym. |
| `corpus_button_rates` | The corpus's per-button press rates, as train_state_ppo computes them for its ButtonRateFloor. |
| `eval_state_policy` | Score a trained state-space policy against the frozen prior, per gym. |
| `gym_fidelity` | Where does the simulator over- or under-predict damage, per gym? |
| `gym_headroom` | How much damage is actually available in each gym's window, in real data. |
| `head_to_head` | Play two trained policies against each other, instead of scoring both against a third. |
| `report_state_grpo` | Read a state-GRPO run's log and say what actually moved, per gym. |
| `state_action_effect` | How much does the SIMULATOR's prediction depend on the buttons? |

## blocking_and_defense_analysis  (16 scripts)

Aug-Oct 2026. Does blocking pay, why does the bot take damage from zoners, how it reacts to bullets. The tools these studies share (`contact_decomp`, `guard_shift`, `threat_conversion`, `upstream`, `copycat_check`, `flicker_eval`, `matchup_profile`, `bc_guard_check`) are still live in `scripts/`.

| script | what it answered |
|---|---|
| `blocking_outcomes` | What does holding away do when an attack actually arrives? |
| `blocking_recovery` | Does the model KNOW that holding toward means no block? |
| `blocking_value` | Does blocking actually pay, in 200 hours of real Hisoutensoku? |
| `causal_effect_truth` | Empirical away-vs-toward effect on guarding, per corpus. |
| `cf_pair` | Compare a counterfactual PAIR of captures: same replay, one forced window. |
| `corpus_density` | How much of each corpus is actually an interaction? |
| `damage_sources` | Where does Cirno's HP go? |
| `guard_eval` | Analysis for the timed-block oracle test (docs/experiments/2026-10-08-guard-oracle-prereg.md). |
| `guard_failures` | POST-HOC (2026-10-09, after the matched-threat result; not pre-registered): when Cirno is free under a visible threat and holds away on ever |
| `proj_com` | Bullets in the COM's storms: does the bot's blocking still depend on how close they are? |
| `proj_distance` | Do humans -- and the policies cloned from them -- block more when a bullet is CLOSE? |
| `proj_probe` | Does the policy network compute "how soon will this bullet hit me"? |
| `proj_sensitivity` | Does the policy react to the bullets it is shown? |
| `proj_visibility` | How often does the opponent have more live bullets than the policy can see? |
| `ranged_rates` | How often is Cirno hit, and how often does she block, with the opponent far? |
| `stance_probe` | Is the defender's stick already readable from the state history? |

## misc  (4 scripts)

Sep-Oct 2026. One-off probes that fit no other era.

| script | what it answered |
|---|---|
| `action_influence` | Action Influence Curve: how far apart do two futures drift, given one state? |
| `action_information` | I_k = I(A_t ; F_{t+k} / F_t), estimated from the corpus. |
| `density` | Interaction density of a capture set, against a human reference. |
| `net_probe` | Can a compute node in one Slurm job reach a listener in another? |
