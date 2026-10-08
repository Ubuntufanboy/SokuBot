# Pre-registration: does within-decision input flicker cause the bot's damage taken?

Written 2026-10-08, BEFORE any data from this test exists. Analysis script:
`scripts/flicker_eval.py`, committed with this file and dry-run on old data first. Nothing in this
file is changed after results arrive; deviations are reported as deviations.

## Hypothesis (H)

`SokuPolicy` samples each of a decision's 5 ticks independently. On human states BC reproduces the
human per-tick marginals, P(away) 0.336 vs 0.334. Independent sampling, though, turns the humans'
held inputs into flicker:
* away held on all 5 ticks: 7.9% vs 29.6%;
* attack onsets inside a chunk: 12.5% vs 1.6%.

H: this flicker is a cause of the bot's damage taken. An incoherent guard and extra commitments
(attacks, accidental dashes) leave it hittable. H predicts that removing the flicker while keeping
every per-tick marginal fixed lowers damage taken.

## Manipulation

`--couple all`: one uniform per chunk shared by its ticks, drawn by inverse CDF. Every per-tick
marginal is the policy's own; only the dependence between ticks changes. Offline on human states,
BC-coupled matches the human chunk structure: 30.1% all-5, 1.2% onsets.

## Arms (Lunatic COM, level 3; one game per task, 10 matches per task, `--capture`)

| arm | policy | sampling | opponents | tasks per opponent |
|---|---|---|---|---|
| bc-ind-a | BC s0 (`bc/bc-cirno-s0.pt`) | independent (as deployed) | Patchouli, Yuyuko, Meiling | 2 |
| bc-ind-b | BC s0 | independent, other seeds (A/A control) | Patchouli, Yuyuko, Meiling | 2 |
| bc-all | BC s0 | `--couple all` | Patchouli, Yuyuko (4 each), Meiling (2) | 4 / 2 |
| bc-dir | BC s0 | `--couple dir` (directions only) | Patchouli, Yuyuko | 2 |
| bc-btn | BC s0 | `--couple btn` (buttons only) | Patchouli, Yuyuko | 2 |
| bc-sticky | BC s0 | `--couple all --sticky 0.75` (holds of ~4 chunks) | Patchouli, Yuyuko | 2 |
| ppo-ind | PPO sq@50M (`vscom-bcppo-s0-sq/policy_at_50M.pt`) | independent | Patchouli, Yuyuko, Meiling | 2 |
| ppo-all | PPO sq@50M | `--couple all` | Patchouli, Yuyuko, Meiling | 2 |
| turtle | scripted | holds away every tick | Patchouli, Yuyuko, Meiling | 1 (3 matches) |
| neutral | scripted | presses nothing | Patchouli, Yuyuko, Meiling | 1 (3 matches) |

Every task has its own seed. Task order in the array is shuffled, so time and node effects spread
across arms.

### Changes made before any test data (from the dry run and the smoke test)

* **Dry run** (`flicker_eval` on old data under the new naming: BC s0 vs s1 as the A/A pair, sq@50M
  as a fake treatment). The match-cluster CI is about twice the round-level estimate: +-13% at 20 vs
  40 matches. bc-all therefore gets 4 tasks per zoner (40 matches each). The primary CI is then
  about +-7.5%, so REFUTE is reachable.
* **Smoke** (f980838, one match each). The BC sticky and dir arms played normally. The turtle held
  away on 99% of frames and spent 28% of the time in blockstun. Against MEILING it took 0 hits in
  5 min, only chip damage from spells. Its rounds are long, so the scripted arms play 3 matches.
  This Meiling observation is NOT the pre-registered premise check, which is on zoners.

## Primary contrast

BC, pooled zoners (Patchouli + Yuyuko), damage taken per second of play:
`sum(1 - p1_hp) / sum(decisions / 12)` over rounds. Compared: bc-all vs bc-ind (a and b pooled), as
a ratio.
* 95% CI by MATCH-cluster bootstrap: 10,000 resamples, matches resampled within each arm.
* Expected SE per arm is about 3% (round-level). The A/A pair shows whether that is realistic.

## Manipulation checks (from the captures, pooled zoner cells, arm vs bc-ind)

**Ranged-threat window.** A 5-tick window aligned to the decision grid, in which:
* a COM live-hitbox bullet is within 180 game units (0.15 stage widths) of Cirno, in 2-D;
* the COM is at least 360 units (0.3) away horizontally.

The grid phase is chosen per round: the phase where the P1 input word changes most often.

* **MC-dir:** the share of threat windows with AWAY held on all 5 ticks is at least 3x bc-ind's.
* **MC-btn:** attack-button onsets (rising edges of a, b, c, spell) per fight-minute are at most
  0.6x bc-ind's.

Which checks each arm must pass:
* bc-all: both.
* bc-dir: MC-dir.
* bc-btn: MC-btn.
* bc-sticky: both, plus a mean away-run length above bc-all's.
* ppo-all: is reported against ppo-ind the same way.

## Decision rule (primary)

* **CONFIRM** (within-chunk flicker causes part of the damage). All four must hold:
  * bc-all passes both manipulation checks;
  * the ratio is at most 0.85;
  * the CI upper bound is below 0.95;
  * |log(A/A ratio)| is less than half of |log(effect ratio)|.
* **REFUTE** (the within-chunk version of H): the manipulation passes AND the CI lower bound is
  above 0.90. That excludes a 10% drop.
* **INCONCLUSIVE:** anything else, including a failed manipulation check.

## Falsification tests beyond the primary

1. **Premise and instrument (turtle vs neutral, zoners).** The turtle must spend at least 10% of
   fight time in blockstun, and take damage per second at most 0.7x neutral's.
   * Otherwise holding away does not stop these COMs, and the guard half of H is falsified. The
     button half can survive.
2. **Mechanism, required to call a CONFIRM "mechanism-consistent".** bc-all vs bc-ind, zoners:
   * time in blockstun at least 1.5x;
   * hits per minute while committed (attack, skill, spell, dash/fly) down;
   * the far fraction and the time a COM bullet is near Cirno each within ±20%;
   * damage per hit sequence within ±15%.
   * A drop in damage taken WITHOUT the blockstun rise means something else did it, such as
     spacing.
3. **Dose-response.**
   * Damage taken: ind > {dir, btn} > all >= sticky.
   * dir raises blockstun more than btn does; btn cuts onsets more than dir does.
   * A reversed order is evidence against the mechanism even if the primary confirms.
4. **Zoner specificity.** H explains the zoner gap only if the drop vs zoners is at least the drop
   vs Meiling, as a ratio. A drop only vs Meiling means H explains frozen defense, not the zoner
   gap.
5. **Replication on PPO.** ppo-all vs ppo-ind, same statistic.
   * If BC confirms and PPO is null: flicker matters, but PPO's marginals adapted to independent
     sampling, so the fix has to be in training.
   * If BC is null and PPO confirms: inconclusive.
6. **Offense confound.** Report damage dealt per second, and hits taken per minute of time the COM
   is NOT in hitstun. Lower offense gives the COM more free time, which pushes damage taken UP,
   against H.

## Scope

* A null on bc-all refutes WITHIN-chunk flicker only. Humans hold for about 20 ticks (about 4
  chunks); bc-sticky tests that longer horizon.
* If bc-all and bc-sticky are both null, temporal coherence up to about 20-tick holds is not the
  cause of the damage, and H is rejected.
* Win rates are reported but underpowered: about 20 matches per cell.
