# Pre-registration: what would well-timed blocking be worth? (the timed-block oracle)

Written 2026-10-08, BEFORE any data from this test exists. Analysis: `scripts/guard_eval.py`,
committed with this file and dry-run on old data first. Nothing here changes after results arrive.

## Background

* The flicker test REFUTED within-chunk flicker as the cause of the bot's damage taken (see
  `2026-10-08-flicker-test-results.md`).
* Its leads, all post-hoc:
  * when hit while free, the bot held away 28% of the time, against 45% at threatened moments
    with no hit;
  * about 90% of hits land while the bot is COMMITTED (attack, skill, dash);
  * pure blocking (the turtle) took 0.08x the damage of doing nothing.

## Hypothesis (H_T)

The bot's damage taken is mainly a TIMING failure: its guard is not up, and it starts actions,
when a hit is about to arrive.

H_T predicts that an oracle which holds the guard exactly when a hit is imminent cuts damage taken
substantially. Being up to 30 ticks early also keeps the bot from starting actions into incoming
attacks.

## Manipulation: `vscom.GuardOverride` (`vscom_play --guard`)

The policy still decides every chunk. The oracle replaces the chunk with "hold away, nothing else"
when any of these triggers fires:
* **bullet:** a COM object with a live hitbox is on Cirno now, or passes within 80 px of her centre
  within H ticks. Closest approach is taken at relative velocity, in 2-D, over all 24 slots, with
  threat.py's geometry.
* **close:** the COM is within 0.3 stage widths and in an attack, skill or spell action (SokuLib
  300-699) or has a live hitbox.
* **spell:** the COM is in a spell card action (600-699), at any range.

It reads privileged state: it is an instrument, not a deployable player.

## Arms (Lunatic, 1 game per task, 10 matches per task, `--capture`)

| arm | policy | oracle | Patchouli, Yuyuko (tasks each) | Meiling |
|---|---|---|---|---|
| ppo-ind-a | PPO sq@50M | none | 2 | 1 |
| ppo-ind-b | PPO sq@50M | none, other seeds (A/A) | 2 | 1 |
| ppo-g-all30 | PPO sq@50M | `--guard all --guard-horizon 30` | 4 | 2 |
| ppo-g-bul30 | PPO sq@50M | `--guard bullets --guard-horizon 30` | 4 | 2 |
| ppo-g-all15 | PPO sq@50M | `--guard all --guard-horizon 15` | 4 | 2 |
| bc-ind | BC s0 | none | 2 | 1 |
| bc-g-all30 | BC s0 | `--guard all --guard-horizon 30` | 2 | 1 |

PPO is primary this time, because it is the policy that would be deployed. The question is the
value of timing, not a sampling manipulation. Seeds are unique per task and the order is shuffled.

## Primary contrast

PPO, pooled zoners (Patchouli + Yuyuko). Damage taken per second of play,
`sum(1 - p1_hp) / sum(decisions / 12)`, ppo-g-all30 vs ppo-ind (a and b pooled).
* The CI is 95% from a TASK-cluster bootstrap, the better-calibrated of the two in the flicker
  test. The match-cluster CI is reported too.

## Manipulation checks

* **MC-a (the oracle acts):** in ppo-g-all30 against zoners, the override fires on at least 5% of
  decisions (from the per-round `agent_stats`).
* **MC-b (the oracle can see the hits).** Replay the same trigger functions on the BASELINE
  (ppo-ind) captures, at every 5th frame in the 30 frames before each hit-sequence opener, stopping
  5 frames before impact. The trigger must fire before at least 60% of hit sequences against
  zoners.
  * Otherwise the hits come from things a threat-timed guard cannot see, and the test is
    INCONCLUSIVE, not a refutation.
* **MC-c:** time in blockstun in ppo-g-all30 is at least 2x ppo-ind's (zoners).

## Decision rule (primary)

* **CONFIRM** (timed defence is a major lever): MC-a, MC-b and MC-c pass, the ratio is at most 0.75,
  and the CI upper bound is below 0.90.
* **REFUTE** (timed defence is not a major lever): the manipulation checks pass and the CI lower
  bound is above 0.85.
* **PARTIAL:** the manipulation checks pass and the CI upper bound is below 1, but CONFIRM is not
  met.
* **INCONCLUSIVE:** anything else.

## Secondary predictions (H_T), stated now

1. **Dose-response:** damage taken all30 <= all15 (anticipation prevents commitments).
   bullets-only helps less than all if close-range and spell hits matter.
2. **Mechanism:** in all30, hits per minute while committed fall, and so do hits while free;
   blockstun time rises.
3. **Offense cost:** damage dealt per second falls (time is spent guarding). Round wins are the
   deployment-relevant number and are reported, though underpowered.
4. **Replication:** bc-g-all30 / bc-ind moves in the same direction as PPO.
5. **What the oracle cannot fix:** hits with no trigger in the 30 frames before them, in the
   baseline, are "invisible to a timed guard". Their share bounds what timing can do.
   * If damage taken does not fall although MC-b passes, the hits are punishments of the bot's own
     commitments: the COM reacts to the bot's action. The lever is then the choice to commit, not
     threat timing.

## Comparison with the previous batch

The flicker test's ppo-ind (same policy, 4 zoner tasks) is a secondary consistency check on the
baseline. It is not pooled into the primary.
