# Results: the timed-block oracle (pre-registration: 2026-10-08-guard-oracle-prereg.md)

Array 62362223: 50/50 tasks COMPLETED, code 3982d3a. Analysed by the committed `scripts/guard_eval.py`,
unchanged. Output: amarel `~/sokubot-runs/guard-test/result.{txt,json}`.

## Primary verdict: PARTIAL

PPO sq@50M, zoners: ppo-g-all30 / ppo-ind, damage taken **0.794, task-cluster 95% CI [0.735, 0.859]**
(match-cluster [0.749, 0.843]). A real reduction of about 20%. It missed the CONFIRM bar
(ratio <= 0.75) and is far from the REFUTE bar.

* **Control:** A/A ppo-ind-a / ppo-ind-b 0.999 [0.891, 1.111]. Clean.
* **Manipulation checks:** all pass.
  * MC-a: the override fired on 27% of decisions.
  * MC-b: the triggers were seen before 92% of baseline hits.
  * MC-c: blockstun 0.12% -> 5.1% of time (the turtle: 38%).

## Secondary

| arm (zoners) | damage taken | damage dealt | zoner rounds won |
|---|---|---|---|
| ppo-ind | 1 | 1 | 0.41 |
| ppo-g-all30 | 0.794 [0.735, 0.859] | 0.672 | 0.27 |
| ppo-g-all15 | 0.796 [0.742, 0.853] | 0.734 | 0.32 |
| ppo-g-bul30 (bullets only) | 0.863 [0.794, 0.936] | 0.860 | 0.44 |
| bc-g-all30 / bc-ind | 0.753 [0.673, 0.837] | 0.578 | 0.10 vs 0.30 |

* **No dose-response from anticipation:** all30 / all15 damage taken is 0.998. Bullets-only helps
  less than all (all30 / bul30 is 0.920).
* **Meiling:** all30 damage taken 0.773, rounds won 0.98 vs 0.85. Offense suffers less there.
* **The cost belongs to this blunt override, not to blocking in general.** It freezes all offense
  on 27% of decisions, so a learned policy that blocks and still attacks is not bounded by these
  win rates.

## Post-hoc (NOT pre-registered): `~/sokubot-runs/guard-test/commit_posthoc.{py,txt}`

* **Chip vs real hits.** Real (unblocked) hits: ppo-ind 10.76/min at 0.0727 each; all30 9.08/min
  at 0.0655. That is -16% hits and -10% damage per hit, so real damage per minute is -24%. Chip
  damage through the guard is small (0.02 bars/min).
* **Real hits while committed (ppo-ind, zoners, 2,100).**
  * The commitment chain runs on average 83 frames from its start to the impact.
  * The threat was already visible at the chain's start for 31% of these hits.
  * For 49%, nothing was visible at the start AND the COM began an attack after the chain began.
* **The COM looks reactive.**
  * After the bot starts a commitment, the COM starts an attack within 20 frames 18.8% of the
    time, against 8.6% after random free frames (2.2x). Within 40 frames: 33.6% vs 16.0%. Median
    delay 63 vs 120 frames.
  * Human Patchouli/Yuyuko players after human Cirno commits: 18.5% vs 17.0% (1.1x).
  * The direction is NOT established: the bot might commit on cues that precede COM attacks. But
    the coupling is COM-specific.

## Reading

* Timed blocking is worth about 20-25% of the damage taken against the COM zoners. It is a real
  lever, but not the main one.
* About half of the bot's hits come from attacks that begin after the bot has committed: long
  chains of actions, about 83 frames, that the COM answers.
* What the bot commits to, and when, against an opponent that reacts, is the larger remaining
  lever. That reactivity is a property of the COM that human opponents did not show in this
  measure, so part of the zoner gap may not transfer to a human Yuyuko.
