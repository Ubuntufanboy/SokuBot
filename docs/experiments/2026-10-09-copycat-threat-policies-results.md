# Results: do the policies WITH threat inputs read the bullets? (pre-registration: 2026-10-09-copycat-threat-policies-prereg.md)

Code 17361ca, Amarel login node (amarel4), attached to a live ssh session, niced, 2 threads:
12:17-12:26, 8 profiles. Output: amarel `~/sokubot-runs/copycat/threat/` (`H-*.npz`, `B1-*.npz`,
`report-*.txt`, `compare.txt`). Every npz member was read back before the report.

## Checks: all PASS

* Null edit: max |dP| = 0 for all four policies.
* 0 manipulation violations.
* Dose check: <= 0.0002.
* No edit flagged off-distribution.
* **The threat block follows the edits.** A test added after the run (`test_threat_block_follows_the_edits`)
  confirms that removing the planted on-course bullet changes the threat-v1 columns rebuilt from the
  edited rows by > 0.05. The policies had the signal in front of them.

## Primary: BOTH pairs BLIND

Human threatened ground ticks (n 2,372), calm ground (n 2,264); at rest:

| policy | E0 | G | R_a (every threat input) | R_c (on-course threats) |
|---|---|---|---|---|
| BC fine-tune WITH threat inputs | 0.630 | +0.297 | +0.041 [+0.026, +0.056] | **+0.010 [+0.002, +0.019]** |
| its control (no threat inputs) | 0.630 | +0.297 | +0.037 | +0.004 |
| PPO threat@50M WITH threat inputs | 0.565 | +0.261 | +0.029 [+0.012, +0.047] | **-0.009 [-0.019, +0.001]** |
| PPO sq@50M (no threat inputs) | 0.571 | +0.264 | +0.031 | -0.008 |

| pair | D_c = R_c(threat) - R_c(control) [95% CI] | D_a | call |
|---|---|---|---|
| BC | +0.006 [+0.002, +0.009] | +0.004 | **BLIND** (R_c 0.010 < 0.25 G = 0.074; D_c < 0.05) |
| PPO | -0.002 [-0.008, +0.004] | -0.001 | **BLIND** (R_c -0.009 < 0.25 G = 0.065) |

Every policy individually reads COPYCAT by the original rule, and the real still ticks agree.

**On the COM's own states (B1; descriptive), threat policy vs control:**

| | E0 - Tc, ground | M - MTc, ground (at rest) | E0 - Tc, air | E0 - Ta, air |
|---|---|---|---|---|
| BC pair | +0.005 vs +0.003 | +0.010 vs +0.007 | +0.023 vs +0.014 | +0.098 vs +0.094 |
| PPO pair | +0.003 vs +0.003 | +0.005 vs +0.003 | +0.014 vs +0.013 | +0.098 vs +0.097 |

Even in COM storm states, where the threat features differ most, the threat policies respond to
on-course bullets no more than their controls (within 0.01).

## Reading

1. **Explicit threat features did not make the bullets matter, in either training regime.**
   * The BC fine-tune and PPO's 10M steps with the threat block respond to on-course bullets exactly
     as their controls do, which is almost not at all.
   * PPO's R_c is even slightly negative.
2. **By the pre-registered overall rule: the training signal is the bottleneck, not the
   information.**
   * Likelihood on human replays cannot reward reading the bullets: on human states, motion,
     recent stun and closeness already predict the guard.
   * PPO's 10M steps (40-50M, the squared COM mix) did not discover it either.
3. **This agrees with the 10-07 validation, by a different instrument.** That found far_incoming KL
   0.061 against 0.033, P(back) 0.311 against 0.308, and val NLL identical. Now: P(away)'s response
   to on-course bullets is 0.010 against 0.004.
4. **What a fix must therefore supply:** a learning signal that pays specifically for guarding when
   a bullet is on course. Options:
   * a teacher or target from the on-course rule (the oracle's rule);
   * a guard reward conditioned on on-course threats;
   * training states where bullets, and not posture, predict the guard.

   More inputs, or the same objectives run longer, are not indicated.

## Caveats

* The primary is ground only. In the air the bullets move P(away) more (E0 - Ta 0.09-0.10 on COM
  states), but no more for the threat policies than for their controls.
* PPO is one seed and one checkpoint at 50M; the BC fine-tune is one seed.
* BLIND describes these trained policies. The features are valid predictors of being hit (AUC
  0.85, 10-07). The policies just never came to use them.
