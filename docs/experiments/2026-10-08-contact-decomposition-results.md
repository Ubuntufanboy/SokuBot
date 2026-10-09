# Results: contact decomposition (pre-registration: 2026-10-08-contact-decomposition-prereg.md, amendment 1)

Array 62372909, 14/14 tasks COMPLETED, code 593450a. Outputs on amarel:
`~/sokubot-runs/contact-decomp/` (`A{5,10}-*.json`, `C-*.json`, `verdict-A{5,10}.txt`, task logs).

## Verdict

| Hypothesis | Verdict |
|---|---|
| H1 (hidden action identity) as the main cause | **Refuted in substance; PARTIAL under the amended rules** |
| H2 (information present, unused) | **MATERIAL** by rule. But 87-89% of the bots' visible hits came while Cirno was already committed 5 ticks before contact: the threat was in the observation, but the bot was locked into an action. Whether it was visible when the commitment BEGAN was not measured here. |
| H3 (unseeable) | Untestable at LEAD = 5 (as amended); at LEAD = 10, descriptive, ~0 |

**The user's objection (projectiles are visible, so H1 cannot be the whole story) was right.** It
understated the result:
* The bots' extra hits come almost entirely from threats that were ALREADY VISIBLE in the
  observation 5 ticks before contact.
* They land while the bot is COMMITTED: attacking, dashing or using a skill.
* The BC reproduces human guarding on human states to within 3 points, including against attacks
  whose identity it cannot see.

## Stage A (LEAD = 5): where the excess hits are

Hits per fight-minute by what existed 5 ticks before contact:

| group | visible | hidden | unseeable | total | blocks/min |
|---|---|---|---|---|---|
| human (300 replays, 773 min) | 1.62 | 4.09 | 0.16 | 5.87 | 6.00 |
| BC vs COM Yuyuko | 6.91 | 4.38 | 0.63 | 11.92 | 1.65 |
| PPO vs COM Yuyuko | 7.52 | 3.98 | 0.55 | 12.05 | 1.05 |
| BC vs BC-Yuyuko | 4.83 | 5.14 | 0.42 | 10.39 | 1.86 |
| PPO vs BC-Yuyuko | 5.17 | 4.25 | 0.49 | 9.90 | 0.94 |

**Share of the excess over humans** (round-cluster 95% CI):

| group | visible | hidden | unseeable |
|---|---|---|---|
| BC vs COM | 0.88 [0.82, 0.93] | 0.05 [-0.01, 0.10] | 0.08 |
| PPO vs COM | 0.96 [0.91, 1.01] | -0.02 [-0.07, 0.03] | 0.06 |
| BC vs BC-Yuyuko | 0.71 [0.62, 0.81] | 0.23 [0.13, 0.33] | 0.06 |
| PPO vs BC-Yuyuko | 0.88 [0.79, 0.99] | 0.04 [-0.07, 0.13] | 0.08 |

**When the bot gets hit: committed, not free.** Hits per fight-minute by Cirno's state 5 ticks
before contact:

| group | free | committed | other |
|---|---|---|---|
| human | 0.88 | 4.59 | 0.39 |
| BC vs COM | 0.90 | 10.41 | 0.63 |
| PPO vs COM | 0.67 | 10.64 | 0.74 |
| BC vs BC-Yuyuko | 0.61 | 9.07 | 0.71 |
| PPO vs BC-Yuyuko | 0.47 | 8.66 | 0.77 |

* **The excess lies while committed.** That is +4.1 to +6.1/min against a total excess of +4.0 to
  +6.2/min.
* **Per fight-minute, hits while free are at or below the human rate.** But the bots are free only
  6-8% of the time against humans' 15%. Per FREE minute they are hit 7.1-12.5 times against 5.8 for
  humans: 1.2-2.2x. See the post-hoc section.
* **The largest single cell is visible while committed:** human 1.29 against bots 4.3-6.5.
* **Denominator:**
  * Bots spend 0.68-0.72 of fight time committed, against human 0.59, i.e. 1.16-1.22x.
  * Per committed minute they are hit 12-15 times, against 7.8 for humans: 1.6-1.9x.

**Block fraction of contacts** (blocks / contacts):

| | visible | hidden | unseeable |
|---|---|---|---|
| human | 0.451 | 0.524 | 0.494 |
| bots pooled | 0.124 | 0.082 | 0.122 |

Amended H1 test (block ratio; Q = R_visible / R_hidden):

| group | Q | 95% CI | call |
|---|---|---|---|
| BC vs COM | 1.52 | [1.20, 1.97] | PARTIAL |
| PPO vs COM | 3.38 | [2.25, 5.51] | PARTIAL, since R_vis is 0.22 (< 0.5) |
| BC vs BC-Yuyuko | 1.57 | [1.18, 2.07] | INCONCLUSIVE |
| PPO vs BC-Yuyuko | 2.13 | [1.40, 3.59] | PARTIAL |

The amended rule therefore reads PARTIAL. The bots block somewhat more of what they can see than
of what they cannot, but they recover only 0.22-0.39 of human blocking even on visible threats.

**The original rules** (printed as pre-registered; superseded by amendment 1 for H1):
* H1 REFUTED as the main cause: the hidden share is < 0.25 in all four groups.
* H2 MATERIAL: the visible share is >= 0.30 in all four.

**Contact kind at t** (hits per fight-minute):

| | melee | projectile | unknown |
|---|---|---|---|
| human | 3.92 | 1.05 | 0.71 |
| bots | 2.2-4.1 | 3.2-5.3 | 2.7-4.6 |

* Bots take 3-5x the human rate of projectile hits; their melee hits are at the human level.
* "Unknown" means no live melee hitbox and no object within 80 px of Cirno's centre. It is likely
  large projectiles whose origin is far from their hitbox. That is not established.

**Checks:**
* human blocks with away held at t - 1: 0.987;
* unknown kind: 0.119 of human contacts (under the 0.20 flag);
* the bullet trigger on the policy's 8 slots agrees with all 24 slots on 0.995-0.999 of ticks in
  every group.

So a projectile's information is in the observation, as the user said.

**LEAD = 10 (descriptive):**
* Visible shares are 0.67-0.85 and hidden shares 0.18-0.25.
* Unseeable is about 0 (-0.03 to +0.08): at a human-ish reaction lead, attacks that start too late
  to see are not where the bots lose.

## Stage C: does the BC guard where humans guard? (held-out human states, decisions with Cirno free)

| subset | human away | BC s0 P(away) | gap s0 [95% CI] | gap s1 [95% CI] |
|---|---|---|---|---|
| visible | 0.656 | 0.630 | +0.026 [+0.017, +0.035] | +0.023 [+0.013, +0.033] |
| startup | 0.778 | 0.744 | +0.034 [+0.028, +0.039] | +0.031 [+0.024, +0.038] |
| decoy | 0.420 | 0.407 | +0.013 [+0.006, +0.019] | +0.006 [-0.001, +0.014] |
| quiet | 0.283 | 0.264 | +0.019 [+0.007, +0.031] | +0.003 [-0.009, +0.014] |

The sample is 579 / 572 held-out replays; 0 were dropped by the hp join check.

**Rule outcome:** H1 is PARTIAL for both seeds.
* The startup gap is under the 0.05 needed for "supported".
* Its CI upper bound (0.038-0.039) exceeds the 0.03 needed for "refuted".
* The decoy gap has the WRONG sign for H1: it is >= 0, not < 0.

**Calibration:** calibrated for both seeds. The visible gap is +0.02 to +0.03 and the quiet gap +0.00
to +0.02.

**What it means.**
* **The BC discriminates attack startups from harmless new moves almost exactly as humans do:**
  0.744 against 0.407, compared with humans' 0.778 against 0.420. That is 94% of the human
  difference.
* So human guarding in startup states is predictable from the observation (action_frame, velocities,
  hitbox counts and history) without an action id. That does not show the observation holds all
  the information an id would.
* **Every gap carries a positive offset of about +0.02**, including visible and quiet. Net of it, the
  startup-specific gap is about +0.01, which strengthens the reading against H1.
* **On the states humans reach, the BC holds away as humans do, in every subset.**
* **Yuyuko only:** the same within 0.06 (visible +0.04 to +0.06, startup +0.03 to +0.04).

**The threat fine-tune** (`ft-threat-s0`, with explicit time-to-impact inputs) is identical to its
control: visible 0.634 against 0.631. Given that the base BC is already calibrated on visible
threats, there was nothing for those inputs to add.

The contact-conditioned table (descriptive, biased by selection) shows gaps of +0.06 to +0.10 at
t - 1 before contacts, against +0.02 to +0.03 at quiet ticks. That is the selection bias amendment 1
predicted: a human who dodged leaves no contact.

## Post-hoc (advisor review, NOT pre-registered): exposure x conversion

`contact_decomp exposure`, on the same captures (array 62373645). Output:
`~/sokubot-runs/contact-decomp/posthoc/exposure.txt`.

**Time share** [free / committed / other] and **hits per minute IN that state**:

| | time share | hits per state-minute |
|---|---|---|
| human | 0.153 / 0.588 / 0.259 | 5.8 / 7.8 / 1.5 |
| BC vs COM | 0.072 / 0.696 / 0.232 | 12.5 / 14.9 / 2.7 |
| PPO vs COM | 0.063 / 0.719 / 0.218 | 10.7 / 14.8 / 3.4 |
| BC vs BC-Yuyuko | 0.075 / 0.679 / 0.246 | 8.1 / 13.4 / 2.9 |
| PPO vs BC-Yuyuko | 0.066 / 0.706 / 0.228 | 7.1 / 12.3 / 3.4 |

The bots are about 1.2-2.2x as exposed per minute in EVERY state, free included.

**Exposure** is the share of fight time with a visible threat on course. It uses the visible
category's own test, applied to every tick. **Conversion** is visible-category hits per minute of
that exposure.

| | exposure, all states | exposure while committed | conversion free / committed |
|---|---|---|---|
| human | 0.145 | 0.045 | 20 / 29 |
| BC vs COM | 0.153 | 0.086 | 119 / 70 |
| PPO vs COM | 0.138 | 0.073 | 113 / 90 |
| BC vs BC-Yuyuko | 0.146 | 0.066 | 58 / 65 |
| PPO vs BC-Yuyuko | 0.128 | 0.056 | 107 / 80 |

Split: log(bot/human visible hits per fight-minute) = log exposure ratio + log conversion ratio.
CIs are round-cluster.

| group | committed: exposure | committed: conversion | free: exposure | free: conversion |
|---|---|---|---|---|
| BC vs COM | +0.64 | +0.89 [0.80, 0.97] | -0.87 | +1.81 |
| PPO vs COM | +0.48 | +1.14 | -1.04 | +1.76 |
| BC vs BC-Yuyuko | +0.38 | +0.82 | -1.17 | +1.09 |
| PPO vs BC-Yuyuko | +0.22 | +1.03 | -1.54 | +1.70 |

* **Total exposure to visible threats is human-level:** 0.13-0.15 against 0.145. The bots are not
  in more threatened states overall, against the COM or the clone.
* **CONVERSION dominates in every group.** Given a threat on course, the bot is hit:
  * 2.3-3.1x as often per minute as humans while committed;
  * 3-6x while free.
* Exposure adds a smaller part while committed (1.25-1.9x): the bot is committed more of the time
  that a threat is present.

## Reading (revised after the post-hoc)

1. **Not an information problem.**
   * 71-96% of the excess hits were visible 5 ticks ahead.
   * On human states, the BC guards as humans do in every subset, attack startups included.
     Human guarding there is predictable without an action id.
   * The action-id hypothesis is refuted in substance as the main cause.
2. **Not positioning (exposure) either.** The bots face visible threats about as much of the time
   as humans do.
3. **It is CONVERSION: what happens once a threat is on course.**
   * With a threat on course, the bot is hit 2-6x as often as a human, free or committed.
   * This IS an in-game defence failure, and the earlier line "while free, not hit more" was wrong
     per free minute.
   * Yet on human states the same BC's per-tick P(away) matches humans. Two explanations remain:
     * **(a) Harder threats.** The bot's threatened states differ from human ones in detail
       (nearer, faster or denser threats, or a worse starting stance).
     * **(b) The ticks don't add up.** The bot's per-tick choices, each matching humans on
       average, do not add up to a successful defence over the many ticks of a threat. Examples:
       holds that flicker (the flicker test moved all-5 holds from 0.03 to 0.11, against humans'
       0.30), or grazes and commitments with no follow-through.

## Pre-registration deviation: stage B not run

* Under the pre-registration, a PARTIAL stage A (amended rule) triggers stage B, the offline
  action-id probe. The user approved that probe.
* It was NOT run. Reason: the excess is not in hidden contacts (0-23% of it); stage C shows human
  guarding is predictable without the id; and the post-hoc puts the loss in conversion of VISIBLE
  threats.
* Skipping it is a proposal for the user to decide, not a decision already made. It is ready to
  build if wanted.

## Next (proposed, not run)

**Matched-threat conversion** separates (a) from (b), offline and cheaply:
* Stratify visible-threat ticks by threat severity: time to impact, miss distance, number of live
  threats, and melee or projectile.
* Compare human and bot conversion WITHIN strata.
* Report what the bot did over the threat's ticks: held away, grazed (dash or fly), committed, or
  moved.

| Result | Points to |
|---|---|
| The bot converts more in matched strata | (b): execution and per-tick independence, or choices on its own states |
| Similar within strata, but the bot sits in harsher ones | (a): which threats it lets itself face |
