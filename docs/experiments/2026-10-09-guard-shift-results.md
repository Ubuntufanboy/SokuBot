# Results: guard shift (pre-registration: 2026-10-09-guard-shift-prereg.md, amendments 1-2)

Array 62378742, 6/6 tasks COMPLETED, code b22d846. Output: amarel `~/sokubot-runs/guard-shift/`
(`{H,B1,B2,P1,P2,Hall}.npz`, `report.txt`, `report-ppo.txt`, `report-hall.txt`).

## Checks

**The gate (amendment 2): PASS.** On the bot's own threatened free decision-grid rows, the
rebuilt BC predicts its actual away-holding:

| group | predicted | actual | difference |
|---|---|---|---|
| B1 (vs COM) | 0.350 | 0.361 | -0.012 |
| B2 (vs clone) | 0.390 | 0.400 | -0.010 |
| PPO's states (descriptive), BC s0 / PPO | | | -0.04 to +0.01 |

So the rebuilt observation is what the policy saw.

**Human calibration (check 2).** Under amendment 2 the gate applies to every group, and H on
decision-grid rows is -0.052: a MARGINAL FAIL of the amended gate. Its direction (the BC
under-predicts human guarding) makes the gap below conservative, so the verdict does not change.
The figures:
* Held-out Yuyuko replays, all threatened free ticks: P_BC 0.611 against human 0.648, -0.037
  (pass).
* The same on decision-grid rows: -0.052, marginally over 0.05 (n = 641).
* All opponents: -0.012 / -0.025 (pass).
* The BC slightly UNDER-predicts human guarding against Yuyuko. That works against the gap
  measured below, not for it.

## P1, the premise: CONFIRMED

| | P_BC(away) on threatened free states | gap to H [95% CI] | decision-grid rows only |
|---|---|---|---|
| H, humans vs Yuyuko (held out, 3,255) | 0.611 | | 0.615 |
| B1, BC vs COM (its own, 2,589) | 0.345 | +0.266 [+0.209, +0.324] | +0.267 |
| B2, BC vs BC-Yuyuko (its own, 1,058) | 0.386 | +0.225 [+0.158, +0.284] | +0.218 |
| PPO vs COM (by BC s0 / by PPO) | 0.319 / 0.327 | +0.292 | |
| PPO vs BC-Yuyuko | 0.393 / 0.371 | +0.218 | |

* The SAME policy that holds away 61% of the time on human threatened states holds away 32-39%
  of the time on its own.
* PPO's policy is the same as BC's on its states (0.33 / 0.37). PPO did not change this.

## P2, what drives it: Cirno's MOTION when the threat arrives

Composition share of the gap (cluster 95% CI). "DRIVER" means share >= 0.5 with CI lower > 0.25 in
both B1 and B2:

| feature | B1 | B2 | call |
|---|---|---|---|
| **F7 velocity vs opponent** | **+0.70 [0.57, 0.86]** | **+0.64 [0.46, 0.84]** | **DRIVER** |
| F5 separation | +0.73 [0.49, 1.03] | +0.34 [0.18, 0.54] | partial |
| F3 free action id | +0.37 | +0.32 | partial |
| F4 recent (r-10..r-1) | +0.29 | +0.34 | partial |
| F1 airborne, F2 height, F6 crossed, F8 spirit, F9 threat, F10 opponent action, F11 hp | -0.03 to +0.11 | -0.02 to +0.08 | none |
| **joint F7 x F5** | **+1.08 [0.90, 1.30]** | **+0.84 [0.67, 1.07]** | most to all |

**Replication of the driver:**
* PPO's states: F7 +0.87 / +0.72, joint +1.23 / +1.04.
* Against humans of every opponent: F7 +0.67 / +0.57 (DRIVER). The joint with F3 is +0.76 / +0.73.

**The bins.** Share of threatened free ticks / P_BC(away):

| F7 | humans | BC vs COM | BC vs clone |
|---|---|---|---|
| moving AWAY | **0.625 / 0.81** | 0.293 / 0.63 | 0.338 / 0.64 |
| still | 0.234 / 0.34 | 0.386 / 0.21 | 0.473 / 0.25 |
| moving toward | 0.141 / 0.17 | 0.321 / 0.25 | 0.189 / 0.28 |

| F3 free action id | humans | BC vs COM | BC vs clone |
|---|---|---|---|
| 5 (walking back) | **0.414 / 0.92** | 0.067 / 0.84 | 0.110 / 0.90 |
| 6-8 (jumps) | 0.123 / 0.55 | **0.406 / 0.23** | **0.382 / 0.27** |
| 9 (falling) | 0.143 / 0.52 | 0.377 / 0.47 | 0.370 / 0.44 |

| F4 in the last 10 ticks | humans | BC vs COM | BC vs clone |
|---|---|---|---|
| dashed | 0.163 | 0.449 | 0.375 |
| nothing | 0.661 | 0.299 | 0.346 |

| F5 separation | humans | BC vs COM | BC vs clone |
|---|---|---|---|
| >= 0.4 | 0.149 | 0.655 | 0.336 |

**Threat kind and severity (F9), airborne (F1), spirit, hp and crossed-up do NOT explain it.**
* The bots are airborne more (53-61% against 27%).
* But on human states the BC guards almost as much in the air as on the ground (0.56 against
  0.63).

## Post-hoc (advisor review, not pre-registered): starting a guard, or continuing one?

F7 ("moving away") and the walk-back bin are partly what holding away PRODUCES, so the driver above
is partly circular. Re-run as array 62379362 (`v2/posthoc.txt`).

**(1) The gap, split on whether away was held on any tick of r-5..r-1.** Each cell is the share of
threatened free ticks / P_BC(away):

| | humans | BC vs COM | BC vs clone | PPO vs COM | PPO vs clone |
|---|---|---|---|---|---|
| NOT already holding away | 0.24 / 0.179 | 0.24 / 0.131 | 0.24 / 0.142 | 0.19 / 0.144 | 0.20 / 0.156 |
| gap | | +0.048 [+0.001, +0.092] | +0.037 [-0.015, +0.086] | +0.035 [-0.016, +0.080] | +0.023 [-0.034, +0.075] |
| ALREADY holding away (any of 5 ticks) | 0.76 / 0.749 | 0.76 / 0.412 | 0.76 / 0.463 | 0.81 / 0.360 | 0.80 / 0.452 |
| gap | | +0.337 [+0.284, +0.388] | +0.286 [+0.221, +0.346] | +0.390 [+0.339, +0.439] | +0.297 [+0.232, +0.361] |

**(2) The share of the gap explained by the variables that are NOT restatements of guarding:**

| | BC vs COM | BC vs clone | PPO vs COM | PPO vs clone |
|---|---|---|---|---|
| jump / fall / other | 0.20 | 0.23 | 0.22 | 0.27 |
| **jump/fall x recent action x separation (joint)** | **0.76 [0.50, 0.92]** | **0.62 [0.33, 0.82]** | **0.80 [0.49, 0.95]** | **0.86 [0.50, 1.14]** |

## Reading (revised after the post-hoc)

1. **The BC's guard probability IS much lower in its own threatened states:** 0.35-0.39 against
   0.61 (P1 CONFIRMED). PPO's policy matches BC's there.
2. **It is NOT the guard ONSET.** From a state with no recent away-holding, the BC starts guards
   on the bot's states at about the human rate (gap +0.02 to +0.05, CI including 0 in 3 of 4).
3. **It IS the CONTINUATION.**
   * Humans meet threats in an established retreat, from which the policy keeps holding away
     (0.75).
   * The bots' recent holds are as frequent by this measure (any of 5 ticks), but brief per-tick
     flicker, not a retreat. The bots meet the threat mid-jump or falling, just after a dash, and
     (against the COM) far away.
   * From those states the policy continues guarding at 0.36-0.46.
   * Those non-circular situational variables explain 62-86% of the gap.
4. **So the fix is UPSTREAM of the guard decision.**
   * Teaching guard onsets (DAgger relabelling of onsets) would aim at the part that already
     matches humans.
   * What differs is how the bot moves INTO threats: jumping and dashing in instead of retreating,
     and holds that never become a sustained retreat. That last is the per-tick flicker; the
     flicker test removed it without changing the approach.
   * Matches the user's 10-06 "lacks the patience to carefully graze Yuyuko's bullets and then
     attack" and the expert's "doesn't respect projectiles".
5. **Not perception and not guard reading.** It is closed-loop covariate shift in the APPROACH.
   PPO inherited it unchanged.

## Next (proposed, not run)

1. **Upstream, offline.** In the ~30 ticks BEFORE a threat becomes visible, what does Cirno do,
   bots against humans (jump, dash, approach, retreat)? Is the BC's P(jump / dash / approach)
   there calibrated on human states against its own? This finds where the trajectories split.
2. **A fix aimed at the approach and at sustained holds** (own pre-registration). Candidates:
   * tick-coherent actions (holds) together with a PPO term that rewards a retreating, guarding
     posture while a threat is on course;
   * or a teacher for the pre-threat approach.

   Guard-onset relabelling is NOT indicated by this result.
