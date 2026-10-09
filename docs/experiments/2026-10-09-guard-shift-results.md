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

**Human calibration (check 2):**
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
| **joint F7 x F5** | **+1.08 [0.90, 1.30]** | **+0.84 [0.67, 1.07]** | |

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

## Reading

1. **When a threat appears, humans are usually ALREADY retreating.** 62% are moving away, 41% in the
   walk-back action. From there the policy keeps holding away (0.81-0.92).
2. **The bots meet the same threats in other states:**
   * mid-jump (38-41% against 12%);
   * just out of a dash (37-45% against 16%);
   * standing still or moving toward the opponent;
   * against the COM, far away (65% at >= 0.4 against 15%).

   Human data says Cirno guards much less from these states (0.17-0.34), and the BC copies that.
3. **The guard is largely a CONTINUATION of a retreat, and the bots are rarely retreating.**
   * Composition by motion explains about 2/3 of the gap. Motion with distance explains all of it,
     in all four bot groups.
   * The rest is within-bin: even when moving away, the bot's states get 0.63 against 0.81.
4. **A caveat on cause.** Moving away at r is partly the RESULT of holding away just before, so
   "already retreating" partly restates "already guarding". The variables that are not
   restatements point upstream, to how the bot APPROACHES threats:
   * jumping (F3);
   * dashing (F4);
   * distance (F5).

   This matches:
   * the user's 10-06 playtest note ("lacks the patience to carefully graze Yuyuko's bullets and
     then attack");
   * the expert's "doesn't respect projectiles";
   * 10-07's "the bot is at range on 58% of decisions, humans 25%".
5. **Not a perception problem and not a guard-reading problem.** It is closed-loop covariate shift:
   * the policy imitates human guarding faithfully state by state;
   * but its own trajectories bring it to threats in states where humans rarely are, and where
     humans guard less;
   * PPO inherited this unchanged.

## Next (proposed, not run)

1. **Upstream, offline:** in the ~30 ticks BEFORE a threat becomes visible, what does Cirno do,
   bots against humans?
   * jump, dash, approach, or retreat;
   * and is the BC's P(jump / dash / approach) there calibrated on human states against its own?

   This finds where the trajectories split.
2. **A fix aimed at the mechanism** (own pre-registration):
   * teach guarding from the states the bot actually reaches: DAgger-style relabelling of its own
     threatened free states, with the timed-guard oracle's rule as teacher (the oracle's guards
     work at the human rate, 1.3%);
   * and/or shape PPO toward a retreating posture when a threat is on course.

   The oracle's bluntness (it froze offense) argues for teaching only the free-and-threatened
   decision.
