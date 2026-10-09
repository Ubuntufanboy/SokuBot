# Results: copycat check (pre-registration: 2026-10-09-copycat-prereg.md)

Code 9ea6c97, run on the Amarel login node (niced, 2 threads, no Slurm). Output: amarel
`~/sokubot-runs/copycat/` (`part0.txt`, `{H,B1,B2}.npz`, `report.txt`).

Wall time: H 98 s (the guard shift's H took 3 min 17 s on a compute node), B1 55 s, B2 33 s.

**Two operational notes:**
* The first launch, a nohup'd background process on amarel4, was killed within 2 minutes with no
  trace (no OOM, no segfault; KillUserProcesses is off). It was rerun attached to a live ssh session.
* The first H.npz (11:21) had a bad CRC in one member (`wall.npy`). It was regenerated, and all
  three files were verified by reading every member before the report.

## Part 0 (no forward passes): INCONCLUSIVE, leaning AGAINST a starting deficit

Guard-shift `v2/H.npz`, decision-grid rows: the BC's prediction (pt0) against the humans' actual
away over r+1..r+5 (emp5).

| | n | BC | humans | emp5 - pt0 [95% CI] |
|---|---|---|---|---|
| NOT already holding away | 155 | 0.196 | 0.111 | **-0.085 [-0.127, -0.042]** |
| already holding away | 486 | 0.750 | 0.846 | +0.096 [+0.061, +0.134] |

The pre-registered signature (the BC predicting FEWER guard starts than humans made) is absent.
It predicts MORE starts and less continuation. All threatened ticks, off-grid, give the same
pattern (0.177 against 0.095; 0.747 against 0.831).

## Checks: all PASS

* **Null edit:** max |dP| = 0 (gate < 1e-5) in every group.
* **Manipulation:** 0 violations for every edit and group.
* **Dose check:** on the 75 already-still threatened ground ticks, mean |P(M) - P(E0)| = 0.0000, so
  M is used.
  * This check is weak by construction: on those ticks the edit changes almost nothing in the raw
    columns.
  * It shows that the M edit alters nothing else (ax and ay are 0 there too).
* **No edit flagged off-distribution.** P(up) does roughly double under M (0.067 -> 0.143), but
  stays within the band.
* **Overflow:** 29,661 opponent rows held more live objects than the 24 capture slots. Tc cannot
  remove objects past slot 24, but those are not among the policy's 8 slots either. Ta, which
  decides the call, removes everything.

## Primary: COPYCAT

Human threatened ground ticks (n 2,372) and calm ground ticks (n 2,264), BC s0's held-out replays
vs Yuyuko:

| quantity | value [95% CI] | threshold |
|---|---|---|
| G = P(E0, threatened) - P(E0, calm) | 0.629 - 0.333 = **+0.296 [+0.234, +0.356]** | |
| R_a = P(M) - P(M+Ta), every threat input removed, at rest | **+0.036 [+0.022, +0.050]** | 0.25 G = 0.074 |
| R_c = P(M) - P(M+Tc), on-course threats removed, at rest | **+0.004 [-0.004, +0.012]** | 0.5 G = 0.148 |

**COPYCAT (R_a < 0.25 G), not at the boundary.**

**Corroboration on real still ticks, with no synthetic history** (n 75): R_a +0.028 [+0.009,
+0.052], R_c +0.005 [-0.007, +0.021]. Also COPYCAT.

## Descriptive

**Mean P_BC(away), human threatened ground ticks:**

| | observed | threat removed, on course (Tc) | every threat input removed (Ta) |
|---|---|---|---|
| motion as observed | 0.629 | 0.633 | 0.620 |
| Cirno at rest (M) | 0.391 | 0.387 | 0.355 |
| current velocity only zeroed (V) | 0.431 | | |

| subset | E0 | Ta | M | M+Ta |
|---|---|---|---|---|
| walking back (57%) | 0.920 | 0.913 | 0.490 | 0.445 |
| not walking back | 0.245 | 0.234 | 0.260 | 0.238 |
| calm, walking back (29%) | 0.888 | 0.885 | 0.271 | 0.266 |
| calm, all | 0.333 | 0.331 | 0.157 | 0.156 |

* **The bullets barely enter.** With her motion intact, removing every opponent object and the live
  hitbox moves P(away) by 0.009. Removing only the ones on course moves it by nothing.
* **Her own motion carries much of it.** Holding her at rest takes 0.629 to 0.391. Zeroing only
  her CURRENT velocity takes it to 0.431, so most of that comes from the present velocity rather
  than the position history.
* **Walking back gives 0.92 whether or not a threat is present** (calm walking back: 0.89).
* **NOT EXPLAINED (not pre-registered):** at rest and with every threat input removed, threatened
  states still get 0.355 against calm states' 0.156.
  * About 0.2 of the policy's threatened-calm difference is carried by context that is neither her
    motion nor the bullets.
  * Candidates:
    * the opponent's own state (an attack animation before its hitbox is live, its position or
      motion);
    * recent blockstun in the history window (humans' pre-threat windows are 35% stun);
    * separation.
  * The first would be a LEGITIMATE threat cue (an attack startup). The second would be another
    copy cue. This run cannot tell them apart.

**Airborne human threatened ticks (Ta and Tc only):** 0.563 -> 0.509 (Ta), 0.564 (Tc). A bullet
effect slightly larger than on the ground; course still does nothing.

**Bot states (ground; descriptive):**

| | E0 | Ta | M | M+Ta | M+Tc | air: E0 -> Ta |
|---|---|---|---|---|---|---|
| B1, BC vs COM (n 1,007) | 0.277 | 0.247 | 0.206 | 0.152 | 0.199 | 0.389 -> 0.296 |
| B2, BC vs BC-Yuyuko (n 497) | 0.385 | 0.364 | 0.252 | 0.200 | 0.231 | 0.387 -> 0.314 |

On its own states the bullets move P(away) a little more: 0.02-0.05 on the ground, 0.07-0.09 in the
air. Whether they are on course still barely matters (<= 0.02).

## Post-hoc (advisor review, NOT pre-registered): what carries the threatened-calm difference?

**G decomposed** (human ground ticks; at-rest values from both groups):

| part of G = 0.296 | amount | share |
|---|---|---|
| Cirno's own motion: G minus the at-rest gap (0.391 - 0.157 = 0.234) | 0.062 | ~21% |
| the bullets and the live hitbox, at rest (R_a) | 0.036 | ~12% |
| **residual:** at rest with no threat inputs, threatened minus calm (0.355 - 0.156) | 0.199 | ~67% |

So motion sets the LEVEL (walking back gives 0.92, threat or not), but it carries only about a fifth
of what separates threatened from calm.

**The residual split** (re-run as `v2/`, code 631f120; the primary report reproduced exactly).
"Residual" is P(M+Ta) on threatened ticks minus calm ticks' P(M+Ta) at the same separation mix, with
a cluster 95% CI.

| humans, threatened ground subset | n | share | E0 | M+Ta | residual |
|---|---|---|---|---|---|
| all | 2,372 | 1.00 | 0.629 | 0.355 | +0.188 [+0.140, +0.237] |
| projectile-only threat | 1,394 | 0.59 | 0.620 | 0.374 | **+0.217 [+0.137, +0.291]** |
| melee-only threat | 934 | 0.39 | 0.649 | 0.334 | +0.151 [+0.111, +0.192] |
| opponent attack/skill/spell | 1,614 | 0.68 | 0.643 | 0.359 | +0.185 |
| opponent dash | 607 | 0.26 | 0.633 | 0.362 | +0.210 |
| opponent free | 118 | 0.05 | 0.571 | 0.345 | +0.188 |
| **hitstun/blockstun in the window** | 658 | 0.28 | 0.812 | 0.522 | **+0.341 [+0.245, +0.433]** |
| no stun in the window | 1,714 | 0.72 | 0.559 | 0.292 | +0.129 [+0.080, +0.182] |
| separation < 0.1 | 283 | 0.12 | 0.703 | 0.509 | +0.307 |
| separation 0.1-0.2 | 791 | 0.33 | 0.747 | 0.447 | +0.232 |
| separation 0.2-0.4 | 949 | 0.40 | 0.638 | 0.312 | +0.172 |
| separation >= 0.4 | 349 | 0.15 | 0.280 | 0.139 | +0.037 [+0.004, +0.071] |
| projectile-only, no stun, opponent not attacking | 510 | 0.22 | 0.497 | 0.267 | +0.123 [+0.027, +0.209] |

* **NOT the opponent's attack state.** The residual is the same whether the opponent is attacking,
  dashing or free. It is also not melee-specific: projectile-only carries it fully. The alternative
  headline "reads melee startups, blind to projectiles" is NOT supported.
* **About half goes with recent hitstun or blockstun in the window**: Cirno in a pressure sequence,
  the guard-shift "continuation" again. That is another copy-type cue: what she was just doing.
* **The rest grows with closeness**, beyond what calm states at the same range get. It is not
  identified further. In the cleanest subset (projectile-only, no stun, opponent not attacking),
  +0.12 remains.
* **Bot states show the same pattern, smaller.** BC vs COM's threatened ground ticks are 65% at
  separation >= 0.4. There E0 is 0.18 and the residual 0.05: at range, nothing the policy uses
  signals the threat.

## Reading (revised after the post-hoc)

1. **High confidence: the policy barely uses the bullets.**
   * Removing every opponent object and the live hitbox moves P(away) by 0.01 with motion intact
     and 0.04 at rest, against a 0.30 threatened-calm difference. On bot states it is 0.02-0.05, and
     0.05-0.09 in the air.
   * Whether a bullet is on course does not enter at all, anywhere.
   * This is the user's observation ("projectiles have hitboxes that move towards Cirno yet it
     still refuses to block"), now measured inside the policy.
2. **The pre-registered call stands: COPYCAT, R_a < 0.25 G.** The meaning written for it ("carried
   by her motion") is only PARTLY right:
   * her own motion sets the level, and is a real shortcut (walking back 0.92, threat or not);
   * it carries only about 1/5 of the threatened-calm difference.
3. **Moderate confidence: what the policy guards from instead.**
   * its own motion;
   * having just been hit or blocking (continuation through pressure);
   * being close to the opponent.

   None of these is the projectile. All are present in human trajectories (humans retreat, block
   in sequences, fight close) and largely absent in the bot's (it fights at range, rarely retreats).
   That accounts for the guard shift without the policy ever reading a bullet.
4. **Part 0 did NOT show the pre-registered copycat signature.** The policy predicts MORE guard
   starts than humans made, not fewer. That is not counted as support.
5. **Caveats:**
   * the primary is ground only;
   * one policy (BC s0);
   * synthetic histories, though the real still ticks agree;
   * part of the closeness effect is unidentified;
   * the post-hoc split is descriptive.

## Next (proposed, not run)

* **Do policies WITH the threat block read it?**
  * Run the same script on the threat-v1 BC fine-tune and PPO threat@50M. `extra_torch` rebuilds
    the threat block from the edited arrays, so it works unchanged. Login node, minutes.
  * If they ignore the bullets too, explicit threat features are not the bottleneck; the training
    signal is.
* **The fix has to make the bullets MATTER, not just remove the shortcuts.**
  * Masking Cirno's motion history alone could strip the guarding she has without adding any
    bullet reading.
  * Candidates (own pre-registration):
    * a threat-conditioned guard target from the oracle's rule (on-course bullet -> hold away);
    * a reward for guarding under on-course threats;
    * training data where bullets, not posture, predict the guard. For example, relabelling or
      reweighting human ticks where a threat arrives while Cirno is not already retreating.
