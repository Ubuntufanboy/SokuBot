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

## Reading

1. **By the pre-registered rule, COPYCAT.**
   * On human states, with Cirno held at rest, removing every bullet and the live hitbox lowers
     P(away) by 0.036 of a 0.296 threatened-calm difference.
   * The on-course test is null: the policy does not use where the bullets are going.
   * The real-still-tick corroboration agrees.
2. **The policy's good guarding on human states is carried mainly by:**
   * Cirno's own motion: walking back gives 0.92, threat or not;
   * and by other context, about 0.2, that is not the bullets and is not yet identified.
   The bullets themselves contribute almost nothing.
3. **What this replaces.** The guard-shift reading was "the bot reaches states where the policy
   guards less". The more specific statement now:
   * the policy guards mostly when Cirno is ALREADY retreating;
   * the bot rarely retreats, so it rarely guards;
   * the incoming bullets barely enter the decision.

   This is causal confusion (copycat), as the pre-registration says for this outcome.
4. **It fits earlier results:**
   * guard severity (F9) explained none of the guard shift;
   * Part 0 shows no missing guard STARTS on human states. Under copycat, starts on human states
     are rare for both, so the deficit only appears closed-loop.
5. **Caveats:**
   * The primary is ground states only.
   * One policy, BC s0. PPO matched it in the guard shift but was not tested here.
   * The edits are synthetic (a frozen history), though the 75 real still ticks agree.
   * The unexplained ~0.2 could include a legitimate threat cue (the opponent's attack state). If
     it does, "never learned to start a guard from the threat" should read "never learned it from
     the BULLETS".

## Next (proposed, not run)

* **Identify the ~0.2 residual** (login node, minutes). Split the same edits by the opponent's
  action class at r and by blockstun in the history window. Alternatively, edit those parts of the
  window too (blockstun history removed; the opponent's state taken from a calm tick).
* **Does a policy WITH the threat block read it?**
  * The same check on the threat-v1 BC fine-tune and on PPO threat@50M.
  * If they ignore the bullets too, explicit threat features do not break the shortcut.
* **The fix direction this points to** (own pre-registration): a guard signal tied to the bullets
  themselves. Options:
  * train with Cirno's own motion history masked or dropped out (the standard copycat remedy);
  * a threat-conditioned teacher (the oracle's rule) relabelling guard decisions;
  * a reward for guarding under on-course threats.
