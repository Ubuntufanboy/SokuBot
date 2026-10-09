# Pre-registration: copycat check. Does the BC guard because of the threat, or because Cirno is already retreating?

Written 2026-10-09 (the user: "If the copycat check only requires the login node then go ahead"),
before any of its numbers. Script: `scripts/copycat_check.py`, committed with this file before it
runs on the data. It follows the "Confidence" section of `2026-10-09-upstream-results.md`.

## The question

On human threatened free states the BC holds away 0.61 of the time; on its own, 0.35-0.39. The
guard-shift result read this as the bot reaching states where the policy guards less. An alternative
was not excluded:

**COPYCAT (causal confusion).** The observation has no past inputs and no action id, but it does have
Cirno's own velocity and 8 history rows of her position. A human who has decided to retreat is
walking back, and the BC may have learned "if moving away, keep moving away" (walking back gets 0.92)
instead of "if a threat is on course, guard". Then its good guarding on human states is inherited from
the human's decision, and it never learned to start a guard from the threat.

The two differ in one testable way: **with Cirno held at rest, does removing the threat change the
BC's P(away)?** A policy that reads threats guards at rest when a threat is on course. A copycat
policy barely does.

Note that "removing the threat barely matters while she is moving" and "removing her motion matters a
lot" do NOT separate the two. A sensible policy also continues a retreat. Those cells are
descriptive.

## Stated prior (seen before writing this)

On human threatened ticks where away was NOT held in the previous 5 ticks, P_BC(away) is 0.179;
in calm windows it is 0.170 (guard-shift post-hoc; upstream). The populations differ, so this decides
nothing, but it leans toward copycat.

## Part 0: no forward passes (guard-shift outputs)

From the guard shift's `H.npz` (BC s0's held-out human replays vs Yuyuko), decision-grid rows only
(amendment 2's unbiased comparison): the BC's predicted away per chunk tick (`pt0`) against the
humans' actual away over r+1..r+5 (`emp5`), split by `prev_away`.

**deficit = mean(emp5 - pt0) on rows with prev_away = 0**, cluster bootstrap over replays.
* **>= +0.10 with CI lower > 0: the copycat-deficit signature.** On the same states, humans started
  guards that the BC does not predict.
* **|deficit| < 0.05: the BC starts guards as humans do** in their states.
* Otherwise inconclusive.

The all-rows comparison (p0 against emp, known bias +0.025 to +0.05) is printed as a sensitivity.

## Part 1: edit the observation

**Units.** In the guard shift's H group (31 captures):
* **Threatened ground ticks:** threatened free ticks (as in the guard shift) with Cirno on the
  ground at r (y <= FLOOR_EPS).
* **Calm ground ticks:** free, alive, on the ground, r+5 in the round, and no visible threat on any
  tick r-35..r (the observation window). Every 10th tick (r % 10 == 0), to keep the run short.
* **Threatened airborne ticks:** descriptive only.

**Edits.** Each edit changes the raw capture rows of the 8-row window; then the canonical `_channels`
and `extra_torch` rebuild every channel. All Cirno-relative quantities follow automatically: dx and
dy, and the opponent's bullets relative to Cirno.

| edit | what changes, in every window row unless stated |
|---|---|
| E0 | nothing (the gate) |
| Tc | **the threat removed, on course:** the opponent's objects that `threat_objects` flags (over all capture slots, horizon 30, from the rows as they are after any other edit) are deleted. The rest are compacted to the front, proj_n and proj_hb are reduced, and the opponent's live hitbox is set to 0. |
| Ta | **every threat input removed:** the opponent's proj_n = proj_hb = 0, hitboxes = 0 |
| M | **Cirno at rest:** her x, y = their values at r; vx, vy, ax, ay = 0 |
| M+Tc, M+Ta | both. M first, so "on course" is judged against Cirno at rest. |
| V | descriptive: vx, vy, ax, ay = 0 at row r only (current velocity, history untouched) |

The score is P_BC(away) averaged over the chunk's 5 ticks, with away taken from the positions at r
(the guard shift's primary measure). P(up), P(D) and the button marginals are recorded beside it.

## Validity checks, read FIRST

1. **Null edit (gate).** E0 reproduces the unedited pipeline's P(away): max |difference| < 1e-5
   over all ticks. If not, stop.
2. **Manipulation (gate).** After Ta or Tc, no object is on course and the opponent's hitboxes are 0
   in any edited row, recomputed from the edited raw rows. After M, Cirno's x and y are constant over
   each window and her velocities are 0. If not, stop.
3. **Dose check for M.** On threatened ground ticks where Cirno was already still (every window row
   on the ground, |x - x_r| < 10, |vx| < 1, |vy| < 1), M should be nearly a no-op: mean |P(M) - P(E0)|
   < 0.03.
   * If it fails, the pre-registered fallback is **M2**: freeze x and y and zero vx and vy, but leave
     ax and ay as observed. Part 1 is read with M2 if M2 passes. Otherwise it is not read.
4. **Off-distribution flag.** For each edit, mean P(up), P(D) and P(a), P(b), P(c). An edit whose
   means fall outside [min - 0.1, max + 0.1] of E0's means on threatened and calm ground ticks is
   flagged. Its P(away) changes are reported but do not decide the reading.

## Primary reading

* **G** = P(E0, threatened ground) - P(E0, calm ground): the BC's own threatened-versus-calm
  difference on human states.
* **R_a** = P(M) - P(M+Ta): the effect of removing every threat input, at rest.
* **R_c** = P(M) - P(M+Tc): the effect of removing the on-course threats, at rest.

The edit cells are scored on the same threatened ground ticks.

| call | rule |
|---|---|
| **COPYCAT** | R_a < 0.25 G. At rest, removing every threat input barely changes P(away): its guarding on human states is carried by her motion. |
| **THREAT-READING** | R_c >= 0.5 G. Removing only the on-course threats, at rest, removes at least half of the threatened-calm difference. |
| **PRESENCE** | R_a >= 0.5 G and R_c < 0.25 G. It reacts to the opponent's objects being on screen, not to their course. |
| **MIXED** | anything else |

* COPYCAT and THREAT-READING together would mean removing a subset matters more than removing all.
  That is reported as INCONSISTENT (an edit artefact) and is not read.
* If G < 0.15, the anchor is too small to decide: UNDECIDABLE.
* Calls are made on the point estimates, with 95% cluster bootstrap CIs (replays, 1,000 resamples)
  printed. A call whose deciding quantity's CI crosses its threshold is labelled (boundary).

**Corroboration, with no synthetic history:** on the REAL still ticks of check 3, R_a(still) =
P(E0) - P(Ta) and R_c(still) = P(E0) - P(Tc), with the same rule against G. If its call disagrees with
the primary, both are reported and the result is called inconsistent.

## Descriptive

* All cells for both threat edits: the threat effect with motion intact (E0 - Ta, E0 - Tc) and the
  motion effect with the threat present (E0 - M); V.
* Split by the guard shift's F7 (moving away / still / toward) and by walk-back (action 5) against
  other ground ids.
* Calm ground ticks: E0 against M (the motion effect without a threat).
* Bot states, the same cells on ground ticks: B1 (BC s0 vs the COM, `bc-ind*_c7`) and B2 (BC s0 vs
  BC-Yuyuko, `bcc-v-byu*_c7`).
* Airborne human threatened ticks: E0, Ta and Tc only (freezing an airborne Cirno makes her hover).
* Wall time on the login node, against the guard shift's 3 min 17 s for H.

## What each result would mean for a fix

* **COPYCAT.** The BC never learned to start a guard from the threat. Its human-state guarding
  comes from the humans' own retreats.
  * Moving the bot's states toward human ones (state matching) would bring the guard back only as
    far as it also brings back the retreat.
  * The guard needs its own learning signal: a threat-conditioned teacher or reward, or training
    with Cirno's motion history masked.
  * The covariate-shift reading is replaced by causal confusion.
* **THREAT-READING.** The alternative is dropped. The composition reading (the bot is in states
  where guarding is harder) stays the leading interpretation, still untested causally.
* **PRESENCE.** It guards when bullets are on screen, whatever their course. Report; no fix
  follows directly.
* **MIXED.** Report the cells.

## Scope

* Ground states only for the primary. The bots are airborne 53-61% of their threatened free time,
  so this says nothing about airborne guarding.
* It tests the BC (s0). PPO's policy matched BC's on these states in the guard shift.

## Compute

The Amarel login node, niced, 2 torch threads, one process. No Slurm job, no game.
