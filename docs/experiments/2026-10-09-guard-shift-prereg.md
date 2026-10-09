# Pre-registration: why is the BC's guard probability low in its OWN threatened states?

Written 2026-10-09 (the user: "Run the offline check on the bot's threatened situations"), before
any of its numbers. Script: `scripts/guard_shift.py`, committed before it runs on the data. It
follows `2026-10-09-matched-threat-results.md`.

## The premise, and how it could be wrong

* On HUMAN threatened states, BC Cirno s0 holds away like the humans (P(away) 0.63 on visible
  threats; contact decomposition, stage C).
* In its OWN games, under coupled sampling, it held a guard through only about 16-20% of threatened
  chunks.
* That figure is INDIRECT: it is read off behaviour, not off the policy. Here the policy itself is
  scored on its own states.
* If its P(away) there is not much lower than on human states, the premise is wrong. The
  coupled-arm reading in the matched-threat results then has to be withdrawn.

## Data

| group | what | source |
|---|---|---|
| H | humans, Cirno vs Yuyuko | BC s0's OWN held-out replays (`ck["bc"]["val_replays"]`), statecap-soku captures |
| B1 | BC s0 vs the Lunatic COM Yuyuko | `vscom-eval/bc-ind*_c7` (6 tasks); its own states |
| B2 | BC s0 vs BC-Yuyuko | `vscom-eval/bcc-v-byu*_c7` (4 tasks); its own states |
| descriptive | PPO sq@50M vs the COM and vs the clone | `ppo-ind*_c7`, `ppo-v-byu*_c7`, scored by BC s0 AND by PPO's own policy |
| descriptive | humans, all opponents | the held-out replays |

**The unit** is a threatened free tick r, as in `threat_conversion`:
* Cirno is free (< 50) at r;
* a visible threat exists at r (a top-8 bullet on course within 30 ticks, or a live opponent
  hitbox);
* r + 5 is in the same round.

**The observation** is rebuilt from the capture exactly as the live `Window` builds it: `_channels`
(8 slots), the card hands and the matchup block (`matchup-v1`), and history rows r - 5k for
k = 7..0, padded with the round's first row.

**Two numbers per tick:**
* P_BC(away): the policy's left/right categorical, P(away) averaged over the chunk's 5 ticks, with
  away taken from the positions at r;
* the empirical away: the share of ticks r+1..r+5 before any stun on which away was actually held.

## Validity checks, read FIRST

1. **Faithful rebuild (B1, B2).** The BC itself played these states, so its mean P_BC must match
   its empirical away within 0.05. If not, the rebuild is not what the policy saw. Stop and report.
2. **Human calibration (H).** Mean P_BC within 0.05 of the human empirical away (stage C: about
   0.03).

## Primary

**P1, the premise.** gap = P_BC(H) - P_BC(B), for B1 and B2 each.
* CONFIRMED if the gap is >= 0.15 in both.
* REFUTED if it is < 0.15 in both. The coupled-arm reading is then withdrawn.
* Mixed otherwise.

**P2, which of Cirno's own features drive the gap.** For each feature f, binned:

```
gap = sum_b (w_H(b) - w_B(b)) p_H(b)      composition: the bot is in bins where the BC, on human
                                          states, guards less
    + sum_b w_B(b) (p_H(b) - p_B(b))      within: same bin, lower P_BC on the bot's states
```

Here p is mean P_BC and w is the share of ticks. An empty human bin takes the overall p_H.

* The composition SHARE is composition / gap, with a 95% CI from a cluster bootstrap (human
  replays; bot rounds; 1,000 resamples).
* **A DRIVER:** share >= 0.5 with CI lower bound > 0.25, in BOTH B1 and B2.
* **A partial driver:** share >= 0.25 in both.
* The top two features are then crossed jointly.
* **If no feature or pair reaches 0.30 in both groups,** the drop is not explained by these
  features of Cirno's own situation. It lives in finer state or in the history, and that is
  reported as the result.

**The features, at r, fixed now:**

| # | feature | bins |
|---|---|---|
| F1 | airborne | y > 1 |
| F2 | height | ground; (0, 100]; > 100 |
| F3 | Cirno's free action id | 0; 1-3; 4; 5; 6-8; 9; 10; 11-49 |
| F4 | what Cirno did in r-10..r-1, first match | stun; attack/skill/spell; dash; none |
| F5 | 2-D separation (stage widths) | < 0.1; 0.1-0.2; 0.2-0.4; >= 0.4 |
| F6 | crossed | facing points away from the opponent |
| F7 | horizontal velocity relative to the opponent | toward (> 1); away (< -1); still |
| F8 | spirit fraction | < 0.25; 0.25-0.5; 0.5-0.75; >= 0.75 |
| F9 | threat | projectile TTI <= 5, 5-10, 10-20, 20-30; melee; both |
| F10 | the opponent's action class at r | |
| F11 | Cirno's hp | < 0.33; 0.33-0.67; >= 0.67 |

## Not in scope

Any fix. The result decides what a fix must target, and the fix gets its own pre-registration.

## Amendment 1 (2026-10-09, after the dry run, before any measured data)

**The dry run** used data outside the measurement: 3 held-out human replays against opponent 13,
and the flicker test's direction-coupled BC capture `bc-dir-t1_L3_c7`, both scored by BC s0. Check 1
came out borderline: P_BC 0.301 against empirical 0.252, +0.049.

**The check as written compares the wrong decision.**
* It scores the policy at r, but the inputs on r+1..r+5 were chosen by the decisions that governed
  them, made up to 4 ticks EARLIER. The threat was less imminent then.
* The DLL (`session.cpp` agentTick) decides every 5th FIGHT tick counted from the round's first.
  The capture does not mark that phase.

**The amended gate for check 1 is a LAG-MATCHED prediction.**
* Each tick u of the window takes the mean of the policy's P(away at u) over the 5 decisions that
  could have set it: rows u-1..u-5, at chunk tick u - d - 1.
* This is averaged over the same valid ticks as the empirical away.
* The gate stays at 0.05. The original check is printed beside it.
* The primary measure (P_BC at r, on human against bot states, scored the same way for both) is
  unchanged.

## Amendment 2 (2026-10-09, after a second dry run, before any measured data; replaces amendment 1)

Amendment 1's lag-matched gate did NOT close the dry-run gap: 0.305 against 0.252. A diagnosis on
the same out-of-sample capture (`bc-dir-t1_L3_c7`; scratch `gs_diag.py`) found the cause.

**On the decision grid** (rows a, a + 5, ... from each round's first deduplicated row, the BC
bank's and the DLL's rule), the rebuilt policy reproduces the bot's play:

| rows | predicted away | actual away |
|---|---|---|
| every decision | 0.213 | 0.213 |
| threatened free decisions (196) | 0.297 | 0.289 over the decision's own 5 ticks |

**The +0.05 came from the CHECK, not the rebuild:**
* +0.025 from scoring at off-grid rows while conditioning on Cirno's state there;
* +0.02 from truncating each window at the next stun.

**The amended gate** applies to every group, and stays at 0.05:
* on threatened free ticks that are decision-grid rows,
* mean P(away), with away taken on each tick of the chunk,
* against the empirical away over all 5 ticks.

**The primary measure is UNCHANGED:** P_BC at every threatened free tick, the same for H and B.
* Its P is not biased by the off-grid rows: grid 0.297 against all 0.301 in the dry run.
* The gap on decision-grid rows only is printed as a sensitivity.

## Correction to the premise text (2026-10-09, after the results)

"held a guard through only about 16-20% of threatened chunks" above was the share of 5-tick windows
held away throughout, not P(away). A window usually spans two decision chunks, so under coupling a
full hold needs two draws (about p^2). The measured P(away) on the bot's own states is 0.35-0.39.
The premise test (gap >= 0.15) is unaffected.
