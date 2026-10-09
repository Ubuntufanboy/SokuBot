# Pre-registration: upstream of the threat. Where do the bot's trajectories split from humans'?

Written 2026-10-09 (the user: "Let's do the upstream check"), before any of its numbers. Script:
`scripts/upstream.py`, committed before it runs on the data. It follows
`2026-10-09-guard-shift-results.md`.

## What is known

When a visible threat is on course and Cirno is free, the BC starts a guard at about the human
rate. What it fails to do is CONTINUE one, because the bot meets threats in different states:
* mid-jump or falling: 38-41% against 12%;
* just out of a dash: 37-45% against 16%;
* against the COM, far away;
* while humans are mostly already retreating.

The question here is what happens in the ~30 ticks BEFORE the threat, and why.

## Candidate explanations, and what each predicts

| | mechanism | prediction |
|---|---|---|
| **S0** | general style | The bots jump and dash more than humans ALL the time, not specially before threats. The bot-human difference is the same before threats and in calm stretches. |
| **S1** | humans anticipate, the bot does not | Humans shift toward retreating before threats (walk-back share up against calm stretches); the bots shift less. |
| **M1** | choice shift (covariate shift upstream) | The BC's per-tick probabilities of up (jump), D (dash) or toward are much higher on the bot's own pre-threat states than on human ones. |
| **M2** | sampling | The bot's per-tick input rates of up and D are near the human ones, but its realized jump and dash STARTS are much more frequent. Independent per-tick sampling turns one held input into many presses; the same mechanism made attack presses 281/min against 64. |

## Data

The same groups as the guard shift:
* **H:** BC s0's held-out human replays against Yuyuko;
* **B1:** BC s0 vs the Lunatic COM Yuyuko (`bc-ind*_c7`);
* **B2:** BC s0 vs BC-Yuyuko (`bcc-v-byu*_c7`).

Descriptive groups:
* PPO vs the COM and vs the clone;
* the coupled-sampling BC (`bc-all*_c7`, from the flicker test).

## Definitions

**A threat onset t0.**
* The visible-threat flag (`threat_conversion.strata`: a top-8 bullet on course within 30 ticks,
  or a live opponent hitbox) rises at t0 and stays up for t0..t0+2.
* There is NO visible threat on t0-10..t0-1 (a genuinely new threat).
* Both players are alive throughout t0-30..t0.
* t0 >= 30 into the round.

**The pre-threat window** is t0-30..t0-1.

**A calm window** is 30 ticks ending at t1, with no visible threat anywhere in t1-30..t1+10. They
are sampled one per threat onset per round where available.

**Per tick, Cirno's posture:**

| posture | action ids |
|---|---|
| walk-back | 5 |
| walk-forward | 4 |
| idle/crouch | 0-3 |
| air-free (jump, fall, air movement) | other free < 50, except 10 |
| landing | 10 |
| dash/flight | 200-299 |
| attack | 300-399 |
| skill/spell | 400-699 |
| stun | 50-166 |
| other | |

**Starts.**
* A jump start: Cirno leaves the ground (y from <= 1 to > 1) while in a free action.
* A dash start: entry into 200-299.
* An attack start: entry into 300-699.

**Inputs per tick** (captured): up, D, toward, away.

**The BC's probabilities** are computed on decision-grid rows (round start + 5k) inside the
window, per chunk tick, averaged over the chunk: P(up) from the up/down categorical, P(D), and
P(toward) and P(away) from the left/right categorical, with directions on each tick.

## Readings, fixed now

**Gate (as in the guard shift).** On the bots' own grid rows in pre-threat windows, the BC's mean
P(up) and P(D) must match the bot's empirical per-tick up and D rates within 0.02, or within 20%
relative if larger. If not, B2-B3 are not read.

| | reading | rule |
|---|---|---|
| **A1** | S0 against S1 | Compare humans' change from calm to pre-threat windows in walk-back share and in air-free + dash share, with the bots' change. **S1** if humans' walk-back share rises by >= 0.05 and the bots' rise is < half of humans'. **S0** if, for both groups, |pre-threat - calm| < 0.05 in those shares while the bot-human difference is >= 0.10 in both window types. Otherwise mixed. |
| **B1** | M1, choice shift | BC P(up) or P(D) on the bot's pre-threat grid rows is >= 1.5x its value on human pre-threat grid rows, in both B1 and B2. |
| **B2** | M2, sampling | Realized jump or dash STARTS per window are >= 1.5x human while the bot's per-tick input rate of that button (up or D) is < 1.25x human, in both B1 and B2. In that case starts per input-tick are inflated. |
| **B3** | | M1 and M2 are not exclusive; both are reported. |

**Descriptive:**
* the per-lag profile, -30..-1, of posture shares and separation for every group;
* the coupled BC: did coupling cut jump and dash starts, as it cut attack starts?

**CIs:** cluster bootstrap (human replays; bot rounds), 1,000 resamples.
