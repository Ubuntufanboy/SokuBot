# Results: matched-threat conversion (pre-registration: 2026-10-09-matched-threat-prereg.md)

Array 62375729, 5/5 tasks COMPLETED, code 9b920ab. Output: amarel `~/sokubot-runs/threat-conversion/`
(`{human,bc-com,ppo-com,bc-bcyu,ppo-bcyu}.json`, `report.txt`). The user chose to skip stage B of the
contact decomposition (the action-id probe).

## Verdict: WITHIN, in 4 of 4 groups

**Against the same threats, the bots play worse.** Harsher threats explain a smaller part.

**Check:** the threatened share of fight ticks is human 0.145 and bots 0.128-0.152, matching the
contact decomposition's exposure.

**Control A/A** (two random halves of the human replays): PASS.

| | value | 95% CI |
|---|---|---|
| total | +0.088 | [-0.017, +0.195] |
| within | +0.084 | [-0.018, +0.183] |
| composition | +0.004 | [-0.022, +0.030] |

**Primary:** log(bot / human hit hazard per threatened tick), round-cluster 95% CI. The human hazard
is 0.0183 per threatened tick, i.e. hit within the next 5 ticks.

| group | hazard | total | within (same threats) | composition (harsher threats) | call |
|---|---|---|---|---|---|
| BC vs COM | 0.0651 | +1.27 [1.20, 1.34] | +0.92 [0.83, 1.00] | +0.35 [0.31, 0.40] | WITHIN |
| PPO vs COM | 0.0788 | +1.46 [1.40, 1.53] | +1.17 [1.08, 1.27] | +0.29 [0.22, 0.35] | WITHIN |
| BC vs BC-Yuyuko | 0.0517 | +1.04 [0.95, 1.12] | +0.94 [0.85, 1.02] | +0.10 [0.06, 0.14] | WITHIN |
| PPO vs BC-Yuyuko | 0.0603 | +1.19 [1.10, 1.29] | +1.10 [1.01, 1.21] | +0.09 [0.05, 0.13] | WITHIN |

* **Matched on the threat, the bot is hit 2.5-3.2x as often** (e^0.92 to e^1.17).
* **Harsher threats add 1.3-1.4x against the COM**, and 1.1x against the clone. The COM's bullet
  play is harder than human Yuyuko's; the clone's is close to human.

**By Cirno's state at r:**

| state | total | within | composition |
|---|---|---|---|
| free | +1.39 to +1.73 | +1.25 to +1.55 | +0.04 to +0.36 |
| committed | +0.75 to +1.00 | +0.74 to +1.09 | -0.15 to +0.01 |

## What Cirno does over a threat (descriptive)

> **ERRATUM (2026-10-09, found in review):** the behaviour tables below (free at r), the "where the
> excess sits" table and the efficacy/choice split are wrong.
> * A tick whose next tick was already the contact went to "other" with its outcome decided (848
>   human blocks sat in a no-away bucket).
> * Fixed in 56aebbd; corrected numbers follow in the "Corrected" section.
> * The primary verdict, the control, the strata and the committed table are NOT affected.

**Free at r**, over the next 5 ticks before any stun. Each cell is the share of free threatened
ticks / the hit hazard:

| | commit | graze (dash/fly) | guard (away every tick) | partial guard | other |
|---|---|---|---|---|---|
| human (27,602 ticks) | 0.074 / 0.034 | 0.108 / 0.004 | **0.539 / 0.010** | 0.067 / 0.024 | 0.213 / 0.121 |
| BC vs COM (2,589) | 0.147 / 0.181 | 0.193 / 0.000 | **0.096 / 0.149** | 0.327 / 0.111 | 0.237 / 0.474 |
| PPO vs COM (2,119) | 0.158 / 0.162 | 0.188 / 0.000 | **0.060 / 0.281** | 0.348 / 0.096 | 0.245 / 0.502 |
| BC vs BC-Yuyuko (1,058) | 0.167 / 0.136 | 0.226 / 0.000 | **0.101 / 0.075** | 0.297 / 0.086 | 0.209 / 0.412 |
| PPO vs BC-Yuyuko (743) | 0.272 / 0.079 | 0.155 / 0.017 | **0.062 / 0.543** | 0.315 / 0.098 | 0.197 / 0.432 |

* **Humans answer a threat with a held guard more than half the time; the bots, 6-10%.**
* **The bots answer with a PARTIAL guard 30-35% of the time; humans, 7%.** This is the per-tick
  flicker of the 2026-10-08 flicker test showing up exactly where it matters.
* **Even the bots' FULL guards are hit 7.5-54% of the time, against humans' 1.0%.**
  * The counts are small: bot guard cells hold 46-248 threatened ticks with 8-37 hits, against
    humans' 14,867 and 143.
  * That is a second failure: holding away is not the same as guarding.
* **"Other"** (free, no away held, no commit, no graze) is hit 0.41-0.50 for bots against 0.12
  for humans.
* **Graze is safe for everyone** (0.000-0.017).

The split (total = efficacy at the human mix + choice of mix) puts it on efficacy: +1.40 to +2.42,
with choice -0.01 to -0.83. Choice comes out NEGATIVE only because the bots' guards fail so often
that the human mix, which is mostly guard, would cost them more at their own hazards. With
efficacy this broken, the split cannot isolate choice; read the two tables above instead.

**Committed at r.** Each cell is the class share of committed threatened ticks / the hit hazard:

| | dash/fly | attack | skill | spell | began with the threat visible |
|---|---|---|---|---|---|
| human | 0.723 / 0.027 | 0.073 / 0.140 | 0.180 / 0.097 | 0.024 / 0.037 | 0.32 |
| bots | 0.46-0.68 / 0.045-0.078 | 0.05-0.14 / 0.17-0.26 | 0.25-0.38 / 0.16-0.22 | 0.01-0.02 / 0.06-0.11 | 0.20-0.29 |

* The bots do NOT commit into visible threats more often than humans: 0.20-0.29 against 0.32.
* They sit in skills more, 0.25-0.38 against 0.18.
* Every class is hit about 1.5-3x as often as the same class for humans.

**Where the bots' excess FREE-state hits sit.** Each behaviour's hits are compared with what the bot's
own ticks would give at the HUMAN hazard for that behaviour, using the counts in `report.txt` and
the json files:

| group | excess hits | commit | guard | partial | other |
|---|---|---|---|---|---|
| BC vs COM | 379 | 15% | 9% | 19% | **57%** |
| PPO vs COM | 327 | 13% | 11% | 16% | **61%** |
| BC vs BC-Yuyuko | 108 | 17% | 6% | 18% | **60%** |
| PPO vs BC-Yuyuko | 98 | 9% | 25% | 18% | **46%** |

* **"Other" carries half or more of the excess:** free under a threat, neither guarding,
  committing nor grazing.
* The bots are in it about as often as humans (20-25% against 21% of free threatened ticks).
* There they are hit 3.4-4.2x as often (0.41-0.50 against 0.12).
* What "other" contains (walking forward, jumping, standing, crouching without away) was not split
  here.

## Post-hoc (not pre-registered): why do the bots' held guards still get hit?

`scripts/guard_failures.py`, job 62376157 (`guard_failures.json`). The ticks are free threatened
ticks with away held on every tick before contact. Each cell is ticks / hit hazard:

| | n | hazard | ground, no up | ground, up held | air, no up | down held | spirit < 0.25 | hits with crush |
|---|---|---|---|---|---|---|---|---|
| human | 14,867 | 0.010 | 10,494 / 0.005 | 699 / 0.086 | 3,370 / 0.009 | 1,162 / 0.003 | 762 / 0.026 | 0.09 |
| BC vs COM | 248 | 0.149 | 83 / 0.084 | 10 / 0.50 | 143 / 0.154 | 33 / 0.030 | 24 / 0.167 | 0.03 |
| PPO vs COM | 128 | 0.281 | 17 / 0.65 | 3 / - | 86 / 0.233 | 32 / 0.281 | 34 / 0.118 | 0.00 |
| BC vs BC-Yuyuko | 107 | 0.075 | 59 / 0.051 | 9 / 0.00 | 35 / 0.143 | 15 / 0.133 | 6 / - | 0.25 |
| PPO vs BC-Yuyuko | 46 | 0.543 | 20 / 0.45 | 2 / - | 24 / 0.583 | 7 / 0.143 | 4 / - | 0.00 |

* **Not back-jumps:** up held is rare for the bots. For humans, away + up is the one guard that
  fails (0.086).
* **Not spirit, not guard crush.**
* **The bots' held guards are mostly AIRBORNE:** 36-84%, against humans' 25%. Humans' air guards
  work (0.009); the bots' do not (0.14-0.58).
* The counts are small: these are overlapping ticks, so there are fewer independent events.
* Not tested:
  * whether the game's guard direction follows Cirno's FACING rather than the opponent's side (a
    crossed-up jump);
  * bullets from the side opposite the opponent.

## Reading

1. **The bots play worse against the SAME threats.** That is the pre-registered verdict, WITHIN in
   all four groups, with the control passing.
   * Matched on the threat, the hit hazard is 2.5-3.2x the human one.
   * Harsher threats are a secondary part (about 1.3x against the COM, 1.1x against the clone).
2. **When free under a threat, humans mostly HOLD a guard (54%).**
   * The bots rarely do (6-10%). They half-hold (30-35%), commit (15-27%) or do "other" (20-25%).
   * Their "other" is hit about 4x as often as humans' and carries about half the excess.
3. **This fits the flicker test's null.**
   * Coupled sampling raised the bot's full guards but would also turn its partial holds into
     full NON-guards ("other").
   * The bot's non-guarding under a threat is where it is most exposed. Hits moved rather than
     fell.
4. **On human states the BC's per-tick P(away) matches humans (stage C).** So the deficit is not in
   reading single states. It is in how the bot's ticks combine over a threat:
   * no sustained guard;
   * non-guard movement that walks into threats;
   * guards that fail mostly in the air.

## Next (proposed, not run)

All of this runs offline on the same captures:

* **Split "other"** (the largest excess) by what Cirno does: walk toward or away, jump (which
  direction), stand, crouch. Compare against humans. Is the bot moving INTO threats?
* **Guard direction:** is a held "away" a real guard in the game's terms?
  * Cut by Cirno's facing against the opponent's side (crossed up in the air).
  * Cut by threats coming from the side opposite the opponent.
* **A model change would then be justified.** A tick-coherent action model (per-chunk holds or
  autoregressive ticks) was proposed on 10-07 and set aside after the flicker null. This result
  argues the null came from what replaced the flicker, not from the flicker being harmless. It
  would need its own pre-registration and a BC retrain.
