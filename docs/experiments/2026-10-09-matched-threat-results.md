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

## What Cirno does over a threat (descriptive; CORRECTED)

> **ERRATUM (2026-10-09, found in review):** the first version of this section was wrong.
> * A tick whose next tick was already the contact went to "other" with its outcome decided. 848
>   human blocks sat in a no-away bucket.
> * Fixed in 56aebbd: those ticks get their own "contact next" bucket. The cases with >= 2 ticks to
>   act are reported as a sensitivity.
> * After the fix, blocks in "other": humans 25 of 4,806 ticks; bots 11-36.
> * Re-run: array 62376484 and job 62376485, output `~/sokubot-runs/threat-conversion/v2/`.
> * The primary verdict, the control, the strata and the committed table did not change.

**Free at r**, the cases with >= 2 ticks to act before any contact. Each cell is share of ticks /
hit hazard:

| | n | commit | graze | guard (away every tick) | partial | other |
|---|---|---|---|---|---|---|
| human | 25,571 | 0.079 / 0.031 | 0.117 / 0.003 | **0.551 / 0.007** | 0.072 / 0.024 | 0.181 / 0.064 |
| BC vs COM | 2,250 | 0.164 / 0.157 | 0.222 / 0.000 | **0.084 / 0.095** | 0.376 / 0.111 | 0.153 / 0.299 |
| PPO vs COM | 1,816 | 0.179 / 0.138 | 0.220 / 0.000 | **0.043 / 0.192** | 0.406 / 0.096 | 0.152 / 0.315 |
| BC vs BC-Yuyuko | 937 | 0.186 / 0.121 | 0.255 / 0.000 | **0.091 / 0.024** | 0.335 / 0.086 | 0.133 / 0.224 |
| PPO vs BC-Yuyuko | 662 | 0.304 / 0.075 | 0.172 / 0.009 | **0.044 / 0.448** | 0.353 / 0.098 | 0.127 / 0.238 |

**Where the excess free hits sit.** Each bot's ticks are evaluated at the human hazard per
behaviour:

| group | commit | guard | partial | other |
|---|---|---|---|---|
| BC vs COM | 22% | 8% | 34% | 37% |
| PPO vs COM | 20% | 8% | 31% | 41% |
| BC vs BC-Yuyuko | 28% | 3% | 35% | 36% |
| PPO vs BC-Yuyuko | 16% | 24% | 32% | 27% |

The table over all ticks (including "contact next") gives the same picture; "contact next" holds
19-24% of the excess.

* **Under a threat, humans hold a guard 55% of the time; the bots, 4-9%.**
* The bots spread instead over half-held guards (34-41%), commitments (16-30%) and "other".
* Each of those is hit 3-5x as often as the guard humans use.

**Committed at r:** unchanged; see the table below the primary.

## Does a held guard work in the bot's own games? (added after review; descriptive)

The same analysis on the flicker test's turtle (holds away every tick) and the timed-block oracle
(PPO plus a forced away-hold when a threat is near), against the same COM:

| | free threatened ticks: guard share | guard hit hazard | of which air | air guard hazard |
|---|---|---|---|---|
| human | 0.54 | 0.010 | 25% | 0.009 |
| turtle | 0.91 | **0.000** (4,890 ticks) | 0% | - |
| oracle | 0.79 | **0.013** (6,366 ticks) | 47% | 0.016 |
| BC vs COM (own guards) | 0.10 | 0.149 (248) | 62% | 0.154 |

* **Held away IS a guard, mechanically, in the bot's own states and on the ground and in the air:**
  the turtle is never hit while holding, and the oracle's guards fail at about the human rate.
* The bots' own guards fail because of WHEN and WHERE they happen to hold, not the hold. These are
  short, incidental holds, and the counts are small.

## Does coupled sampling explain the flicker test's null? (added after review; descriptive)

The flicker test's coupled BC arm (bc-all, one uniform per chunk) against independent BC (bc-ind),
on the same COM:

| free threatened ticks | guard | partial | other | hit hazard per threatened tick (all states) |
|---|---|---|---|---|
| bc-ind | 0.096 | 0.327 | 0.168 | 0.0651 |
| bc-all (coupled) | 0.164 | 0.145 | **0.440** | 0.0631 |

* Coupling did raise full guards and remove most half-holds.
* But most former half-holds became FULL NON-guards: "other" went from 0.17 to 0.44. That carries
  61-77% of bc-all's excess, at hazard 0.22-0.29.
* The hazard per threatened tick is unchanged. This is what the explanation predicted, now seen in
  the data, not argued after the fact.
* It also suggested the policy guards less in its OWN threatened states.
  * CORRECTED 10-09: the "about 16-20% of chunks" first written here was the share of 5-tick
    windows held away throughout, not P(away). A window usually spans two decision chunks, so under
    coupling a full hold needs two draws, about p^2.
  * Measured directly (guard shift, 2026-10-09): P(away) is 0.35-0.39 on its own threatened states
    against 0.61 on human ones.

## Reading

1. **Pre-registered: the bots play worse against the SAME threats.**
   * WITHIN in 4 of 4 groups; the control passes.
   * Matched on the threat, the hit hazard is 2.5-3.2x the human one.
   * Harsher threats add a smaller part (about 1.3x against the COM, 1.1x against the clone).
2. **The difference is the guard decision under threat.**
   * Humans hold one through 55% of threatened moments; the bots hold one through 4-9%.
   * A held guard works mechanically in the bots' states (turtle 0%, oracle 1.3%).
3. **Two layers, both visible in the data:**
   * Per-tick independence turns the bot's guard probability into half-holds.
   * Underneath, that probability is LOW in the bot's own threatened states: 0.35-0.39 against
     0.61 on human ones (guard shift, measured directly; the first version here said 16-20%,
     which was a window-hold share, not P(away)).
   * Coupling alone therefore converts half-holds into non-guards. That is why the flicker test
     was null.
4. **Why is the BC's guard probability low in its own states?** The threat's severity explains
   little (composition 1.1-1.4x), so it is something about Cirno's own context in those states.
   Examples: airborne, mid-movement, just out of a dash or skill. This is closed-loop covariate
   shift, and it is untested.

## Next (proposed, not run)

1. **Covariate shift in the guard decision (offline, cheap).**
   * Rebuild the observation on the bots' own threatened free states from the captures (the
     proj_com path).
   * Score the BC's P(away) there against matched human states.
   * Find which of Cirno's own features (airborne, recent action, distance, height, spirit) drive
     the drop.
2. **Then a fix aimed at the guard decision in the bot's own states** (each needs its own
   pre-registration):
   * a tick-coherent action model PLUS a guard prior or reward that holds in those states;
   * or DAgger-style relabelling of the bot's own threatened states with a human-like guard policy
     (the oracle's rule as a teacher).
