# Results: the flicker test (pre-registration: 2026-10-08-flicker-test-prereg.md)

Array 62360074: 52/52 tasks COMPLETED, code 92e2a7b. Analysed by the committed
`scripts/flicker_eval.py`, unchanged. Output: amarel `~/sokubot-runs/flicker-test/result.{txt,json}`.

## Primary verdict: REFUTE (within-chunk flicker)

BC, zoners (Patchouli + Yuyuko), bc-all vs bc-ind (a and b pooled).

**Manipulation checks: both PASS.**

| | bc-ind | bc-all |
|---|---|---|
| Threat windows with away held on all 5 ticks | 0.029 | 0.112 (MC-dir: 3.9x) |
| Attack-button onsets per fight-minute | 274 | 71 (MC-btn: 0.26x) |
| Mean away-hold run, ticks | 1.8 | 6.9 |
| Time in blockstun | 0.44% | 1.84% |
| Free time | 7% | 21% |
| Hits per minute while committed | 10.2 | 7.1 |

**Damage taken, ratio bc-all / bc-ind: 0.966, match-cluster 95% CI [0.915, 1.021].** The CI lower
bound is above 0.90, so the result is REFUTE.

* A/A (bc-ind-a / bc-ind-b): 0.924 [0.854, 0.999]. Identical arms differ by about 8%, so the
  match-cluster CI is somewhat too narrow.
* Post-hoc sensitivity (task-cluster bootstrap): 0.966 [0.901, 1.044]. A drop of 15% or more is
  excluded; about 5-10% is not.

## Secondary results

* **Hits per minute vs zoners are about 11 in every non-scripted arm**: bc ind/all/dir/btn and
  ppo ind/all.
  * Coupling moved hits from committed time into free time; it did not remove them.
  * Hits per minute of the COM's free time: 13.24 -> 13.16.
* **PPO replication:** ppo-all / ppo-ind, damage taken 1.013 [0.942, 1.090]. Null, the same as BC.
* **Dose-response prediction FAILED.**

  | arm | damage taken vs bc-ind | damage dealt vs bc-ind |
  |---|---|---|
  | dir | 0.955 | 1.25x |
  | btn | 0.879 [0.83, 0.93] | 0.66x |
  | all | 0.966 | 0.85x |
  | sticky | **1.140** | 0.49x |

  Sticky had 10x bc-ind's blockstun time and was hit MORE (13.0 vs 11.4 per minute). So untimed
  blocking does not help.
* **Premise holds.** Turtle vs neutral on zoners: 0.0029 vs 0.0354 damage taken per second (0.08x).
  The turtle spent 38% of its time in blockstun, and 94% of its hits landed as chip damage. Holding
  away stops these COMs.
* **Zoner specificity:** vs Meiling, bc-all / bc-ind damage taken was 1.093 [0.98, 1.21].
* **Offense:** coupling the buttons cuts damage dealt (btn 0.66x, all 0.85x). Mashing is productive
  offense against the COM.

## Post-hoc and exploratory (NOT pre-registered; treat these as leads)

* **Guard at impact, hits while free (zoners):**
  * bc-ind held away on 28% of them. At matched threatened free moments with no hit, it held away
    45% of the time.
  * bc-all: 17% vs 43%. Sticky: 13% vs 53%.
  * So a held guard works; it is just not up when hits arrive. **New hypothesis (untested): guard
    timing or anticipation.**
* **Airborne play:** bc-ind is airborne in 74% of its free, threatened frames.
  * With away held, transitions into blockstun vs hitstun: grounded 96% blocked, airborne 72%.
  * During jump ascent (actions 7/8) only about 40% are blocked.
* **bc-dir:** zoner rounds won 38% vs 17% for bc-ind, with damage dealt 1.25x [1.15, 1.36].
  * This was unplanned and comes from one contrast among many; it needs a pre-registered
    replication on BC and PPO, zoners and melee.
  * It could be a free deployment-time gain for offense. It says nothing about defense.

Scripts: amarel `~/sokubot-runs/flicker-test/{timing_posthoc,guardable_posthoc}.py` and their `.txt`.
