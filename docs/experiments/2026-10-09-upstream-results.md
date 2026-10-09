# Results: upstream of the threat (pre-registration: 2026-10-09-upstream-prereg.md)

Array 62380461, 6/6 tasks COMPLETED, code a67c816. Output: amarel `~/sokubot-runs/upstream/`
(`{H,B1,B2,P1,P2,BCall}.npz`, `report.txt`, `report-desc.txt`).

Window counts, pre-threat / calm:
* humans, held out vs Yuyuko: 2,297 / 2,297;
* BC vs COM: 4,375 / 4,375;
* BC vs clone: 2,967 / 2,967.

## Gate: PASS

On the bots' own pre-threat decision-grid chunks, the BC's probabilities match the bots' actual
per-tick inputs. For BC vs COM:

| | P | actual |
|---|---|---|
| up | 0.088 | 0.089 |
| D | 0.231 | 0.230 |
| toward | 0.297 | 0.299 |
| away | 0.304 | 0.302 |

BC vs the clone and the descriptive groups are the same, within 0.004. On human states, the BC is
also close to the humans' actual inputs (away 0.460 against 0.487).

## Pre-registered readings

| reading | result | why |
|---|---|---|
| **A1** S0 (general style) vs S1 (humans anticipate) | **MIXED** in both groups | Humans' walk-back share rises +0.049 [0.036, 0.061] from calm to pre-threat, just under the 0.05 bar; the bots' rises +0.003 / +0.006. S0 needed bot-human differences >= 0.10 in calm windows too; calm walk-back differs by only 0.03. |
| **M1** choice shift (P(up) or P(D) >= 1.5x in both) | **NO** | P(D): 1.51x [1.39, 1.67] vs COM, 1.33x [1.21, 1.45] vs clone. P(up): 1.11x / 1.04x. |
| **M2** sampling (starts >= 1.5x with input < 1.25x) | **NO** | Jump starts are at the human rate (1.03x / 1.06x). Dash starts (1.58x / 1.67x) track the D input (1.44x / 1.27x). |

**Per-tick independence does NOT inflate the bot's jumps or dashes in the approach.** Jumps are at
the human rate. The extra dashes come from the policy pressing D more, not from presses being split.

## What does differ (descriptive)

**Inputs per tick, calm → pre-threat:**

| | away | toward | D |
|---|---|---|---|
| humans | 0.184 → **0.481** (+0.30) | 0.274 → 0.192 | 0.153 → 0.158 |
| BC vs COM | 0.201 → 0.302 (+0.10) | 0.305 → 0.296 | 0.191 → 0.228 |
| BC vs clone | 0.165 → 0.337 (+0.17) | 0.310 → 0.244 | 0.189 → 0.201 |

**The BC's own P(away) (post-hoc, from the same files), calm → pre-threat:**

| states | calm | pre-threat | rise |
|---|---|---|---|
| human | 0.170 | 0.460 | **+0.29** |
| its own, vs COM | 0.199 | 0.304 | +0.10 |
| its own, vs clone | 0.164 | 0.337 | +0.17 |
| PPO's own (vs COM / vs clone) | 0.19 / 0.16 | 0.30 / 0.31 | +0.11 / +0.14 |
| coupled BC's own | 0.205 | 0.304 | +0.10 |

* In CALM stretches the policy holds away the same on human and bot states (0.16-0.21).
* Before threats, on HUMAN trajectories it anticipates as humans do (+0.29 against humans'
  +0.30).
* On its OWN trajectories it anticipates a third to a half as much.

**Posture in the 30 ticks before a threat** (humans / BC vs COM / BC vs clone):

| posture | humans | BC vs COM | BC vs clone |
|---|---|---|---|
| dash/flight | 0.225 | 0.377 | 0.329 |
| walk-back | 0.081 | 0.006 | 0.008 |
| stun | 0.347 | 0.247 | 0.264 |
| attack | 0.057 | 0.073 | 0.087 |
| skill/spell | 0.122 | 0.189 | 0.179 |

Humans' pre-threat windows are often a pressure sequence in progress: 35% stun (hit or block; not split),
against 12% in calm windows.

**Separation** in the last 30 ticks: humans 0.22 → 0.19 (closing); bots vs COM 0.45 (flat); bots
vs clone 0.33 → 0.30. The bots fight at about 1.5-2x the human range, against the clone too.

## Reading

1. **The split is NOT in the last 30 ticks' mechanics.**
   * Jumps are at the human rate.
   * Dashes track the policy's own D presses.
   * Per-tick sampling does not inflate starts.
2. **It is in ANTICIPATION, and anticipation is state-dependent.**
   * Humans shift hard to away before threats.
   * The same policy reproduces that shift on human trajectories (+0.29), but not on its own
     (+0.10 to +0.17).
   * In calm stretches the two agree.
   * So the signals that drive human anticipation are present on human trajectories and weaker on
     the bot's. The bot's trajectories differ from the start: more dash/flight (1.5-1.7x), longer
     range (1.5-2x, against the clone too), fewer sustained guards through pressure sequences.
3. **This is closed-loop covariate shift at the trajectory scale.**
   * Each per-state choice matches humans on human states.
   * The bot's own states drift toward dash/flight and range.
   * In those states the human-derived policy neither anticipates nor sustains a guard.
   * PPO (same numbers) and coupled sampling (same numbers) do not change it.
4. **The pre-registered mechanisms M1 and M2 are not the answer.** The descriptive anticipation
   gap was not a pre-registered test. It is post-hoc and should be confirmed before a fix is built
   on it.

## Options for a fix (none run; each needs its own pre-registration)

* **State-distribution matching.** A discriminator between human and bot states as a PPO reward
  (GAIL/AIRL-style). It targets the drift (range, dash/flight, missing sustained defence) directly.
  This is the largest build.
* **A teacher on the bot's own states (DAgger-style).** Relabel threatened and pre-threat states
  with an anticipatory guard rule. A rule is a crude teacher: the oracle cut damage taken 21% but
  froze offense.
* **A soft in-game probe first (cheap, causal).** When a visible threat is on course and Cirno is
  free, add a bias toward away to the policy. This restores the human anticipation level (+0.29),
  without overriding buttons the way the oracle did. Measure damage taken AND dealt against the
  baseline. If it cuts damage taken without the oracle's offense loss, a learned fix has a target.
