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

## Post-hoc check (advisor review): anticipation, or continuation through pressure?

Humans' pre-threat windows are 35% stun against 12% in calm windows. Many "new" threats arrive in
the middle of a pressure sequence the human is already guarding, so holding away there is
CONTINUATION (the guard-shift finding), not anticipation. The same files, restricted to windows
without stun ticks, and then also without attack or skill ticks:

| rise in P_BC(away), calm → pre-threat | all windows | no stun | no stun, no attack/skill |
|---|---|---|---|
| humans | +0.29 | +0.19 (55% of windows kept) | +0.16 (27%) |
| BC vs COM | +0.10 | +0.08 | **+0.03** (28%) |
| BC vs clone | +0.17 | +0.13 | **+0.13** (23%) |
| PPO vs COM / vs clone | +0.11 / +0.14 | +0.08 / +0.11 | +0.04 / +0.13 |
| coupled BC vs COM | +0.10 | +0.06 | +0.03 |

The inputs agree within 0.02 everywhere.

* **Part of the +0.29 against +0.10-0.17 was stun composition:** continuation through pressure
  sequences.
* **On clean windows, the bot vs the human-like CLONE anticipates about 3/4 as much as humans**
  (+0.13 against +0.16).
* **Against the COM, it barely anticipates** (+0.03 to +0.08). There it plays at 0.45 range
  against humans' 0.2, where threats come from afar.

## Reading (revised after the check)

1. **Pre-registered, the clean negatives:**
   * per-tick independent sampling does NOT inflate the bot's jumps or dashes (M2 no);
   * the BC's jump/dash choice does not shift by 1.5x in both groups (M1 no);
   * style against anticipation is mixed (A1).
2. **Anticipation of fresh threats is only partly missing.**
   * Against a human-like opponent (the clone) it is about 3/4 of human.
   * Against the COM, which keeps away, it is small.
   * The larger part of the original gap was continuation through pressure sequences: the
     guard-shift finding, seen again from upstream.
3. **The bot's trajectories differ from the start:** more dash/flight (1.5-1.7x) and longer range
   (1.5-2x, against the clone too). Those states are where the human-derived policy defends worst.
   This is closed-loop covariate shift. (An earlier draft also said "fewer sustained guards through
   pressure sequences"; that was not measured here and is withdrawn.)
4. **What this set of checks has NOT changed:** most of the excess hits land while the bot is
   COMMITTED (contact decomposition).
   * Committed hits are 8.7-10.6/min against human 4.6; the bot is free only 6-8% of the time.
   * Free-state guarding, onset or continuation, can reach only a minority of the excess.

## Options for a fix (none run; each needs its own pre-registration)

* **A soft in-game probe** (cheap, causal, LIMITED reach). When a visible threat is on course and
  Cirno is free, bias the policy toward away, without overriding buttons the way the oracle did.
  * Measure damage taken AND dealt.
  * Ceiling: free-state hits are a minority of the excess, and the oracle found the bot free on
    only 15% of its firings. Expect a small effect; a null would not refute the diagnosis.
* **Commitment exposure** (where most of the excess is). The bot dashes/flies and uses skills more,
  at range. Any fix has to change WHEN it commits. Its ceiling and its evidence:
  * Per the oracle post-hoc, 49% of the hits taken while committed came from attacks NOT visible
    when the commitment began. "Commit less while a threat is on course" reaches about half of the
    committed excess at most.
  * A partial null already exists. Coupling (not threat-timed) cut attack onsets 274 -> 71/min and
    committed hits 10.2 -> 7.1/min, but total hits did not move; they migrated to free time.
  * Do NOT cite "hit 1.6-1.9x as often per committed minute" as the bot's fault. It is a bot-vs-human
    hazard confounded by the opponent: the COM starts an attack within 20 frames of a commitment 2.2x
    as often as after random frames, while human opponents do so 1.1x.

## Confidence (added 2026-10-09, after the user asked how sure this is)

* **Established** (pre-registered, controlled, replicated in BC/PPO and vs COM/clone):
  * the gap is damage taken from visible threats, at human-level exposure, 2.5-3.2x per matched
    threat;
  * not perception, the action id, flicker or sampling;
  * a held guard works.
* **Inferred, NOT tested:** "closed-loop covariate shift in the approach" as THE root cause.
  * The decompositions are accounting, not causation.
  * F3 still has a large within-bin gap: on jumps P(away) is 0.55 on human states against 0.23-0.27
    on the bot's.
  * As phrased it cannot be falsified, because any imperfect BC drifts closed-loop.
  * The free-state checks (guard shift, upstream) explain a part that holds NONE of the excess per
    fight-minute (bot free-time hits 0.47-0.90/min against human 0.88). They matter only through
    migration: once commitment falls, free-state guarding becomes the bottleneck.
* **Not excluded: copycat-style causal confusion.** The BC may guard well on human states mostly by
  continuing the human's ongoing retreat (walk-back gives 0.92), not by reading the threat. The
  offline discriminator: on human threatened states, perturb the threat inputs with posture and
  history fixed, and the reverse; see which moves P(away).
* **The causal test for the commitment lead (proposed, not run).** Mask only NEW commitments
  (buttons, dash) while a visible threat is on course; leave movement to the policy; add an A/A
  control.
  * Taken unchanged: the lead dies.
  * Hits migrate to free time: the two-piece story holds.
  * Taken falls with dealt intact: the lead is confirmed.
* **State-distribution matching** (GAIL/AIRL-style discriminator reward in PPO) addresses the drift
  as a whole: range, dash/flight share, sustained defence. It is the largest build.
