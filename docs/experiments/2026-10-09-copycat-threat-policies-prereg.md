# Pre-registration: do the policies WITH threat inputs read the bullets?

Written 2026-10-09 (the user approved "the same edits on the threat-input policies"), before any of
its numbers. Script: `scripts/copycat_check.py` (`profile`, `report`, and a new `compare`), committed
with this file before it runs. It follows `2026-10-09-copycat-results.md`.

## Question

BC s0 barely uses the bullets: at rest, removing every threat input moves P(away) by 0.036 against a
0.296 threatened-calm gap, and removing the on-course ones moves it by 0.004. Two policies were given
EXPLICIT threat features (`threat-v1`: per-bullet time to impact, miss distance at impact, counts and
an overflow column; spec `matchup-v1+threat-v1`). Do they use them?

* If not, explicit threat features are not the bottleneck; the training signal is.
* If they do, the inputs work, and the failure is elsewhere.

## Policies, in matched pairs

| pair | threat policy | control | what differs |
|---|---|---|---|
| BC | `bc/ft-threat-s0.pt` | `bc/ft-control-s0.pt` | the same 8k-step fine-tune from BC s0, with and without the threat block |
| PPO | `vscom-bcppo-s0-threat/policy_v003052.pt` (50.00M decisions) | `vscom-bcppo-s0-sq/policy_at_50M.pt` (49.99M) | the same run to 40M; then 10M steps with and without the threat block |

**Stated prior.** The 10-07 validation found the BC fine-tune's bullet sensitivity at 0.061 KL
against the control's 0.033 (far_incoming), with P(back) near COM bullets 0.311 against 0.308. That
leans BLIND for the BC pair. The PPO pair has no such measurement.

## Data and edits

Exactly as in the copycat check: BC s0's held-out human replays vs Yuyuko (H, primary) and BC s0's
own games vs the COM (B1, descriptive). The same edits and gates. `extra_torch` rebuilds the threat
block from the edited arrays, so a removed bullet also disappears from the threat features.

## Readings, fixed now (per pair; human threatened ground ticks)

* G, R_a and R_c as before, for each policy.
* **D_c = R_c(threat policy) - R_c(control):** paired over the same ticks, cluster bootstrap over
  replays, 1,000 resamples.

| call for the threat policy | rule |
|---|---|
| **BLIND** | R_c < 0.25 G AND D_c < 0.05 |
| **READS** | R_c >= 0.5 G AND D_c's 95% CI lower bound > 0 |
| **PARTIAL** | otherwise |

Gates (null edit, manipulation) are as before, per policy. A gate failure stops that policy's
reading.

**Overall:**
* both pairs BLIND: explicit threat features did not make the bullets matter; the training signal
  is the bottleneck;
* either pair READS: the features can be used, and that pair's training is the one to build on;
* anything else is reported as it is.

## Descriptive

* R_a with D_a;
* the motion-intact contrasts (E0 - Tc, E0 - Ta);
* the same contrasts on B1 (COM storm states), ground and air.

## Compute

The Amarel login node, niced, 2 threads, attached to a live ssh session, about 15 minutes. Every npz
member is read back before the report.
