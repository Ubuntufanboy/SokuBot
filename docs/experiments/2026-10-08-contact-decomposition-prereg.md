# Pre-registration: are the bot's extra hits ones it could not have seen coming?

Written 2026-10-08, before any of the numbers below were computed. Scripts:
`scripts/contact_decomp.py` (stage A) and `scripts/bc_guard_check.py` (stage C), both committed
before they are run on the data.

## The hypothesis, and why it is already partly wrong

**H1 (hidden action identity).** The policy's observation carries no action id for either player.
* It does see the opponent's `action_frame` and `hitboxes` over an 8-decision history, so it can
  tell that a NEW action started.
* It cannot tell WHICH action: an attack starting up looks like a walk starting.
* So it cannot time a guard against an attack whose hitbox is not live yet. H1 says this is why
  every policy we train (BC Cirno, PPO, BC Yuyuko) blocks about 1/10 to 1/30 as much as humans.

**The user's objection (2026-10-08), which stands.** Bullets are fully visible.
* They are in the observation's 8 projectile slots, danger-first, with position, velocity, live
  hitbox and closing flag.
* A fine-tune that added explicit time-to-impact inputs did not help.
* The bullets-only oracle, acting at the same decision times on the same information, cut damage
  taken by about 14%.

So for bullets the information is present and unused. H1 can at most explain melee. There is a
second candidate mechanism, **H2 (present information unused)**, and a third, **H3
(unseeable)**: the attack started too late for anyone to see it, and only anticipation or
positioning helps.

## Stage A: the decomposition (decides the main question on its own)

**A contact** is a tick t where Cirno enters hitstun (SokuLib 50-149) or blockstun (150-166) from
a non-stun action, inside a round with both players alive. A hit is a hitstun entry and a block is
a blockstun entry.

**The reference tick** is r = t - 5. Information present at t - 5 reaches the decision that sets
Cirno's input on tick t, whatever that decision's phase on the 5-tick grid.

**Category, from what existed at r:**
1. **visible:** either of these holds at r.
   * An opponent object with a live hitbox, in the first 8 slots (exactly the policy's slots; the
     capture orders them danger-first), is on Cirno or passes within 80 px of her centre within 30
     ticks. This is `vscom.imminent_bullet`'s geometry.
   * The opponent has a live melee hitbox.
2. **hidden:** not visible, but the opponent is in an attack, skill or spell action (300-699).
   Only the action's identity tells it apart.
3. **unseeable:** neither. Within the last 5 ticks before contact the opponent was not yet
   attacking.

**Cirno's state at r:** free (< 50), committed (dash, attack, skill or spell: 200-699), or other.

**Groups.** All are Cirno vs Yuyuko, with the same capture sets as the 10-08 matchup profiles:
* **human:** 300 replays, the `matchup_profile` sample (seed 0).
* **BC vs COM:** `vscom-eval/bc-ind*_c7`, 6 tasks.
* **PPO vs COM:** `vscom-eval/ppo-ind*_c7`, 6 tasks.
* **BC vs BC-Yuyuko:** `vscom-eval/bcc-v-byu*_c7`, 4 tasks.
* **PPO vs BC-Yuyuko:** `vscom-eval/ppo-v-byu*_c7`, 4 tasks.

**The measure.** Hits per fight-minute in each category, and the EXCESS over humans:
excess_c = bot_c - human_c. The share of category c is excess_c / (total bot hits - total human
hits). CIs come from a round-cluster bootstrap with 2,000 resamples.

**Reading, fixed now.** Each rule needs at least 3 of the 4 bot groups.
1. **H1 refuted as the main cause** if the hidden share of the excess is < 0.25.
2. **H1 supported as a main cause** if both hold. Stage B then tests whether the action id
   carries the information.
   * The hidden share is >= 0.40.
   * Humans block hidden contacts more than the bots do: human block fraction minus pooled bot
     block fraction >= 0.10.
3. Otherwise, **H1 is partial.**
4. **H2 is material** if the visible share is >= 0.30.
5. **H3 is material** if the unseeable share is >= 0.30.

Rules 1-5 are not exclusive. Each reports its own verdict.

**Descriptive, not decisive:**
* the excess split into free and committed within each category;
* the contact kind at t (melee, projectile, both, unknown), answering the user's projectile
  question directly;
* how often Cirno was holding away at t - 1.

**Checks, made before reading the verdict:**
* blocks must be preceded by holding away at t - 1 in >= 80% of human blocks (validates the
  definitions);
* the unknown kind under 20% of human contacts (else the kind table is flagged);
* oracle slots: the share of ticks where the bullet trigger fires on all 24 slots that it also
  fires on the policy's top 8. If this is under 0.9, "present in the observation" is weaker than
  claimed above and is reported as such.

## Stage C: does the existing BC use what it sees? (zero training)

The BC Cirno checkpoints s0 and s1 are scored on their OWN held-out human replays, all opponents,
with Yuyuko reported separately.
* Each held-out decision's capture rows are matched through the bank's ROW index.
* The join is verified: the bank's hp must equal the capture's hp, both players, every decision.
  A replay that fails is dropped and counted.

**The measure.** For each contact t with Cirno free at t - 1, by stage A's category, compare:
* the human's actual hold-away at t - 1;
* the BC's probability of holding away at t - 1. That is its left/right categorical on the chunk
  tick covering t - 1, with away taken from the positions at t - 1.

A baseline is computed the same way at free ticks with no contact within 10 ticks either side.

**Descriptive extra (not in the reading):** the 10-07 threat fine-tune `ft-threat-s0` and its
control `ft-control-s0`, which share s0's held-out replays.
* Does adding explicit time-to-impact inputs raise P(away) before visible contacts?

**Dry runs:** both scripts are exercised first on data outside the measurement.
* Stage A: 5 human replays and one bot task, reading only the CHECKS block.
* Stage C: `--dry-run 5` on TRAINING replays, which prints counts only.

**Reading, fixed now** (gap = human minus BC, per category, both seeds):
* **H1's signature:** gap_hidden >= 0.10 and gap_hidden > gap_visible. Humans guard against
  hidden attacks on information the BC cannot see.
* **H2's signature:** gap_visible >= 0.10. The BC under-guards even where the threat is in its
  observation.
* **Neither:** every gap < 0.05. The BC reproduces human guard choices on human states, so the
  in-game deficit comes from the different states the bot reaches (for example, being committed
  more often), not from reading its inputs.

## Stage B (contingent): does the action id carry the information?

Run only if stage A does not refute H1 (rule 2 or 3).

* **Samples:** Cirno vs Yuyuko replays, built fresh from the captures with `_channels`, so S, P and
  the action ids come from one parse.
* **Target:** opponent contact (hit or block) within h = 5, 10 and 20 ticks of a decision where
  Cirno is free.
* **Inputs:**
  * F0, the policy's window;
  * F0 + the opponent's action class;
  * F0 + the opponent's action id;
  * F0 + the opponent's action id shuffled across rows (the capacity control).
* **Training:** two seeds per arm, with a replay split.
* **Supported:** the melee-contact AUC at h = 10 rises by >= 0.05 over BOTH F0 and the shuffled
  control.
* **Refuted:** it rises by < 0.02.

## Not in scope here

A BC retrain with action ids, which is the causal test. It runs only if A or C point to H1, and
gets its own pre-registration.

## Amendment 1 (2026-10-08, after the dry runs, before any measurement run)

**What the dry runs showed.** Neither touched the measured data: 5 human replays drawn with seed 99,
the neutral agent's capture, and 5 TRAINING replays for stage C.
* Of 82 human contacts with Cirno free, 72 were hidden, 10 visible and 0 unseeable. Almost every
  attack is already under way 5 ticks before it lands, with no hitbox yet.
* So "hidden" is simply where most contacts fall, for everyone.
* A bot that blocks nothing would put about 80% of its excess there. It would pass rule 2 by
  construction, and rule 5 (H3) can never fire at a 5-tick lead.

The checks passed:
* human blocks with away held at t - 1: 0.972;
* unknown kind: 0.058;
* the bullet trigger on the 8 policy slots agrees with all 24 slots on 0.989 of ticks, so bullets
  ARE in the observation.

**Stage A, amended.** The original rules stay printed, labelled "original".
* **The H1 test is the RATIO** R_c = bot block fraction / human block fraction per category.
  * Fractions use a +0.5 / +1 pseudo-count.
  * Q = R_visible / R_hidden, with a round-cluster bootstrap CI.
  * Under H1 the bot recovers human blocking where it can see the threat, and not where it
    cannot.
* **Per group:**
  * H1 supported if R_visible >= 0.5 and Q >= 2;
  * H1 refuted if Q <= 1.25;
  * inconclusive if Q's CI spans both 1.25 and 2;
  * partial otherwise.
* **The verdict needs >= 3 of 4 groups.**
* **Counts:** every category and group prints its n contacts and n blocks.
* **H2 materiality stays:** the visible share of the excess >= 0.30.
* **H3** is not testable at LEAD = 5. A LEAD = 10 run (about human reaction time) is reported
  descriptively.

**Stage C, amended: the primary H1 test.** The contact-conditioned table is biased. Whether a
contact happens depends on the human's own input: a dodge, jump or graze removes the case. So it
is kept as descriptive only.

The test uses decisions d with Cirno free, from held-out replays. Subsets are defined at d from the
OPPONENT's side only, whether or not a contact follows. "Within reach" means 2-D separation <= 0.3
stage widths.
* **visible:** a top-8 bullet threat, or a live opponent hitbox within reach. The calibration
  check.
* **startup:** within reach, the opponent is in an attack, skill or spell, with no hitbox yet in
  this action and no visible threat. H1's case.
* **decoy:** within reach, the opponent started a non-attack free-class action (walk, jump, stand)
  within the last 5 ticks, with no threat. The BC cannot tell this from a startup either.
* **quiet:** the opponent is free-class for more than 5 ticks, with no threat. A 20% sample.

**The measure:** over the 5 chunk ticks, the human's actual hold-away against the BC's P(away),
on the same tick. Gap = human minus BC, with a replay-cluster bootstrap CI.

**Reading** (both seeds, all opponents; Yuyuko reported alone):
* **H1 supported:** gap_startup >= 0.05 with CI lower bound > 0, AND gap_decoy with CI upper
  bound < 0. Humans guard on the identity that the BC averages over.
* **H1 refuted:** gap_startup's CI upper bound < 0.03. Humans guard no more in startups than the
  BC already predicts from its observation.
* **Inconclusive:** any of these CIs is wider than 0.10.
* **Partial:** otherwise.
* **Calibration:**
  * |gap_visible| < 0.05 and |gap_quiet| < 0.03: the BC uses the information it has.
  * gap_visible >= 0.05: the BC under-guards visible threats, which is H2 at the BC level.
