# Pre-registration: matched-threat conversion. Harder threats, or worse play against the same threats?

Written 2026-10-08 (the user: "run the matched-threat test"), before any of its numbers. Script:
`scripts/threat_conversion.py`, committed before it is run on the data. It follows
`2026-10-08-contact-decomposition-results.md`.

## The question

Against Yuyuko, the bots face a visible threat about as much of the time as humans do: exposure
0.13-0.15 against 0.145. But once a threat is on course they are hit 2-6x as often (conversion).
Yet on HUMAN states the BC holds away as humans do. Two explanations remain:

* **(a) Harder threats.** The bot's threatened moments are harsher in detail: sooner impact, more
  bullets, point-blank melee.
* **(b) Worse play against the same threats.** Over a threat's ticks the bot's choices (or their
  execution) fail where a human's succeed.

The user also chose to skip the action-id probe (stage B); that is recorded here.

## Data

The same five Cirno-vs-Yuyuko groups and captures as the contact decomposition:
* humans: the 300-replay sample, seed 0;
* BC vs COM;
* PPO vs COM;
* BC vs BC-Yuyuko;
* PPO vs BC-Yuyuko.

## Definitions

**Threatened tick r.**
* A fight tick (both players alive) with r + 5 in the same round.
* The visible test of the contact decomposition must hold:
  * an opponent object among the policy's 8 slots is on Cirno, or will pass within 80 px of her
    centre within 30 ticks; or
  * the opponent has a live melee hitbox.

**Outcome.** Cirno enters hitstun from a non-stun action on some tick in (r, r + 5]: the window
of the decision that sees the threat. Blocks, as blockstun entries, are reported alongside.

**Severity stratum at r** is a property of the threat only, 19 strata:

| kind | stratum by | strata |
|---|---|---|
| projectile only | min time to impact over the threatening objects (0 if on Cirno): [0,5], (5,10], (10,20], (20,30] ticks, crossed with the number of threatening objects: 1, 2-3, 4+ | 12 |
| melee only (live opponent hitbox, no projectile threat) | 2-D separation: < 0.1, 0.1-0.2, >= 0.2 stage widths | 3 |
| both | min time to impact, the 4 buckets | 4 |

**Hazard** c_g(s) is the share of group g's threatened ticks in stratum s whose outcome is a hit.
Its mix w_g(s) is the share of g's threatened ticks that fall in s.

## Primary: the decomposition

Per bot group, against humans, over all of Cirno's states:

```
C_g    = sum_s w_g(s) c_g(s)                  (the group's hazard)
C_b|h  = sum_s w_h(s) c_b(s)                  (the bot's hazards at the HUMAN mix)
total  = log(C_b / C_h)
       = within      log(C_b|h / C_h)         worse play against the same threats  -> (b)
       + composition log(C_b / C_b|h)         harsher threats                      -> (a)
```

* A stratum where the bot has no threatened ticks but humans do takes the bot's pooled hazard for
  that kind. The human weight so filled is printed.
* CIs come from a round-cluster bootstrap, 1,000 resamples, humans and bots resampled
  independently.

**Reading, fixed now** (per group; the verdict needs >= 3 of 4):
* **(b) WITHIN:** within >= 2/3 of total, and its CI lower bound > 0.
* **(a) COMPOSITION:** composition >= 2/3 of total, and its CI lower bound > 0.
* **MIXED:** otherwise.

**Control (A/A).** The 300 human replays are split into two random halves (seed 1) and decomposed
against each other. Both terms must be near 0: |total|, |within| and |composition| < 0.15, with
CIs including 0. If they are not, the method is not trusted and that is reported first.

## Secondary: what Cirno does over the threat

Descriptive, by Cirno's state at r.

**Free at r: behaviour on ticks r+1..r+5, before any stun.** The first match wins:
* commit: enters an attack, skill or spell;
* graze: enters a dash or flight (200-299);
* guard: away held on every one of those ticks;
* partial: away held on some;
* other.

For each: its share and its hit hazard, humans against bots. The split, with the same algebra over
behaviours instead of strata:
* **choice:** the bot's behaviour mix at its own hazards, against the human mix;
* **efficacy:** the bot's hazard per behaviour at the human mix.

**Committed at r.**
* The class (dash/flight, attack, skill, spell): its share and hazard.
* Whether the commitment BEGAN with a visible threat already present ("committed into it"): its
  share and hazard.

**Also reported:** the stratum table (human and bot hazards in the strata humans weight most) and
the decomposition within free and within committed ticks.

**Check:** the number of threatened ticks per fight-minute must match the contact decomposition's
post-hoc exposure (human 0.145) within 0.01. It is the same test on nearly the same ticks.
