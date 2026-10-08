# Results: BC Yuyuko validation (pre-registration: 2026-10-08-bc-yuyuko-validation-prereg.md)

Array 62365798, 14/14 tasks COMPLETED, code 11727bf, versus DLL SFE 1087428. Profiles:
`scripts/matchup_profile.py`, amarel `~/sokubot-runs/yuyuko-opp/*.json`.

## Cirno side (the pre-registered table)

| Cirno vs Yuyuko | taken/s | dealt/s | Cirno rounds won | real hits/min | blockstun | opp. attacks <=20t after a commitment |
|---|---|---|---|---|---|---|
| human vs human (300 replays) | 0.0117 | 0.0119 | 0.52 | 6.45 | 0.061 | x1.02 |
| BC Cirno vs BC Yuyuko s0 / s1 | 0.0159 / 0.0153 | 0.0119 / 0.0127 | 0.26 / 0.23 | 9.68 / 9.64 | 0.008 / 0.009 | x1.79 / x1.67 |
| PPO vs BC Yuyuko s0 / s1 | 0.0147 / 0.0151 | 0.0137 / 0.0142 | 0.44 / 0.53 | 9.70 / 9.55 | 0.002 / 0.002 | x2.10 / x1.98 |
| PPO vs COM Yuyuko (Lunatic) | 0.0122 | 0.0117 | 0.48 | 10.66 | 0.001 | x1.75 |

1. **Proxy validity: FAIL on all three criteria.** For BC Cirno vs BC Yuyuko, both seeds pooled:
   * rounds won 0.25 (bar: 0.37-0.67);
   * damage taken 0.0156/s, +33% (bar: +-30%);
   * reactivity x1.71 (bar: <= 1.3).

   As pre-registered, comparisons against the clone are clone-specific.
2. **Competence: strong.** BC Yuyuko as P1 against the Lunatic COM, rounds won for seed s0 / s1:
   * vs Cirno: 20/22 and 20/21;
   * vs Meiling: 20/20 and 20/22;
   * vs Yuyuko: 13/23 and 11/23.

   It wins every match against the COM Cirno and Meiling.
3. **The user's question.** Against the clone, PPO still differs from human Cirno in the same way it
   does against the COM:
   * 1.5x the real hits;
   * about 1/30 of the blockstun time.

   Per the reading, that is the bot's own play, within the clone-specific caveat. PPO wins 0.49 of
   its rounds against the clone (BC Cirno: 0.25).
4. **Seeds agree** on every direction.

## Why the proxy fails: the clone shares the bots' deficit (post-hoc, `--profile-other`)

| Yuyuko side | blockstun | real hits taken/min | committed | Cirno attacks <=20t after Yuyuko commits |
|---|---|---|---|---|
| human Yuyuko vs human Cirno | 0.076 | 7.04 | 0.58 | x0.84 |
| BC Yuyuko vs BC Cirno | 0.004 | 9.58 | 0.69 | x1.87 |
| BC Yuyuko vs PPO Cirno | 0.004 | 10.64 | 0.65 | x1.59 |

* A policy cloned from human YUYUKO data barely blocks either: 0.4% vs 7.6%.
* The "opponent attacks right after you commit" pattern follows the CLONED player, whoever plays
  the other side: the COM, a clone, or PPO, x1.6-2.1. Between humans it is x0.84-1.02.
* So the frozen defense is NOT about Cirno, PPO, the COM or zoners. It is a property of every
  policy we train on this observation and action model.
* The "reactive COM" reading from the oracle test's post-hoc analysis is withdrawn. The COM
  reacts no more than a human-cloned Yuyuko does.

## Lead (untested hypothesis)

The observation has NO action id for either player, and none of the input history the game sends:
33 state channels, bullet slots, and the matchup/hand block.
* An attack is visible to the policy only once its hitbox is live. A human sees the start-up
  animation before that.
* A policy that cannot see an attack coming cannot time a guard. That fits all of these:
  * the guard is held at the human rate but is not up when hits arrive;
  * PPO cannot fix it;
  * the bullet threat inputs did not help against melee;
  * the oracle, which reads the COM's action id, cut damage taken.
