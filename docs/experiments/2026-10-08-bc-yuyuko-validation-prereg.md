# Pre-registration: is the BC Yuyuko a usable human stand-in, and how does the bot fare against it?

Written 2026-10-08, before any in-game data of the BC Yuyuko. Measure: `scripts/matchup_profile.py`,
the same yardstick for every opponent.

## The opponent

`bc-yuyuko-s{0,1}.pt` was behaviour-cloned from the Yuyuko side of the 1,498 Cirno-vs-Yuyuko replays
already captured. Training data: bank `/scratch/ajt270/bc-bank-yuyuko`, 2.84M decisions.
* Held-out NLL: 10.11 / 10.10, against 13.7 / 13.9 for the marginal prior.
* The best checkpoint is at about step 4k; it overfits after that.

The deck is the modal Yuyuko deck in those games (85 of 1,498):
`12,13,13,13,102,104,104,104,104,201,201,202,202,202,202,203,205,205,208,208`.

## References (measured BEFORE this batch; `~/sokubot-runs/yuyuko-opp/*.json`)

| Cirno vs Yuyuko | taken/s | dealt/s | Cirno rounds won | real hits/min | blockstun | opponent reactivity |
|---|---|---|---|---|---|---|
| human vs human (300 replays) | 0.0117 | 0.0119 | 0.52 | 6.45 | 0.061 | x1.02 |
| PPO sq@50M vs COM Lunatic | 0.0122 | 0.0117 | 0.48 | 10.66 | 0.001 | x1.75 |
| BC s0 vs COM Lunatic | 0.0125 | 0.0095 | 0.24 | 10.89 | 0.005 | x1.43 |

## Batch (Lunatic irrelevant in versus; 1 game, 10 matches per task, `--capture`)

* **Competence:** BC Yuyuko s0 and s1 as P1 against the Lunatic COM Cirno, Meiling and Yuyuko.
  One task each, 6 tasks.
* **Versus,** P1 Cirno vs P2 BC Yuyuko, through the B-line DLL (SFE 1087428):
  * BC Cirno s0 vs BC Yuyuko s0, and vs s1: 2 tasks each.
  * PPO sq@50M vs BC Yuyuko s0, and vs s1: 2 tasks each.
  * 8 tasks.

## Reading, fixed now

1. **Proxy validity (BC Cirno vs BC Yuyuko against human vs human).** The proxy counts as usable
   if, for both Yuyuko seeds pooled:
   * Cirno's round win rate is within 0.52 +- 0.15;
   * damage taken per second is within +-30% of 0.0117;
   * opponent reactivity is at most x1.3.

   Failing any of these: the BC pair does not reproduce the human matchup. Report which, and treat
   comparisons against the clone as clone-specific.
2. **Competence (not a pass bar, a description).** BC Yuyuko's round win rate against the Lunatic
   COM, beside BC Cirno's 51% grid figure. A clone that loses nearly everything to the COM
   (under 10% of rounds) is flagged as weak.
3. **The user's question: PPO bot vs BC Yuyuko against PPO bot vs COM Yuyuko and against humans.**
   Report:
   * damage taken and dealt per second;
   * real hits per minute;
   * time in blockstun;
   * round wins;
   * the opponent's reactivity.

   Read it as: does the bot's DIFFERENCE from human Cirno persist against the clone?
   * The difference against the COM is: about the same damage taken, but 1.65x the real hits and
     1/60 of the blockstun time.
   * Persisting against the clone means it is the bot's own play.
   * If it disappears, it was the COM.
4. **Seeds.** Every claim needs both Yuyuko seeds to agree in direction. If they disagree, report
   them separately.
