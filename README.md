<div align="center">

# SokuBot

**A fighting-game AI for Touhou 12.3 *Hisoutensoku*.**<br>
It plays Cirno. It learned from 20,000 human replays, then from the game's own AI, then from itself.

![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![BC + PPO](https://img.shields.io/badge/RL-BC%20%E2%86%92%20PPO%20%E2%86%92%20self--play-ff5fa2)
![TrueSkill](https://img.shields.io/badge/ratings-TrueSkill-4fd6c7)
![License](https://img.shields.io/badge/license-GPL--3.0-blue)

<img src="docs/media/hero.webp" width="420" alt="SokuBot playing Cirno in Hisoutensoku">

</div>

---

## Results

<p align="center"><img src="docs/media/progress.webp" width="760" alt="Rounds won against the Lunatic AI by training stage: 1.7%, 18.4%, 95.3%, 96.1%"></p>

| Stage | Rounds won vs the game's AI on Lunatic (all 20 characters) |
|---|---|
| Untrained starting policy | 7 / 407 (1.7%) |
| PPO self-play inside a learned world model | 164 / 893 (18.4%) |
| Behaviour cloning on human replays, then PPO on the real game | 3,181 / 3,339 (95.3%) |
| Self-play on top of that | **395 / 411 (96.1%)**, and 196 of 200 matches |

Against people it has won rounds without taking a hit, including one against a player with years of experience. On the online ladder it sits at about **1200 Elo** ("Bronze"). The best players have more than double that, so there's a long way to go.

<p align="center"><img src="docs/media/no_damage_round.webp" width="400" alt="A round against a human player won without taking damage"><br><sub>A round against a human player, won without taking a single hit.</sub></p>

<table>
<tr>
<td align="center"><img src="docs/media/vs_human_marisa_r1.webp" width="200" alt="vs a human Marisa"><br><sub>vs a human (Marisa)</sub></td>
<td align="center"><img src="docs/media/vs_human_youmu.webp" width="200" alt="vs a human Youmu"><br><sub>vs a human (Youmu)</sub></td>
<td align="center"><img src="docs/media/vs_ai_tenshi.webp" width="200" alt="vs the game's AI playing Tenshi"><br><sub>vs the Lunatic AI (Tenshi)</sub></td>
<td align="center"><img src="docs/media/vs_ai_yuyuko.webp" width="200" alt="vs the game's AI playing Yuyuko"><br><sub>vs the Lunatic AI (Yuyuko)</sub></td>
</tr>
</table>

---

## How it works

```mermaid
flowchart LR
    G[Hisoutensoku<br/>+ SokuFrameExtractor] -->|frames, inputs and<br/>game state per frame| R[20k captured<br/>human replays]
    R --> BC[Behaviour cloning<br/>Cirno's state policy]
    BC --> PPO[PPO vs the game's AI<br/>on the real game]
    PPO --> A[Self-play arena<br/>20 characters, TrueSkill]
    A --> L[Live play<br/>vs people]
```

**1. Data.** Everything starts with [SokuFrameExtractor](https://github.com/Ubuntufanboy/SokuFrameExtractor), a module loaded into the game. It hooks the frame present call, streams every frame into FFmpeg, and writes both players' inputs and the game state for that same frame. Replays turn into training data with no menus and no keypresses. It also runs matches against the game's AI with no menus, and hands the controls to an agent over a socket.

**2. Behaviour cloning.** A state policy learns what diamond-, platinum- and gold-league Cirno players pressed, from about 20,000 replays. This was the step change: it found actions that PPO alone would have taken ages to discover, *including blocking*.

**3. PPO on the real game.** One GPU learner and many CPU actors, each running the game under Wine, play the Lunatic AI with the BC policy as the starting point and the KL anchor.

**4. Self-play.** Once it won over 90% against the Lunatic AI, that signal was too weak to learn from. The arena trains **20 agents, one per character**, against each other, rates them with TrueSkill, and gives extra matches to any character that falls behind ([`sokubot/arena/`](sokubot/arena)).

<details>
<summary><b>Decoding temperature mattered as much as training</b></summary>

At one point the bot beat melee characters over 90% of the time and zoners only about 40%. The cause turned out to be how the policy was *decoded*: sampling at temperature 1 made it too aggressive. Separate temperatures for direction and buttons, then an adaptive rule, made it win a steady 75-80% against zoners and melee characters alike.

<p align="center"><img src="docs/media/temperature.webp" width="560" alt="Round win rate against four zoner characters by direction and button temperature"></p>

<sub>The same trained bot against four zoner characters at different temperatures. Plain sampling (bottom right) won 46% of rounds; sharper settings won up to 91%.</sub>

</details>

---

## Vision vs RAM

There are two ways the bot can see the game:

- **Game state (the strong bot).** Positions, health, meters, cards and projectiles, read straight from the game's memory through SokuFrameExtractor.
- **Pure vision.** [`sokubot/live/agent.py`](sokubot/live/agent.py) captures only the window's pixels and drives a virtual gamepad. The HUD is tiny, positions are hard to read at Soku's resolution, and telling which character is the bot is surprisingly hard, so this variant is weaker for now.

---

## The world-model line

The first approach was to learn the game entirely inside a world model and plan or train in imagination: a ViT-Tiny pixel encoder and a JEPA-style predictor trained end to end with SIGReg ([`sokubot/model/`](sokubot/model)), then MPC and GRPO inside it.

<p align="center"><img src="docs/media/world_model_horizon.webp" width="560" alt="How quickly the world model's imagined state drifts from the real one"></p>

<sub>How fast the early world model's imagination drifted. By about three seconds, the imagined game has almost nothing in common with what really happened.</sub>

The hardest problem: the model learned that *touching an attack means taking damage*. That's not true in Soku. Hold away from an attack and you block it. The link between blocking and health could only be learned from direct experience, and a bot sees no reason to block until it has blocked. Behaviour cloning fixed that, and RL then tied blocking to health. The world-model findings are written up in [`future_paper/`](future_paper), and the bugs found along the way in [`docs/BUGS.md`](docs/BUGS.md).

---

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q          # the test suite

# Play the bot yourself: you on P1 with your own controller, the bot on P2
python -m scripts.play_vs_bot --policy path/to/policy.pt
```

- The game itself, replays, checkpoints and cluster job scripts are not included. Running against the real game needs Hisoutensoku and [SokuFrameExtractor](https://github.com/Ubuntufanboy/SokuFrameExtractor) from its [`vscom-render-skip`](https://github.com/Ubuntufanboy/SokuFrameExtractor/tree/vscom-render-skip) branch, which has the vs-AI loop, the agent link and the game sandbox. Point `--sfe` at that checkout.
- [`docs/CODEMAP.md`](docs/CODEMAP.md) maps every module and entry point: data capture, BC, PPO, the arena and evaluation.

---

## Repository map

| Path | What it does |
|---|---|
| [`sokubot/data/`](sokubot/data) | Replay and state loaders, the game-state channels, the BC bank |
| [`sokubot/rl/`](sokubot/rl) | Policies, PPO on the real game, GRPO, rewards, critics |
| [`sokubot/arena/`](sokubot/arena) | 20-character self-play: roster, matchmaking and catch-up rule, TrueSkill, P2 mirroring |
| [`sokubot/env/`](sokubot/env) | The real game against its own AI, as an environment |
| [`sokubot/live/`](sokubot/live) | The live loop: capture, inference link, scheduler, virtual gamepad, hotkeys |
| [`sokubot/model/`](sokubot/model) | Pixel encoder, predictor and world model |
| [`sokubot/planning/`](sokubot/planning) | HitQ, a value net for planning |
| [`sokubot/rating/`](sokubot/rating) | TrueSkill player ratings |
| [`scripts/`](scripts) | Entry points (`python -m scripts.NAME`): BC, PPO, arena, evaluation, play |
| [`tests/`](tests) | pytest suite |
| [`future_paper/`](future_paper) | Findings and open questions from the world-model line |

Licensed under the [GPL-3.0](LICENSE).
