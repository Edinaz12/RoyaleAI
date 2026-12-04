# RoyaleAI

A Clash Royale simulator for the Mortar deck with Skeleton King. The included model runs on the CPU. You need neither the game nor an emulator for training.

**Deck:** Mortar · Skeleton King · Archers (normal or Evo) · Knight · The Log · Bats · Rocket · Goblin Gang

## Quickstart for Windows

In the project folder with Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[simulator]"
.\.venv\Scripts\python -m pyclashbot.learning simulate --evaluate --battles 10 --opponent strategic

```

## Model Comparison

Wins across 16 simulator battles per opponent deck, using the same starting conditions.

| Model | Mortar | Hog Rider | Giant | Total |
| --- | --- | --- | --- | --- |
| Default | 11 | 16 | 15 | **42 / 48** |
| After 64 additional training battles | 9 | 14 | 16 | **39 / 48** |

[Training](https://www.google.com/search?q=docs/training.md) · [Experimental Model](https://www.google.com/search?q=experiments/mortar-plus64/) · [Emulator](https://www.google.com/search?q=docs/emulator.md) · [Contributing](CONTRIBUTING.md)

RoyaleAI extends py-clash-bot with replay training, a simulator, and model control. [Upstream](https://www.google.com/search?q=docs/upstream.md) · [License](https://www.google.com/search?q=LICENSE)

```

```
