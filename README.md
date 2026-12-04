# RoyaleAI

Ein Clash-Royale-Simulator für das Mörser-Deck mit Skelettkönig. Das mitgelieferte Modell spielt auf der CPU. Für das Training brauchst du weder das Spiel noch einen Emulator.

**Deck:** Mörser · Skelettkönig · Bogenschützen (normal oder Evo) · Ritter · Holzstamm · Fledermäuse · Rakete · Koboldgang

## Schnellstart für Windows

Im Projektordner mit Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[simulator]"
.\.venv\Scripts\python -m pyclashbot.learning simulate --evaluate --battles 10 --opponent strategic
```

## Modellvergleich

Siege in je 16 Simulator-Kämpfen pro Gegnerdeck, mit denselben Startbedingungen.

| Modell | Mörser | Schweinereiter | Riese | Gesamt |
| --- | ---: | ---: | ---: | ---: |
| Standard | 11 | 16 | 15 | **42 / 48** |
| Nach 64 weiteren Trainingskämpfen | 9 | 14 | 16 | **39 / 48** |

[Training](docs/training.md) · [Versuchsmodell](experiments/mortar-plus64/) · [Emulator](docs/emulator.md) · [Entwicklung](CONTRIBUTING.md)

RoyaleAI erweitert py-clash-bot um Replay-Training, Simulator und Modellsteuerung. [Herkunft](docs/upstream.md) · [Lizenz](LICENSE)
