# Entwicklung

Python 3.12 verwenden. Der Paketname `pyclashbot` bleibt mit dem Basisprojekt kompatibel.

| Verzeichnis | Inhalt |
| --- | --- |
| `pyclashbot/learning/` | Simulator, Training, Standardmodell |
| `pyclashbot/bot/`, `detection/`, `emulators/` | Kampfablauf, Bilderkennung, Emulator-Anbindung |
| `pyclashbot/interface/` | Desktop-Oberfläche |
| `tests/` | Offline-Tests und separat markierte Emulator-Tests |
| `experiments/` | Vergleichsläufe und optionale Modellstände |

```sh
uv sync --extra simulator --group dev
uv run pytest
uv run ruff check .
uv run ty check
```

`make lint` führt die Pre-Commit-Prüfungen aus. Live-Tests benötigen einen eingerichteten Emulator. [Testaufbau](tests/clash_royale/readme.md) · [Platzierungszonen](docs/placement-zones.md)
