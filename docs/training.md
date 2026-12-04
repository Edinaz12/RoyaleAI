# Training

Ein neues Verzeichnis startet mit dem mitgelieferten Mörser-Modell. Nach einem gewerteten Kampf speichert der Trainer Gewichte und Optimierer in `latest.pt`. Ein erneuter Aufruf im selben Verzeichnis setzt den Lauf fort.

```powershell
.\.venv\Scripts\python -m pyclashbot.learning simulate --directory mein-lauf --battles 100 --opponent self --archers mixed
.\.venv\Scripts\python -m pyclashbot.learning simulate --directory mein-lauf --battles 32 --opponent strategic --matchup hog --evaluate --seed 81000
```

| Option | Auswahl |
| --- | --- |
| `--opponent` | `random`, `simple`, `strategic` oder `self` |
| `--matchup` | `mirror`, `hog`, `giant`. Self-Play verwendet `mirror`. |
| `--archers` | `normal`, `evo` oder `mixed` |
| `--evaluate` | Spielt mit eingefrorenen Gewichten. |

**Replay-Vorwissen.** 7.310 Kartenplatzierungen aus 825 Leaderboard-Kämpfen liefern Startwerte für die Platzwahl. 195 andere Kämpfe blieben für die Prüfung zurück. Danach trainiert PPO im Simulator. [Datenquelle](https://huggingface.co/datasets/Cochon123/clash-royale-replays/tree/10cca44e9d863d06cf078f142d3e744f78698b0a/cleaned-legacy) · [Spielerfilter und Statistik](../pyclashbot/learning/leaderboard.json)

**Frühere Messung.** In einem separaten Test gegen das eigene Deck gewann das Standardmodell 50 von 64 Kämpfen. Die echte Ladder wurde nicht gemessen. [Messwerte und Seeds](mortar-benchmark.json)
