# Mörser · 64 zusätzliche Kämpfe

Ausgangspunkt war das veröffentlichte Modell nach 192 Kämpfen. Es folgten je 16 Kämpfe gegen Schweinereiter, Riese, die eigene Policy und einen strategischen Mörser-Gegner.

Im separaten Vergleich gewann der neue Stand **39/48**, der Ausgangsstand **42/48**. Gegen Riese gewann der neue Stand alle 16 Partien. Gegen Schweinereiter und Mörser lag er zurück. Beide Modelle ließen die Skelettkönig-Fähigkeit in diesen Prüfkämpfen ungenutzt. [Messwerte und Seeds](results.json)

Vom Projektordner aus in einem neuen Lauf testen:

```powershell
.\.venv\Scripts\python -m pyclashbot.learning init --snapshot experiments/mortar-plus64/model.npz --output versuch/latest.pt
.\.venv\Scripts\python -m pyclashbot.learning simulate --directory versuch --evaluate --opponent strategic --matchup giant --battles 16 --seed 712200
```
