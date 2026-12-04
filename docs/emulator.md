# Im Emulator spielen

Für den Offline-Simulator reicht der [Schnellstart](../README.md). Für die Bildschirmsteuerung unter Windows:

1. Den [Google Play Games Developer Emulator](https://developer.android.com/games/playgames/emulator) installieren und anmelden. Clash Royale im Emulator installieren, das Tutorial abschließen und Emulator sowie Spiel auf Englisch stellen.
2. Dein Mörser-Deck im Spiel auswählen. RoyaleAI mit `.\.venv\Scripts\python -m pyclashbot` starten und im Tab **Emulator** den passenden Eintrag wählen.
3. Unter **Jobs** die Optionen **Classic 1v1** und **RoyaleAI policy (1v1)** aktivieren. **Start** beginnt die Kampfschleife. **Learn after each battle** aktualisiert das Modell nach einem bestätigten Ergebnis.

Der Live-Checkpoint liegt unter `%APPDATA%\py-clash-bot\royaleai\latest.pt`. Ein durchgehender Livebetrieb wurde hier nicht getestet. Supercell untersagt Bots auf Spielkonten. [Spielregeln](https://supercell.com/en/safe-and-fair-play/)
