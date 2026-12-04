```markdown
# Training

A new directory starts with the included Mortar model. After a scored battle, the trainer saves weights and optimizer state to `latest.pt`. Running the command again in the same directory resumes the run.

```powershell
.\.venv\Scripts\python -m pyclashbot.learning simulate --directory my-run --battles 100 --opponent self --archers mixed
.\.venv\Scripts\python -m pyclashbot.learning simulate --directory my-run --battles 32 --opponent strategic --matchup hog --evaluate --seed 81000

```

| Option | Choices |
| --- | --- |
| `--opponent` | `random`, `simple`, `strategic`, or `self` |
| `--matchup` | `mirror`, `hog`, `giant`. Self-play uses `mirror`. |
| `--archers` | `normal`, `evo`, or `mixed` |
| `--evaluate` | Plays with frozen weights. |

**Replay Prior.** 7,310 card placements from 825 leaderboard battles provide initial values for tile selection. Another 195 battles were held out for validation. Afterwards, PPO trains in the simulator. [Data Source](https://huggingface.co/datasets/Cochon123/clash-royale-replays/tree/10cca44e9d863d06cf078f142d3e744f78698b0a/cleaned-legacy) · [suspicious link removed]

**Earlier Benchmark.** In a separate test against its own deck, the default model won 50 out of 64 battles. The real ladder was not measured. [Metrics and Seeds](https://www.google.com/search?q=mortar-benchmark.json)

```

```
