"""Learn a card- and time-conditioned placement prior from observed human plays."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from pyclashbot.bot.coords import ARENA_PLAY_REGION_LTRB, LEARNING_PLAY_COORDS
from pyclashbot.learning.observation import CARD_KEYS

REVISION = "10cca44e9d863d06cf078f142d3e744f78698b0a"
DATASET = "Cochon123/clash-royale-replays"
CHECKSUMS = {
    "events": "3bd0060fa16eb3fed8d97740e1024962f7599d270bab25c256f106077e42d173",
    "matches": "19307c14857c1734c9d675f6b3e5d6893289a1f367670b6c170abecb1b113a34",
}
POSITIONS = len(LEARNING_PLAY_COORDS)
DEFAULT_PROFILE = Path(__file__).with_name("leaderboard.json")
# Account links on https://clashest.com/pros/<slug>, checked 2026-12-02.
PRO_ACCOUNTS = {
    "Y9R22RQ2": "ian77",
    "R09228V": "sk-morten",
    "C0V0UQ9UY": "ryley",
    "Y022GRCJQ": "sandbox",
    "92L9R2JG": "surgical-goblin",
}


def download(cache: Path, name: str) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{name}.jsonl"
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == CHECKSUMS[name]:
        return path
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/cleaned-legacy/{name}.jsonl"
    with urlopen(url, timeout=90) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != CHECKSUMS[name]:
        raise ValueError(f"Replay checksum mismatch for {name}")
    path.write_bytes(data)
    return path


def position(side: str, x: int, y: int, *, spell: bool = False) -> int | None:
    if side not in ("team", "opponent") or not (0 <= x <= 18000 and 0 <= y <= 32000):
        return None
    if side == "opponent":
        x, y = 18000 - x, 32000 - y
    if y >= 16000 and not spell:
        return None  # The current bot can deploy only on the friendly half.
    left, top, right, bottom = ARENA_PLAY_REGION_LTRB
    points = [
        ((px - left) / (right - left) * 18, (bottom - py) / (bottom - top) * 32) for px, py in LEARNING_PLAY_COORDS
    ]
    return min(
        range(POSITIONS if spell else 8), key=lambda i: (x / 1000 - points[i][0]) ** 2 + (y / 1000 - points[i][1]) ** 2
    )


def rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def fit(events: Path, matches: Path, tags: set[str]) -> dict:
    participants = {r["battle_id"]: r["participant_tags"] for r in rows(matches)}
    counts = np.zeros((3, len(CARD_KEYS), POSITIONS), dtype=np.int64)
    held = np.zeros_like(counts)
    pro_counts = np.zeros_like(counts)
    pro_plays = dict.fromkeys(PRO_ACCOUNTS.values(), 0)
    battles: list[set[str]] = [set(), set()]
    observed = set()
    seen = set()
    for event in rows(events):
        battle, side = event["battle_id"], event["side"]
        if event["event_type"] != "card_play" or event["card"] not in CARD_KEYS:
            continue
        players = participants.get(battle, {}).get(side, [])
        if len(players) != 1 or (tags and players[0] not in tags):
            continue
        if event["x"] is None or event["y"] is None or event["seconds"] < 0:
            continue
        zone = position(side, event["x"], event["y"], spell=event["card"] in ("the-log", "rocket"))
        key = (battle, event["sequence"])
        if zone is None or key in seen:
            continue
        seen.add(key)
        test = hashlib.sha256(battle.encode()).digest()[0] < 51
        battles[int(test)].add(battle)
        if not test:
            observed.add(players[0])
        phase = int(event["seconds"] >= 120) + int(event["seconds"] >= 180)
        idx = (phase, CARD_KEYS.index(event["card"]), zone)
        (held if test else counts)[idx] += 1
        if not test and players[0] in PRO_ACCOUNTS:
            pro_counts[idx] += 1
            pro_plays[PRO_ACCOUNTS[players[0]]] += 1
    if not counts.sum() or not held.sum():
        raise ValueError("Need matching plays in both the training and held-out battles.")
    # Sparse phases back off to the same card across phases. Unknown cards stay neutral.
    weighted = counts + pro_counts
    pooled = weighted.sum(axis=0) + 1
    smooth = weighted + 12 * pooled / pooled.sum(axis=-1, keepdims=True)
    prob = smooth / smooth.sum(axis=-1, keepdims=True)
    global_counts = counts.sum(axis=(0, 1)) + 1
    baseline = global_counts / global_counts.sum()
    return {
        "schema": 1,
        "dataset": DATASET,
        "revision": REVISION,
        "cards": list(CARD_KEYS),
        "positions": list(LEARNING_PLAY_COORDS),
        "tags": sorted(tags),
        "training_players": len(observed),
        "pro_training_plays": pro_plays,
        "training_battles": len(battles[0]),
        "heldout_battles": len(battles[1]),
        "training_plays": int(counts.sum()),
        "heldout_plays": int(held.sum()),
        "heldout_nll": float(-(held * np.log(prob)).sum() / held.sum()),
        "pooled_baseline_nll": float(-(held * np.log(baseline)).sum() / held.sum()),
        "uniform_nll": math.log(POSITIONS),
        "log_bias": np.log(prob * POSITIONS).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("royaleai-data/replays"))
    parser.add_argument("--tag", action="append", default=[], help="Exact player tag; repeat to combine accounts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = fit(
        download(args.cache, "events"),
        download(args.cache, "matches"),
        {tag.strip().lstrip("#").upper() for tag in args.tag},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in profile.items() if k != "log_bias"}, indent=2))


if __name__ == "__main__":
    main()
