"""One battle's lifecycle, crash-safe checkpoints, and exact-once result learning."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

import numpy as np

from pyclashbot.learning.agent import Agent
from pyclashbot.utils.platform import get_app_data_dir


def learning_directory() -> Path:
    return Path(get_app_data_dir("py-clash-bot")) / "royaleai"


STARTER = Path(__file__).with_name("mortar.npz")


class BattleSession:
    def __init__(self, directory: Path, *, train: bool, archive: bool = True) -> None:
        self.directory = Path(directory)
        self.checkpoint = self.directory / "latest.pt"
        if self.checkpoint.exists():
            self.agent = Agent.load(self.checkpoint)
        elif STARTER.is_file():
            self.agent = Agent.from_snapshot(STARTER)
            self.directory.mkdir(parents=True, exist_ok=True)
            if train:
                self.agent.save(self.checkpoint)
        elif train:
            self.agent = Agent()
            self.agent.save(self.checkpoint)
        else:
            raise FileNotFoundError("No RoyaleAI model. Enable learning first or supply latest.pt.")
        self.train = train
        self.archive = archive
        self.episode_id = uuid.uuid4().hex
        self.rows: list[tuple] = []
        self.finished = False

    def decide(self, observation: np.ndarray, mask: np.ndarray) -> int:
        if self.finished or len(self.rows) >= 720:
            raise ValueError("Battle session is closed or exceeded its decision limit.")
        action, logp, value = self.agent.act(observation, mask, deterministic=not self.train)
        self.rows.append((observation.copy(), mask.copy(), action, logp, value))
        return action

    def cancel_last_decision(self) -> None:
        """Screen changed before executing the action; it must not receive credit."""
        if self.rows:
            self.rows.pop()

    def finish(self, outcome: str | None) -> dict:
        if self.finished:
            return {"status": "already_finished"}
        self.finished = True
        if outcome not in ("win", "loss", "draw") or not self.rows:
            return {"status": "discarded", "reason": "unknown_result_or_empty_battle"}
        result = {"win": 1, "loss": -1, "draw": 0}[outcome]
        obs, masks, actions, logp, values = zip(*self.rows, strict=True)
        episode = {
            "policy_id": self.agent.policy_id,
            "outcome": result,
            "observations": np.stack(obs),
            "masks": np.stack(masks),
            "actions": np.array(actions),
            "log_probs": np.array(logp, dtype=np.float32),
            "values": np.array(values, dtype=np.float32),
        }
        metrics = {
            "status": "evaluated",
            "outcome": outcome,
            "episode_id": self.episode_id,
            "policy_id": self.agent.policy_id,
            "decisions": len(self.rows),
            "timestamp": time.time(),
        }
        if self.train and self.archive:
            # Archive the pre-update model as well as the newest model. Training during
            # a battle would invalidate its PPO probabilities, so update only here.
            self.agent.save(self.directory / "models" / f"{self.agent.policy_id}.pt")
            episodes = self.directory / "episodes"
            episodes.mkdir(parents=True, exist_ok=True)
            target = episodes / f"{self.episode_id}.npz"
            temporary = target.with_suffix(".tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(
                    handle, allow_pickle=False, **{key: np.asarray(val) for key, val in episode.items()}
                )
            os.replace(temporary, target)
        if self.train:
            metrics.update(self.agent.update(episode))
            self.agent.save(self.checkpoint)
            metrics["status"] = "trained"
        with (self.directory / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics) + "\n")
        self.rows.clear()
        return metrics


def load_episode(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {
            "policy_id": str(data["policy_id"].item()),
            "outcome": int(data["outcome"].item()),
            **{key: data[key] for key in ("observations", "masks", "actions", "log_probs", "values")},
        }
