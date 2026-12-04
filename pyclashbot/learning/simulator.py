"""Offline CPU battles in RoyaleGym using the same action and checkpoint contract as the bot."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
from royalegym import (
    ClashGymEnv,
    DefaultStateMutator,
    EntityListObsBuilder,
    GameOverCondition,
    PatientOpponent,
    PushOpponent,
    RandomLegalOpponent,
    Reveal,
    RustEngine,
    StepLimitCondition,
    TileActionParser,
)

from pyclashbot.bot.coords import ARENA_PLAY_REGION_LTRB, LEARNING_PLAY_COORDS, REFERENCE_FRAME_SIZE
from pyclashbot.learning.observation import ABILITY_ACTION, CARD_KEYS, DECK, encode
from pyclashbot.learning.session import BattleSession

if TYPE_CHECKING:
    from pathlib import Path


def tile_indices(shape: tuple[int, int, int]) -> np.ndarray:
    slots, height, width = shape
    left, top, right, bottom = ARENA_PLAY_REGION_LTRB
    indices = [0]
    for slot in range(slots):
        for x, y in LEARNING_PLAY_COORDS:
            column = min(width - 1, max(0, int((x - left) / (right - left) * width)))
            row = min(height - 1, max(0, int((bottom - y) / (bottom - top) * height)))
            indices.append(1 + (slot * height + row) * width + column)
    indices.append(1 + slots * height * width)
    return np.asarray(indices, dtype=np.int64)


def draw_board(entities: np.ndarray) -> np.ndarray:
    width, height = REFERENCE_FRAME_SIZE
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    left, top, right, bottom = ARENA_PLAY_REGION_LTRB
    cv2.rectangle(frame, (left, top), (right, bottom), (61, 110, 64), -1)
    for row in entities:
        if not row[0]:
            continue
        point = (int(left + row[7] * (right - left)), int(bottom - row[8] * (bottom - top)))
        color = (225, 125, 35) if row[1] else (35, 70, 225)
        radius = 7 if row[5] or row[6] else 4
        cv2.circle(frame, point, radius, color, -1)
        x, y = point
        cv2.line(frame, (x - radius, y - radius), (x - radius + int(2 * radius * row[9]), y - radius), (90, 245, 95), 2)
    return frame


def features(obs, builder, offsets, indices, step):
    first_button = 1 + obs["mask_planes"].size
    buttons = np.flatnonzero(obs["action_mask"][first_button:])
    indices[-1] = first_button + (int(buttons[0]) if len(buttons) else 0)
    mask = obs["action_mask"][indices].astype(bool)
    slots = np.flatnonzero(mask[1:-1].reshape(4, -1).any(axis=1)).tolist()
    vector = obs["vector"]
    elixir = int(np.clip(np.floor(vector[offsets["own_elixir"]][0] * 10 + 1e-5), 0, 10))
    card_ids = vector[offsets["own_hand_cards"]].reshape(4, -1).argmax(axis=1)
    names = []
    for slot, card_id in enumerate(card_ids):
        name = builder.cards[card_id].name if card_id < len(builder.cards) and slot in slots else ""
        key = CARD_KEYS[DECK.index(name)] if name in DECK else "unknown"
        if key == "archers" and vector[offsets["own_hand_evolved"]][slot]:
            key = "evo_archers"
        names.append(key)
    observation = encode(draw_board(obs["entities"]), slots, elixir, step * 0.75, names)
    return observation, mask


class FrozenOpponent:
    """Use the greedy pre-update policy throughout a battle from the opponent's seat."""

    def __init__(self, agent, builder):
        self.agent = agent
        self.builder = builder
        self.step = 0

    def act(self, obs, mask, rng):
        indices = tile_indices(obs["mask_planes"].shape)
        state, legal = features(obs, self.builder, self.builder.vector_offsets(), indices, self.step)
        self.step += 1
        action, _, _ = self.agent.act(state, legal, deterministic=True)
        return int(indices[action])


MATCHUPS = {
    "mirror": DECK,
    "giant": ("Giant", "Knight", "Archer", "Minions", "Fireball", "Zap", "Cannon", "Musketeer"),
    "hog": ("HogRider", "Knight", "Musketeer", "Cannon", "Fireball", "Log", "Skeletons", "Bats"),
}


def simulate(
    directory: Path,
    battles: int,
    opponent: str,
    seed: int,
    *,
    evaluate: bool,
    archers: str = "mixed",
    matchup: str = "mirror",
) -> dict:
    if battles < 1 or seed < 0:
        raise ValueError("battles must be positive and seed nonnegative.")
    if opponent == "self" and matchup != "mirror":
        raise ValueError("Self-play requires the same eight-card deck in both seats.")
    rivals = {"random": RandomLegalOpponent, "simple": PushOpponent, "strategic": PatientOpponent}
    summary = {
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "truncated": 0,
        "decisions": 0,
        "evo_archer_plays": 0,
        "ability_presses": 0,
        "evo_deck_battles": 0,
    }
    for i in range(battles):
        session = BattleSession(directory, train=not evaluate, archive=False)
        builder = EntityListObsBuilder(max_entities=64, reveal=Reveal(), evolutions=True)
        index = i if evaluate else session.agent.battles
        evolved = archers == "evo" or (archers == "mixed" and index % 4 in (1, 2))
        our_form = [int(evolved), 0, 0, 0, 0, 0, 0, 0]
        their_deck = MATCHUPS[matchup]
        decks = [DECK, their_deck]
        forms = [our_form, our_form if matchup == "mirror" else [0] * 8]
        if index % 2:
            decks.reverse()
            forms.reverse()
        summary["evo_deck_battles"] += int(evolved)
        rival = FrozenOpponent(session.agent, builder) if opponent == "self" else rivals[opponent]()
        env = ClashGymEnv(
            engine=RustEngine(card_names=tuple(dict.fromkeys((*DECK, *their_deck)))),
            action_parser=TileActionParser(ability_buttons=True),
            agent="red" if index % 2 else "blue",
            opponent=rival,
            obs_builder=builder,
            state_mutator=DefaultStateMutator(decks=decks, forms=forms),
            decision_ms=750,
            termination_cond=GameOverCondition(),
            truncation_cond=StepLimitCondition(720),
        )
        try:
            # New training runs continue the deterministic seed stream after restart.
            obs, _ = env.reset(seed=seed + index)
            offsets = builder.vector_offsets()
            indices = tile_indices(obs["mask_planes"].shape)
            for step in range(720):
                observation, mask = features(obs, builder, offsets, indices, step)
                action = session.decide(observation, mask)
                if action == ABILITY_ACTION:
                    summary["ability_presses"] += 1
                elif action:
                    slot = (action - 1) // len(LEARNING_PLAY_COORDS)
                    summary["evo_archer_plays"] += int(obs["vector"][offsets["own_hand_evolved"]][slot])
                obs, _, terminated, truncated, info = env.step(int(indices[action]))
                summary["decisions"] += 1
                if terminated or truncated:
                    outcome = {1: "win", 0: "draw", -1: "loss"}.get(info.get("outcome")) if terminated else None
                    session.finish(outcome)
                    key = {"win": "wins", "loss": "losses", "draw": "draws", None: "truncated"}[outcome]
                    summary[key] += 1
                    print(f"Battle {i + 1}/{battles}: {outcome or 'truncated'}, {step + 1} decisions", flush=True)
                    break
        finally:
            env.close()
    return summary
