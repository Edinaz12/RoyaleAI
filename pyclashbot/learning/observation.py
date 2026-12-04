"""A versioned screen observation and conservative, affordable action space."""

from __future__ import annotations

import cv2
import numpy as np

from pyclashbot.bot.coords import LEARNING_PLAY_COORDS, REFERENCE_FRAME_SIZE

SCHEMA = 2
IMAGE_SIZE = 48
DECK = ("Archer", "SkeletonKing", "Knight", "Mortar", "Log", "Bats", "Rocket", "GoblinGang")
CARD_KEYS = ("archers", "skeleton-king", "knight", "mortar", "the-log", "bats", "rocket", "goblin-gang")
FEATURE_COUNT = IMAGE_SIZE * IMAGE_SIZE * 3 + 10 + 4 * (len(DECK) + 1)
ABILITY_ACTION = 1 + 4 * len(LEARNING_PLAY_COORDS)
ACTION_COUNT = ABILITY_ACTION + 1
FRIENDLY_POSITIONS = 8


def card_key(name: str) -> str:
    name = name.replace("_", "-")
    return {"log": "the-log", "evo-archers": "archers"}.get(name, name)


def action_mask(available: list[int], hand: list[str] | None = None, *, ability: bool = False) -> np.ndarray:
    """Only detected affordable slots; wait is always possible.

    This is NOT a full game-engine legality oracle (occupied tiles can refuse a tap).
    """
    mask = np.zeros(ACTION_COUNT, dtype=bool)
    mask[0] = True
    for slot in available:
        if not 0 <= slot < 4:
            raise ValueError(f"Invalid hand slot: {slot}")
        start = 1 + slot * len(LEARNING_PLAY_COORDS)
        count = (
            len(LEARNING_PLAY_COORDS) if hand and card_key(hand[slot]) in ("rocket", "the-log") else FRIENDLY_POSITIONS
        )
        mask[start : start + count] = True
    mask[ABILITY_ACTION] = ability
    return mask


def encode(frame: np.ndarray, available: list[int], elixir: int, elapsed: float, hand: list[str]) -> np.ndarray:
    width, height = REFERENCE_FRAME_SIZE
    if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
        raise ValueError(f"Expected a {width}x{height} BGR uint8 emulator frame.")
    if not 0 <= elixir <= 10 or not np.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Invalid elixir or battle clock.")
    # Keep BGR order and include hand artwork; no RGB fingerprint mismatch.
    image = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    extras = [elixir / 10, min(elapsed / 360, 1), *(float(i in available) for i in range(4))]
    if len(hand) != 4:
        raise ValueError("Expected four hand slots.")
    extras.extend(float(name in ("evo_archers", "evo-archers")) for name in hand)
    cards = np.zeros((4, len(DECK) + 1), dtype=np.float32)
    for i, name in enumerate(hand):
        key = card_key(name)
        cards[i, CARD_KEYS.index(key) if key in CARD_KEYS else -1] = 1.0
    return np.concatenate([image.reshape(-1) / 255.0, extras, cards.ravel()]).astype(np.float32)


def decode(action: int) -> tuple[int, tuple[int, int]] | None:
    if not 0 <= action < ABILITY_ACTION:
        raise ValueError("Action is outside the policy contract.")
    if action == 0:
        return None
    slot, position = divmod(action - 1, len(LEARNING_PLAY_COORDS))
    return slot, LEARNING_PLAY_COORDS[position]
