"""Opt-in RoyaleAI fight loop, reusing upstream detection and emulator controls."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from pyclashbot.bot.card_detection import (
    check_which_cards_are_available,
    identify_hand_cards,
    is_hero_champion_ability_visible,
    trigger_hero_champion_ability,
)
from pyclashbot.bot.coords import HAND_CARDS_COORDS
from pyclashbot.bot.recorder import log_play, stop_fight_capture
from pyclashbot.bot.state_detect import check_if_battle_has_ended, check_if_in_battle, count_elixir

if TYPE_CHECKING:
    from pyclashbot.learning.session import BattleSession

_active: BattleSession | None = None
DECISION_INTERVAL_SECONDS = 0.75
MAX_BATTLE_SECONDS = 360


class FrozenFrame:
    """Make all upstream detectors read the same BGR screenshot."""

    def __init__(self, image):
        self.image = image

    def screenshot(self):
        return self.image


def has_pending_result() -> bool:
    return _active is not None


def finish_result(outcome: str | None, logger) -> None:
    global _active
    session, _active = _active, None
    if session is not None:
        metrics = session.finish(outcome)
        logger.log(f"RoyaleAI: {metrics}")


def abandon() -> None:
    global _active
    _active = None  # An interrupted or unlabelled fight supplies no training reward.


def run(emulator, logger, *, train: bool, recording: bool) -> bool:
    # Optional dependency is loaded only after the user selects the learning mode.
    from pyclashbot.learning.observation import ABILITY_ACTION, action_mask, decode, encode
    from pyclashbot.learning.session import BattleSession, learning_directory

    global _active
    _active = BattleSession(learning_directory(), train=train)
    logger.change_status("RoyaleAI learning" if train else "RoyaleAI evaluation")
    started = time.monotonic()
    missing = 0
    try:
        while time.monotonic() - started < MAX_BATTLE_SECONDS:
            tick_started = time.monotonic()
            frame = FrozenFrame(emulator.screenshot())
            if not check_if_in_battle(frame):
                if check_if_battle_has_ended(frame):
                    return True
                missing += 1
                if missing >= 4:
                    return True  # Keep the result pending; never invent a loss.
                time.sleep(DECISION_INTERVAL_SECONDS)
                continue
            missing = 0
            available = check_which_cards_are_available(frame)
            elixir = next((n for n in range(10, 0, -1) if count_elixir(frame, n)), 0)
            elapsed = tick_started - started
            hand = [identify_hand_cards(frame, i) if i in available else "unknown" for i in range(4)]
            observation = encode(frame.image, available, elixir, elapsed, hand)
            action = _active.decide(
                observation, action_mask(available, hand, ability=is_hero_champion_ability_visible(frame))
            )
            if action == ABILITY_ACTION:
                fresh = FrozenFrame(emulator.screenshot())
                if check_if_in_battle(fresh) and is_hero_champion_ability_visible(fresh):
                    trigger_hero_champion_ability(emulator, logger)
                else:
                    _active.cancel_last_decision()
            placement = None if action == ABILITY_ACTION else decode(action)
            if placement is not None:
                # Inference can take time; verify a fresh frame before clicking.
                fresh = FrozenFrame(emulator.screenshot())
                slot, position = placement
                if (
                    not check_if_in_battle(fresh)
                    or slot not in check_which_cards_are_available(fresh)
                    or identify_hand_cards(fresh, slot) != hand[slot]
                ):
                    _active.cancel_last_decision()
                    time.sleep(DECISION_INTERVAL_SECONDS)
                    continue
                emulator.click(*HAND_CARDS_COORDS[slot])
                emulator.click(*position)
                logger.add_card_played()
                if recording:
                    log_play(slot, *position, elapsed)
            remaining = DECISION_INTERVAL_SECONDS - (time.monotonic() - tick_started)
            if remaining > 0:
                time.sleep(remaining)
        abandon()
        logger.change_status("RoyaleAI battle timed out — no training result recorded")
        return False
    except Exception:
        abandon()
        raise
    finally:
        stop_fight_capture()
