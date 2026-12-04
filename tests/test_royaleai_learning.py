"""Offline contracts shared by replay fitting, PPO and the screen bot."""

import json

import numpy as np
import pytest

from pyclashbot.learning.experts import DEFAULT_PROFILE, POSITIONS, fit, position
from pyclashbot.learning.observation import ACTION_COUNT, FEATURE_COUNT, action_mask


def test_replay_orientation_and_enemy_half():
    assert position("team", 3500, 3000) == position("opponent", 14500, 29000)
    assert position("team", 3500, 29000) is None
    assert position("opponent", 100, 33000) is None


def test_player_filter_and_match_split(tmp_path):
    events, matches = [], []
    for i in range(40):
        battle = str(i)
        matches.append({"battle_id": battle, "participant_tags": {"team": ["A"], "opponent": ["B"]}})
        for seq, side, y in [(0, "team", 4000), (1, "opponent", 28000)]:
            row = {
                "battle_id": battle,
                "sequence": seq,
                "side": side,
                "x": 3500,
                "y": y,
                "seconds": 10,
                "card": "knight",
                "event_type": "card_play",
            }
            events.extend([row, row])
    for file, data in [("matches", matches), ("events", events)]:
        (tmp_path / file).write_text("\n".join(map(json.dumps, data)), encoding="utf-8")
    report = fit(tmp_path / "events", tmp_path / "matches", {"A"})
    assert report["training_players"] == 1
    assert report["training_plays"] + report["heldout_plays"] == 40
    assert report["training_battles"] + report["heldout_battles"] == 40
    assert report["heldout_nll"] < report["uniform_nll"]


def test_prior_is_in_policy_and_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from pyclashbot.learning.agent import Agent

    expert, baseline = Agent(), Agent(profile=None)
    state = np.zeros(FEATURE_COUNT, dtype=np.float32)
    state[-36] = 1  # First slot contains Archers.
    mask = action_mask([0])
    inputs = torch.from_numpy(state[None]), torch.from_numpy(mask[None])
    expert_probs = expert.network(*inputs)[0].probs
    blank_probs = baseline.network(*inputs)[0].probs
    assert not torch.allclose(expert_probs, blank_probs)
    assert not expert_probs[0, 1 + POSITIONS :].any()
    assert expert_probs.shape == (1, ACTION_COUNT)
    expert.save(tmp_path / "model.pt")
    restored = Agent.load(tmp_path / "model.pt")
    assert torch.equal(restored.network(*inputs)[0].probs, expert_probs)
    assert json.loads(DEFAULT_PROFILE.read_text())["pro_training_plays"]["surgical-goblin"] > 0


def test_training_updates_only_after_confirmed_result(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from pyclashbot.learning.session import BattleSession

    monkeypatch.setattr("pyclashbot.learning.session.STARTER", tmp_path / "empty.npz")
    session = BattleSession(tmp_path, train=True, archive=False)
    state = np.zeros(FEATURE_COUNT, dtype=np.float32)
    session.decide(state, action_mask([0]))
    assert session.finish(None)["status"] == "discarded"
    training = BattleSession(tmp_path, train=True, archive=False)
    assert training.agent.updates == 0
    training.decide(state, action_mask([0]))
    assert training.finish("win")["updates"] == 1
    assert training.finish("win")["status"] == "already_finished"
    assert BattleSession(tmp_path, train=False).agent.updates == 1


def test_mortar_spells_and_champion_actions():
    from pyclashbot.learning.observation import ABILITY_ACTION, CARD_KEYS, DECK, FRIENDLY_POSITIONS, card_key

    assert DECK == ("Archer", "SkeletonKing", "Knight", "Mortar", "Log", "Bats", "Rocket", "GoblinGang")
    assert [card_key(c) for c in ("evo_archers", "skeleton_king", "log", "goblin_gang")] == [
        CARD_KEYS[i] for i in (0, 1, 4, 7)
    ]
    mask = action_mask([0, 1], ["mortar", "rocket", "bats", "archers"], ability=True)
    assert not mask[1 + FRIENDLY_POSITIONS : 1 + POSITIONS].any()
    assert mask[1 + POSITIONS : 1 + 2 * POSITIONS].all() and mask[ABILITY_ACTION]
    target = position("team", 3500, 28000, spell=True)
    assert target is not None and target >= FRIENDLY_POSITIONS


def test_shipped_mortar_model_plays_without_game_or_existing_checkpoint(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("royalesim")
    pytest.importorskip("royalegym")
    from pyclashbot.learning.agent import Agent
    from pyclashbot.learning.session import STARTER
    from pyclashbot.learning.simulator import simulate

    assert Agent.from_snapshot(STARTER).battles > 0
    summary = simulate(tmp_path, 1, "strategic", 43210, evaluate=True, archers="evo", matchup="hog")
    assert summary["wins"] + summary["draws"] + summary["losses"] == 1
    assert summary["evo_deck_battles"] == 1
    assert summary["decisions"] > 0
    assert not (tmp_path / "latest.pt").exists()
