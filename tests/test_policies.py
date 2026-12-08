"""Tests for inference-time policies and the scripted weapon choice."""

from __future__ import annotations

import numpy as np
import pytest

from src.actions import ACTION_NAMES
from src.agents.dqn import DQNAgent, DQNConfig
from src.agents.policies import (
    DEFAULT_SWITCH_COOLDOWN,
    NEXT_WEAPON,
    PREV_WEAPON,
    PolicyConfig,
    QPolicyAgent,
    WeaponRule,
    best_weapon,
    switch_direction,
    usable_weapons,
)

NUM_ACTIONS = len(ACTION_NAMES)


def make_info(selected: int = 2, **overrides: float) -> dict:
    info = {
        "health": 100.0,
        "armor": 0.0,
        "dead": 0.0,
        "selected_weapon": float(selected),
        "selected_weapon_ammo": 50.0,
        "ammo2": 50.0,
        "ammo3": 0.0,
        "ammo5": 0.0,
        "ammo6": 0.0,
        **{f"weapon{i}": 0.0 for i in range(1, 8)},
        "weapon1": 1.0,
        "weapon2": 1.0,
    }
    info.update(overrides)
    return info


def screens(n: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (240, 320, 3), dtype=np.uint8) for _ in range(n)]


# --- weapon choice ----------------------------------------------------------


def test_usable_weapons_needs_ownership_and_ammo():
    info = make_info(weapon3=1.0, weapon6=1.0, ammo3=0.0, ammo6=10.0)
    assert usable_weapons(info) == [1, 2, 6]


def test_bfg_needs_40_cells():
    assert 7 not in usable_weapons(make_info(weapon7=1.0, ammo6=39.0))
    assert 7 in usable_weapons(make_info(weapon7=1.0, ammo6=40.0))


def test_best_weapon_follows_priority():
    info = make_info(weapon3=1.0, ammo3=8.0, weapon4=1.0)
    assert best_weapon(info) == 4  # chaingun before shotgun (bullets left)
    assert best_weapon(info, priority=(3, 4)) == 3
    assert best_weapon(make_info(ammo2=0.0)) == 1


def test_switch_direction_takes_shorter_way_round():
    usable = [1, 2, 3, 4, 6]
    assert switch_direction(2, 4, usable) == NEXT_WEAPON
    assert switch_direction(1, 6, usable) == PREV_WEAPON
    assert switch_direction(6, 1, usable) == NEXT_WEAPON


def test_weapon_rule_presses_once_then_waits():
    rule = WeaponRule(cooldown=2)
    info = make_info(selected=2, weapon4=1.0)
    assert rule.override(info) == NEXT_WEAPON
    assert rule.override(info) is None
    assert rule.override(info) is None
    assert rule.override(info) == NEXT_WEAPON  # still not switched
    assert rule.override(make_info(selected=4, weapon4=1.0)) is None
    assert rule.switches == 2


def test_weapon_rule_idle_when_best_or_dead():
    rule = WeaponRule()
    assert rule.override(make_info(selected=2)) is None
    assert rule.override(make_info(selected=2, weapon4=1.0, health=0.0)) is None


# --- policy config ----------------------------------------------------------


def test_weapon_rule_masks_switch_actions():
    config = PolicyConfig(masked=("NOOP",), weapon_rule=True)
    assert set(config.masked_actions()) == {"NOOP", NEXT_WEAPON, PREV_WEAPON}


def test_slug():
    assert PolicyConfig().slug() == "eps0.05"
    config = PolicyConfig(
        epsilon=0.0, masked=("NOOP", NEXT_WEAPON, PREV_WEAPON), weapon_rule=False
    )
    assert config.slug(ensemble_size=2) == "eps0_mask-noop-weapon_ens2"
    assert PolicyConfig(epsilon=0.01, weapon_rule=True).slug() == "eps0.01_wrule"


# --- QPolicyAgent -----------------------------------------------------------


@pytest.fixture(scope="module")
def dqn() -> DQNAgent:
    return DQNAgent(NUM_ACTIONS, DQNConfig(hidden=32), device="cpu", seed=1)


def test_matches_dqn_agent_with_default_policy(dqn):
    dqn.epsilon = 0.3
    reference = DQNAgent(NUM_ACTIONS, DQNConfig(hidden=32), device="cpu", seed=7)
    reference.online.load_state_dict(dqn.online.state_dict())
    reference.epsilon = 0.3
    policy = QPolicyAgent([dqn], PolicyConfig(epsilon=0.3), seed=7)
    info = make_info()
    reference.reset()
    policy.reset()
    for obs in screens(30):
        assert policy.act(obs, info) == reference.act(obs, info)


def test_masked_actions_are_never_taken(dqn):
    masked = tuple(n for n in ACTION_NAMES if n not in ("ATTACK", "TURN_LEFT"))
    policy = QPolicyAgent([dqn], PolicyConfig(epsilon=0.5, masked=masked), seed=0)
    allowed = {ACTION_NAMES.index("ATTACK"), ACTION_NAMES.index("TURN_LEFT")}
    policy.reset()
    actions = {policy.act(obs, make_info()) for obs in screens(40)}
    assert actions <= allowed


def test_weapon_rule_overrides_network(dqn):
    policy = QPolicyAgent([dqn], PolicyConfig(epsilon=0.0, weapon_rule=True))
    policy.reset()
    obs = screens(1)[0]
    info = make_info(selected=2, weapon4=1.0)
    assert policy.act(obs, info) == ACTION_NAMES.index(NEXT_WEAPON)
    # during the cooldown the network acts and never picks a switch itself
    for _ in range(DEFAULT_SWITCH_COOLDOWN):
        assert ACTION_NAMES[policy.act(obs, info)] not in (NEXT_WEAPON, PREV_WEAPON)


def test_ensemble_averages_q_values(dqn):
    other = DQNAgent(NUM_ACTIONS, DQNConfig(hidden=32), device="cpu", seed=2)
    policy = QPolicyAgent([dqn, other], PolicyConfig(epsilon=0.0))
    state = np.zeros((12, 45, 60), dtype=np.uint8)
    info = make_info()
    expected = (
        dqn.q_values(state, dqn.features_of(info))
        + other.q_values(state, other.features_of(info))
    ) / 2
    np.testing.assert_allclose(policy.q_values(state, info), expected, rtol=1e-6)


def test_rejects_mismatched_action_space():
    small = DQNAgent(5, DQNConfig(hidden=32), device="cpu")
    with pytest.raises(ValueError):
        QPolicyAgent([small])
