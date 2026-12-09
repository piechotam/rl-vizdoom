"""Integration tests that run the real ViZDoom engine (headless)."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest
import vizdoom as vzd

from src.actions import ACTIONS
from src.agents import RandomAgent
from src.env import DoomEnv
from src.evaluation import evaluate, run_episode


@pytest.fixture(scope="module")
def env():
    env = DoomEnv(visible=False, frame_skip=4)
    yield env
    env.close()


def random_agent(env: DoomEnv, seed: int) -> RandomAgent:
    return RandomAgent(env.num_actions, seed=seed)


def test_reset_returns_screen(env):
    obs = env.reset()
    assert obs.ndim == 3
    assert obs.shape[2] == 3
    assert obs.dtype == np.uint8


def test_action_space(env):
    assert env.num_actions == len(ACTIONS) == 31
    assert not any(env.action_space[0])  # NOOP
    assert len({tuple(a) for a in env.action_space}) == env.num_actions
    buttons = [b.name for b in env.game.get_available_buttons()]
    for vector, action in zip(env.action_space, ACTIONS, strict=True):
        assert {buttons[i] for i, v in enumerate(vector) if v} == set(action)


def test_actions_with_attack(env):
    attack = env.actions_with(vzd.Button.ATTACK)
    assert len(attack) == 10
    assert all("ATTACK" in env.action_names[i] for i in attack)


def test_no_attack_agent_never_shoots(env):
    attack = env.actions_with(vzd.Button.ATTACK)
    agent = RandomAgent(env.num_actions, seed=0, excluded_actions=attack)
    actions = {agent.act(np.zeros(1), {}) for _ in range(5000)}
    assert actions.isdisjoint(attack)
    assert len(actions) == env.num_actions - len(attack)
    env.seed(0)
    m = run_episode(env, agent)
    assert m.shots_fired == 0
    assert m.hits == 0
    assert m.attributed_kills == 0


def test_skill_is_applied():
    env = DoomEnv(skill=1)
    try:
        assert env.game.get_doom_skill() == 1
        env.reset()
        assert env.get_info()["health"] > 0
    finally:
        env.close()


def test_info_contains_game_variables(env):
    env.reset()
    _, _, done, info = env.step(0)
    assert not done
    for key in (
        "killcount",
        "health",
        "armor",
        "dead",
        "episode_time",
        "hitcount",
        "damagecount",
        "ammo2",
    ):
        assert key in info
    assert info["health"] > 0


def test_episode_metrics_are_consistent(env):
    env.seed(0)
    m = run_episode(env, RandomAgent(env.num_actions, seed=0))
    assert m.died != m.timed_out
    assert 0 < m.survival_time <= env.episode_timeout
    assert m.kill_count >= 0
    assert m.shots_fired >= 0
    assert 0 <= m.action_entropy <= np.log2(env.num_actions) + 1e-9


def test_same_seed_is_reproducible(env):
    runs = [
        [asdict(m) for m in evaluate(env, random_agent, [0], 2, verbose=False).episodes]
        for _ in range(2)
    ]
    assert runs[0] == runs[1]


def test_different_seeds_differ(env):
    episodes = evaluate(env, random_agent, [0, 1], 1, verbose=False).episodes
    a, b = (asdict(m) | {"seed": 0} for m in episodes)
    assert a != b


def test_labels_add_enemy_flags():
    env = DoomEnv(visible=False, frame_skip=4, seed=2, labels=True)
    try:
        env.reset()
        seen = 0.0
        for _ in range(200):
            _, _, done, info = env.step(7)  # keep turning right
            assert info["enemy_visible"] in (0.0, 1.0)
            assert info["enemy_in_crosshair"] <= info["enemy_visible"]
            seen += info["enemy_visible"]
            if done:
                break
        assert seen > 0  # a full turn shows at least one monster
    finally:
        env.close()


def test_direct_weapon_action_space():
    from src.actions import DIRECT_WEAPON_ACTIONS

    env = DoomEnv(actions=DIRECT_WEAPON_ACTIONS)
    try:
        assert env.num_actions == 35
        assert env.action_names[-1] == "SELECT_WEAPON7"
        buttons = [b.name for b in env.game.get_available_buttons()]
        for vector, action in zip(env.action_space, DIRECT_WEAPON_ACTIONS, strict=True):
            assert {buttons[i] for i, v in enumerate(vector) if v} == set(action)
    finally:
        env.close()


def test_set_skill_applies_from_next_episode(env):
    env.set_skill(5)
    env.reset()
    assert env.game.get_doom_skill() == 5
    env.set_skill(3)
    env.reset()
    assert env.game.get_doom_skill() == 3
