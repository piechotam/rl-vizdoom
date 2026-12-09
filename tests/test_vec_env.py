"""Vector environment tests with the real engine (short episodes)."""

from __future__ import annotations

import numpy as np
import pytest

from src.agents.ppo import PPOAgent, PPOConfig
from src.game_state import AUX_KEYS, GAME_FEATURE_DIM
from src.ppo_training import summarize, vec_evaluate
from src.vec_env import EnvSpec, EnvWorker, SubprocVecEnv, SyncVecEnv, worker_seeds

SPEC = EnvSpec(labels=True)
SHORT_TIMEOUT = 40  # tics = 10 agent steps at frame skip 4


def shorten(venv: SyncVecEnv) -> None:
    for w in venv.workers:
        w.env.game.set_episode_timeout(SHORT_TIMEOUT)


@pytest.fixture
def venv():
    venv = SyncVecEnv(SPEC, worker_seeds(0, 2), skills=[3])
    shorten(venv)
    yield venv
    venv.close()


def test_reset_and_step_shapes(venv):
    obs = venv.reset()
    assert obs.state.shape == (2, 12, 45, 60)
    assert obs.state.dtype == np.uint8
    assert obs.features.shape == (2, GAME_FEATURE_DIM)
    assert obs.aux.shape == (2, len(AUX_KEYS))
    assert venv.num_actions == 35
    obs, rewards, dones, episodes = venv.step(np.zeros(2, dtype=int))
    assert obs.state.shape == (2, 12, 45, 60)
    assert rewards.shape == dones.shape == (2,)
    assert not dones.any()
    assert episodes == []


def test_auto_reset_reports_episode(venv):
    venv.reset()
    finished = []
    for _ in range(SHORT_TIMEOUT):
        _, _, dones, episodes = venv.step(np.zeros(2, dtype=int))
        finished += episodes
        if dones.all():
            break
    assert {e.env for e in finished} == {0, 1}
    for e in finished:
        assert e.timed_out and not e.died
        assert e.skill == 3
        assert e.survival_s == pytest.approx(SHORT_TIMEOUT / 35, abs=0.2)
    # the next step continues in the new episode
    _, _, dones, _ = venv.step(np.zeros(2, dtype=int))
    assert not dones.any()


def test_skills_are_drawn_per_episode():
    worker = EnvWorker(SPEC, seed=1, skills=[1])
    try:
        worker.reset()
        assert worker.skill == 1
        worker.set_skills([2, 5])
        seen = set()
        for _ in range(20):
            worker.reset()
            seen.add(worker.skill)
            assert worker.env.game.get_doom_skill() == worker.skill
        assert seen == {2, 5}
    finally:
        worker.close()


def test_same_seed_same_episode():
    a = EnvWorker(SPEC, seed=7, skills=[3])
    b = EnvWorker(SPEC, seed=7, skills=[3])
    try:
        obs_a, obs_b = a.reset(), b.reset()
        for action in [2, 2, 6, 1, 2, 7]:
            obs_a, reward_a, _, _ = a.step(action)
            obs_b, reward_b, _, _ = b.step(action)
            assert reward_a == reward_b
        np.testing.assert_array_equal(obs_a.state, obs_b.state)
    finally:
        a.close()
        b.close()


def test_subprocess_vec_env_matches_sync():
    seeds = worker_seeds(3, 2)
    actions = [np.array([2, 6]), np.array([1, 2]), np.array([7, 0])]
    sync = SyncVecEnv(SPEC, seeds, skills=[3])
    sub = SubprocVecEnv(SPEC, seeds, skills=[3])
    try:
        np.testing.assert_array_equal(sync.reset().state, sub.reset().state)
        for a in actions:
            obs_s, rew_s, done_s, _ = sync.step(a)
            obs_p, rew_p, done_p, _ = sub.step(a)
            np.testing.assert_array_equal(obs_s.state, obs_p.state)
            np.testing.assert_array_equal(rew_s, rew_p)
            np.testing.assert_array_equal(done_s, done_p)
        sub.set_skills([5])
        sub.seed([1, 2])
        assert sub.reset().state.shape == (2, 12, 45, 60)
    finally:
        sync.close()
        sub.close()


def test_vec_evaluate_splits_episodes_over_games():
    venv = SyncVecEnv(EnvSpec(labels=False), [0, 1], skills=[3])
    shorten(venv)
    agent = PPOAgent(35, PPOConfig(hidden=32, lstm_hidden=16), device="cpu")
    try:
        episodes = vec_evaluate(agent, venv, episodes=3, seed=50, skill=3)
        assert sorted(e.env for e in episodes) == [0, 0, 1]
        summary = summarize(episodes)
        assert summary["episodes"] == 3
        assert summary["timeout_rate"] == 1.0
    finally:
        venv.close()
