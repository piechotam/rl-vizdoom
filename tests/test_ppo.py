"""Tests for the PPO network, GAE, reward scaling and agent (no game engine)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.agents.dqn import DQNAgent, DQNConfig
from src.agents.ppo import (
    PPOAgent,
    PPOConfig,
    RecurrentActorCritic,
    ReturnNormalizer,
    RolloutBuffer,
    RunningMeanStd,
    compute_gae,
    is_ppo_checkpoint,
    load_dqn_weights,
)
from src.game_state import GAME_FEATURE_DIM

SMALL = PPOConfig(hidden=32, lstm_hidden=16, num_steps=6, num_minibatches=2)
STATE_SHAPE = (12, 45, 60)


def rand_states(*shape: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(*shape, *STATE_SHAPE), dtype=np.uint8)


def rand_features(*shape: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((*shape, GAME_FEATURE_DIM), dtype=np.float32)


# --- GAE and reward scaling ----------------------------------------------


def test_gae_without_episode_ends_matches_definition():
    gamma, lam = 0.9, 0.8
    rewards = np.array([[1.0], [0.0], [2.0]], dtype=np.float32)
    values = np.array([[0.5], [1.0], [0.2]], dtype=np.float32)
    dones = np.zeros((3, 1), dtype=np.float32)
    last_value = np.array([0.7], dtype=np.float32)
    adv, ret = compute_gae(
        rewards, values, dones, last_value, np.array([False]), gamma, lam
    )
    next_values = np.array([1.0, 0.2, 0.7])
    deltas = rewards[:, 0] + gamma * next_values - values[:, 0]
    expected = np.zeros(3)
    running = 0.0
    for t in reversed(range(3)):
        running = deltas[t] + gamma * lam * running
        expected[t] = running
    np.testing.assert_allclose(adv[:, 0], expected, rtol=1e-6)
    np.testing.assert_allclose(ret, adv + values, rtol=1e-6)


def test_gae_does_not_bootstrap_across_episodes():
    rewards = np.array([[1.0], [5.0]], dtype=np.float32)
    values = np.array([[0.0], [0.0]], dtype=np.float32)
    # observation 1 starts a new episode, so step 0 was terminal
    dones = np.array([[0.0], [1.0]], dtype=np.float32)
    adv, _ = compute_gae(
        rewards, values, dones, np.array([100.0]), np.array([True]), 0.99, 0.95
    )
    assert adv[0, 0] == pytest.approx(1.0)
    assert adv[1, 0] == pytest.approx(5.0)


def test_running_mean_std_matches_numpy():
    rng = np.random.default_rng(0)
    data = rng.normal(3.0, 2.0, size=1000)
    stats = RunningMeanStd()
    for chunk in np.split(data, 10):
        stats.update(chunk)
    assert stats.mean == pytest.approx(data.mean(), rel=1e-3)
    assert stats.var == pytest.approx(data.var(), rel=1e-3)


def test_return_normalizer_keeps_sign_and_resets_on_done():
    norm = ReturnNormalizer(num_envs=2, gamma=0.9)
    scaled = np.zeros(2)
    for _ in range(50):
        scaled = norm(np.array([10.0, -10.0]), np.array([False, False]))
    assert scaled[0] > 0 > scaled[1]
    assert abs(scaled[0]) < 10.0
    norm(np.array([1.0, 1.0]), np.array([True, False]))
    assert norm.returns[0] == 0.0
    assert norm.returns[1] != 0.0
    state = norm.state_dict()
    other = ReturnNormalizer(2, 0.9)
    other.load_state_dict(state)
    assert other.stats.var == pytest.approx(norm.stats.var)


# --- network ---------------------------------------------------------------


def make_net(lstm: bool = True) -> RecurrentActorCritic:
    torch.manual_seed(0)
    return RecurrentActorCritic(
        35,
        hidden=32,
        feature_dim=GAME_FEATURE_DIM,
        aux_dim=2,
        lstm=lstm,
        lstm_hidden=16,
    )


def test_forward_shapes():
    net = make_net()
    t, b = 3, 2
    x = torch.as_tensor(rand_states(t * b))
    f = torch.as_tensor(rand_features(t * b))
    logits, values, aux, (h, c) = net(
        x, f, net.initial_state(b, "cpu"), torch.zeros(t * b)
    )
    assert logits.shape == (t * b, 35)
    assert values.shape == (t * b,)
    assert aux is not None and aux.shape == (t * b, 2)
    assert h.shape == c.shape == (1, b, 16)


def test_sequence_equals_step_by_step():
    """The update replays whole sequences; acting goes one step at a time."""
    net = make_net()
    t, b = 4, 2
    x = torch.as_tensor(rand_states(t, b).reshape(t * b, *STATE_SHAPE))
    f = torch.as_tensor(rand_features(t, b).reshape(t * b, -1))
    done = torch.tensor([1, 1, 0, 0, 0, 1, 0, 0], dtype=torch.float32)
    with torch.no_grad():
        seq_logits, _, _, seq_state = net(x, f, net.initial_state(b, "cpu"), done)
        state = net.initial_state(b, "cpu")
        step_logits = []
        for i in range(t):
            sl = slice(i * b, (i + 1) * b)
            logits, _, _, state = net(x[sl], f[sl], state, done[sl])
            step_logits.append(logits)
    torch.testing.assert_close(seq_logits, torch.cat(step_logits))
    torch.testing.assert_close(seq_state[0], state[0])


def test_done_resets_lstm_state():
    net = make_net()
    x = torch.as_tensor(rand_states(1))
    f = torch.as_tensor(rand_features(1))
    with torch.no_grad():
        fresh, _, _, _ = net(x, f, net.initial_state(1, "cpu"), torch.ones(1))
        busy = (torch.randn(1, 1, 16), torch.randn(1, 1, 16))
        reset, _, _, _ = net(x, f, busy, torch.ones(1))
        kept, _, _, _ = net(x, f, busy, torch.zeros(1))
    torch.testing.assert_close(fresh, reset)
    assert not torch.allclose(fresh, kept)


def test_feedforward_network_ignores_state():
    net = make_net(lstm=False)
    x = torch.as_tensor(rand_states(2))
    f = torch.as_tensor(rand_features(2))
    logits, values, _, _ = net(x, f, net.initial_state(2, "cpu"), torch.zeros(2))
    assert logits.shape == (2, 35)
    assert values.shape == (2,)


def test_load_dqn_weights_copies_shared_parts(tmp_path):
    dqn = DQNAgent(31, DQNConfig(hidden=16), device="cpu")
    path = tmp_path / "dqn.pt"
    dqn.save(path)
    net = make_net()
    copied = load_dqn_weights(net, path)
    assert "encoder.0.weight" in copied
    assert "features.0.weight" in copied
    assert "aux.2.weight" in copied
    assert not any(name.startswith(("policy", "value", "body")) for name in copied)
    torch.testing.assert_close(
        net.state_dict()["encoder.0.weight"],
        dqn.online.state_dict()["encoder.0.weight"],
    )


# --- agent -----------------------------------------------------------------


def filled_buffer(agent: PPOAgent, n: int = 4) -> tuple[RolloutBuffer, tuple]:
    t = agent.config.num_steps
    buffer = RolloutBuffer(t, n, STATE_SHAPE, GAME_FEATURE_DIM, 2)
    state = agent.initial_state(n)
    initial = state
    dones = np.ones(n, dtype=bool)
    rng = np.random.default_rng(0)
    for i in range(t):
        states, features = rand_states(n, seed=i), rand_features(n, seed=i)
        actions, logprobs, values, state = agent.step(states, features, state, dones)
        buffer.add(
            i,
            state=states,
            features=features,
            aux=rng.integers(0, 2, size=(n, 2)),
            done=dones,
            action=actions,
            logprob=logprobs,
            value=values,
            reward=rng.normal(size=n).astype(np.float32),
        )
        dones = rng.random(n) < 0.2
    return buffer, initial


def test_step_returns_valid_actions():
    agent = PPOAgent(35, SMALL, device="cpu")
    actions, logprobs, values, _ = agent.step(
        rand_states(3), rand_features(3), agent.initial_state(3), np.ones(3, bool)
    )
    assert actions.shape == logprobs.shape == values.shape == (3,)
    assert ((actions >= 0) & (actions < 35)).all()
    assert (logprobs <= 0).all()


def test_update_changes_weights_and_reports_stats():
    agent = PPOAgent(35, SMALL, device="cpu")
    buffer, initial = filled_buffer(agent)
    adv, ret = compute_gae(
        buffer.rewards,
        buffer.values,
        buffer.dones,
        np.zeros(4, dtype=np.float32),
        np.zeros(4, dtype=bool),
        0.99,
        0.95,
    )
    before = [p.detach().clone() for p in agent.model.parameters()]
    stats = agent.update(buffer, adv, ret, initial)
    for key in ("pg_loss", "v_loss", "entropy", "approx_kl", "aux_loss"):
        assert np.isfinite(stats[key])
    assert stats["entropy"] == pytest.approx(np.log(35), rel=0.05)
    changed = [
        not torch.equal(a, b)
        for a, b in zip(before, agent.model.parameters(), strict=True)
    ]
    assert all(changed)


def test_update_needs_divisible_minibatches():
    agent = PPOAgent(35, SMALL, device="cpu")
    buffer, initial = filled_buffer(agent, n=3)
    zeros = np.zeros((SMALL.num_steps, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="divisible"):
        agent.update(buffer, zeros, zeros, initial)


def test_first_update_keeps_policy_close_to_old_one():
    agent = PPOAgent(35, SMALL, device="cpu")
    buffer, initial = filled_buffer(agent)
    adv = np.random.default_rng(1).normal(size=(SMALL.num_steps, 4)).astype(np.float32)
    stats = agent.update(buffer, adv, adv + buffer.values, initial)
    assert stats["approx_kl"] < 0.1


def test_act_protocol_and_reset():
    agent = PPOAgent(35, SMALL, device="cpu", seed=3)
    frame = np.random.default_rng(0).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    info = {
        "health": 100.0,
        "armor": 0.0,
        "selected_weapon": 2.0,
        "selected_weapon_ammo": 50.0,
        "ammo2": 50.0,
        "ammo3": 0.0,
        "ammo5": 0.0,
        "ammo6": 0.0,
    }
    agent.reset()
    first = [agent.act(frame, info) for _ in range(5)]
    assert all(0 <= a < 35 for a in first)
    again = PPOAgent(35, SMALL, device="cpu", seed=3)
    again.reset()
    assert [again.act(frame, info) for _ in range(5)] == first
    agent.deterministic = True
    agent.reset()
    greedy = [agent.act(frame, info) for _ in range(3)]
    agent.reset()
    assert [agent.act(frame, info) for _ in range(3)] == greedy


def test_save_and_load_roundtrip(tmp_path):
    agent = PPOAgent(35, SMALL, device="cpu")
    path = tmp_path / "ppo.pt"
    agent.save(path, optimizer=True, frames=123)
    assert is_ppo_checkpoint(path)
    loaded = PPOAgent.load(path, device="cpu")
    assert loaded.config == agent.config
    for a, b in zip(
        agent.model.state_dict().values(),
        loaded.model.state_dict().values(),
        strict=True,
    ):
        torch.testing.assert_close(a, b)
    other = PPOAgent(35, SMALL, device="cpu", seed=9)
    meta = other.load_weights(path, optimizer=True)
    assert meta == {"frames": 123}
    assert not list(tmp_path.glob("*.tmp"))


def test_dqn_checkpoint_is_not_ppo(tmp_path):
    path = tmp_path / "dqn.pt"
    DQNAgent(31, DQNConfig(hidden=16), device="cpu").save(path)
    assert not is_ppo_checkpoint(path)


def test_lr_schedule():
    agent = PPOAgent(35, PPOConfig(lr=1e-3, lr_end=1e-4), device="cpu")
    assert agent.lr_at(0.0) == pytest.approx(1e-3)
    assert agent.lr_at(1.0) == pytest.approx(1e-4)
    assert agent.lr_at(2.0) == pytest.approx(1e-4)
