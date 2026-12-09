"""Rollout storage, generalized advantage estimation and reward scaling."""

from __future__ import annotations

import numpy as np


class RolloutBuffer:
    """``num_steps`` steps of ``num_envs`` games, time-major.

    ``dones[t]`` marks that observation ``t`` is the first of a new episode
    (the convention of ``src.vec_env``): the step before it ended an episode.
    """

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        state_shape: tuple[int, ...],
        feature_dim: int,
        aux_dim: int,
    ) -> None:
        t, n = num_steps, num_envs
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.states = np.zeros((t, n, *state_shape), dtype=np.uint8)
        self.features = np.zeros((t, n, feature_dim), dtype=np.float32)
        self.aux = np.zeros((t, n, aux_dim), dtype=np.float32)
        self.actions = np.zeros((t, n), dtype=np.int64)
        self.logprobs = np.zeros((t, n), dtype=np.float32)
        self.values = np.zeros((t, n), dtype=np.float32)
        self.rewards = np.zeros((t, n), dtype=np.float32)
        self.dones = np.zeros((t, n), dtype=np.float32)

    def add(
        self,
        t: int,
        *,
        state: np.ndarray,
        features: np.ndarray,
        aux: np.ndarray,
        done: np.ndarray,
        action: np.ndarray,
        logprob: np.ndarray,
        value: np.ndarray,
        reward: np.ndarray,
    ) -> None:
        self.states[t] = state
        self.features[t] = features
        self.aux[t] = aux
        self.dones[t] = done
        self.actions[t] = action
        self.logprobs[t] = logprob
        self.values[t] = value
        self.rewards[t] = reward


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: np.ndarray,
    last_done: np.ndarray,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Advantages and returns (Schulman et al. 2016), arrays ``(T, N)``.

    ``dones`` follows the ``RolloutBuffer`` convention; ``last_value`` and
    ``last_done`` belong to the observation after the last step.
    """
    num_steps = rewards.shape[0]
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_gae = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            next_nonterminal = 1.0 - last_done.astype(np.float32)
            next_value = last_value
        else:
            next_nonterminal = 1.0 - dones[t + 1]
            next_value = values[t + 1]
        delta = rewards[t] + gamma * next_value * next_nonterminal - values[t]
        last_gae = delta + gamma * lam * next_nonterminal * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values


class RunningMeanStd:
    """Streaming mean and variance (parallel algorithm of Chan et al.)."""

    def __init__(self) -> None:
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64)
        if values.size == 0:
            return
        batch_mean, batch_var, batch_count = values.mean(), values.var(), values.size
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean += delta * batch_count / total
        m2 = (
            self.var * self.count
            + batch_var * batch_count
            + delta**2 * self.count * batch_count / total
        )
        self.var = m2 / total
        self.count = total


class ReturnNormalizer:
    """Divides rewards by the running std of the discounted return.

    The same scaling as gym's ``NormalizeReward``: rewards keep their sign and
    zero, only their scale changes, so value targets stay near unit size
    whatever the reward weights are.
    """

    def __init__(self, num_envs: int, gamma: float, epsilon: float = 1e-8) -> None:
        self.gamma = gamma
        self.epsilon = epsilon
        self.returns = np.zeros(num_envs, dtype=np.float64)
        self.stats = RunningMeanStd()

    def __call__(self, rewards: np.ndarray, dones: np.ndarray) -> np.ndarray:
        """Scale one step of rewards; ``dones`` = that step ended an episode."""
        self.returns = self.returns * self.gamma + rewards
        self.stats.update(self.returns)
        self.returns[dones] = 0.0
        return (rewards / np.sqrt(self.stats.var + self.epsilon)).astype(np.float32)

    def state_dict(self) -> dict[str, float]:
        return {
            "mean": float(self.stats.mean),
            "var": float(self.stats.var),
            "count": float(self.stats.count),
        }

    def load_state_dict(self, state: dict[str, float]) -> None:
        self.stats.mean = state["mean"]
        self.stats.var = state["var"]
        self.stats.count = state["count"]
