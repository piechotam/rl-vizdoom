"""PPO agent (Schulman et al. 2017) with an optional LSTM and auxiliary loss.

``step`` acts in a batch of games during training; ``act``/``reset``
implement the ``Agent`` protocol for one game (``src.evaluation``), with
their own frame stack and LSTM state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from src.actions import ACTION_SETS
from src.agents.dqn.agent import default_device
from src.agents.ppo.network import LSTMState, RecurrentActorCritic
from src.agents.ppo.rollout import RolloutBuffer
from src.game_state import AUX_KEYS, GAME_FEATURE_DIM, game_features
from src.preprocessing import FrameStack, preprocess


@dataclass
class PPOConfig:
    lr: float = 2.5e-4
    lr_end: float = 2.5e-5  # linear decay over training
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_steps: int = 128  # rollout length per game
    num_minibatches: int = 4  # split over games, so LSTM sequences stay whole
    update_epochs: int = 4
    clip_coef: float = 0.1
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.0  # stop the epoch loop above this KL (0 = never)
    norm_adv: bool = True
    norm_reward: bool = True  # divide rewards by the running return std
    stack_size: int = 4
    hidden: int = 512
    lstm: bool = True
    lstm_hidden: int = 256
    feature_dim: int = GAME_FEATURE_DIM
    aux_dim: int = len(AUX_KEYS)
    aux_weight: float = 0.5
    action_set: str = "direct"  # src.actions.ACTION_SETS
    deterministic: bool = False  # evaluation: argmax instead of sampling


class PPOAgent:
    def __init__(
        self,
        num_actions: int,
        config: PPOConfig | None = None,
        device: torch.device | str | None = None,
        seed: int = 0,
    ) -> None:
        self.num_actions = num_actions
        self.config = config or PPOConfig()
        self.device = torch.device(device) if device else default_device()
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        c = self.config
        self.model = RecurrentActorCritic(
            num_actions,
            stack_size=c.stack_size,
            hidden=c.hidden,
            feature_dim=c.feature_dim,
            aux_dim=c.aux_dim,
            lstm=c.lstm,
            lstm_hidden=c.lstm_hidden,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=c.lr, eps=1e-5)
        self.deterministic = c.deterministic
        self._stack = FrameStack(c.stack_size)
        self._state: LSTMState | None = None
        self._episode_started = False

    @property
    def actions(self) -> tuple[tuple[str, ...], ...]:
        return ACTION_SETS[self.config.action_set]

    # --- schedules --------------------------------------------------------

    def lr_at(self, progress: float) -> float:
        c = self.config
        return c.lr + min(1.0, max(0.0, progress)) * (c.lr_end - c.lr)

    def set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    # --- acting in a batch of games ---------------------------------------

    def initial_state(self, batch: int) -> LSTMState:
        return self.model.initial_state(batch, self.device)

    def _tensors(
        self, states: np.ndarray, features: np.ndarray, dones: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        x = torch.as_tensor(states, device=self.device)
        f = (
            torch.as_tensor(features, device=self.device)
            if self.config.feature_dim
            else None
        )
        d = torch.as_tensor(dones, device=self.device, dtype=torch.float32)
        return x, f, d

    @torch.no_grad()
    def step(
        self,
        states: np.ndarray,
        features: np.ndarray,
        lstm_state: LSTMState,
        dones: np.ndarray,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, LSTMState]:
        """Actions, their log-probabilities, values and the next LSTM state."""
        x, f, d = self._tensors(states, features, dones)
        logits, values, _, lstm_state = self.model(x, f, lstm_state, d)
        dist = Categorical(logits=logits)
        actions = logits.argmax(dim=-1) if deterministic else dist.sample()
        return (
            actions.cpu().numpy(),
            dist.log_prob(actions).cpu().numpy(),
            values.cpu().numpy(),
            lstm_state,
        )

    @torch.no_grad()
    def value(
        self,
        states: np.ndarray,
        features: np.ndarray,
        lstm_state: LSTMState,
        dones: np.ndarray,
    ) -> np.ndarray:
        x, f, d = self._tensors(states, features, dones)
        return self.model(x, f, lstm_state, d)[1].cpu().numpy()

    # --- acting in one game (Agent protocol) ------------------------------

    def reset(self) -> None:
        self._episode_started = False
        self._state = None

    def act(self, observation: np.ndarray, info: dict) -> int:
        frame = preprocess(observation)
        if self._episode_started:
            state = self._stack.push(frame)
        else:
            state = self._stack.reset(frame)
            self._episode_started = True
        if self._state is None:
            self._state = self.initial_state(1)
        with torch.no_grad():
            x, f, d = self._tensors(state[None], game_features(info)[None], np.zeros(1))
            logits, _, _, self._state = self.model(x, f, self._state, d)
        if self.deterministic:
            return int(logits.argmax(dim=-1).item())
        probs = torch.softmax(logits[0].cpu().double(), dim=-1).numpy()
        cdf = np.cumsum(probs)
        index = np.searchsorted(cdf, self.rng.random() * cdf[-1], side="right")
        return int(min(index, self.num_actions - 1))

    # --- learning ---------------------------------------------------------

    def update(
        self,
        buffer: RolloutBuffer,
        advantages: np.ndarray,
        returns: np.ndarray,
        initial_state: LSTMState,
    ) -> dict[str, float]:
        """PPO epochs over the rollout; minibatches are subsets of games."""
        c = self.config
        dev = self.device
        t, n = buffer.num_steps, buffer.num_envs
        if n % c.num_minibatches:
            raise ValueError("num_envs must be divisible by num_minibatches")
        envs_per_batch = n // c.num_minibatches

        def flat(array: np.ndarray, envs: np.ndarray) -> torch.Tensor:
            part = array[:, envs]
            return torch.as_tensor(
                part.reshape(t * len(envs), *part.shape[2:]), device=dev
            )

        stats: dict[str, list[float]] = {}
        stop = False
        for _ in range(c.update_epochs):
            order = self.rng.permutation(n)
            for start in range(0, n, envs_per_batch):
                envs = np.sort(order[start : start + envs_per_batch])
                state = (
                    initial_state[0][:, envs].contiguous(),
                    initial_state[1][:, envs].contiguous(),
                )
                logits, values, aux_logits, _ = self.model(
                    flat(buffer.states, envs),
                    flat(buffer.features, envs) if c.feature_dim else None,
                    state,
                    flat(buffer.dones, envs),
                )
                dist = Categorical(logits=logits)
                actions = flat(buffer.actions, envs)
                new_logprob = dist.log_prob(actions)
                entropy = dist.entropy().mean()
                old_logprob = flat(buffer.logprobs, envs)
                log_ratio = new_logprob - old_logprob
                ratio = log_ratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > c.clip_coef).float().mean()

                adv = flat(advantages, envs)
                if c.norm_adv:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                pg_loss = torch.max(
                    -adv * ratio,
                    -adv * ratio.clamp(1 - c.clip_coef, 1 + c.clip_coef),
                ).mean()

                ret = flat(returns, envs)
                if c.clip_vloss:
                    old_values = flat(buffer.values, envs)
                    clipped = old_values + (values - old_values).clamp(
                        -c.clip_coef, c.clip_coef
                    )
                    v_loss = (
                        0.5
                        * torch.max((values - ret) ** 2, (clipped - ret) ** 2).mean()
                    )
                else:
                    v_loss = 0.5 * ((values - ret) ** 2).mean()

                loss = pg_loss - c.ent_coef * entropy + c.vf_coef * v_loss
                batch_stats = {
                    "pg_loss": pg_loss.item(),
                    "v_loss": v_loss.item(),
                    "entropy": entropy.item(),
                    "approx_kl": approx_kl.item(),
                    "clip_frac": clip_frac.item(),
                }
                if aux_logits is not None:
                    aux_targets = flat(buffer.aux, envs)
                    aux_loss = F.binary_cross_entropy_with_logits(
                        aux_logits, aux_targets
                    )
                    loss = loss + c.aux_weight * aux_loss
                    batch_stats["aux_loss"] = aux_loss.item()

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), c.max_grad_norm
                )
                self.optimizer.step()
                batch_stats["grad_norm"] = float(grad_norm.item())
                for key, value in batch_stats.items():
                    stats.setdefault(key, []).append(value)
                if c.target_kl > 0 and approx_kl.item() > c.target_kl:
                    stop = True
                    break
            if stop:
                break

        y_pred, y_true = buffer.values.ravel(), returns.ravel()
        var_y = float(np.var(y_true))
        explained = float("nan") if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
        return {
            **{key: float(np.mean(values)) for key, values in stats.items()},
            "explained_variance": float(explained),
        }

    # --- persistence ------------------------------------------------------

    def save(self, path: str | Path, optimizer: bool = False, **metadata: Any) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data: dict[str, Any] = {
            "algo": "ppo",
            "model": self.model.state_dict(),
            "num_actions": self.num_actions,
            "config": asdict(self.config),
            "metadata": metadata,
        }
        if optimizer:
            data["optimizer"] = self.optimizer.state_dict()
        # write then rename, so readers (PBT members) never see half a file
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(data, tmp)
        tmp.replace(path)

    def load_weights(self, path: str | Path, optimizer: bool = False) -> dict:
        """Load weights (and optimizer state) into this agent; returns the
        checkpoint's metadata."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["model"])
        if optimizer and "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        return checkpoint.get("metadata", {})

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device | str | None = None,
        seed: int = 0,
    ) -> PPOAgent:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        agent = cls(
            checkpoint["num_actions"],
            PPOConfig(**checkpoint["config"]),
            device=device,
            seed=seed,
        )
        agent.model.load_state_dict(checkpoint["model"])
        return agent


def is_ppo_checkpoint(path: str | Path) -> bool:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint.get("algo") == "ppo"
