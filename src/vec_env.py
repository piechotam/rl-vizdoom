"""Many ViZDoom games stepped together, for on-policy training (PPO).

``EnvWorker`` wraps one ``DoomEnv`` with everything that happens per step:
preprocessing and frame stacking, game-state features, auxiliary targets,
reward shaping and auto-reset (with the ``doom_skill`` drawn per episode).
``SyncVecEnv`` runs workers in this process (tests, debugging);
``SubprocVecEnv`` runs each in its own process, which is where the speed-up
comes from: one ViZDoom game uses one CPU core.

Auto-reset follows the usual convention: when an episode ends, ``step``
returns ``done=True`` with the first observation of the next episode, and the
finished episode's statistics in ``episodes``.
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
from collections.abc import Sequence
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from typing import Any, NamedTuple

import numpy as np

from src.actions import ACTION_SETS
from src.env import DoomEnv
from src.game_state import AUX_KEYS, aux_targets, game_features
from src.metrics import TICS_PER_SECOND
from src.preprocessing import FrameStack, preprocess
from src.reward import RewardConfig, RewardShaper


@dataclass(frozen=True)
class EnvSpec:
    """Everything a worker needs to build its game (picklable)."""

    frame_skip: int = 4
    stack_size: int = 4
    labels: bool = True  # enemy flags for the auxiliary loss
    action_set: str = "direct"
    reward: RewardConfig = field(default_factory=RewardConfig)


class Obs(NamedTuple):
    """Observation of one game, or a batch (leading ``num_envs`` axis)."""

    state: np.ndarray  # uint8 (stack * 3, 45, 60)
    features: np.ndarray  # float32 (GAME_FEATURE_DIM,)
    aux: np.ndarray  # uint8 (len(AUX_KEYS),), zeros without labels


class EpisodeStats(NamedTuple):
    env: int
    skill: int
    game_reward: float
    shaped_reward: float
    kills: int
    attributed_kills: int
    survival_s: float
    died: bool
    timed_out: bool


class EnvWorker:
    """One game with preprocessing, reward shaping and auto-reset."""

    def __init__(
        self, spec: EnvSpec, seed: int, skills: Sequence[int], index: int = 0
    ) -> None:
        self.spec = spec
        self.index = index
        self.env = DoomEnv(
            frame_skip=spec.frame_skip,
            seed=seed,
            labels=spec.labels,
            actions=ACTION_SETS[spec.action_set],
        )
        self.rng = np.random.default_rng(seed)
        self.skills = list(skills)
        self.skill = self.skills[0]
        self.shaper = RewardShaper(spec.reward)
        self.stack = FrameStack(spec.stack_size)
        self._game_reward = self._shaped_reward = 0.0

    @property
    def num_actions(self) -> int:
        return self.env.num_actions

    def set_skills(self, skills: Sequence[int]) -> None:
        """Skills to draw from, uniformly, at every following reset."""
        self.skills = list(skills)

    def set_reward(self, config: RewardConfig) -> None:
        """New shaping weights; the running episode continues with them."""
        self.shaper.set_config(config)

    def seed(self, seed: int) -> None:
        """Reseed the game and the skill draw; call ``reset()`` afterwards."""
        self.env.seed(seed)
        self.rng = np.random.default_rng(seed)

    def _obs(self, frame: np.ndarray, info: dict, start: bool) -> Obs:
        small = preprocess(frame)
        state = self.stack.reset(small) if start else self.stack.push(small)
        aux = (
            aux_targets(info)
            if self.spec.labels
            else np.zeros(len(AUX_KEYS), dtype=np.uint8)
        )
        return Obs(state, game_features(info), aux)

    def reset(self) -> Obs:
        self.skill = int(self.rng.choice(self.skills))
        self.env.set_skill(self.skill)
        frame = self.env.reset()
        info = self.env.get_info()
        self.shaper.reset(info)
        self._game_reward = self._shaped_reward = 0.0
        return self._obs(frame, info, start=True)

    def step(self, action: int) -> tuple[Obs, float, bool, EpisodeStats | None]:
        """``(next obs, shaped reward, done, stats of the finished episode)``."""
        frame, game_reward, done, info = self.env.step(int(action))
        reward, _ = self.shaper.step(info, game_reward, done)
        self._game_reward += game_reward
        self._shaped_reward += reward
        if not done and frame is not None:
            return self._obs(frame, info, start=False), reward, False, None
        died = bool(info["dead"]) or info["health"] <= 0
        stats = EpisodeStats(
            env=self.index,
            skill=self.skill,
            game_reward=self._game_reward,
            shaped_reward=self._shaped_reward,
            kills=int(info["killcount"]),
            attributed_kills=self.shaper.attributed_kills,
            survival_s=info["episode_time"] / TICS_PER_SECOND,
            died=died,
            timed_out=not died and info["episode_time"] >= self.env.episode_timeout,
        )
        return self.reset(), reward, True, stats

    def close(self) -> None:
        self.env.close()


def _stack_obs(observations: Sequence[Obs]) -> Obs:
    return Obs(*(np.stack(parts) for parts in zip(*observations, strict=True)))


StepResult = tuple[Obs, np.ndarray, np.ndarray, list[EpisodeStats]]


def worker_seeds(seed: int, num_envs: int) -> list[int]:
    """Distinct engine seeds per game, away from the evaluation seeds."""
    return [100_000 + 1_000 * seed + i for i in range(num_envs)]


class SyncVecEnv:
    """All workers in this process, stepped one after another."""

    def __init__(
        self, spec: EnvSpec, seeds: Sequence[int], skills: Sequence[int]
    ) -> None:
        self.workers = [
            EnvWorker(spec, s, skills, index=i) for i, s in enumerate(seeds)
        ]

    @property
    def num_envs(self) -> int:
        return len(self.workers)

    @property
    def num_actions(self) -> int:
        return self.workers[0].num_actions

    def reset(self) -> Obs:
        return _stack_obs([w.reset() for w in self.workers])

    def step(self, actions: np.ndarray) -> StepResult:
        return _collect([w.step(a) for w, a in zip(self.workers, actions, strict=True)])

    def set_skills(self, skills: Sequence[int]) -> None:
        for w in self.workers:
            w.set_skills(skills)

    def set_reward(self, config: RewardConfig) -> None:
        for w in self.workers:
            w.set_reward(config)

    def seed(self, seeds: Sequence[int]) -> None:
        for w, s in zip(self.workers, seeds, strict=True):
            w.seed(s)

    def close(self) -> None:
        for w in self.workers:
            w.close()


def _collect(
    results: Sequence[tuple[Obs, float, bool, EpisodeStats | None]],
) -> StepResult:
    obs, rewards, dones, stats = zip(*results, strict=True)
    return (
        _stack_obs(obs),
        np.asarray(rewards, dtype=np.float32),
        np.asarray(dones, dtype=bool),
        [s for s in stats if s is not None],
    )


def _worker_main(
    conn: Connection, spec: EnvSpec, seed: int, skills: list[int], index: int
) -> None:
    worker = EnvWorker(spec, seed, skills, index=index)
    conn.send(worker.num_actions)
    try:
        while True:
            command, arg = conn.recv()
            if command == "step":
                conn.send(worker.step(arg))
            elif command == "reset":
                conn.send(worker.reset())
            elif command == "set_skills":
                worker.set_skills(arg)
            elif command == "set_reward":
                worker.set_reward(arg)
            elif command == "seed":
                worker.seed(arg)
            elif command == "close":
                break
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        worker.close()
        conn.close()


class SubprocVecEnv:
    """One process per game; ``step`` runs all games in parallel."""

    def __init__(
        self,
        spec: EnvSpec,
        seeds: Sequence[int],
        skills: Sequence[int],
        start_method: str = "spawn",
    ) -> None:
        ctx: Any = mp.get_context(start_method)
        self._conns: list[Connection] = []
        self._procs: list[Any] = []
        for i, seed in enumerate(seeds):
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_main,
                args=(child, spec, seed, list(skills), i),
                daemon=True,
            )
            proc.start()
            child.close()
            self._conns.append(parent)
            self._procs.append(proc)
        self._num_actions = [c.recv() for c in self._conns][0]
        self._closed = False

    @property
    def num_envs(self) -> int:
        return len(self._conns)

    @property
    def num_actions(self) -> int:
        return self._num_actions

    def _broadcast(self, command: str, arg: Any = None) -> None:
        for c in self._conns:
            c.send((command, arg))

    def reset(self) -> Obs:
        self._broadcast("reset")
        return _stack_obs([c.recv() for c in self._conns])

    def step(self, actions: np.ndarray) -> StepResult:
        for c, a in zip(self._conns, actions, strict=True):
            c.send(("step", int(a)))
        return _collect([c.recv() for c in self._conns])

    def set_skills(self, skills: Sequence[int]) -> None:
        self._broadcast("set_skills", list(skills))

    def set_reward(self, config: RewardConfig) -> None:
        self._broadcast("set_reward", config)

    def seed(self, seeds: Sequence[int]) -> None:
        for c, s in zip(self._conns, seeds, strict=True):
            c.send(("seed", s))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for c in self._conns:
            with contextlib.suppress(BrokenPipeError, OSError):
                c.send(("close", None))
        for p in self._procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()


VecEnv = SyncVecEnv | SubprocVecEnv


def make_vec_env(
    spec: EnvSpec,
    seeds: Sequence[int],
    skills: Sequence[int],
    subprocess: bool = True,
) -> VecEnv:
    if subprocess and len(seeds) > 1:
        return SubprocVecEnv(spec, seeds, skills)
    return SyncVecEnv(spec, seeds, skills)
