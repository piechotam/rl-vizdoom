"""PPO training on many games at once, with a skill curriculum and PBT.

Evaluation also runs on a vector of games (``vec_evaluate``), so it costs
seconds instead of minutes. Checkpointing follows ``src.training``: periodic
evaluation on ``EVAL_SEED`` keeps ``best.pt`` and the top-k candidates; at the
end the candidates and ``last.pt`` are validated on ``VALIDATION_SEED`` and
the winner is copied to ``selected.pt``.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.tensorboard.writer import SummaryWriter

from src.agents.ppo import (
    PPOAgent,
    PPOConfig,
    ReturnNormalizer,
    RolloutBuffer,
    compute_gae,
    load_dqn_weights,
)
from src.curriculum import Curriculum
from src.pbt import PBTConfig, Population, hyperparameters, initial_config
from src.reward import RewardConfig
from src.training import EVAL_SEED, VALIDATION_SEED, CsvLog, TopK, eval_score
from src.vec_env import EnvSpec, EpisodeStats, VecEnv, make_vec_env, worker_seeds


@dataclass
class PPOTrainConfig:
    output_dir: Path
    tensorboard_dir: Path
    frame_skip: int = 4
    total_frames: int = 50_000_000
    seed: int = 0
    num_envs: int = 16
    subprocess: bool = True  # one process per game (False: all in this one)
    device: str | None = None
    # skill stages, e.g. "1/3/3,4,5" (src.curriculum); "3" = fixed skill 3
    curriculum: str = "3"
    promote_at: str = ""  # mean attributed kills per transition, e.g. "15/12"
    promote_window: int = 100  # episodes averaged for promotion
    eval_skills: str = "3,5"
    eval_every_frames: int = 2_000_000
    eval_episodes: int = 16  # per evaluation skill
    eval_envs: int = 8
    deterministic_eval: bool = False
    select_top_k: int = 3
    select_episodes: int = 48  # per evaluation skill (0 = skip selection)
    init_from_dqn: Path | None = None  # copy encoder/features/aux of a DQN
    checkpoint: Path | None = None  # PPO weights to continue from
    ppo: PPOConfig = field(default_factory=PPOConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    pbt: PBTConfig = field(default_factory=PBTConfig)

    @property
    def eval_skill_list(self) -> list[int]:
        return [int(s) for s in self.eval_skills.split(",") if s.strip()]


def summarize(episodes: list[EpisodeStats]) -> dict[str, float]:
    def mean(values: list[float]) -> float:
        return float(np.mean(values)) if values else 0.0

    return {
        "kills": mean([e.kills for e in episodes]),
        "attributed_kills": mean([e.attributed_kills for e in episodes]),
        "survival_s": mean([e.survival_s for e in episodes]),
        "game_reward": mean([e.game_reward for e in episodes]),
        "timeout_rate": mean([float(e.timed_out) for e in episodes]),
        "episodes": float(len(episodes)),
    }


def vec_evaluate(
    agent: PPOAgent,
    venv: VecEnv,
    episodes: int,
    seed: int,
    skill: int,
    deterministic: bool = False,
) -> list[EpisodeStats]:
    """``episodes`` episodes split over the games of ``venv``.

    Game ``i`` is seeded with ``seed + i``, so the same call replays the same
    engine episodes.
    """
    n = venv.num_envs
    quota = np.array([episodes // n + (i < episodes % n) for i in range(n)])
    venv.seed([seed + i for i in range(n)])
    venv.set_skills([skill])
    obs = venv.reset()
    state = agent.initial_state(n)
    dones = np.ones(n, dtype=bool)
    counts = np.zeros(n, dtype=int)
    results: list[EpisodeStats] = []
    while (counts < quota).any():
        actions, _, _, state = agent.step(
            obs.state, obs.features, state, dones, deterministic=deterministic
        )
        obs, _, dones, finished = venv.step(actions)
        for stats in finished:
            if counts[stats.env] < quota[stats.env]:
                results.append(stats)
                counts[stats.env] += 1
    return results


def evaluate_skills(
    agent: PPOAgent,
    venv: VecEnv,
    skills: list[int],
    episodes: int,
    seed: int,
    deterministic: bool,
) -> dict[str, float]:
    """Per-skill metrics (``s3/kills``, ...) and their mean over skills."""
    out: dict[str, float] = {}
    per_skill = []
    for skill in skills:
        result = summarize(
            vec_evaluate(agent, venv, episodes, seed, skill, deterministic)
        )
        per_skill.append(result)
        out |= {f"s{skill}/{k}": v for k, v in result.items()}
    for key in per_skill[0]:
        out[key] = float(np.mean([r[key] for r in per_skill]))
    return out


def _config_json(cfg: PPOTrainConfig) -> dict[str, Any]:
    def convert(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        return value

    return convert(asdict(cfg))


def _episode_row(
    stats: EpisodeStats, frames: int, stage: int
) -> dict[str, float | int]:
    return {
        "frames": frames,
        "stage": stage,
        **stats._asdict(),
        "died": int(stats.died),
        "timed_out": int(stats.timed_out),
    }


def select_ppo_checkpoint(
    cfg: PPOTrainConfig, candidates: list[Path], venv: VecEnv
) -> Path | None:
    if cfg.select_episodes <= 0 or not candidates:
        return None
    results = []
    for path in candidates:
        agent = PPOAgent.load(path, device=cfg.device, seed=VALIDATION_SEED)
        result = evaluate_skills(
            agent,
            venv,
            cfg.eval_skill_list,
            cfg.select_episodes,
            VALIDATION_SEED,
            cfg.deterministic_eval,
        )
        results.append({"checkpoint": str(path), **result})
        print(
            f"[select] {path.name}: attributed kills "
            f"{result['attributed_kills']:.2f}, survival "
            f"{result['survival_s']:.1f}s, timeout {result['timeout_rate']:.2f}"
        )
    best = max(results, key=eval_score)
    selected = cfg.output_dir / "selected.pt"
    shutil.copyfile(best["checkpoint"], selected)
    with open(cfg.output_dir / "selection.json", "w") as f:
        json.dump(
            {
                "validation_seed": VALIDATION_SEED,
                "episodes_per_skill": cfg.select_episodes,
                "skills": cfg.eval_skill_list,
                "selected": best["checkpoint"],
                "candidates": results,
            },
            f,
            indent=2,
        )
    print(f"[select] -> {selected} (from {Path(best['checkpoint']).name})")
    return selected


def train_ppo(cfg: PPOTrainConfig) -> Path:
    """Train a PPO agent; returns the path of the best checkpoint."""
    population = None
    if cfg.pbt.directory is not None:
        population = Population(cfg.pbt, seed=cfg.seed)
        cfg = initial_config(cfg, cfg.pbt, population.rng)
    pbt_keys = cfg.pbt.key_list
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.output_dir / "config.json", "w") as f:
        json.dump(_config_json(cfg), f, indent=2)

    c = cfg.ppo
    curriculum = Curriculum.from_text(
        cfg.curriculum, cfg.promote_at, cfg.promote_window
    )
    spec = EnvSpec(
        frame_skip=cfg.frame_skip,
        stack_size=c.stack_size,
        labels=c.aux_dim > 0,
        action_set=c.action_set,
        reward=cfg.reward,
    )
    eval_spec = EnvSpec(
        frame_skip=cfg.frame_skip,
        stack_size=c.stack_size,
        labels=False,
        action_set=c.action_set,
    )
    venv = make_vec_env(
        spec, worker_seeds(cfg.seed, cfg.num_envs), curriculum.skills, cfg.subprocess
    )
    eval_venv = make_vec_env(
        eval_spec,
        [EVAL_SEED + i for i in range(cfg.eval_envs)],
        cfg.eval_skill_list,
        cfg.subprocess,
    )
    agent = PPOAgent(venv.num_actions, c, device=cfg.device, seed=cfg.seed)
    if cfg.checkpoint is not None:
        agent.load_weights(cfg.checkpoint)
        print(f"Loaded PPO weights from {cfg.checkpoint}")
    elif cfg.init_from_dqn is not None:
        copied = load_dqn_weights(agent.model, cfg.init_from_dqn)
        print(f"Initialized {len(copied)} tensors from DQN {cfg.init_from_dqn}")

    n, t_steps = cfg.num_envs, c.num_steps
    obs = venv.reset()
    buffer = RolloutBuffer(
        t_steps, n, obs.state.shape[1:], obs.features.shape[1], obs.aux.shape[1]
    )
    normalizer = ReturnNormalizer(n, c.gamma) if c.norm_reward else None
    frames_per_update = t_steps * n * cfg.frame_skip
    num_updates = max(1, cfg.total_frames // frames_per_update)

    writer = SummaryWriter(str(cfg.tensorboard_dir))
    episode_log = CsvLog(cfg.output_dir / "train_episodes.csv")
    eval_log = CsvLog(cfg.output_dir / "eval.csv")
    update_log = CsvLog(cfg.output_dir / "updates.csv")
    event_log = CsvLog(cfg.output_dir / "events.csv")
    best_path = cfg.output_dir / "best.pt"
    best_score = (-np.inf, -np.inf)
    top_k = TopK(cfg.output_dir / "candidates", cfg.select_top_k)
    last_eval: dict[str, float] = {}

    print(
        f"Training PPO: {num_updates} updates x {frames_per_update} frames "
        f"({n} games x {t_steps} steps x frame skip {cfg.frame_skip}), "
        f"lstm={c.lstm}, actions={c.action_set} ({venv.num_actions}), "
        f"curriculum={cfg.curriculum}, seed={cfg.seed}, device={agent.device}"
    )

    def evaluate_and_checkpoint(update: int, frames: int) -> None:
        nonlocal best_score, last_eval
        t0 = time.time()
        result = evaluate_skills(
            agent,
            eval_venv,
            cfg.eval_skill_list,
            cfg.eval_episodes,
            EVAL_SEED,
            cfg.deterministic_eval,
        )
        last_eval = result
        eval_log.write({"update": update, "frames": frames, **result})
        for key, value in result.items():
            writer.add_scalar(f"eval/{key}", value, frames)
        score = eval_score(result)
        meta = {"update": update, "frames": frames, "eval": result}
        if score > best_score:
            best_score = score
            agent.save(best_path, **meta)
        if update > 0:
            top_k.offer(score, agent, step=update, **{"frames": frames, "eval": result})
        per_skill = ", ".join(
            f"s{s} {result[f's{s}/attributed_kills']:.1f}/"
            f"{result[f's{s}/timeout_rate']:.2f}"
            for s in cfg.eval_skill_list
        )
        print(
            f"[eval {frames:>10d} frames] attributed kills / timeout: {per_skill} "
            f"({time.time() - t0:.0f}s)"
        )

    def pbt_step(frames: int) -> None:
        nonlocal cfg
        assert population is not None
        if not last_eval:
            return
        hparams = hyperparameters(cfg, pbt_keys)
        agent.save(population.checkpoint_path, optimizer=True, frames=frames)
        population.report(eval_score(last_eval), frames, hparams)
        parent = population.choose_parent(frames)
        if parent is None:
            event_log.write({"frames": frames, "event": "pbt_keep", **hparams})
            return
        agent.load_weights(parent["checkpoint"], optimizer=True)
        cfg = population.exploit_and_explore(cfg, parent)
        agent.config = cfg.ppo
        venv.set_reward(cfg.reward)
        new = hyperparameters(cfg, pbt_keys)
        event_log.write(
            {
                "frames": frames,
                "event": f"pbt_copy_member{parent['member']}",
                **new,
            }
        )
        print(f"[pbt] copied member {parent['member']}; now {new}")

    evaluate_and_checkpoint(0, 0)
    next_eval = cfg.eval_every_frames
    next_pbt = cfg.pbt.interval_frames
    dones = np.ones(n, dtype=bool)
    lstm_state = agent.initial_state(n)
    t_start = time.time()
    update = frames = 0
    recent: list[EpisodeStats] = []
    trained = False

    try:
        for update in range(1, num_updates + 1):
            t_update = time.time()
            agent.set_lr(agent.lr_at((update - 1) / num_updates))
            initial_state = (lstm_state[0].clone(), lstm_state[1].clone())
            for t in range(t_steps):
                actions, logprobs, values, lstm_state = agent.step(
                    obs.state, obs.features, lstm_state, dones
                )
                next_obs, rewards, next_dones, finished = venv.step(actions)
                scaled = (
                    normalizer(rewards, next_dones)
                    if normalizer is not None
                    else rewards
                )
                buffer.add(
                    t,
                    state=obs.state,
                    features=obs.features,
                    aux=obs.aux,
                    done=dones,
                    action=actions,
                    logprob=logprobs,
                    value=values,
                    reward=scaled,
                )
                obs, dones = next_obs, next_dones
                step_frames = ((update - 1) * t_steps + t + 1) * n * cfg.frame_skip
                for stats in finished:
                    episode_log.write(
                        _episode_row(stats, step_frames, curriculum.stage)
                    )
                    recent.append(stats)
                    if curriculum.record(stats.skill, stats.attributed_kills):
                        venv.set_skills(curriculum.skills)
                        event_log.write(
                            {
                                "frames": step_frames,
                                "event": f"curriculum_stage{curriculum.stage}",
                                "skills": ",".join(map(str, curriculum.skills)),
                            }
                        )
                        print(
                            f"[curriculum] stage {curriculum.stage}: "
                            f"skills {curriculum.skills}"
                        )
            rollout_s = time.time() - t_update

            last_value = agent.value(obs.state, obs.features, lstm_state, dones)
            advantages, returns = compute_gae(
                buffer.rewards,
                buffer.values,
                buffer.dones,
                last_value,
                dones,
                c.gamma,
                c.gae_lambda,
            )
            stats = agent.update(buffer, advantages, returns, initial_state)
            frames = update * frames_per_update
            fps = frames_per_update / (time.time() - t_update)
            stats |= {
                "lr": agent.lr_at((update - 1) / num_updates),
                "fps": fps,
                "rollout_share": rollout_s / (time.time() - t_update),
                "curriculum_stage": float(curriculum.stage),
            }
            for key, value in stats.items():
                writer.add_scalar(f"update/{key}", value, frames)
            if recent:
                for key, value in summarize(recent).items():
                    writer.add_scalar(f"train/{key}", value, frames)

            if update % 10 == 0 or update == num_updates:
                update_log.write({"update": update, "frames": frames, **stats})
                summary = summarize(recent)
                eta_min = (num_updates - update) * frames_per_update / fps / 60
                print(
                    f"update {update:>6d}/{num_updates} | {frames:>10d} frames | "
                    f"{fps:.0f} fps | stage {curriculum.stage} | "
                    f"attributed kills {summary['attributed_kills']:.1f} | "
                    f"survival {summary['survival_s']:.0f}s | "
                    f"entropy {stats.get('entropy', 0):.2f} | ETA {eta_min:.0f} min"
                )
                recent = []

            if frames >= next_eval:
                next_eval += cfg.eval_every_frames * math.ceil(
                    (frames - next_eval + 1) / cfg.eval_every_frames
                )
                evaluate_and_checkpoint(update, frames)
            if population is not None and frames >= next_pbt:
                next_pbt += cfg.pbt.interval_frames
                pbt_step(frames)
        trained = True
    finally:
        last_path = cfg.output_dir / "last.pt"
        agent.save(last_path, optimizer=True, update=update, frames=frames)
        writer.close()
        venv.close()
        if not trained:
            eval_venv.close()
        print(f"Done in {(time.time() - t_start) / 60:.1f} min; best: {best_path}")

    try:
        select_ppo_checkpoint(cfg, [*top_k.paths, last_path], eval_venv)
    finally:
        eval_venv.close()
    return best_path
