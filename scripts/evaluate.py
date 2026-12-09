"""Evaluate an agent over many episodes and policy seeds."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import vizdoom as vzd

from src.actions import ACTION_SETS, ACTIONS
from src.agents import Agent, RandomAgent
from src.agents.dqn import DQNAgent
from src.agents.policies import (
    DEFAULT_WEAPON_PRIORITY,
    MASK_GROUPS,
    PolicyConfig,
    QPolicyAgent,
)
from src.agents.ppo import PPOAgent
from src.env import DoomEnv
from src.evaluation import AgentFactory, evaluate


class CountingAgent:
    """Wraps an agent and tallies the actions it takes."""

    def __init__(self, agent: Agent, counts: np.ndarray) -> None:
        self.agent = agent
        self.counts = counts

    def act(self, observation: np.ndarray, info: dict) -> int:
        action = self.agent.act(observation, info)
        self.counts[action] += 1
        return action

    def reset(self) -> None:
        self.agent.reset()


def make_factory(args: argparse.Namespace) -> AgentFactory:
    if args.agent == "random":
        return lambda env, seed: RandomAgent(env.num_actions, seed=seed)
    if args.agent == "no_attack":
        return lambda env, seed: RandomAgent(
            env.num_actions,
            seed=seed,
            excluded_actions=env.actions_with(vzd.Button.ATTACK),
        )

    if args.agent == "ppo":

        def ppo_factory(env: DoomEnv, seed: int) -> Agent:
            agent = PPOAgent.load(checkpoint_path(args, seed), args.device, seed=seed)
            agent.deterministic = args.deterministic
            return agent

        return ppo_factory

    def dqn_factory(env: DoomEnv, seed: int) -> Agent:
        main = checkpoint_path(args, seed)
        paths = [main, *(Path(p) for p in args.ensemble)]
        agents = [DQNAgent.load(p, device=args.device, seed=seed) for p in paths]
        return QPolicyAgent(agents, policy_config(args, agents[0]), seed=seed)

    return dqn_factory


def checkpoint_path(args: argparse.Namespace, seed: int) -> Path:
    """``--checkpoint-path`` or ``<checkpoint-dir>/seed<seed>/<checkpoint>``."""
    if args.checkpoint_path:
        return Path(args.checkpoint_path)
    return Path(args.checkpoint_dir) / f"seed{seed}" / args.checkpoint


def policy_config(args: argparse.Namespace, agent: DQNAgent) -> PolicyConfig:
    epsilon = (
        args.eval_epsilon
        if args.eval_epsilon is not None
        else agent.config.eval_epsilon
    )
    masked = tuple(name for group in args.mask for name in MASK_GROUPS[group])
    return PolicyConfig(
        epsilon=epsilon,
        masked=masked,
        weapon_rule=args.weapon_rule,
        weapon_priority=tuple(args.weapon_priority),
    )


def checkpoint_frame_skip(checkpoint: Path) -> int:
    with open(checkpoint.parent / "config.json") as f:
        return int(json.load(f)["frame_skip"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an agent in ViZDoom deathmatch"
    )
    parser.add_argument(
        "--agent",
        choices=["random", "no_attack", "dqn", "ppo"],
        default="random",
        help="Agent to evaluate",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Policy/environment seeds (default: 0-4 for baselines, 0-2 for "
        "dqn/ppo); for dqn/ppo the seed selects the training run "
        "<checkpoint-dir>/seed<N>",
    )
    parser.add_argument(
        "--episodes", type=int, default=100, help="Episodes per seed (default: 100)"
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=None,
        help="Tics per action (default: 4, or the training value for dqn)",
    )
    parser.add_argument("--skill", type=int, default=None, help="doom_skill 1-5")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="results/dqn/fs4",
        help="dqn/ppo: directory with seed<N>/ training runs",
    )
    parser.add_argument("--checkpoint", type=str, default="best.pt")
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=None,
        help="dqn/ppo: one .pt file used for every seed; --seeds then only seed "
        "the game and the policy (default 0-2)",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="ppo: take the most probable action instead of sampling",
    )
    parser.add_argument("--device", type=str, default=None)
    policy = parser.add_argument_group("dqn policy (src/agents/policies.py)")
    policy.add_argument(
        "--eval-epsilon",
        type=float,
        default=None,
        help="Share of random actions (default: the checkpoint's eval_epsilon)",
    )
    policy.add_argument(
        "--mask",
        nargs="+",
        choices=sorted(MASK_GROUPS),
        default=[],
        help="Action groups the policy never takes",
    )
    policy.add_argument(
        "--weapon-rule",
        action="store_true",
        help="Scripted weapon choice: switch to the best usable weapon; the "
        "network no longer switches weapons",
    )
    policy.add_argument(
        "--weapon-priority",
        type=int,
        nargs="+",
        default=list(DEFAULT_WEAPON_PRIORITY),
        help="Weapon slots, best first (default: %(default)s)",
    )
    policy.add_argument(
        "--ensemble",
        nargs="+",
        default=[],
        metavar="PATH",
        help="Extra .pt checkpoints whose Q-values are averaged with the main one",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Default: results/<agent>[/skill<N>] or <checkpoint-dir>/eval[_skill<N>]",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seeds is None:
        trained = args.agent in ("dqn", "ppo")
        if trained and args.checkpoint_path:
            args.seeds = [0, 1, 2]
        elif trained:
            found = sorted(
                int(p.name[4:])
                for p in Path(args.checkpoint_dir).glob("seed*")
                if p.is_dir() and p.name[4:].isdigit()
            )
            args.seeds = found or [0, 1, 2]
        else:
            args.seeds = [0, 1, 2, 3, 4]
    if args.frame_skip is None:
        args.frame_skip = (
            checkpoint_frame_skip(checkpoint_path(args, args.seeds[0]))
            if args.agent in ("dqn", "ppo")
            else 4
        )
    actions = ACTIONS
    if args.agent == "ppo":
        if args.mask or args.weapon_rule or args.ensemble:
            sys.exit("--mask, --weapon-rule and --ensemble work only with --agent dqn")
        ppo_checkpoint = checkpoint_path(args, args.seeds[0])
        actions = ACTION_SETS[PPOAgent.load(ppo_checkpoint, "cpu").config.action_set]
    skill_suffix = f"skill{args.skill}" if args.skill is not None else ""
    policy_meta: dict | None = None
    policy_slug = ""
    default_policy = True
    if args.agent == "dqn":
        main_checkpoint = checkpoint_path(args, args.seeds[0])
        main_agent = DQNAgent.load(main_checkpoint, device="cpu")
        config = policy_config(args, main_agent)
        default_policy = (
            config == PolicyConfig(epsilon=main_agent.config.eval_epsilon)
            and not args.ensemble
            and not args.checkpoint_path
        )
        policy_slug = config.slug(ensemble_size=1 + len(args.ensemble))
        policy_meta = {
            **asdict(config),
            "masked_actions": list(config.masked_actions()),
            "ensemble": [str(main_checkpoint), *args.ensemble],
            "slug": policy_slug,
        }
    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif args.agent == "ppo":
        greedy = "greedy" if args.deterministic else ""
        name = "_".join(p for p in ("eval", skill_suffix, greedy) if p)
        base = (
            Path(args.checkpoint_path).parent
            if args.checkpoint_path
            else Path(args.checkpoint_dir)
        )
        output_dir = base / name
    elif args.agent == "dqn" and default_policy:
        name = f"eval_{skill_suffix}" if skill_suffix else "eval"
        output_dir = Path(args.checkpoint_dir) / name
    elif args.agent == "dqn":
        # non-default policies: <run>/policies/eval_skill3_eps0_wrule/
        base = (
            Path(args.checkpoint_path).parent.parent
            if args.checkpoint_path
            else Path(args.checkpoint_dir)
        )
        name = "_".join(p for p in ("eval", skill_suffix, policy_slug) if p)
        output_dir = base / "policies" / name
    else:
        output_dir = Path("results") / args.agent / skill_suffix

    env = DoomEnv(
        visible=False, frame_skip=args.frame_skip, skill=args.skill, actions=actions
    )
    counts = np.zeros(env.num_actions, dtype=np.int64)
    base_factory = make_factory(args)

    def factory(env: DoomEnv, seed: int) -> Agent:
        return CountingAgent(base_factory(env, seed), counts)

    print(
        f"Evaluating '{args.agent}' agent: {args.episodes} episodes x "
        f"{len(args.seeds)} seeds {args.seeds}, frame_skip={args.frame_skip}, "
        f"skill={args.skill if args.skill is not None else 'cfg'} ..."
    )
    collector = evaluate(env, factory, args.seeds, args.episodes)

    uses_dir = args.agent in ("dqn", "ppo") and not args.checkpoint_path
    collector.to_csv(output_dir / "episodes.csv")
    collector.summary_to_json(
        output_dir / "summary.json",
        agent=args.agent,
        episodes_per_seed=args.episodes,
        frame_skip=args.frame_skip,
        skill=args.skill,
        checkpoint_dir=args.checkpoint_dir if uses_dir else None,
        checkpoint=args.checkpoint if uses_dir else None,
        checkpoint_path=args.checkpoint_path,
        policy=policy_meta,
        deterministic=args.deterministic if args.agent == "ppo" else None,
    )
    with open(output_dir / "action_counts.json", "w") as f:
        json.dump(
            dict(zip(env.action_names, counts.tolist(), strict=True)), f, indent=2
        )
    env.close()
    print(f"\nResults saved to: {output_dir}/")
    collector.print_summary(title=f"Agent '{args.agent}'")


if __name__ == "__main__":
    main()
