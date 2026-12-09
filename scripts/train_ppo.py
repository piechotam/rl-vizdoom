"""Train a PPO (+LSTM) agent in ViZDoom deathmatch on many games at once.

Every field of ``PPOTrainConfig`` (``src/ppo_training.py``) and its ``ppo``,
``reward`` and ``pbt`` sections can be set from a TOML file and ``--set``:

    uv run python scripts/train_ppo.py --config configs/phase3/ppo_lstm.toml \\
        --run-name phase3/lstm/seed0 --seed 0 --set ppo.lr=1e-4 num_envs=32
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import apply_overrides, load_toml, parse_set
from src.ppo_training import PPOTrainConfig, train_ppo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO in ViZDoom deathmatch")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None, help="mps, cuda or cpu")
    parser.add_argument("--config", type=Path, default=None, help="TOML config")
    parser.add_argument(
        "--set",
        dest="overrides",
        nargs="+",
        default=[],
        metavar="KEY=VALUE",
        help="Override any field last, e.g. ppo.lstm=false curriculum=1/3/3,4,5",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Results under results/ppo/<run-name> (default: seed<seed>)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_name = args.run_name or f"seed{args.seed}"
    config = PPOTrainConfig(
        output_dir=Path("results/ppo") / run_name,
        tensorboard_dir=Path("runs/ppo") / run_name,
        seed=args.seed,
        device=args.device,
    )
    if args.config is not None:
        config = apply_overrides(config, load_toml(args.config))
    if args.overrides:
        config = apply_overrides(config, parse_set(args.overrides))
    train_ppo(config)


if __name__ == "__main__":
    main()
