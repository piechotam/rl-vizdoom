"""Population based training (Jaderberg et al. 2017) through a shared directory.

Every member is an ordinary training job (e.g. one task of a SLURM array)
pointed at the same ``directory``. Every ``interval_frames`` a member
publishes its latest evaluation score, hyperparameters and weights
(``member<i>.json`` / ``member<i>.pt``), then reads the others' reports. If it
ranks in the bottom ``quantile`` it *exploits*: copies the weights, optimizer
state and hyperparameters of a random member from the top ``quantile``. Then
it *explores*: multiplies each tuned hyperparameter by ``perturb`` or
``1 / perturb``. No coordinator process is needed; files are written
atomically (write, then rename).

Tuned hyperparameters are dotted config keys of float fields, e.g.
``ppo.lr`` or ``reward.alive``. A value of 0 stays 0 under multiplication.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import apply_overrides


@dataclass
class PBTConfig:
    directory: Path | None = None  # shared by the population; None = PBT off
    member: int = 0
    interval_frames: int = 10_000_000
    quantile: float = 0.25
    keys: str = "ppo.lr,ppo.ent_coef,reward.alive,reward.death"
    perturb: float = 1.25
    # members start from base values x log-uniform factor in [1/s, s]
    init_spread: float = 2.0
    # frames a report may lag behind to still count (0 = interval_frames)
    max_lag_frames: int = 0

    @property
    def key_list(self) -> list[str]:
        return [k.strip() for k in self.keys.split(",") if k.strip()]


def get_dotted(config: Any, key: str) -> Any:
    value = config
    for part in key.split("."):
        value = getattr(value, part)
    return value


def nested(values: dict[str, Any]) -> dict[str, Any]:
    """``{"ppo.lr": 1.0}`` -> ``{"ppo": {"lr": 1.0}}``."""
    out: dict[str, Any] = {}
    for key, value in values.items():
        *parents, leaf = key.split(".")
        node = out
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return out


def hyperparameters(config: Any, keys: list[str]) -> dict[str, float]:
    values = {key: get_dotted(config, key) for key in keys}
    for key, value in values.items():
        if not isinstance(value, float):
            raise TypeError(f"PBT can only tune float fields, {key} = {value!r}")
    return values


def scale(
    config: Any, keys: list[str], factors: dict[str, float]
) -> tuple[Any, dict[str, float]]:
    """Multiply the ``keys`` of ``config`` by ``factors``; returns the new
    config and the new values."""
    values = {
        key: value * factors[key]
        for key, value in hyperparameters(config, keys).items()
    }
    return apply_overrides(config, nested(values)), values


def initial_config(config: Any, pbt: PBTConfig, rng: np.random.Generator) -> Any:
    """Spread the starting hyperparameters of a member."""
    if pbt.init_spread <= 1.0:
        return config
    log_s = math.log(pbt.init_spread)
    factors = {key: math.exp(rng.uniform(-log_s, log_s)) for key in pbt.key_list}
    return scale(config, pbt.key_list, factors)[0]


def explore(config: Any, pbt: PBTConfig, rng: np.random.Generator) -> Any:
    factors = {
        key: pbt.perturb if rng.random() < 0.5 else 1.0 / pbt.perturb
        for key in pbt.key_list
    }
    return scale(config, pbt.key_list, factors)[0]


class Population:
    """This member's view of the shared population directory."""

    def __init__(self, config: PBTConfig, seed: int = 0) -> None:
        if config.directory is None:
            raise ValueError("PBT needs a directory")
        self.config = config
        self.directory = Path(config.directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng(seed * 7919 + config.member)

    @property
    def checkpoint_path(self) -> Path:
        return self.member_checkpoint(self.config.member)

    def member_checkpoint(self, member: int) -> Path:
        return self.directory / f"member{member}.pt"

    def report(
        self, score: tuple[float, ...], frames: int, hparams: dict[str, float]
    ) -> None:
        """Publish this member's state; save the weights to
        ``checkpoint_path`` first."""
        path = self.directory / f"member{self.config.member}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "member": self.config.member,
                    "score": list(score),
                    "frames": frames,
                    "hparams": hparams,
                    "checkpoint": str(self.checkpoint_path),
                }
            )
        )
        tmp.replace(path)

    def reports(self) -> list[dict[str, Any]]:
        out = []
        for path in sorted(self.directory.glob("member*.json")):
            try:
                out.append(json.loads(path.read_text()))
            except (json.JSONDecodeError, OSError):
                continue  # being replaced right now
        return out

    def choose_parent(self, frames: int) -> dict[str, Any] | None:
        """A top-quantile report to copy, or ``None`` if this member is not in
        the bottom quantile (or too few members have reported)."""
        lag = self.config.max_lag_frames or self.config.interval_frames
        members = [r for r in self.reports() if r["frames"] >= frames - lag]
        if len(members) < 2 or not any(
            r["member"] == self.config.member for r in members
        ):
            return None
        members.sort(key=lambda r: tuple(r["score"]), reverse=True)
        cut = max(1, int(round(len(members) * self.config.quantile)))
        ranks = [r["member"] for r in members]
        if ranks.index(self.config.member) < len(members) - cut:
            return None
        own = tuple(members[ranks.index(self.config.member)]["score"])
        top = [r for r in members[:cut] if tuple(r["score"]) > own]
        return top[int(self.rng.integers(len(top)))] if top else None

    def exploit_and_explore(self, config: Any, parent: dict[str, Any]) -> Any:
        """Config with the parent's hyperparameters, then perturbed."""
        copied = apply_overrides(config, nested(parent["hparams"]))
        return explore(copied, self.config, self.rng)
