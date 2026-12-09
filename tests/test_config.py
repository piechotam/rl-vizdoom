"""Tests for config overrides from TOML and ``--set``."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import apply_overrides, load_toml, parse_set, parse_value
from src.training import TrainConfig


def base() -> TrainConfig:
    return TrainConfig(output_dir=Path("out"), tensorboard_dir=Path("tb"))


def test_parse_value_follows_field_type():
    assert parse_value("0.995", 0.99) == 0.995
    assert parse_value("5", 3) == 5
    assert parse_value("5e6", 10) == 5_000_000
    assert parse_value("true", False) is True
    assert parse_value("none", 3) is None
    assert parse_value("3", None) == 3
    assert parse_value("cuda", None) == "cuda"
    with pytest.raises(ValueError):
        parse_value("maybe", False)


def test_set_overrides_nested_fields():
    cfg = apply_overrides(
        base(),
        parse_set(
            [
                "dqn.gamma=0.995",
                "dqn.prioritized=true",
                "reward.alive=0.001",
                "total_frames=5e6",
                "skill=5",
                "checkpoint=a/b.pt",
            ]
        ),
    )
    assert cfg.dqn.gamma == 0.995
    assert cfg.dqn.prioritized is True
    assert cfg.reward.alive == 0.001
    assert cfg.total_frames == 5_000_000
    assert cfg.skill == 5
    assert cfg.checkpoint == Path("a/b.pt")
    # untouched fields keep their defaults
    assert cfg.dqn.n_step == base().dqn.n_step


def test_toml_overrides(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(
        "total_frames = 1_000\ncheckpoint = 'x.pt'\n"
        "[dqn]\nlr = 1\nn_step = 5\n[reward]\ndeath = -3\n"
    )
    cfg = apply_overrides(base(), load_toml(path))
    assert cfg.total_frames == 1_000
    assert cfg.checkpoint == Path("x.pt")
    assert cfg.dqn.lr == 1.0 and isinstance(cfg.dqn.lr, float)
    assert cfg.dqn.n_step == 5
    assert cfg.reward.death == -3.0


def test_unknown_keys_and_bad_shapes_fail():
    with pytest.raises(KeyError, match="dqn.gama"):
        apply_overrides(base(), parse_set(["dqn.gama=0.9"]))
    with pytest.raises(ValueError):
        apply_overrides(base(), parse_set(["dqn=1"]))
    with pytest.raises(ValueError):
        apply_overrides(base(), parse_set(["seed.x=1"]))
    with pytest.raises(ValueError):
        parse_set(["dqn.gamma"])
