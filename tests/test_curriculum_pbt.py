"""Tests for the skill curriculum and file-based population based training."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.agents.ppo import PPOConfig
from src.curriculum import Curriculum, parse_stages, parse_thresholds
from src.pbt import (
    PBTConfig,
    Population,
    explore,
    hyperparameters,
    initial_config,
    nested,
)
from src.ppo_training import PPOTrainConfig

# --- curriculum ----------------------------------------------------------


def test_parse_stages_and_thresholds():
    assert parse_stages("1/3/3,4,5") == [[1], [3], [3, 4, 5]]
    assert parse_stages("3") == [[3]]
    assert parse_thresholds("20/15") == [20.0, 15.0]
    assert parse_thresholds("") == []
    with pytest.raises(ValueError):
        parse_stages("1//3")
    with pytest.raises(ValueError):
        parse_stages("0/6")


def test_curriculum_needs_one_threshold_per_transition():
    with pytest.raises(ValueError, match="thresholds"):
        Curriculum([[1], [3]], [])


def test_curriculum_promotes_on_window_mean():
    cur = Curriculum.from_text("1/3/3,4,5", "10/5", window=3)
    assert cur.skills == [1]
    assert not cur.record(1, 20.0)
    assert not cur.record(1, 20.0)  # window not full yet
    assert not cur.record(3, 50.0)  # episode of another stage: ignored
    assert cur.record(1, 0.0)  # mean (20 + 20 + 0) / 3 >= 10
    assert cur.stage == 1
    assert cur.recent_mean == 0.0  # the window starts over


def test_curriculum_promotion_sequence():
    cur = Curriculum.from_text("1/3/3,4,5", "10/5", window=2)
    cur.record(1, 12.0)
    assert cur.record(1, 12.0)
    assert cur.stage == 1 and cur.skills == [3]
    assert not cur.record(1, 100.0)  # late skill-1 episode does not count
    cur.record(3, 1.0)
    assert not cur.record(3, 1.0)  # mean 1 < 5
    assert cur.record(3, 9.0)  # sliding window: (1 + 9) / 2 >= 5
    assert cur.final and cur.skills == [3, 4, 5]
    assert not cur.record(4, 100.0)  # nothing after the last stage


def test_single_stage_curriculum_is_fixed():
    cur = Curriculum.from_text("3", "", window=1)
    assert cur.final
    assert not cur.record(3, 99.0)
    assert cur.skills == [3]


# --- PBT -------------------------------------------------------------------


def make_config(tmp_path: Path, member: int = 0, **pbt) -> PPOTrainConfig:
    return PPOTrainConfig(
        output_dir=tmp_path / "out",
        tensorboard_dir=tmp_path / "tb",
        ppo=PPOConfig(lr=1e-3, ent_coef=0.01),
        pbt=PBTConfig(
            directory=tmp_path / "pop",
            member=member,
            keys="ppo.lr,ppo.ent_coef,reward.death",
            **pbt,
        ),
    )


def test_nested_keys():
    assert nested({"ppo.lr": 1.0, "ppo.ent_coef": 2.0, "seed": 3}) == {
        "ppo": {"lr": 1.0, "ent_coef": 2.0},
        "seed": 3,
    }


def test_only_float_fields_can_be_tuned(tmp_path):
    cfg = make_config(tmp_path)
    with pytest.raises(TypeError, match="float"):
        hyperparameters(cfg, ["ppo.num_steps"])


def test_initial_config_spreads_within_bounds(tmp_path):
    cfg = make_config(tmp_path, init_spread=2.0)
    keys = cfg.pbt.key_list
    base = hyperparameters(cfg, keys)
    for seed in range(20):
        new = hyperparameters(
            initial_config(cfg, cfg.pbt, np.random.default_rng(seed)), keys
        )
        for key in keys:
            ratio = new[key] / base[key]
            assert 0.5 - 1e-9 <= ratio <= 2.0 + 1e-9
    flat = make_config(tmp_path, init_spread=1.0)
    same = initial_config(flat, flat.pbt, np.random.default_rng(0))
    assert same.ppo.lr == flat.ppo.lr


def test_explore_multiplies_by_perturb(tmp_path):
    cfg = make_config(tmp_path, perturb=1.25)
    new = explore(cfg, cfg.pbt, np.random.default_rng(0))
    for key, value in hyperparameters(new, cfg.pbt.key_list).items():
        ratio = value / hyperparameters(cfg, [key])[key]
        assert math.isclose(ratio, 1.25) or math.isclose(ratio, 0.8)
    # untouched fields stay
    assert new.ppo.num_steps == cfg.ppo.num_steps


def report(pop_dir: Path, member: int, score: float, frames: int, lr: float) -> None:
    pop = Population(PBTConfig(directory=pop_dir, member=member))
    pop.report((score, 0.0), frames, {"ppo.lr": lr})


def test_bottom_member_copies_a_top_member(tmp_path):
    pop_dir = tmp_path / "pop"
    for member, score in enumerate([5.0, 1.0, 3.0, 9.0]):
        report(pop_dir, member, score, frames=100, lr=float(member))
    bottom = Population(PBTConfig(directory=pop_dir, member=1, quantile=0.25))
    parent = bottom.choose_parent(frames=100)
    assert parent is not None and parent["member"] == 3
    top = Population(PBTConfig(directory=pop_dir, member=3, quantile=0.25))
    assert top.choose_parent(frames=100) is None
    middle = Population(PBTConfig(directory=pop_dir, member=2, quantile=0.25))
    assert middle.choose_parent(frames=100) is None


def test_lagging_reports_are_ignored(tmp_path):
    pop_dir = tmp_path / "pop"
    report(pop_dir, 0, 1.0, frames=1000, lr=0.1)
    report(pop_dir, 1, 9.0, frames=100, lr=0.2)  # far behind
    me = Population(
        PBTConfig(directory=pop_dir, member=0, interval_frames=500, quantile=0.5)
    )
    assert me.choose_parent(frames=1000) is None


def test_ties_do_not_trigger_a_copy(tmp_path):
    pop_dir = tmp_path / "pop"
    report(pop_dir, 0, 2.0, frames=10, lr=0.1)
    report(pop_dir, 1, 2.0, frames=10, lr=0.2)
    for member in (0, 1):
        pop = Population(PBTConfig(directory=pop_dir, member=member, quantile=0.5))
        assert pop.choose_parent(frames=10) is None


def test_exploit_takes_parent_hparams_then_perturbs(tmp_path):
    cfg = make_config(tmp_path, perturb=2.0)
    pop = Population(cfg.pbt)
    parent = {"hparams": {"ppo.lr": 0.5, "ppo.ent_coef": 0.1, "reward.death": -4.0}}
    new = pop.exploit_and_explore(cfg, parent)
    assert new.ppo.lr in (pytest.approx(1.0), pytest.approx(0.25))
    assert new.ppo.ent_coef in (pytest.approx(0.2), pytest.approx(0.05))
    assert new.reward.death in (pytest.approx(-8.0), pytest.approx(-2.0))


def test_report_is_valid_json(tmp_path):
    pop_dir = tmp_path / "pop"
    report(pop_dir, 4, 7.0, frames=55, lr=0.3)
    data = json.loads((pop_dir / "member4.json").read_text())
    assert data["member"] == 4
    assert data["score"] == [7.0, 0.0]
    assert data["checkpoint"].endswith("member4.pt")
    assert not list(pop_dir.glob("*.tmp"))
