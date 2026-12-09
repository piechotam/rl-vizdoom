"""Tests for training helpers that do not need the game engine."""

from __future__ import annotations

from src.agents.dqn import DQNAgent, DQNConfig
from src.training import TopK, eval_score


def test_top_k_keeps_best_checkpoints_on_disk(tmp_path):
    agent = DQNAgent(4, DQNConfig(hidden=16), device="cpu")
    top = TopK(tmp_path, k=2)
    for step, kills in [(1, 5.0), (2, 9.0), (3, 7.0), (4, 1.0), (5, 9.5)]:
        top.offer((kills, 0.0), agent, step=step)
    assert [p.name for p in top.paths] == ["step5.pt", "step2.pt"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["step2.pt", "step5.pt"]


def test_top_k_disabled(tmp_path):
    top = TopK(tmp_path, k=0)
    top.offer((1.0, 1.0), DQNAgent(4, DQNConfig(hidden=16), device="cpu"), step=1)
    assert top.paths == []


def test_eval_score_ranks_kills_then_survival():
    a = {"attributed_kills": 10.0, "survival_s": 50.0}
    b = {"attributed_kills": 10.0, "survival_s": 80.0}
    c = {"attributed_kills": 11.0, "survival_s": 10.0}
    assert max([a, b, c], key=eval_score) is c
    assert eval_score(b) > eval_score(a)
