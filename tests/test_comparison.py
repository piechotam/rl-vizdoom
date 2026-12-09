"""Tests for the variant comparison tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.comparison import Run, cluster_bootstrap_diff_ci, report


def episodes(kills_by_seed: dict[int, list[float]]) -> pd.DataFrame:
    rows = [
        {
            "seed": seed,
            "attributed_kills": k,
            "timed_out": k > 20,
            "survival_time": 3500.0,
            "kills_per_shot": 0.1,
        }
        for seed, kills in kills_by_seed.items()
        for k in kills
    ]
    return pd.DataFrame(rows)


def test_cluster_bootstrap_is_wider_than_seed_noise():
    # seeds differ a lot, episodes within a seed hardly at all
    a = [np.full(100, m) for m in (10.0, 30.0, 50.0)]
    b = [np.full(100, m) for m in (12.0, 32.0, 52.0)]
    low, high = cluster_bootstrap_diff_ci(a, b)
    assert low < 0.0 < high  # a 2-kill gap is not significant across seeds


def test_report_marks_baseline_and_significance():
    rng = np.random.default_rng(0)
    base = Run(3, "base", episodes({0: list(rng.normal(10, 1, 100))}))
    better = Run(3, "better", episodes({0: list(rng.normal(25, 1, 100))}))
    text = report("t", [base, better], "base")
    assert "## Skill 3" in text
    assert "**base**" in text
    better_row = next(line for line in text.splitlines() if "| better" in line)
    assert "*" in better_row.split("|")[9]  # Δ kills is significant


def test_cluster_mode_needs_two_seeds():
    base = Run(3, "base", episodes({0: [10.0] * 50}))
    other = Run(3, "other", episodes({0: [30.0] * 50}))
    row = next(
        line
        for line in report("t", [base, other], "base", cluster=True).splitlines()
        if "| other" in line
    )
    assert "CI needs ≥2 seeds" in row
    assert "*" not in row
