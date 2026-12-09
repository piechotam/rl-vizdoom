"""Markdown tables comparing evaluated variants (policies or training setups).

Each ``Run`` is one variant on one skill level with its per-episode metrics
(``episodes.csv`` rows; the ``seed`` column tells seeds apart). Rows show the
pooled mean with a 95% bootstrap CI, the IQM, the time-limit share and the
per-seed means, and the difference from a baseline variant.

Two bootstrap modes for the difference:

- episodes (default): resample episodes; right when the seeds only seed the
  game, e.g. one checkpoint under several policies;
- ``cluster=True``: resample whole seeds; right when each seed is a separate
  training run, whose spread is usually much larger than the episode noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.metrics import TICS_PER_SECOND, bootstrap_ci, bootstrap_diff_ci, iqm


@dataclass
class Run:
    skill: int | None
    name: str
    episodes: pd.DataFrame

    def values(self, column: str) -> np.ndarray:
        return self.episodes[column].to_numpy(dtype=float)

    def seed_groups(self, column: str) -> list[np.ndarray]:
        """``column`` values split by seed (one group without a seed column)."""
        if "seed" not in self.episodes:
            return [self.values(column)]
        seeds = self.episodes["seed"].to_numpy()
        values = self.values(column)
        return [values[seeds == s] for s in np.unique(seeds)]

    def seed_means(self, column: str) -> np.ndarray:
        return np.array([g.mean() for g in self.seed_groups(column)])


def cluster_bootstrap_diff_ci(
    a: list[np.ndarray],
    b: list[np.ndarray],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """CI for ``mean(a) - mean(b)`` resampling clusters (seeds), not episodes."""
    rng = np.random.default_rng(seed)

    def resampled_means(groups: list[np.ndarray]) -> np.ndarray:
        idx = rng.integers(len(groups), size=(n_resamples, len(groups)))
        return np.array(
            [np.concatenate([groups[i] for i in row]).mean() for row in idx]
        )

    diffs = resampled_means(a) - resampled_means(b)
    alpha = (1 - confidence) / 2
    return float(np.quantile(diffs, alpha)), float(np.quantile(diffs, 1 - alpha))


def fmt_diff(
    run: Run, base: Run, column: str, scale: float = 1.0, cluster: bool = False
) -> str:
    diff = (run.values(column).mean() - base.values(column).mean()) * scale
    if cluster and min(len(run.seed_groups(column)), len(base.seed_groups(column))) < 2:
        return f"{diff:+.2f} (CI needs ≥2 seeds)"
    if cluster:
        low, high = cluster_bootstrap_diff_ci(
            run.seed_groups(column), base.seed_groups(column)
        )
    else:
        low, high = bootstrap_diff_ci(run.values(column), base.values(column))
    mark = "*" if low > 0 or high < 0 else ""
    return f"{diff:+.2f}{mark} [{low * scale:+.2f}, {high * scale:+.2f}]"


def skill_table(runs: list[Run], baseline: str, cluster: bool = False) -> str:
    base = next((r for r in runs if r.name == baseline), None)
    lines = [
        "| Variant | N | Kills (mean [CI]) | Kills IQM | Per-seed kills "
        "| Timeout % | Survival s | Kills/shot | Δ kills vs base "
        "| Δ timeout pp vs base |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for run in sorted(runs, key=lambda r: -r.values("attributed_kills").mean()):
        kills = run.values("attributed_kills")
        timeout = run.values("timed_out")
        low, high = bootstrap_ci(kills)
        if base is None or run is base:
            d_kills = d_timeout = "—"
        else:
            d_kills = fmt_diff(run, base, "attributed_kills", cluster=cluster)
            d_timeout = fmt_diff(run, base, "timed_out", scale=100, cluster=cluster)
        name = f"**{run.name}**" if run is base else run.name
        per_seed = " / ".join(f"{m:.1f}" for m in run.seed_means("attributed_kills"))
        survival = run.values("survival_time").mean() / TICS_PER_SECOND
        lines.append(
            f"| {name} | {len(kills)} | {kills.mean():.2f} [{low:.2f}, {high:.2f}] "
            f"| {iqm(kills):.2f} | {per_seed} | {100 * timeout.mean():.1f} "
            f"| {survival:.1f} | {run.values('kills_per_shot').mean():.3f} "
            f"| {d_kills} | {d_timeout} |"
        )
    return "\n".join(lines)


def report(title: str, runs: list[Run], baseline: str, cluster: bool = False) -> str:
    """Full Markdown report: one table per skill level."""
    unit = "training seeds" if cluster else "episodes"
    sections = [
        f"# {title}",
        "",
        "Attributed kills and episodes surviving to the time limit, pooled over "
        f"seeds x episodes. Δ = difference vs `{baseline}` with a 95% bootstrap "
        f"CI over {unit}; * = CI excludes 0.",
    ]
    for skill in sorted({r.skill for r in runs}, key=lambda s: (s is None, s)):
        group = [r for r in runs if r.skill == skill]
        sections += ["", f"## Skill {skill}", "", skill_table(group, baseline, cluster)]
    return "\n".join(sections) + "\n"
