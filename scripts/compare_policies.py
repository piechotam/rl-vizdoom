"""Compare inference-time policies evaluated by ``scripts/eval_policies.sh``.

Reads ``<run>/policies/eval_skill<S>_<slug>/`` and writes a Markdown table per
skill to ``<run>/policies/comparison.md`` (and prints it). Statistics are
pooled over all episodes (seeds x episodes). Each variant is compared with the
baseline policy: ``Δ`` columns hold the mean difference and its 95% bootstrap
CI; ``*`` marks a CI that excludes 0.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.metrics import TICS_PER_SECOND, bootstrap_ci, bootstrap_diff_ci, iqm


@dataclass
class PolicyRun:
    skill: int | None
    slug: str
    episodes: pd.DataFrame

    def values(self, column: str) -> np.ndarray:
        return self.episodes[column].to_numpy(dtype=float)


def load_runs(policies_dir: Path) -> list[PolicyRun]:
    runs = []
    for summary_path in sorted(policies_dir.glob("eval*/summary.json")):
        with open(summary_path) as f:
            meta = json.load(f)["metadata"]
        policy = meta.get("policy") or {}
        runs.append(
            PolicyRun(
                skill=meta.get("skill"),
                slug=policy.get("slug", summary_path.parent.name),
                episodes=pd.read_csv(summary_path.parent / "episodes.csv"),
            )
        )
    return runs


def fmt_diff(a: np.ndarray, b: np.ndarray, scale: float = 1.0) -> str:
    low, high = bootstrap_diff_ci(a, b)
    mark = "*" if low > 0 or high < 0 else ""
    diff = (a.mean() - b.mean()) * scale
    return f"{diff:+.2f}{mark} [{low * scale:+.2f}, {high * scale:+.2f}]"


def skill_table(runs: list[PolicyRun], baseline: str) -> str:
    base = next((r for r in runs if r.slug == baseline), None)
    lines = [
        "| Policy | N | Kills (mean [CI]) | Kills IQM | Timeout % | Survival s "
        "| Kills/shot | Δ kills vs base | Δ timeout pp vs base |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for run in sorted(runs, key=lambda r: -r.values("attributed_kills").mean()):
        kills = run.values("attributed_kills")
        timeout = run.values("timed_out")
        low, high = bootstrap_ci(kills)
        if base is None or run is base:
            d_kills = d_timeout = "—"
        else:
            d_kills = fmt_diff(kills, base.values("attributed_kills"))
            d_timeout = fmt_diff(timeout, base.values("timed_out"), scale=100)
        name = f"**{run.slug}**" if run is base else run.slug
        survival = run.values("survival_time").mean() / TICS_PER_SECOND
        lines.append(
            f"| {name} | {len(kills)} | {kills.mean():.2f} [{low:.2f}, {high:.2f}] "
            f"| {iqm(kills):.2f} | {100 * timeout.mean():.1f} | {survival:.1f} "
            f"| {run.values('kills_per_shot').mean():.3f} | {d_kills} | {d_timeout} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare evaluated DQN policies")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("results/dqn/fs4_skill3_cont3"),
        help="Training run whose policies/ directory is compared",
    )
    parser.add_argument(
        "--baseline", default="eps0.05", help="Policy slug used as reference"
    )
    args = parser.parse_args()

    policies_dir = args.run_dir / "policies"
    runs = load_runs(policies_dir)
    if not runs:
        sys.exit(f"No evaluations in {policies_dir}/ — run scripts/eval_policies.sh")

    sections = [
        f"# Policy comparison: `{args.run_dir}`",
        "",
        "Attributed kills and episodes surviving to the time limit, pooled over "
        "seeds x episodes. Δ = difference vs the baseline "
        f"(`{args.baseline}`) with a 95% bootstrap CI; * = CI excludes 0.",
    ]
    for skill in sorted({r.skill for r in runs}, key=lambda s: (s is None, s)):
        group = [r for r in runs if r.skill == skill]
        sections += ["", f"## Skill {skill}", "", skill_table(group, args.baseline)]
    report = "\n".join(sections) + "\n"

    out = policies_dir / "comparison.md"
    out.write_text(report)
    print(report)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
