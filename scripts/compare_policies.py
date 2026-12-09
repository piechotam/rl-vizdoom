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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.comparison import Run, report


def load_runs(policies_dir: Path) -> list[Run]:
    runs = []
    for summary_path in sorted(policies_dir.glob("eval*/summary.json")):
        with open(summary_path) as f:
            meta = json.load(f)["metadata"]
        policy = meta.get("policy") or {}
        runs.append(
            Run(
                skill=meta.get("skill"),
                name=policy.get("slug", summary_path.parent.name),
                episodes=pd.read_csv(summary_path.parent / "episodes.csv"),
            )
        )
    return runs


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

    text = report(f"Policy comparison: `{args.run_dir}`", runs, args.baseline)

    out = policies_dir / "comparison.md"
    out.write_text(text)
    print(text)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
