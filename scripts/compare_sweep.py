"""Compare training variants of a sweep, e.g. ``scripts/sweep_phase2.sh``.

Reads ``<sweep>/<variant>/seed<N>/eval_skill<S>/episodes.csv``, pools the
training seeds of each variant and writes ``<sweep>/comparison.md``. The
difference from the baseline variant uses a bootstrap over training seeds
(``src.comparison``), because separate training runs differ much more than
episodes of one run.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.comparison import Run, report


def load_runs(sweep_dir: Path) -> list[Run]:
    frames: dict[tuple[str, int | None], list[pd.DataFrame]] = {}
    for path in sorted(sweep_dir.glob("*/seed*/eval*/episodes.csv")):
        variant = path.parents[2].name
        match = re.fullmatch(r"eval_skill(\d+)", path.parent.name)
        skill = int(match.group(1)) if match else None
        frames.setdefault((variant, skill), []).append(pd.read_csv(path))
    return [
        Run(skill=skill, name=variant, episodes=pd.concat(dfs, ignore_index=True))
        for (variant, skill), dfs in frames.items()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the variants of a sweep")
    parser.add_argument(
        "sweep_dir", type=Path, nargs="?", default=Path("results/dqn/phase2")
    )
    parser.add_argument("--baseline", default="base", help="Reference variant")
    args = parser.parse_args()

    runs = load_runs(args.sweep_dir)
    if not runs:
        sys.exit(f"No evaluations in {args.sweep_dir}/<variant>/seed*/eval*/")
    text = report(
        f"Sweep comparison: `{args.sweep_dir}`", runs, args.baseline, cluster=True
    )
    out = args.sweep_dir / "comparison.md"
    out.write_text(text)
    print(text)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
