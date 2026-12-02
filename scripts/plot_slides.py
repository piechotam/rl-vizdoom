"""Slide-sized figures for the stage-2 presentation (docs/presentations/etap2_agenci.tex).

Unlike ``plot_results.py`` (wide, many-panel figures for reports), every figure here
is drawn at the size it occupies on a 16:9 beamer slide, so fonts render at roughly
their nominal point size. Reads the same ``results/`` and ``runs/`` inputs and writes
PDF + PNG files to ``docs/presentations/img/slides/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import plot_results as pr
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# Slide text width of the 16:9 beamer template (160 mm - 2 x 12 mm margins)
FULL_W = 5.3

plt.rcParams.update(
    {
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 8,
    }
)

FS_LABELS = {2: "FS 2", 4: "FS 4", 8: "FS 8"}
STAGE_LABELS = ["etap 1", "etap 2", "etap 3", "etap 4"]
RNG = np.random.default_rng(0)


# --- data helpers -------------------------------------------------------------


def episodes(eval_dir: Path) -> dict[str, np.ndarray] | None:
    path = eval_dir / "episodes.csv"
    if not path.exists():
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))

    def num(v: str) -> float:
        if v in ("True", "False"):
            return float(v == "True")
        return float(v) if v else np.nan

    return {k: np.array([num(r[k]) for r in rows]) for k in rows[0]}


def mean_ci(x: np.ndarray, n_boot: int = 4000) -> tuple[float, float, float]:
    """Mean and 95% bootstrap CI over episodes."""
    idx = RNG.integers(0, len(x), size=(n_boot, len(x)))
    boot = x[idx].mean(axis=1)
    return float(x.mean()), *np.percentile(boot, [2.5, 97.5]).tolist()


def metric(ep: dict[str, np.ndarray], name: str) -> np.ndarray:
    if name == "survival_s":
        return ep["survival_time"] / pr.TICS_PER_SECOND
    if name == "timeout_pct":
        timed_out = ep["timed_out"] if "timed_out" in ep else 1.0 - ep["died"]
        return 100.0 * timed_out
    return ep[name]


def fs4_stages(results: Path, runs: Path) -> list[dict]:
    stages = pr._load_fs4_stages(results, runs)
    for i, st in enumerate(stages):
        st["label"] = STAGE_LABELS[min(i, len(STAGE_LABELS) - 1)]
    return stages


def agents_skill3(results: Path, runs: Path) -> list[tuple[str, str, Path]]:
    """(label, colour, eval dir) for every agent evaluated on skill 3."""
    dqn = results / "dqn"
    out = [
        ("losowy", pr.RANDOM_COLOR, results / "random"),
        ("bez strzelania", pr.NO_ATTACK_COLOR, results / "no_attack"),
        ("FS 2", pr.FS_COLORS[2], dqn / "fs2" / "eval_skill3"),
        ("FS 8", pr.FS_COLORS[8], dqn / "fs8" / "eval_skill3"),
    ]
    for st in fs4_stages(results, runs):
        out.append((f"FS 4, {st['label']}", st["color"], st["dir"] / "eval_skill3"))
    return [a for a in out if (a[2] / "episodes.csv").exists()]


# --- drawing helpers ------------------------------------------------------------


def style_title(ax: Axes, title: str) -> None:
    ax.set_title(title, loc="left", color=pr.INK, pad=4)


def stage_bounds(ax: Axes, stages: list[dict], labels: bool = True) -> None:
    for st in stages[1:]:
        ax.axvline(st["offset"] / 1e6, color=pr.MUTED, ls="--", lw=0.7, alpha=0.6)
    if labels:
        for st in stages:
            mid = (st["offset"] + st["end"]) / 2 / 1e6
            wide = (st["end"] - st["offset"]) / 1e6 >= 5
            ax.text(
                mid,
                1.0,
                st["label"] if wide else st["label"].removeprefix("etap "),
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=7,
                color=st["color"],
                fontweight="bold",
            )


# --- figures --------------------------------------------------------------------


def fig_learning_fs(results: Path, out: Path, runs: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.0))
    panels = [
        ("attributed_kills", "Zabójstwa agenta (eval, 10 ep.)", "attributed_kills"),
        ("survival_s", "Przeżycie [s] (eval, 10 ep.)", "survival_time"),
    ]
    for ax, (col, title, base_metric) in zip(axes, panels, strict=True):
        for fs, d in pr.fs_dirs(results).items():
            ev = pr.read_csv(d / "seed0" / "eval.csv")
            x = ev["frames"] / 1e6
            ax.plot(x, ev[col], color=pr.FS_COLORS[fs], lw=0.5, alpha=0.3)
            ax.plot(x, pr.ema(ev[col]), color=pr.FS_COLORS[fs], lw=1.6)
        base = pr.baseline_mean(results, "random", base_metric)
        if base is not None:
            if base_metric == "survival_time":
                base /= pr.TICS_PER_SECOND
            ax.axhline(base, color=pr.RANDOM_COLOR, ls=":", lw=1.0)
        ax.set_xlabel("klatki gry [mln]")
        ax.set_ylim(bottom=0)
        style_title(ax, title)
    handles = [
        Line2D([], [], color=pr.FS_COLORS[fs], lw=1.8, label=FS_LABELS[fs])
        for fs in (2, 4, 8)
    ] + [Line2D([], [], color=pr.RANDOM_COLOR, ls=":", lw=1.2, label="losowy")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    pr.save(fig, out, "learning_fs")


def fig_diag_fs(results: Path, out: Path, runs: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 1.85))
    updates = pr._fs_updates(results, runs)
    for fs in (2, 4, 8):
        for u in updates.get(fs, []):
            x = u["frames"] / 1e6
            axes[0].plot(x, pr.ema(u["loss"], 0.9), color=pr.FS_COLORS[fs], lw=1.5)
            axes[1].plot(x, pr.ema(u["q_mean"], 0.9), color=pr.FS_COLORS[fs], lw=1.5)
        d = pr.fs_dirs(results).get(fs)
        if d is not None:
            ev = pr.read_csv(d / "seed0" / "eval.csv")
            axes[2].plot(
                ev["frames"] / 1e6,
                pr.ema(ev["action_entropy"]),
                color=pr.FS_COLORS[fs],
                lw=1.5,
            )
    axes[2].axhline(np.log2(31), color=pr.MUTED, ls="--", lw=0.8)
    axes[2].text(
        0.2, np.log2(31) - 0.15, "jednostajny", fontsize=6.5, va="top", color=pr.MUTED
    )
    for ax, title in zip(
        axes,
        ["Strata TD (Huber)", "Średnie Q(s, a)", "Entropia akcji [bit]"],
        strict=True,
    ):
        style_title(ax, title)
        ax.set_xlabel("klatki [mln]")
    axes[2].set_ylim(0, 5.3)
    handles = [
        Line2D([], [], color=pr.FS_COLORS[fs], lw=1.8, label=FS_LABELS[fs])
        for fs in (2, 4, 8)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    pr.save(fig, out, "diag_fs")


def fig_fs4_trajectory(results: Path, out: Path, runs: Path) -> None:
    stages = fs4_stages(results, runs)
    if not stages:
        return
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.15))
    panels = [
        ("attributed_kills", "attributed_kills", "Zabójstwa agenta", 1.0),
        ("timeout_rate", "timeout_pct", "Epizody do limitu czasu [%]", 100.0),
    ]
    for ax, (col, ep_metric, title, scale) in zip(axes, panels, strict=True):
        for st in stages:
            ev = st["eval"]
            x = (st["offset"] + ev["frames"]) / 1e6
            y = ev[col] * scale
            ax.plot(x, y, color=st["color"], lw=0.5, alpha=0.3)
            ax.plot(x, pr.ema(y), color=st["color"], lw=1.6)
            # 100-episode evaluation of the stage's best.pt, at the frame it was saved
            ep = episodes(st["dir"] / "eval_skill3")
            if ep is not None:
                best = int(np.argmax(ev["attributed_kills"]))
                ax.plot(
                    (st["offset"] + ev["frames"][best]) / 1e6,
                    metric(ep, ep_metric).mean(),
                    marker="D",
                    ms=5.5,
                    color=st["color"],
                    mec=pr.INK,
                    mew=0.7,
                    zorder=5,
                )
        stage_bounds(ax, stages)
        ax.set_xlabel("łączny budżet klatek gry [mln]")
        ax.set_ylim(bottom=0)
        ax.set_title(title, loc="left", color=pr.INK, pad=12)
    handles = [
        Line2D([], [], color=pr.MUTED, lw=1.6, label="ewaluacja w treningu (EMA)"),
        Line2D(
            [],
            [],
            color=pr.MUTED,
            marker="D",
            ls="",
            mec=pr.INK,
            label="100 epizodów, best.pt",
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    pr.save(fig, out, "fs4_trajectory")


def fig_fs4_loss_q(results: Path, out: Path, runs: Path) -> None:
    stages = fs4_stages(results, runs)
    if not stages:
        return
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 1.9))
    for ax, (key, title) in zip(
        axes,
        [("loss", "Strata TD (Huber)"), ("q_mean", "Średnie Q(s, a)")],
        strict=True,
    ):
        for st in stages:
            u = st["updates"]
            if u is None:
                continue
            ax.plot(
                (st["offset"] + u["frames"]) / 1e6,
                pr.ema(u[key], 0.9),
                color=st["color"],
                lw=1.5,
            )
        stage_bounds(ax, stages)
        ax.set_xlabel("łączny budżet klatek gry [mln]")
        ax.set_title(title, loc="left", color=pr.INK, pad=12)
    fig.tight_layout()
    pr.save(fig, out, "fs4_loss_q")


def fig_final(results: Path, out: Path, runs: Path) -> None:
    agents = agents_skill3(results, runs)
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.0), sharey=True)
    panels = [
        ("attributed_kills", "Zabójstwa agenta", "{:.1f}"),
        ("survival_s", "Przeżycie [s]", "{:.0f}"),
        ("timeout_pct", "Do limitu czasu [%]", "{:.0f}"),
    ]
    y = np.arange(len(agents))[::-1]
    for ax, (name, title, fmt) in zip(axes, panels, strict=True):
        xmax = 0.0
        for yi, (_, color, d) in zip(y, agents, strict=True):
            ep = episodes(d)
            if ep is None:
                continue
            m, lo, hi = mean_ci(metric(ep, name))
            ax.barh(yi, m, color=color, height=0.7)
            ax.errorbar(
                m, yi, xerr=[[m - lo], [hi - m]], color=pr.INK, lw=0.8, capsize=1.8
            )
            ax.text(
                hi, yi, " " + fmt.format(m).replace(".", ","), va="center", fontsize=7
            )
            xmax = max(xmax, hi)
        ax.set_xlim(0, xmax * 1.3)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        style_title(ax, title)
    axes[0].set_yticks(y, [a[0] for a in agents])
    fig.tight_layout(w_pad=0.6)
    pr.save(fig, out, "final")


def fig_skill(results: Path, out: Path, runs: Path) -> None:
    stages = fs4_stages(results, runs)
    dqn = results / "dqn"
    series = [
        ("losowy", pr.RANDOM_COLOR, "--", lambda k: results / "random" / f"skill{k}"),
        ("FS 2", pr.FS_COLORS[2], "-", lambda k: dqn / "fs2" / f"eval_skill{k}"),
        ("FS 8", pr.FS_COLORS[8], "-", lambda k: dqn / "fs8" / f"eval_skill{k}"),
        (
            "FS 4, etap 1",
            pr.FS_COLORS[4],
            "-",
            lambda k: dqn / "fs4" / f"eval_skill{k}",
        ),
    ]
    if stages:
        last = stages[-1]
        series.append(
            (
                f"FS 4, {last['label']}",
                last["color"],
                "-",
                lambda k: last["dir"] / f"eval_skill{k}",
            )
        )
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 1.95))
    for ax, (name, title) in zip(
        axes,
        [("attributed_kills", "Zabójstwa agenta"), ("survival_s", "Przeżycie [s]")],
        strict=True,
    ):
        for label, color, ls, get_dir in series:
            xs, ys = [], []
            for k in (1, 3, 5):
                d = get_dir(k)
                if k == 3 and label == "losowy":
                    d = results / "random"
                ep = episodes(d)
                if ep is not None:
                    xs.append(k)
                    ys.append(metric(ep, name).mean())
            ax.plot(xs, ys, color=color, ls=ls, marker="o", ms=3.5, lw=1.5, label=label)
        ax.set_xticks([1, 3, 5])
        ax.set_xlabel("poziom trudności (doom_skill)")
        ax.set_ylim(bottom=0)
        style_title(ax, title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.55))
    fig.tight_layout()
    pr.save(fig, out, "skill")


ACTION_WORDS = {
    "ATTACK": "strzał",
    "MOVE_FORWARD": "przód",
    "MOVE_BACKWARD": "tył",
    "MOVE_LEFT": "w lewo",
    "MOVE_RIGHT": "w prawo",
    "TURN_LEFT": "obrót L",
    "TURN_RIGHT": "obrót P",
    "SPEED": "sprint",
    "SELECT_NEXT_WEAPON": "broń +",
    "SELECT_PREV_WEAPON": "broń −",
    "NOOP": "nic",
}


def fig_actions(results: Path, out: Path, runs: Path) -> None:
    """Full action distribution (all 31 actions) of the last FS 4 stage, skill 3."""
    stages = fs4_stages(results, runs)
    if not stages:
        return
    last = stages[-1]
    with open(last["dir"] / "eval_skill3" / "action_counts.json") as f:
        counts = json.load(f)
    total = sum(counts.values())
    names = sorted(counts, key=lambda k: -counts[k])
    shares = [100 * counts[n] / total for n in names]
    colors = [last["color"] if "ATTACK" in n else pr.NO_ATTACK_COLOR for n in names]

    fig, ax = plt.subplots(figsize=(FULL_W, 2.2))
    x = np.arange(len(names))
    ax.bar(x, shares, color=colors, width=0.75)
    ax.axhline(100 / len(names), color=pr.MUTED, ls="--", lw=0.8)
    ax.text(
        len(names) - 0.5,
        100 / len(names) + 0.3,
        "rozkład jednostajny",
        ha="right",
        va="bottom",
        fontsize=6.5,
        color=pr.MUTED,
    )
    labels = [
        " + ".join(ACTION_WORDS.get(t) or t for t in str(n).split("+")) for n in names
    ]
    ax.set_xticks(
        x, labels, rotation=55, ha="right", rotation_mode="anchor", fontsize=6
    )
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylabel("udział akcji [%]")
    handles = [
        Rectangle((0, 0), 1, 1, color=last["color"], label="ze strzałem"),
        Rectangle((0, 0), 1, 1, color=pr.NO_ATTACK_COLOR, label="bez strzału"),
    ]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 0.92))
    style_title(ax, f"Rozkład wszystkich 31 akcji: FS 4, {last['label']} (skill 3)")
    fig.tight_layout()
    pr.save(fig, out, "actions")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument(
        "--out", type=Path, default=Path("docs/presentations/img/slides")
    )
    args = parser.parse_args()
    for fig in (
        fig_learning_fs,
        fig_diag_fs,
        fig_fs4_trajectory,
        fig_fs4_loss_q,
        fig_final,
        fig_skill,
        fig_actions,
    ):
        fig(args.results, args.out, args.runs)


if __name__ == "__main__":
    main()
