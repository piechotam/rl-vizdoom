"""Plot learning curves, loss/Q diagnostics, continuation runs, and evaluations.

Reads ``results/`` (written by ``train.py`` and ``evaluate.py``) plus ``runs/``
(TensorBoard event files for ``update/*`` scalars when ``updates.csv`` is not
present) and saves PDF + PNG figures to ``docs/presentations/img/``. Missing
inputs are skipped.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from src.metrics import TICS_PER_SECOND, describe

# Presentation palette (validated for CVD separation on the slide background)
INK = "#1F2328"
MUTED = "#646B75"
FAINT = "#D7D9DD"
PAPER = "#FAFAF8"
FS_COLORS = {2: "#3F6FB5", 4: "#D9480F", 8: "#1A9E8F"}
DQN_COLOR = FS_COLORS[4]
RANDOM_COLOR = "#646B75"
NO_ATTACK_COLOR = "#A9AEB6"
STAGE_COLORS = ["#D9480F", "#B42318", "#862E9C", "#5F3DC4", "#0B7285"]
SKILL5_CURR_COLOR = "#5F3DC4"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": FAINT,
        "axes.facecolor": PAPER,
        "figure.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": FAINT,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
    }
)


def read_csv(path: Path) -> dict[str, np.ndarray]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def read_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def read_tb_updates(tb_dir: Path) -> dict[str, np.ndarray] | None:
    """Extract ``update/*`` scalars from TensorBoard event files in ``tb_dir``."""
    if not tb_dir.exists() or not any(tb_dir.glob("events.out.tfevents.*")):
        return None
    ea = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0})
    ea.Reload()
    tags = [t for t in ea.Tags().get("scalars", []) if t.startswith("update/")]
    if not tags:
        return None

    series_by_tag: dict[str, dict[int, float]] = {}
    for tag in tags:
        # Keep the latest value per step if a run was restarted in the same dir
        by_step: dict[int, float] = {}
        for event in ea.Scalars(tag):
            by_step[int(event.step)] = float(event.value)
        series_by_tag[tag.removeprefix("update/")] = by_step

    anchor = "loss" if "loss" in series_by_tag else next(iter(series_by_tag))
    frames = sorted(series_by_tag[anchor])
    if not frames:
        return None

    data: dict[str, np.ndarray] = {"frames": np.array(frames, dtype=float)}
    for key, by_step in series_by_tag.items():
        data[key] = np.array([by_step.get(fr, np.nan) for fr in frames], dtype=float)
    return data


def read_updates(
    seed_dir: Path, runs_root: Path, run_rel: Path
) -> dict[str, np.ndarray] | None:
    """Read ``updates.csv`` if present and up-to-date, else fall back to TB ``runs/``."""
    csv_path = seed_dir / "updates.csv"
    csv_data = read_csv(csv_path) if csv_path.exists() else None
    tb_data = read_tb_updates(runs_root / run_rel / seed_dir.name)
    if csv_data is not None and tb_data is not None:
        return csv_data if csv_data["frames"][-1] >= tb_data["frames"][-1] else tb_data
    return csv_data if csv_data is not None else tb_data


def export_tb_updates(results: Path, runs_root: Path) -> None:
    """Export TensorBoard ``update/*`` scalars into ``results/dqn/**/updates.csv``."""
    dqn_root = results / "dqn"
    if not dqn_root.exists() or not runs_root.exists():
        return
    for seed_dir in sorted(dqn_root.glob("*/seed*")):
        if not seed_dir.is_dir():
            continue
        run_rel = Path(seed_dir.parent.name)
        tb_data = read_tb_updates(runs_root / run_rel / seed_dir.name)
        if tb_data is None:
            continue
        out_path = seed_dir / "updates.csv"
        keys = list(tb_data)
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for i in range(len(tb_data["frames"])):
                row = {
                    k: int(tb_data[k][i]) if k == "frames" else tb_data[k][i]
                    for k in keys
                }
                writer.writerow(row)
        print(f"exported {out_path} ({len(tb_data['frames'])} rows)")


def save(fig: Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_dir / name}.pdf/.png")


def fs_dirs(results: Path) -> dict[int, Path]:
    dirs = {}
    for d in sorted((results / "dqn").glob("fs*")):
        if d.name[2:].isdigit():
            dirs[int(d.name[2:])] = d
    return dirs


def _cont_order(name: str) -> tuple[int, str]:
    """Natural order for ``fs4_skill3_cont``, ``fs4_skill3_cont2``, ``cont3``, ..."""
    m = re.search(r"cont(\d*)$", name)
    if m is None:
        return (999, name)
    idx = int(m.group(1)) if m.group(1) else 1
    return (idx, name)


def fs4_chain_dirs(results: Path) -> list[tuple[str, Path]]:
    """Ordered FS 4 skill-3 trajectory directories: base ``fs4`` + ``fs4_skill3_cont*``."""
    dqn = results / "dqn"
    chain: list[tuple[str, Path]] = []
    base = dqn / "fs4"
    if base.exists() and any(base.glob("seed*/eval.csv")):
        chain.append(("od zera", base))
    conts = sorted(
        (
            d
            for d in dqn.glob("fs4_skill3_cont*")
            if d.is_dir() and any(d.glob("seed*/eval.csv"))
        ),
        key=lambda d: _cont_order(d.name),
    )
    for d in conts:
        idx, _ = _cont_order(d.name)
        label = "cont" if idx == 1 else f"cont{idx}"
        chain.append((label, d))
    return chain


def extra_dqn_variants(results: Path) -> list[tuple[str, str, Path]]:
    """Continuation / curriculum variants under ``results/dqn`` beyond ``fs2/4/8``."""
    dqn = results / "dqn"
    variants: list[tuple[str, str, Path]] = []
    conts = sorted(
        (d for d in dqn.glob("fs4_skill3_cont*") if d.is_dir()),
        key=lambda d: _cont_order(d.name),
    )
    for i, d in enumerate(conts, start=1):
        color = STAGE_COLORS[min(i, len(STAGE_COLORS) - 1)]
        short = "cont" if i == 1 else f"cont{i}"
        variants.append((f"DQN FS 4 ({short})", color, d))
    for d in sorted(dqn.glob("fs4_skill5_curr*")):
        if d.is_dir():
            variants.append(("DQN FS 4 (curr S5)", SKILL5_CURR_COLOR, d))
    return variants


def baseline_mean(results: Path, agent: str, metric: str) -> float | None:
    s = read_summary(results / agent / "summary.json")
    return None if s is None else s["across_seeds"][metric]["mean"]


def eval_metric_stats(eval_dir: Path, metric: str) -> dict[str, float] | None:
    """Read across-seed stats from ``summary.json``, computing ``timed_out`` from CSV if needed."""
    s = read_summary(eval_dir / "summary.json")
    if s is None:
        return None
    seeds = s.get("metadata", {}).get("seeds", [])
    bucket = "pooled" if len(seeds) == 1 else "across_seeds"
    if metric in s.get(bucket, {}):
        return s[bucket][metric]
    if metric in s.get("across_seeds", {}):
        return s["across_seeds"][metric]

    ep_csv = eval_dir / "episodes.csv"
    if metric == "timed_out" and ep_csv.exists():
        with open(ep_csv) as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return None
        by_seed: dict[str, list[float]] = {}
        for r in rows:
            val = 1.0 if r["timed_out"] in ("True", "1", "1.0") else 0.0
            by_seed.setdefault(r["seed"], []).append(val)
        if len(by_seed) == 1:
            return describe(np.array(next(iter(by_seed.values())), dtype=float))
        seed_means = np.array([np.mean(vs) for vs in by_seed.values()], dtype=float)
        return describe(seed_means)
    return None


# --- smoothing & layout helpers --------------------------------------------


def ema(y: np.ndarray, weight: float = 0.6) -> np.ndarray:
    """Exponential moving average, as TensorBoard's smoothing slider."""
    out = np.empty(len(y))
    last = y[0]
    for i, v in enumerate(y):
        if np.isnan(v):
            out[i] = last
        else:
            last = v if np.isnan(last) else weight * last + (1 - weight) * v
            out[i] = last
    return out


def rolling(r: np.ndarray, window: int) -> tuple[np.ndarray, int]:
    k = min(window, len(r))
    return np.convolve(r, np.ones(k) / k, mode="valid"), k


def grid_figure(n: int, ncols: int) -> tuple[Figure, list]:
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 2.4 * nrows))
    axes = list(np.ravel(axes))
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes[:n]


def finish_grid(fig: Figure, axes: list, name: str, out: Path) -> None:
    for ax in axes:
        ax.set_xlabel("klatki gry [mln]")
    handles, labels = [], []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=len(labels))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, out, name)


def _fmt_sci(v: float) -> str:
    s = f"{v:.0e}".replace("e-0", "e-").replace("e+0", "e")
    return s


def _stage_annotation(cfg_path: Path, stage_name: str) -> str:
    if not cfg_path.exists():
        return stage_name
    with open(cfg_path) as f:
        cfg = json.load(f)
    d = cfg.get("dqn", {})
    lr0, lr1 = d.get("lr"), d.get("lr_end")
    lr_str = _fmt_sci(lr0) if lr0 == lr1 else f"{_fmt_sci(lr0)}→{_fmt_sci(lr1)}"
    e0, e1 = d.get("eps_start"), d.get("eps_end")
    eps_str = f"{e0:g}" if e0 == e1 else f"{e0:g}→{e1:g}"
    return f"{stage_name}\nlr {lr_str}\nε {eps_str}"


# --- learning curves (FS 2 / 4 / 8) ----------------------------------------

CURVE_METRICS = {
    "attributed_kills": ("Zabójstwa przypisane agentowi", "attributed_kills", 1.0),
    "survival_s": ("Przeżycie [s]", "survival_time", 1 / TICS_PER_SECOND),
    "kills": ("Wszystkie zabójstwa (KILLCOUNT)", "kill_count", 1.0),
}


def plot_learning_curves(
    results: Path, out: Path, runs_root: Path | None = None
) -> None:
    del runs_root
    runs = {
        fs: [read_csv(p) for p in sorted(d.glob("seed*/eval.csv"))]
        for fs, d in fs_dirs(results).items()
    }
    runs = {fs: r for fs, r in runs.items() if r}
    if not runs:
        return
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
    for ax, (key, (title, base_key, base_scale)) in zip(
        axes, CURVE_METRICS.items(), strict=True
    ):
        for fs, seeds in runs.items():
            n = min(len(s["frames"]) for s in seeds)
            x = seeds[0]["frames"][:n] / 1e6
            ys = np.stack([s[key][:n] for s in seeds])
            color = FS_COLORS.get(fs, INK)
            ax.plot(x, ys.mean(0), color=color, lw=2, label=f"DQN, frame skip {fs}")
            if len(seeds) > 1:
                ax.fill_between(x, ys.min(0), ys.max(0), color=color, alpha=0.15, lw=0)
        for agent, color, ls, label in (
            ("random", RANDOM_COLOR, "--", "losowy"),
            ("no_attack", NO_ATTACK_COLOR, ":", "bez strzelania"),
        ):
            value = baseline_mean(results, agent, base_key)
            if value is not None:
                ax.axhline(value * base_scale, color=color, ls=ls, lw=1.2, label=label)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("klatki gry [mln]")
        ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        bbox_to_anchor=(0.5, -0.1),
    )
    fig.tight_layout()
    save(fig, out, "learning_curves")


def plot_train_reward(
    results: Path, out: Path, runs_root: Path | None = None, window: int = 100
) -> None:
    del runs_root
    runs = {
        fs: [read_csv(p) for p in sorted(d.glob("seed*/train_episodes.csv"))]
        for fs, d in fs_dirs(results).items()
    }
    runs = {fs: r for fs, r in runs.items() if r}
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(5, 3.0))
    for fs, seeds in runs.items():
        grid = np.linspace(0, max(s["frames"].max() for s in seeds), 200)
        curves = []
        for s in seeds:
            r = s["shaped_reward"]
            k = min(window, len(r))
            smooth = np.convolve(r, np.ones(k) / k, mode="valid")
            curves.append(np.interp(grid, s["frames"][k - 1 :], smooth, right=np.nan))
        ys = np.stack(curves)
        color = FS_COLORS.get(fs, INK)
        ax.plot(grid / 1e6, np.nanmean(ys, 0), color=color, lw=2, label=f"FS {fs}")
        if len(seeds) > 1:
            ax.fill_between(
                grid / 1e6,
                np.nanmin(ys, 0),
                np.nanmax(ys, 0),
                color=color,
                alpha=0.15,
                lw=0,
            )
    ax.set_title(
        f"Nagroda kształtowana (średnia krocząca, {window} epizodów)",
        fontsize=9,
        color=INK,
        loc="left",
    )
    ax.set_xlabel("klatki gry [mln]")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, out, "train_reward")


# --- loss, Q-values & entropy (FS 2 / 4 / 8) -------------------------------

UPDATE_PANELS = {
    "loss": "Strata TD (Huber)",
    "aux_loss": "Strata pomocnicza BCE (detekcja wroga)",
    "q_mean": "Średnia wartość Q(s, a)",
    "grad_norm": "Norma gradientu (przed przycięciem)",
    "aux_acc_enemy_visible": "Trafność detekcji: wróg w kadrze",
    "aux_acc_enemy_in_crosshair": "Trafność detekcji: wróg na celowniku",
}


def _fs_updates(
    results: Path, runs_root: Path
) -> dict[int, list[dict[str, np.ndarray]]]:
    out: dict[int, list[dict[str, np.ndarray]]] = {}
    for fs, d in fs_dirs(results).items():
        series = []
        for seed_dir in sorted(d.glob("seed*")):
            if seed_dir.is_dir():
                u = read_updates(seed_dir, runs_root, Path(d.name))
                if u is not None:
                    series.append(u)
        if series:
            out[fs] = series
    return out


def plot_loss_and_q(results: Path, out: Path, runs_root: Path = Path("runs")) -> None:
    """Slide-ready 2x2 diagnostic plot: TD loss, aux BCE loss, mean Q, and action entropy."""
    upd_runs = _fs_updates(results, runs_root)
    eval_runs = {
        fs: [read_csv(p) for p in sorted(d.glob("seed*/eval.csv"))]
        for fs, d in fs_dirs(results).items()
    }
    eval_runs = {fs: r for fs, r in eval_runs.items() if r}
    if not upd_runs and not eval_runs:
        return

    fig, axes_arr = plt.subplots(2, 2, figsize=(9.6, 5.0))
    axes = list(np.ravel(axes_arr))
    upd_specs = [
        ("loss", "Strata TD (Huber)"),
        ("aux_loss", "Strata pomocnicza BCE (detekcja wroga)"),
        ("q_mean", "Średnia wartość Q(s, a)"),
    ]
    for ax, (key, title) in zip(axes[:3], upd_specs, strict=True):
        for fs, seeds in upd_runs.items():
            valid = [s for s in seeds if key in s]
            if not valid:
                continue
            n = min(len(s["frames"]) for s in valid)
            x = valid[0]["frames"][:n] / 1e6
            y = np.nanmean(np.stack([s[key][:n] for s in valid]), axis=0)
            color = FS_COLORS.get(fs, INK)
            ax.plot(x, y, color=color, lw=0.6, alpha=0.28)
            ax.plot(x, ema(y, 0.75), color=color, lw=1.9, label=f"FS {fs}")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("klatki gry [mln]")

    # Panel 4: Action entropy across FS 2 / 4 / 8
    ax_ent = axes[3]
    for fs, seeds in eval_runs.items():
        n = min(len(s["frames"]) for s in seeds)
        x = seeds[0]["frames"][:n] / 1e6
        y = np.stack([s["action_entropy"][:n] for s in seeds]).mean(0)
        color = FS_COLORS.get(fs, INK)
        ax_ent.plot(x, y, color=color, lw=0.6, alpha=0.28)
        ax_ent.plot(x, ema(y, 0.6), color=color, lw=1.9, label=f"FS {fs}")
    ax_ent.axhline(
        np.log2(31),
        color=RANDOM_COLOR,
        ls="--",
        lw=1.1,
        label="rozkład jednostajny (log₂31)",
    )
    ax_ent.set_title("Entropia akcji [bity] (eval)", fontsize=9, color=INK, loc="left")
    ax_ent.set_xlabel("klatki gry [mln]")
    ax_ent.set_ylim(bottom=0)

    handles, labels = [], []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=len(labels),
            bbox_to_anchor=(0.5, -0.02),
        )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out, "loss_and_q")


def plot_update_metrics(
    results: Path, out: Path, runs_root: Path = Path("runs")
) -> None:
    """Every ``update/*`` scalar from TensorBoard / ``updates.csv``."""
    upd_runs = _fs_updates(results, runs_root)
    if not upd_runs:
        return
    fig, axes = grid_figure(len(UPDATE_PANELS), 3)
    for ax, (key, title) in zip(axes, UPDATE_PANELS.items(), strict=True):
        for fs, seeds in upd_runs.items():
            valid = [s for s in seeds if key in s]
            if not valid:
                continue
            n = min(len(s["frames"]) for s in valid)
            x = valid[0]["frames"][:n] / 1e6
            y = np.nanmean(np.stack([s[key][:n] for s in valid]), axis=0)
            color = FS_COLORS.get(fs, INK)
            ax.plot(x, y, color=color, lw=0.6, alpha=0.28)
            ax.plot(x, ema(y, 0.75), color=color, lw=1.8, label=f"FS {fs}")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    finish_grid(fig, axes, "update_metrics", out)


# --- full FS 4 trajectory (0 -> 10M -> 20M -> 30M+) ------------------------


def _load_fs4_stages(results: Path, runs_root: Path) -> list[dict]:
    stages: list[dict] = []
    offset = 0.0
    for idx, (stage_name, d) in enumerate(fs4_chain_dirs(results)):
        eval_files = sorted(d.glob("seed*/eval.csv"))
        if not eval_files:
            continue
        seed_dir = eval_files[0].parent
        ev = read_csv(eval_files[0])
        tr_path = seed_dir / "train_episodes.csv"
        tr = read_csv(tr_path) if tr_path.exists() else None
        upd = read_updates(seed_dir, runs_root, Path(d.name))
        span = float(ev["frames"][-1])
        stages.append(
            {
                "idx": idx,
                "name": stage_name,
                "dir": d,
                "seed_dir": seed_dir,
                "offset": offset,
                "end": offset + span,
                "color": STAGE_COLORS[min(idx, len(STAGE_COLORS) - 1)],
                "annotation": _stage_annotation(seed_dir / "config.json", stage_name),
                "eval": ev,
                "train": tr,
                "updates": upd,
            }
        )
        offset += span
    return stages


def _draw_stage_boundaries(
    ax,
    stages: list[dict],
    annotate: bool = False,
    all_boundaries: list[dict] | None = None,
) -> None:
    bounds = all_boundaries if all_boundaries is not None else stages
    for st in bounds[1:]:
        ax.axvline(st["offset"] / 1e6, color=MUTED, ls="--", lw=0.9, alpha=0.55)
    if annotate:
        for st in stages:
            mid_x = (st["offset"] + st["end"]) / 2 / 1e6
            ax.annotate(
                st["annotation"],
                xy=(mid_x, 0.97),
                xycoords=("data", "axes fraction"),
                ha="center",
                va="top",
                fontsize=7,
                color=st["color"],
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": PAPER,
                    "edgecolor": FAINT,
                    "alpha": 0.92,
                    "lw": 0.6,
                },
            )


def plot_fs4_continuation(
    results: Path, out: Path, runs_root: Path = Path("runs")
) -> None:
    """Full FS 4 skill-3 trajectory (0->10M->20M->30M+) with lr/eps stage markers."""
    stages = _load_fs4_stages(results, runs_root)
    if len(stages) < 2:
        return

    fig, axes_arr = plt.subplots(2, 2, figsize=(10.6, 5.6), sharex=True)
    axes = list(np.ravel(axes_arr))
    ax_kills, ax_surv, ax_to, ax_rew = axes

    for st in stages:
        ev = st["eval"]
        x = (st["offset"] + ev["frames"]) / 1e6
        c = st["color"]
        stage_span = f"{st['offset'] / 1e6:.0f}–{st['end'] / 1e6:g}M ({st['name']})"

        # 1. Attributed kills + peak marker
        yk = ev["attributed_kills"]
        ax_kills.plot(x, yk, color=c, lw=0.65, alpha=0.28)
        ax_kills.plot(x, ema(yk, 0.6), color=c, lw=2.0, label=stage_span)
        best_i = int(np.argmax(yk))
        ax_kills.scatter(
            [x[best_i]], [yk[best_i]], color=c, s=22, zorder=5, edgecolors=PAPER, lw=0.6
        )

        # 2. Survival [s]
        ys = ev["survival_s"]
        ax_surv.plot(x, ys, color=c, lw=0.65, alpha=0.28)
        ax_surv.plot(x, ema(ys, 0.6), color=c, lw=2.0)

        # 3. Timeout rate [%]
        yt = ev["timeout_rate"] * 100.0
        ax_to.plot(x, yt, color=c, lw=0.65, alpha=0.28)
        ax_to.plot(x, ema(yt, 0.6), color=c, lw=2.0)

        # 4. Rolling shaped training reward
        tr = st["train"]
        if tr is not None and len(tr["shaped_reward"]) > 0:
            smooth, k = rolling(tr["shaped_reward"], 100)
            tx = (st["offset"] + tr["frames"][k - 1 :]) / 1e6
            ax_rew.plot(tx, smooth, color=c, lw=1.8)

    # Reference lines
    rnd_k = baseline_mean(results, "random", "attributed_kills")
    if rnd_k is not None:
        ax_kills.axhline(rnd_k, color=RANDOM_COLOR, ls=":", lw=1.1)
    ax_surv.axhline(
        120.0, color=MUTED, ls=":", lw=1.1, label="limit czasu epizodu (120 s)"
    )

    ax_kills.set_title(
        "Zabójstwa przypisane agentowi (eval)", fontsize=9, color=INK, loc="left"
    )
    ax_surv.set_title(
        "Przeżycie [s] (eval, limit 120 s)", fontsize=9, color=INK, loc="left"
    )
    ax_to.set_title(
        "Udział epizodów do limitu czasu [%] (eval)", fontsize=9, color=INK, loc="left"
    )
    ax_rew.set_title(
        "Nagroda kształtowana (trening, średnia krocząca 100 ep.)",
        fontsize=9,
        color=INK,
        loc="left",
    )

    ax_kills.set_ylim(
        0, max(st["eval"]["attributed_kills"].max() for st in stages) * 1.28
    )
    ax_surv.set_ylim(0, 145)
    ax_to.set_ylim(
        0,
        max(65.0, max(st["eval"]["timeout_rate"].max() * 100 for st in stages) * 1.15),
    )
    x_right = stages[-1]["end"] / 1e6 + max(
        1.0, 3.0 - (stages[-1]["end"] - stages[-1]["offset"]) / 1e6 * 0.5
    )
    ax_kills.set_xlim(-0.8, x_right)

    _draw_stage_boundaries(ax_kills, stages, annotate=True)
    _draw_stage_boundaries(ax_surv, stages, annotate=True)
    _draw_stage_boundaries(ax_to, stages, annotate=False)
    _draw_stage_boundaries(ax_rew, stages, annotate=False)

    for ax in (ax_to, ax_rew):
        ax.set_xlabel("łączny budżet klatek gry [mln]")

    handles, labels = ax_kills.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out, "fs4_continuation")


def plot_fs4_continuation_loss_q(
    results: Path, out: Path, runs_root: Path = Path("runs")
) -> None:
    """TD loss, aux BCE loss, and mean Q across the FS 4 continuation trajectory."""
    stages = _load_fs4_stages(results, runs_root)
    active = [st for st in stages if st["updates"] is not None]
    if not active:
        return

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3), sharex=True)
    specs = [
        ("loss", "Strata TD (Huber)"),
        ("aux_loss", "Strata pomocnicza BCE"),
        ("q_mean", "Średnia wartość Q(s, a)"),
    ]
    x_left = active[0]["offset"] / 1e6 - 0.8
    x_right = active[-1]["end"] / 1e6 + max(
        1.0, 3.0 - (active[-1]["end"] - active[-1]["offset"]) / 1e6 * 0.5
    )
    for ax, (key, title) in zip(axes, specs, strict=True):
        ymin, ymax = np.inf, 0.0
        for st in active:
            upd = st["updates"]
            if upd is None or key not in upd:
                continue
            x = (st["offset"] + upd["frames"]) / 1e6
            y = upd[key]
            c = st["color"]
            stage_span = f"{st['offset'] / 1e6:.0f}–{st['end'] / 1e6:g}M ({st['name']})"
            ax.plot(x, y, color=c, lw=0.6, alpha=0.25)
            ax.plot(x, ema(y, 0.75), color=c, lw=1.9, label=stage_span)
            ymin = min(ymin, float(np.nanmin(y)))
            ymax = max(ymax, float(np.nanmax(y)))
        if ymax > ymin:
            span = ymax - ymin
            ax.set_ylim(ymin - span * 0.06, ymax + span * 0.34)
        ax.set_xlim(x_left, x_right)
        _draw_stage_boundaries(
            ax, active, annotate=(ax is axes[0]), all_boundaries=active
        )
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("łączny budżet klatek gry [mln]")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=len(labels),
            bbox_to_anchor=(0.5, -0.08),
        )
    fig.tight_layout()
    save(fig, out, "fs4_continuation_loss_q")


# --- timeout_rate dedicated plot & statistics ------------------------------


def plot_timeout_rate(results: Path, out: Path, runs_root: Path = Path("runs")) -> None:
    """Dedicated plot for episode timeout rate (surviving the full 4200 tics / 120 s)."""
    stages = _load_fs4_stages(results, runs_root)
    fs_eval = {
        fs: [read_csv(p) for p in sorted(d.glob("seed*/eval.csv"))]
        for fs, d in fs_dirs(results).items()
    }
    fs_eval = {fs: r for fs, r in fs_eval.items() if r}
    if not fs_eval and not stages:
        return

    fig, (ax_curve, ax_bar) = plt.subplots(
        1, 2, figsize=(10.4, 3.4), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    # Left panel: training evolution across FS 2 / 8 (0-10M) and FS 4 chain (0-30M+)
    for fs in sorted(fs_eval):
        if fs == 4 and len(stages) >= 2:
            continue
        seeds = fs_eval[fs]
        n = min(len(s["frames"]) for s in seeds)
        x = seeds[0]["frames"][:n] / 1e6
        y = np.stack([s["timeout_rate"][:n] * 100.0 for s in seeds]).mean(0)
        c = FS_COLORS.get(fs, INK)
        ax_curve.plot(x, y, color=c, lw=0.55, alpha=0.25)
        ax_curve.plot(x, ema(y, 0.6), color=c, lw=1.8, label=f"FS {fs} (0–10M)")

    for st in stages:
        ev = st["eval"]
        x = (st["offset"] + ev["frames"]) / 1e6
        y = ev["timeout_rate"] * 100.0
        c = st["color"]
        label = f"FS 4: {st['offset'] / 1e6:.0f}–{st['end'] / 1e6:g}M ({st['name']})"
        ax_curve.plot(x, y, color=c, lw=0.6, alpha=0.25)
        ax_curve.plot(x, ema(y, 0.6), color=c, lw=2.0, label=label)

    if len(stages) >= 2:
        _draw_stage_boundaries(ax_curve, stages, annotate=False)
    ax_curve.set_title(
        "Ewolucja odsetka epizodów do limitu 120 s (eval)",
        fontsize=9,
        color=INK,
        loc="left",
    )
    ax_curve.set_xlabel("klatki gry [mln]")
    ax_curve.set_ylabel("timeout_rate [%]")
    ax_curve.set_ylim(bottom=0)
    ax_curve.legend(loc="upper left", fontsize=7.5)

    # Right panel: comparison across baselines, FS 2/4/8, and FS 4 continuation stages
    bars: list[tuple[str, str, float, float, float]] = []
    for agent, color, label in (
        ("random", RANDOM_COLOR, "losowy"),
        ("no_attack", NO_ATTACK_COLOR, "bez strzelania"),
    ):
        st_to = eval_metric_stats(results / agent, "timed_out")
        if st_to is not None:
            bars.append(
                (
                    label,
                    color,
                    st_to["mean"] * 100,
                    st_to["ci_low"] * 100,
                    st_to["ci_high"] * 100,
                )
            )

    for fs, d in fs_dirs(results).items():
        if fs == 4 and len(stages) >= 2:
            continue
        st_to = eval_metric_stats(d / "eval_skill3", "timed_out")
        if st_to is not None:
            bars.append(
                (
                    f"DQN FS {fs}",
                    FS_COLORS.get(fs, INK),
                    st_to["mean"] * 100,
                    st_to["ci_low"] * 100,
                    st_to["ci_high"] * 100,
                )
            )

    for st in stages:
        d = st["dir"]
        st_to = eval_metric_stats(d / "eval_skill3", "timed_out")
        if st_to is not None:
            tag = "10M" if st["idx"] == 0 else st["name"]
            bars.append(
                (
                    f"FS 4 ({tag})",
                    st["color"],
                    st_to["mean"] * 100,
                    st_to["ci_low"] * 100,
                    st_to["ci_high"] * 100,
                )
            )
        else:
            ev = st["eval"]
            best_i = int(np.argmax(ev["attributed_kills"]))
            best_to = float(ev["timeout_rate"][best_i] * 100.0)
            tag = "10M*" if st["idx"] == 0 else f"{st['name']}*"
            bars.append((f"FS 4 ({tag})", st["color"], best_to, best_to, best_to))

    if bars:
        x_idx = np.arange(len(bars))
        ymax = max(b[4] for b in bars) if bars else 10.0
        for i, (_lbl, color, mean, lo, hi) in enumerate(bars):
            ax_bar.bar(i, mean, width=0.68, color=color, edgecolor=PAPER, lw=1.8)
            if hi > lo:
                err = [[max(0.0, mean - lo)], [max(0.0, hi - mean)]]
                ax_bar.errorbar(i, mean, yerr=err, color=INK, lw=1, capsize=3)
            ax_bar.text(
                i,
                hi + max(0.8, ymax * 0.02),
                f"{mean:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=INK,
            )
        ax_bar.set_xticks(
            x_idx, [b[0] for b in bars], rotation=28, ha="right", fontsize=7.5
        )
        ax_bar.set_ylim(0, max(15.0, ymax * 1.22))
        ax_bar.set_ylabel("epizody przetrwane do końca [%]")
        has_star = any(b[0].endswith("*)") for b in bars)
        subtitle = " (* best.pt z eval treningowej)" if has_star else ""
        ax_bar.set_title(
            f"Porównanie wariantów na skill 3{subtitle}",
            fontsize=9,
            color=INK,
            loc="left",
        )

    fig.tight_layout()
    save(fig, out, "timeout_rate")


# --- TensorBoard-style grids (eval/*, train/*) -----------------------------


def accuracy(s: dict[str, np.ndarray]) -> np.ndarray:
    return np.divide(
        s["hits"] * 100, s["shots"], out=np.zeros_like(s["hits"]), where=s["shots"] > 0
    )


EVAL_PANELS = {
    "Zabójstwa przypisane agentowi": lambda s: s["attributed_kills"],
    "Wszystkie zabójstwa": lambda s: s["kills"],
    "Przeżycie [s]": lambda s: s["survival_s"],
    "Nagroda z gry": lambda s: s["game_reward"],
    "Trafienia": lambda s: s["hits"],
    "Strzały": lambda s: s["shots"],
    "Celność [%]": accuracy,
    "Entropia akcji": lambda s: s["action_entropy"],
    "Odsetek epizodów do limitu czasu": lambda s: s["timeout_rate"],
}


def plot_eval_metrics(results: Path, out: Path, runs_root: Path | None = None) -> None:
    """Every ``eval/*`` scalar: raw (thin) and EMA-smoothed (bold)."""
    del runs_root
    runs = {
        fs: [read_csv(p) for p in sorted(d.glob("seed*/eval.csv"))]
        for fs, d in fs_dirs(results).items()
    }
    runs = {fs: r for fs, r in runs.items() if r}
    if not runs:
        return
    fig, axes = grid_figure(len(EVAL_PANELS), 3)
    for ax, (title, get) in zip(axes, EVAL_PANELS.items(), strict=True):
        for fs, seeds in runs.items():
            n = min(len(s["frames"]) for s in seeds)
            x = seeds[0]["frames"][:n] / 1e6
            y = np.stack([get(s)[:n] for s in seeds]).mean(0)
            color = FS_COLORS.get(fs, INK)
            ax.plot(x, y, color=color, lw=0.6, alpha=0.3)
            ax.plot(x, ema(y), color=color, lw=1.8, label=f"FS {fs}")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    finish_grid(fig, axes, "eval_metrics", out)


TRAIN_PANELS = {
    "shaped_reward": "Nagroda kształtowana",
    "game_reward": "Nagroda z gry",
    "attributed_kills": "Zabójstwa przypisane agentowi",
    "kills": "Wszystkie zabójstwa",
    "survival_s": "Przeżycie [s]",
    "epsilon": "Epsilon (eksploracja)",
}

REWARD_PANELS = {
    "r_kill": "Zabójstwo",
    "r_damage_dealt": "Zadane obrażenia",
    "r_hit": "Trafienie",
    "r_missed_shot": "Chybiony strzał",
    "r_health_lost": "Utrata zdrowia",
    "r_death": "Śmierć",
    "r_health_gained": "Zebrane zdrowie",
    "r_armor_collected": "Zebrany pancerz",
    "r_ammo_collected": "Zebrana amunicja",
    "r_distance": "Przebyty dystans",
}


def plot_train_grid(
    results: Path,
    out: Path,
    panels: dict[str, str],
    name: str,
    ncols: int,
    window: int = 100,
) -> None:
    """Per-episode ``train/*`` scalars, rolling mean over ``window`` episodes."""
    runs = {
        fs: [read_csv(p) for p in sorted(d.glob("seed*/train_episodes.csv"))]
        for fs, d in fs_dirs(results).items()
    }
    runs = {fs: r for fs, r in runs.items() if r}
    if not runs:
        return
    fig, axes = grid_figure(len(panels), ncols)
    for ax, (key, title) in zip(axes, panels.items(), strict=True):
        for fs, seeds in runs.items():
            grid = np.linspace(0, max(s["frames"].max() for s in seeds), 300)
            curves = []
            for s in seeds:
                smooth, k = rolling(s[key], window)
                curves.append(
                    np.interp(grid, s["frames"][k - 1 :], smooth, right=np.nan)
                )
            ax.plot(
                grid / 1e6,
                np.nanmean(np.stack(curves), 0),
                color=FS_COLORS.get(fs, INK),
                lw=1.8,
                label=f"FS {fs}",
            )
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    fig.suptitle(
        f"Trening: średnia krocząca z {window} epizodów",
        fontsize=9,
        color=MUTED,
        x=0.01,
        ha="left",
    )
    finish_grid(fig, axes, name, out)


def plot_train_metrics(results: Path, out: Path, runs_root: Path | None = None) -> None:
    del runs_root
    plot_train_grid(results, out, TRAIN_PANELS, "train_metrics", ncols=3)


def plot_reward_components(
    results: Path, out: Path, runs_root: Path | None = None
) -> None:
    del runs_root
    plot_train_grid(results, out, REWARD_PANELS, "reward_components", ncols=5)


# --- final evaluation (including cont variants when evaluated) -------------

BAR_METRICS = {
    "attributed_kills": ("Zabójstwa przypisane", 1.0),
    "kill_count": ("Wszystkie zabójstwa", 1.0),
    "survival_time": ("Przeżycie [s]", 1 / TICS_PER_SECOND),
}


def plot_final_comparison(
    results: Path, out: Path, runs_root: Path | None = None
) -> None:
    del runs_root
    entries: list[tuple[str, str, dict]] = []
    for agent, color, label in (
        ("random", RANDOM_COLOR, "losowy"),
        ("no_attack", NO_ATTACK_COLOR, "bez strzelania"),
    ):
        s = read_summary(results / agent / "summary.json")
        if s:
            entries.append((label, color, s))
    for fs, d in fs_dirs(results).items():
        s = read_summary(d / "eval_skill3" / "summary.json")
        if s:
            entries.append((f"DQN FS {fs}", FS_COLORS.get(fs, INK), s))
    for label, color, d in extra_dqn_variants(results):
        s = read_summary(d / "eval_skill3" / "summary.json")
        if s:
            entries.append((label, color, s))
    if not any(label.startswith("DQN") for label, _, _ in entries):
        return
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.9))
    for ax, (key, (title, scale)) in zip(axes, BAR_METRICS.items(), strict=True):
        x = np.arange(len(entries))
        ymax = 0.0
        for i, (_label, color, s) in enumerate(entries):
            st = s["across_seeds"][key]
            mean = st["mean"] * scale
            err = [[mean - st["ci_low"] * scale], [st["ci_high"] * scale - mean]]
            ax.bar(i, mean, width=0.7, color=color, edgecolor=PAPER, lw=2)
            ax.errorbar(i, mean, yerr=err, color=INK, lw=1, capsize=3)
            top = st["ci_high"] * scale
            ymax = max(ymax, top)
            ax.text(
                i,
                top,
                f"{mean:.2f}",
                ha="center",
                va="bottom",
                fontsize=7,
                color=MUTED,
            )
        if ymax > 0:
            ax.set_ylim(top=ymax * 1.14)
        ax.set_xticks(x, [e[0] for e in entries], rotation=30, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    save(fig, out, "final_comparison")


def plot_skill(results: Path, out: Path, runs_root: Path | None = None) -> None:
    del runs_root

    def series(get_dir) -> tuple[list[int], dict[str, list[float]]]:
        skills, values = [], {k: [] for k in BAR_METRICS}
        for skill in range(1, 6):
            s = read_summary(get_dir(skill) / "summary.json")
            if s is None:
                continue
            skills.append(skill)
            for k, (_, scale) in BAR_METRICS.items():
                values[k].append(s["across_seeds"][k]["mean"] * scale)
        return skills, values

    lines = [
        (
            series(lambda k, d=d: d / f"eval_skill{k}"),
            FS_COLORS.get(fs, INK),
            "-",
            f"DQN FS {fs}",
        )
        for fs, d in fs_dirs(results).items()
    ]
    for label, color, d in extra_dqn_variants(results):
        ser = series(lambda k, d=d: d / f"eval_skill{k}")
        if len(ser[0]) >= 2:
            lines.append((ser, color, "-.", label))
    if not any(len(skills) >= 2 for (skills, _), *_ in lines):
        return
    rnd = series(lambda k: results / "random" / ("" if k == 3 else f"skill{k}"))
    lines.append((rnd, RANDOM_COLOR, "--", "losowy"))
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.9))
    for ax, (key, (title, _)) in zip(axes, BAR_METRICS.items(), strict=True):
        for (skills, values), color, ls, label in lines:
            if skills:
                ax.plot(
                    skills,
                    values[key],
                    color=color,
                    ls=ls,
                    lw=2,
                    marker="o",
                    ms=5,
                    label=label,
                )
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("doom_skill")
        ax.set_xticks(range(1, 6))
        ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(len(labels), 5),
        bbox_to_anchor=(0.5, -0.12),
    )
    fig.tight_layout()
    save(fig, out, "skill_comparison")


def plot_actions(results: Path, out: Path, runs_root: Path | None = None) -> None:
    del runs_root

    def load(path: Path) -> dict[str, float] | None:
        s = read_summary(path)
        if s is None:
            return None
        total = sum(s.values())
        return {k: v / total for k, v in s.items()}

    dqn = load(results / "dqn" / "fs4" / "eval_skill3" / "action_counts.json")
    dqn_label = "DQN (FS 4, 10M)"
    # Also overlay latest evaluated cont run if available
    cont_counts: tuple[str, str, dict[str, float]] | None = None
    for label, color, d in extra_dqn_variants(results):
        if "curr" in d.name:
            continue
        c_dict = load(d / "eval_skill3" / "action_counts.json")
        if c_dict is not None:
            cont_counts = (label, color, c_dict)

    rnd = load(results / "random" / "action_counts.json")
    if dqn is None and cont_counts is None:
        return
    primary = cont_counts[2] if cont_counts is not None else dqn
    assert primary is not None
    names = sorted(primary, key=lambda k: primary[k])
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(5.2, 6))
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    if cont_counts is not None and dqn is not None:
        ax.barh(
            y + 0.25,
            [cont_counts[2][n] * 100 for n in names],
            0.25,
            color=cont_counts[1],
            label=cont_counts[0],
        )
        ax.barh(
            y,
            [dqn[n] * 100 for n in names],
            0.25,
            color=DQN_COLOR,
            alpha=0.75,
            label=dqn_label,
        )
        if rnd:
            ax.barh(
                y - 0.25,
                [rnd[n] * 100 for n in names],
                0.25,
                color=RANDOM_COLOR,
                label="losowy",
            )
    else:
        assert dqn is not None
        ax.barh(
            y + 0.2,
            [dqn[n] * 100 for n in names],
            0.4,
            color=DQN_COLOR,
            label="DQN (FS 4)",
        )
        if rnd:
            ax.barh(
                y - 0.2,
                [rnd[n] * 100 for n in names],
                0.4,
                color=RANDOM_COLOR,
                label="losowy",
            )
    ax.set_yticks(y, names, fontsize=7)
    ax.set_xlabel("udział akcji [%]")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, out, "action_histogram")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("docs/presentations/img"))
    parser.add_argument(
        "--export-tb-csv",
        action="store_true",
        help="Export TensorBoard update/* scalars into results/dqn/**/updates.csv",
    )
    args = parser.parse_args()
    if args.export_tb_csv:
        export_tb_updates(args.results, args.runs)
    for plot in (
        plot_learning_curves,
        plot_train_reward,
        plot_loss_and_q,
        plot_update_metrics,
        plot_fs4_continuation,
        plot_fs4_continuation_loss_q,
        plot_timeout_rate,
        plot_eval_metrics,
        plot_train_metrics,
        plot_reward_components,
        plot_final_comparison,
        plot_skill,
        plot_actions,
    ):
        plot(args.results, args.out, args.runs)


if __name__ == "__main__":
    main()
