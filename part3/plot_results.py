"""Draw the Experiment 1 and 2 figures from saved CSV and JSON files.

Replotting reads the recorded results; it never trains or changes the model.
"""

import csv
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "atnlp-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from configs.settings import MILESTONES, TRAIN_EVERY, SMOKE_TEST, get_run_dir
from part3.utils import blimp_result_dir, check_arguments

# These names only control stable colors; every category found in results is plotted.
CATEGORY_ORDER = [
    "anaphor_agreement", "argument_structure", "binding", "control_raising",
    "determiner_noun_agreement", "ellipsis", "filler_gap_dependency", "irregular_forms",
    "island_effects", "npi_licensing", "quantifiers", "s-selection", "subject_verb_agreement",
]


def read_csv(path):
    """Read saved metric rows; numerical strings are converted when plotting."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save_plot(fig, path):
    """Save a figure at readable resolution and release its plotting memory."""
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def sample_training_rows(rows, every):
    """Keep every Nth update, both endpoints and the lowest training loss.

    Keeping the minimum explicitly makes the blue line pass through its star,
    even when that optimizer step is between the regularly displayed points.
    """
    if every < 1:
        raise ValueError("The plotting interval must be positive.")
    minimum_step = int(min(rows, key=lambda row: float(row["training_loss"]))["global_step"])
    selected = []
    for i, row in enumerate(rows):
        step = int(row["global_step"])
        if i == 0 or i == len(rows) - 1 or step % every == 0 or step == minimum_step:
            selected.append(row)
    return selected


def annotate_minimum(ax, rows, column, label, color, position, alignment):
    """Mark the lowest recorded loss with a star and a box showing its step."""
    if not rows:
        return
    best = min(rows, key=lambda row: float(row[column]))
    step, value = int(best["global_step"]), float(best[column])
    ax.scatter([step], [value], marker="*", s=145, color=color,
               edgecolors="#172b3a", linewidths=.9, zorder=5)
    ax.annotate(
        f"{label} min {value:.3f}\n(step {step})", xy=(step, value),
        xytext=position, textcoords="axes fraction", ha=alignment, va="bottom",
        fontsize=9, color=color,
        bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": color, "alpha": .95},
        arrowprops={"arrowstyle": "-", "color": color, "lw": .9}, zorder=6,
    )


def plot_losses(run_dir, output_dir=None, train_every=TRAIN_EVERY):
    """Plot epoch one and all recorded epochs, using optimizer step on the x axis.

    Training points are batch token means; validation points are means over the
    full held-out split. The display interval changes neither the CSV nor the
    training process. Each figure marks its own lowest recorded values.
    """
    run_dir = Path(run_dir)
    output = Path(output_dir or run_dir / "figures")
    output.mkdir(parents=True, exist_ok=True)
    training = read_csv(run_dir / "train_steps.csv")
    validation = read_csv(run_dir / "validation.csv")
    smoke = json.loads((run_dir / "config.json").read_text())["smoke_test"]
    paths = []

    for first_only, filename in [(True, "loss_epoch_01.png"), (False, "loss_all_epochs.png")]:
        tr = [row for row in training if not first_only or int(row["epoch"]) == 1]
        va = [row for row in validation if not first_only or int(row["epoch"]) <= 1]
        if not tr:
            continue
        displayed = sample_training_rows(tr, train_every)
        fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
        label = "Training batch loss" if train_every == 1 else f"Training batch loss (every {train_every} steps + minimum)"
        ax.plot([int(r["global_step"]) for r in displayed],
                [float(r["training_loss"]) for r in displayed],
                color="#2675aa", linewidth=.8, label=label)
        ax.plot([int(r["global_step"]) for r in va],
                [float(r["validation_loss"]) for r in va],
                "o-", color="#d07836", markersize=3, label="Validation token mean")
        title = "First epoch" if first_only else "Training and validation loss"
        ax.set(xlabel="Optimizer step", ylabel="Cross-entropy (nats per token)",
               title=("SMOKE TEST — " if smoke else "") + title)
        annotate_minimum(ax, tr, "training_loss", "Train", "#2675aa", (.61, .07), "center")
        annotate_minimum(ax, va, "validation_loss", "Validation", "#d07836", (.98, .24), "right")
        ax.text(.015, .025, "Stars: minima over all recorded values",
                transform=ax.transAxes, fontsize=7.5, color="#536576")
        ax.legend()
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        paths.append(save_plot(fig, output / filename))
    return paths


def plot_categories(summary, output):
    """Draw category accuracy, its macro mean, and the 50 percent chance line."""
    groups = summary["by_linguistics_term"]
    names = sorted(groups)
    values = [100 * groups[name]["accuracy"] for name in names]
    palette = plt.get_cmap("tab20")
    colors = []
    for i, name in enumerate(names):
        index = CATEGORY_ORDER.index(name) if name in CATEGORY_ORDER else i % 20
        colors.append(palette(index))

    fig, ax = plt.subplots(figsize=(11.5, max(4.5, len(names) * .4)), layout="constrained")
    bars = ax.barh([n.replace("_", " ") for n in names], values, color=colors)
    ax.bar_label(bars, labels=[f"{v:.1f}" for v in values],
                 padding=3, fontsize=8, color="#536576")
    ax.axvline(50, color="#999999", ls="--", lw=1, label="Chance (50%)", zorder=0)
    mean = 100 * summary["macro_category_accuracy"]
    ax.axvline(mean, color="#333333", ls="--", lw=1,
                label=f"Category mean ({mean:.1f}%)", zorder=0)
    diagnostic = summary["smoke_test"] or not summary["complete_benchmark"]
    title = f"BLiMP after epoch {summary['epoch']}"
    ax.set(xlim=(0, 105), xticks=range(0, 101, 20), xlabel="Pair accuracy (%)",
           title=("DIAGNOSTIC — " if diagnostic else "") + title)
    ax.invert_yaxis()
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    return save_plot(fig, output / f"blimp_epoch_{summary['epoch']:02d}.png")


def plot_comparison(summaries, output):
    """Place checkpoints side by side within each linguistic category."""
    names = set()
    for summary in summaries:
        names.update(summary["by_linguistics_term"])
    names = sorted(names)
    positions = np.arange(len(names))
    height = .8 / len(summaries)
    fig, ax = plt.subplots(figsize=(10, max(4.5, len(names) * .45)), layout="constrained")

    for i, summary in enumerate(summaries):
        values = [100 * summary["by_linguistics_term"].get(name, {}).get("accuracy", float("nan"))
                  for name in names]
        offset = (i - (len(summaries) - 1) / 2) * height
        ax.barh(positions + offset, values, height, label=f"Epoch {summary['epoch']}")
    diagnostic = any(s["smoke_test"] or not s["complete_benchmark"] for s in summaries)
    ax.set_yticks(positions, [n.replace("_", " ") for n in names])
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="Pair accuracy (%)",
           title=("DIAGNOSTIC — " if diagnostic else "") + "BLiMP checkpoint comparison")
    ax.axvline(50, color="gray", ls="--", lw=1)
    ax.legend()
    ax.grid(axis="x", alpha=.2)
    return save_plot(fig, output / "blimp_comparison.png")


def plot_blimp(summary_paths, output_dir):
    """Read evaluation summaries and create the individual and comparison charts."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summaries = [json.loads(Path(path).read_text()) for path in summary_paths]
    paths = [plot_categories(summary, output) for summary in summaries]
    if len(summaries) > 1:
        paths.append(plot_comparison(summaries, output))
    return paths


def main():
    """Replot the existing run, including whichever milestone evaluations exist."""
    check_arguments()
    run_dir = get_run_dir(SMOKE_TEST)
    sample_size = 16 if SMOKE_TEST else None
    plot_losses(run_dir)
    summaries = []
    for epoch in MILESTONES:
        path = blimp_result_dir(run_dir, epoch, sample_size) / "summary.json"
        if path.exists():
            summaries.append(path)
    if summaries:
        plot_blimp(summaries, run_dir / "figures")


if __name__ == "__main__":
    main()
