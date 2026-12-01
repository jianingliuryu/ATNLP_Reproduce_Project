"""Plot saved experiment metrics without training or evaluating again."""

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

# A writable cache also supports installations with a read-only home directory.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "atnlp-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sample_training_rows(rows, every):
    """Thin the displayed line without averaging or altering the saved metrics."""
    if every < 1:
        raise ValueError("Training plotting interval must be positive")
    return [row for i, row in enumerate(rows)
            if i == 0 or i == len(rows) - 1 or int(row["global_step"]) % every == 0]


def annotate_minimum(ax, rows, column, label, color, position, alignment):
    """Mark the minimum over ALL records, even if the line skips that step."""
    if not rows:
        return
    best = min(rows, key=lambda row: float(row[column]))
    step, value = int(best["global_step"]), float(best[column])
    ax.scatter([step], [value], marker="*", s=145, color=color,
               edgecolors="#172b3a", linewidths=.9, zorder=5)
    ax.annotate(f"{label} min {value:.3f}\n(step {step})", xy=(step, value),
                xytext=position, textcoords="axes fraction", ha=alignment, va="bottom",
                fontsize=9, color=color,
                bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": color, "alpha": .95},
                arrowprops={"arrowstyle": "-", "color": color, "lw": .9}, zorder=6)


def plot_losses(run_dir, output_dir=None, train_every=10):
    if train_every < 1:
        raise ValueError("Training plotting interval must be positive")
    run_dir = Path(run_dir)
    output = Path(output_dir or run_dir / "figures")
    output.mkdir(parents=True, exist_ok=True)
    training, validation = read_csv(run_dir / "train_steps.csv"), read_csv(run_dir / "validation.csv")
    smoke = json.loads((run_dir / "config.json").read_text())["smoke_test"]
    paths = []
    for first_only, filename in [(True, "loss_epoch_01.png"), (False, "loss_all_epochs.png")]:
        tr = [row for row in training if not first_only or int(row["epoch"]) == 1]
        va = [row for row in validation if not first_only or int(row["epoch"]) <= 1]
        if not tr:
            continue
        displayed = sample_training_rows(tr, train_every)
        fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
        line_label = "Training batch loss" if train_every == 1 else f"Training batch loss (every {train_every} steps)"
        ax.plot([int(r["global_step"]) for r in displayed], [float(r["training_loss"]) for r in displayed],
                 color="#2675aa", linewidth=.8, label=line_label)
        ax.plot([int(r["global_step"]) for r in va], [float(r["validation_loss"]) for r in va],
                 "o-", color="#d07836", markersize=3, label="Validation token mean")
        ax.set(xlabel="Optimizer step", ylabel="Cross-entropy (nats per token)",
               title=("SMOKE TEST — " if smoke else "") + ("First epoch" if first_only else "Training and validation loss"))
        annotate_minimum(ax, tr, "training_loss", "Train", "#2675aa", (.61, .07), "center")
        annotate_minimum(ax, va, "validation_loss", "Validation", "#d07836", (.98, .24), "right")
        ax.text(.015, .025, "Stars: minima over all recorded values", transform=ax.transAxes,
                 fontsize=7.5, color="#536576")
        ax.legend(); ax.grid(alpha=.2); ax.spines[["top", "right"]].set_visible(False)
        path = output / filename
        fig.savefig(path, dpi=180); plt.close(fig); paths.append(path)
    return paths


def plot_blimp(summary_paths, output_dir):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    summaries = [json.loads(Path(p).read_text()) for p in summary_paths]
    paths = []
    for summary in summaries:
        groups = summary["by_linguistics_term"]
        names = sorted(groups)
        fig, ax = plt.subplots(figsize=(11.5, max(4.5, len(names) * .4)), layout="constrained")
        palette = plt.get_cmap("tab20")
        # Fix each category's color across checkpoints, including subset plots.
        known = ["anaphor_agreement", "argument_structure", "binding", "control_raising",
                 "determiner_noun_agreement", "ellipsis", "filler_gap_dependency", "irregular_forms",
                 "island_effects", "npi_licensing", "quantifiers", "s-selection", "subject_verb_agreement"]
        colors = [palette(known.index(name) if name in known else i % 20) for i, name in enumerate(names)]
        values = [100 * groups[x]["accuracy"] for x in names]
        bars = ax.barh([x.replace("_", " ") for x in names], values, color=colors)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=3, fontsize=8, color="#536576")
        ax.axvline(50, color="#999999", ls="--", lw=1, label="Chance (50%)", zorder=0)
        mean = 100 * summary["macro_category_accuracy"]
        ax.axvline(mean, color="#333333", ls="--", lw=1,
                    label=f"Category mean ({mean:.1f}%)", zorder=0)
        diagnostic = summary["smoke_test"] or not summary["complete_benchmark"]
        ax.set(xlim=(0, 105), xticks=range(0, 101, 20), xlabel="Pair accuracy (%)",
               title=("DIAGNOSTIC — " if diagnostic else "") + f"BLiMP after epoch {summary['epoch']}")
        ax.invert_yaxis(); ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        ax.grid(axis="x", alpha=.2); ax.set_axisbelow(True)
        path = output / f"blimp_epoch_{summary['epoch']:02d}.png"
        fig.savefig(path, dpi=180); plt.close(fig); paths.append(path)
    if len(summaries) > 1:
        names = sorted(set().union(*(s["by_linguistics_term"] for s in summaries)))
        y = np.arange(len(names)); height = .8 / len(summaries)
        fig, ax = plt.subplots(figsize=(10, max(4.5, len(names) * .45)), layout="constrained")
        for i, summary in enumerate(summaries):
            values = [100 * summary["by_linguistics_term"].get(n, {}).get("accuracy", float("nan")) for n in names]
            ax.barh(y + (i - (len(summaries) - 1) / 2) * height, values, height, label=f"Epoch {summary['epoch']}")
        ax.set_yticks(y, [n.replace("_", " ") for n in names]); ax.invert_yaxis()
        diagnostic = any(s["smoke_test"] or not s["complete_benchmark"] for s in summaries)
        ax.set(xlim=(0, 100), xlabel="Pair accuracy (%)", title=("DIAGNOSTIC — " if diagnostic else "") + "BLiMP checkpoint comparison")
        ax.axvline(50, color="gray", ls="--", lw=1); ax.legend(); ax.grid(axis="x", alpha=.2)
        path = output / "blimp_comparison.png"
        fig.savefig(path, dpi=180); plt.close(fig); paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--blimp-summaries", nargs="*", type=Path, default=[])
    parser.add_argument("--train-every", type=int, default=10,
                        help="Display training loss every N optimizer steps (default 10); endpoints and true minima retained")
    args = parser.parse_args()
    if args.train_every < 1:
        parser.error("--train-every must be positive")
    output = args.output_dir or args.run_dir / "figures"
    paths = plot_losses(args.run_dir, output, args.train_every)
    if args.blimp_summaries:
        paths += plot_blimp(args.blimp_summaries, output)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
