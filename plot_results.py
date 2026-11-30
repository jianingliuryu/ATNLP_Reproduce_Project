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


def plot_losses(run_dir, output_dir=None):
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
        fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
        ax.plot([int(r["global_step"]) for r in tr], [float(r["training_loss"]) for r in tr],
                 color="#2675aa", linewidth=.8, label="Training batch loss")
        ax.plot([int(r["global_step"]) for r in va], [float(r["validation_loss"]) for r in va],
                 "o-", color="#d07836", markersize=3, label="Validation token mean")
        ax.set(xlabel="Optimizer step", ylabel="Cross-entropy (nats per token)",
               title=("SMOKE TEST — " if smoke else "") + ("First epoch" if first_only else "Training and validation loss"))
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
        fig, ax = plt.subplots(figsize=(10, max(4.5, len(names) * .36)), layout="constrained")
        ax.barh([x.replace("_", " ") for x in names], [100 * groups[x]["accuracy"] for x in names], color="#2675aa")
        ax.axvline(50, color="gray", ls="--", lw=1, label="Random choice reference (50%)")
        ax.axvline(100 * summary["macro_category_accuracy"], color="#d07836", ls=":", label="Mean across categories (macro)")
        diagnostic = summary["smoke_test"] or not summary["complete_benchmark"]
        ax.set(xlim=(0, 100), xlabel="Pair accuracy (%)",
               title=("DIAGNOSTIC — " if diagnostic else "") + f"BLiMP after epoch {summary['epoch']}")
        ax.invert_yaxis(); ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="x", alpha=.2)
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
    args = parser.parse_args()
    output = args.output_dir or args.run_dir / "figures"
    paths = plot_losses(args.run_dir, output)
    if args.blimp_summaries:
        paths += plot_blimp(args.blimp_summaries, output)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
