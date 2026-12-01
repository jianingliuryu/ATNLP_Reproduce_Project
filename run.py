"""Run the Part 3 experiments and figures for epochs 1 and 10.

    python run.py                      # Complete the real BabyLM/BLiMP pipeline.
    python run.py --dry-run            # Show the stages without running them.
    python run.py --until-epoch 1      # Stop after the epoch-one results.
    python run.py --smoke-test         # Tiny diagnostic pipeline, not formal results.

The learning and scoring logic stays in train.py and evaluate_blimp.py. This
file only coordinates those functions and reuses compatible completed stages.
"""

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path

from download_blimp import download
from evaluate_blimp import evaluate_checkpoint
from part3_config import PROJECT_ROOT, TrainConfig, smoke_config
from part3_data import load_tokenizer
from part3_utils import load_checkpoint, model_source_hash, sha256_file
from plot_results import plot_blimp, plot_losses
from train import run_training


def load_config(run_dir, smoke_test):
    """Continue this run's recorded settings, or use assignment defaults."""
    saved = run_dir / "config.json"
    if saved.exists():
        config = TrainConfig(**json.loads(saved.read_text()))
        if config.smoke_test != smoke_test:
            raise ValueError("Run mode differs: use a different --run-dir or the matching --smoke-test flag")
    else:
        config = smoke_config() if smoke_test else TrainConfig()
    config.validate()
    return config


def verify_checkpoint(path, config):
    """Check identity before reusing a completed training stage."""
    checkpoint = load_checkpoint(path)
    for key, value in config.to_dict().items():
        if key not in ("epochs", "validate_every") and checkpoint["config"][key] != value:
            raise ValueError(f"Checkpoint {path.name} has a different {key}")
    if checkpoint["model_source_sha256"] != model_source_hash():
        raise ValueError(f"Checkpoint {path.name} uses a different transformer.py")
    data_record = path.parent.parent / "data.json"
    if data_record.exists() and json.loads(data_record.read_text()) != checkpoint["data_signature"]:
        raise ValueError(f"Checkpoint {path.name} has different data from this run's data.json")
    snapshot = path.parent.parent / "tokenizer"
    load_tokenizer(checkpoint["data_signature"]["tokenizer_sha256"],
                   snapshot if snapshot.exists() else PROJECT_ROOT)
    return checkpoint


def ensure_checkpoint(run_dir, epoch, config, device):
    """Reuse a milestone, resume last.pt, or start a fresh training run."""
    target = run_dir / "checkpoints" / f"epoch_{epoch:02d}.pt"
    if target.exists():
        checkpoint = verify_checkpoint(target, config)
        if checkpoint["completed_epoch"] != epoch:
            raise ValueError(f"{target.name} contains the wrong epoch")
        print(f"Reusing completed epoch {epoch}: {target}", flush=True)
        return target

    last = run_dir / "checkpoints" / "last.pt"
    resume = None
    if last.exists():
        checkpoint = verify_checkpoint(last, config)
        if checkpoint["completed_epoch"] >= epoch:
            raise FileNotFoundError(f"Missing historical {target.name}; a later checkpoint cannot recreate its weights")
        print(f"Continuing epoch {checkpoint['completed_epoch']} to {epoch} total epochs", flush=True)
        resume = last
    elif (run_dir / "config.json").exists():
        raise FileNotFoundError("This run has no completed checkpoint to resume; choose a fresh --run-dir")

    run_training(replace(config, epochs=epoch), run_dir, device_name=device, resume=resume)
    checkpoint = verify_checkpoint(target, config)
    if checkpoint["completed_epoch"] != epoch:
        raise ValueError("Training did not produce the requested milestone")
    return target


def ensure_blimp(run_dir, epoch, checkpoint, data_dir, hashes, device, batch_size, smoke_test):
    """Reuse matching results; otherwise run the appropriate full/sample evaluation."""
    label = f"epoch_{epoch:02d}" + ("_per_subtask_16" if smoke_test else "")
    output = run_dir / "blimp" / label
    summary_path, pairs_path = output / "summary.json", output / "pairs.csv"
    if summary_path.exists() and pairs_path.exists():
        summary = json.loads(summary_path.read_text())
        expected = {
            "epoch": epoch,
            "checkpoint_sha256": sha256_file(checkpoint),
            "scorer_source_sha256": sha256_file(PROJECT_ROOT / "evaluate_blimp.py"),
            "benchmark_file_sha256": hashes,
            "smoke_test": smoke_test,
            "complete_benchmark": not smoke_test,
            "official_result_candidate": not smoke_test,
        }
        for key, value in expected.items():
            if summary.get(key) != value:
                raise ValueError(f"Existing BLiMP results have a different {key}: {output}. Move that result folder aside to preserve it, then rerun the pipeline.")
        expected_pairs = 1072 if smoke_test else 67000
        with pairs_path.open(newline="", encoding="utf-8") as stream:
            recorded_pairs = sum(1 for _ in csv.DictReader(stream))
        if summary["overall"]["pairs"] != expected_pairs or recorded_pairs != expected_pairs:
            raise ValueError(f"Existing BLiMP results have an unexpected pair count: {output}")
        print(f"Reusing completed BLiMP evaluation for epoch {epoch}", flush=True)
        return summary_path

    if output.exists() and any(output.iterdir()):
        # A partial output is preserved before restarting the interrupted scoring stage.
        backup = output.with_name(output.name + f"_incomplete_{time.time_ns()}")
        output.rename(backup)
        print(f"Preserved incomplete evaluation at {backup}; restarting scoring", flush=True)
    evaluate_checkpoint(checkpoint, data_dir, output_dir=output, device_name=device,
                        batch_size=batch_size, pairs_per_subtask=16 if smoke_test else None)
    return summary_path


def run_pipeline(run_dir, device="auto", until_epoch=10, smoke_test=False,
                 blimp_batch_size=16, train_every=10, dry_run=False):
    """The pipeline in execution order; all artifacts live under run_dir."""
    if until_epoch not in (1, 10):
        raise ValueError("until_epoch must be 1 or 10")
    if blimp_batch_size < 1 or train_every < 1:
        raise ValueError("Batch size and plotting interval must be positive")
    run_dir = Path(run_dir).resolve()
    config = load_config(run_dir, smoke_test)
    milestones = [1] if until_epoch == 1 else [1, 10]
    data_dir = PROJECT_ROOT / "cache" / "blimp"
    figures = run_dir / "figures"
    mode = "SMOKE TEST: tiny model, synthetic text, sampled BLiMP" if smoke_test else "BABYLM: assignment model, full corpus and full BLiMP"
    print(f"\n{mode}\nRun directory: {run_dir}\n", flush=True)

    if dry_run:
        print("Would download or verify the pinned BLiMP files.")
        for epoch in milestones:
            target = run_dir / "checkpoints" / f"epoch_{epoch:02d}.pt"
            action = "verify/reuse" if target.exists() else "train/resume to"
            print(f"Would {action} epoch {epoch}, evaluate/reuse BLiMP, and generate plots.")
        print("No training, evaluation, downloads or output writes were performed.")
        return figures

    # 1. Prepare the benchmark once. The existing downloader verifies cached data.
    download(data_dir)
    hashes = {p.name: sha256_file(p) for p in sorted(data_dir.glob("*.jsonl"))}

    # 2. At each milestone, train only if needed and complete both experiments.
    summaries = []
    for epoch in milestones:
        print(f"\n--- Results after {epoch} training epoch(s) ---", flush=True)
        checkpoint = ensure_checkpoint(run_dir, epoch, config, device)
        # Produce loss figures immediately, even if scoring is later interrupted.
        plot_losses(run_dir, figures, train_every=train_every)
        summary = ensure_blimp(run_dir, epoch, checkpoint, data_dir, hashes,
                               device=device, batch_size=blimp_batch_size, smoke_test=smoke_test)
        summaries.append(summary)
        # At epoch 10 this also generates the direct checkpoint comparison.
        plot_blimp(summaries, figures)

    print(f"\nPipeline complete. Figures: {figures}", flush=True)
    if smoke_test:
        print("Diagnostic outputs only; these are not the assignment results.", flush=True)
    return figures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, help="Default: runs/baseline (runs/pipeline-smoke with --smoke-test)")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--until-epoch", type=int, choices=(1, 10), default=10,
                        help="Stop after epoch 1, or complete epochs 1 and 10 (default)")
    parser.add_argument("--blimp-batch-size", type=int, default=16)
    parser.add_argument("--train-every", type=int, default=10, help="Training-loss plot interval only")
    parser.add_argument("--smoke-test", action="store_true", help="Test the complete pipeline using diagnostic settings")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without running or writing anything")
    args = parser.parse_args()
    run_dir = args.run_dir or PROJECT_ROOT / "runs" / ("pipeline-smoke" if args.smoke_test else "baseline")
    run_pipeline(run_dir=run_dir, device=args.device, until_epoch=args.until_epoch,
                 smoke_test=args.smoke_test, blimp_batch_size=args.blimp_batch_size,
                 train_every=args.train_every, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
