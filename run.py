"""Run Part 3: training losses and BLiMP results after epochs 1 and 10.

Edit configs/settings.py, then run: python run.py
The main function below shows the shared settings used for the pipeline.
"""

from configs.settings import DEVICE, MILESTONES, SMOKE_TEST, TRAIN_EVERY, BLIMP_BATCH_SIZE, BLIMP_DIR
from configs.settings import get_config, get_run_dir
from part3.utils import blimp_result_dir, check_arguments
from part3.download_blimp import download
from part3.train import run_training
from part3.evaluate_blimp import evaluate_checkpoint
from part3.plot_results import plot_losses, plot_blimp


def run_pipeline(config, run_dir, milestones, device_name="auto"):
    """Complete both experiments at each milestone, reusing finished stages.

    run_training resumes the last completed epoch, and evaluate_checkpoint
    reuses saved scores for the same weights. The final training stage therefore
    continues the epoch-one model rather than starting a second model.
    """
    data_dir = download(BLIMP_DIR)
    summaries = []
    sample_size = 16 if config["smoke_test"] else None
    mode = "SMOKE TEST" if config["smoke_test"] else "BABYLM BASELINE"
    print(f"\n{mode}: results will be saved in {run_dir}", flush=True)

    for epoch in milestones:
        print(f"\nResults after {epoch} training epoch(s)", flush=True)

        # Experiment 1: reach this epoch and draw the saved loss curves.
        epoch_config = config.copy()
        epoch_config["epochs"] = epoch
        checkpoint = run_training(epoch_config, run_dir, device_name)
        plot_losses(run_dir, train_every=TRAIN_EVERY)

        # Experiment 2: score the same checkpoint and add its category chart.
        evaluate_checkpoint(
            checkpoint, data_dir, device_name=device_name,
            batch_size=BLIMP_BATCH_SIZE, pairs_per_subtask=sample_size,
        )
        summary = blimp_result_dir(run_dir, epoch, sample_size) / "summary.json"
        summaries.append(summary)
        plot_blimp(summaries, run_dir / "figures")

    print(f"\nFinished. Figures are in {run_dir / 'figures'}", flush=True)


def main():
    """Read the plain settings and call the complete pipeline."""
    check_arguments()
    config = get_config(SMOKE_TEST)
    run_dir = get_run_dir(SMOKE_TEST)
    run_pipeline(config, run_dir, MILESTONES, DEVICE)


if __name__ == "__main__":
    main()
