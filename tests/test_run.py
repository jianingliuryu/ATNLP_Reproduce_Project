"""Offline checks for milestone order, saved-result reuse and experiment identity."""

import json
import sys

import pytest
import torch

import run as pipeline
from part3 import train
from part3 import evaluate_blimp
from configs.settings import get_config
from part3.utils import check_arguments, sha256_file


def checkpoint_metadata(path, epoch, config):
    """Create just enough checkpoint information to test reuse without training."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"completed_epoch": epoch, "config": config}, path)
    return path


def test_existing_epoch_one_is_reused_without_preparing_data(tmp_path, monkeypatch):
    config = get_config()
    config["epochs"] = 1
    existing = checkpoint_metadata(tmp_path / "checkpoints/epoch_01.pt", 1, config)

    def forbidden(*args, **kwargs):
        pytest.fail("A completed milestone must not prepare data or train again")

    monkeypatch.setattr(train, "prepare_data", forbidden)
    assert train.run_training(config, tmp_path, "cpu") == existing


def test_missing_earlier_checkpoint_is_not_recreated_from_later_weights(tmp_path):
    config = get_config()
    checkpoint_metadata(tmp_path / "checkpoints/last.pt", 3, config)
    config["epochs"] = 1
    with pytest.raises(FileNotFoundError, match="missing earlier checkpoint"):
        train.run_training(config, tmp_path, "cpu")


def test_smoke_and_formal_runs_cannot_be_mixed(tmp_path):
    config = get_config(True)
    checkpoint_metadata(tmp_path / "checkpoints/last.pt", 1, config)
    with pytest.raises(ValueError, match="differs"):
        train.run_training(get_config(False), tmp_path, "cpu")


def test_unfinished_first_epoch_does_not_duplicate_logs(tmp_path):
    saved = json.dumps(get_config())
    (tmp_path / "config.json").write_text(saved)
    with pytest.raises(FileExistsError, match="unfinished first epoch"):
        train.run_training(get_config(), tmp_path, "cpu")
    assert (tmp_path / "config.json").read_text() == saved


def test_old_command_line_flags_are_not_silently_ignored(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run.py", "--smoke-test"])
    with pytest.raises(SystemExit, match="without arguments"):
        check_arguments()


def test_cached_evaluation_is_reused_without_scoring(tmp_path, monkeypatch):
    checkpoint = checkpoint_metadata(tmp_path / "checkpoints/epoch_01.pt", 1, get_config())
    output = tmp_path / "blimp/epoch_01"
    output.mkdir(parents=True)
    summary = {"epoch": 1, "checkpoint_sha256": sha256_file(checkpoint)}
    (output / "summary.json").write_text(json.dumps(summary))
    (output / "pairs.csv").write_text("correct\nTrue\n")

    def forbidden(*args, **kwargs):
        pytest.fail("Matching saved results must not be scored again")

    monkeypatch.setattr(evaluate_blimp, "score_sentences", forbidden)
    assert evaluate_blimp.evaluate_checkpoint(checkpoint, tmp_path) == summary


def test_mismatched_results_are_preserved_and_rejected(tmp_path):
    checkpoint = checkpoint_metadata(tmp_path / "checkpoints/epoch_01.pt", 1, get_config())
    output = tmp_path / "blimp/epoch_01"
    output.mkdir(parents=True)
    original = json.dumps({"epoch": 1, "checkpoint_sha256": "different weights"})
    (output / "summary.json").write_text(original)
    (output / "pairs.csv").write_text("correct\nTrue\n")
    with pytest.raises(ValueError, match="different weights"):
        evaluate_blimp.evaluate_checkpoint(checkpoint, tmp_path)
    assert (output / "summary.json").read_text() == original


def test_epoch_one_is_evaluated_before_continuing_to_ten(tmp_path, monkeypatch):
    calls, plotted = [], []
    config = get_config()
    original_config = config.copy()

    def download(output_dir):
        assert output_dir == pipeline.BLIMP_DIR
        calls.append("download")
        return tmp_path / "benchmark"

    def training(stage_config, run_dir, device):
        epoch = stage_config["epochs"]
        calls.append(f"train:{epoch}")
        return run_dir / "checkpoints" / f"epoch_{epoch:02d}.pt"

    def evaluation(checkpoint, data_dir, **kwargs):
        calls.append(f"evaluate:{checkpoint.stem}")

    monkeypatch.setattr(pipeline, "download", download)
    monkeypatch.setattr(pipeline, "run_training", training)
    monkeypatch.setattr(pipeline, "evaluate_checkpoint", evaluation)
    monkeypatch.setattr(pipeline, "plot_losses", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "plot_blimp",
                        lambda summaries, figures: plotted.append(list(summaries)))

    pipeline.run_pipeline(config, tmp_path, [1, 10], "cpu")

    assert calls == ["download", "train:1", "evaluate:epoch_01",
                     "train:10", "evaluate:epoch_10"]
    assert plotted[-1] == [tmp_path / "blimp/epoch_01/summary.json",
                          tmp_path / "blimp/epoch_10/summary.json"]
    assert config == original_config   # Stage copies did not modify the settings.


def test_smoke_pipeline_samples_each_subtask(tmp_path, monkeypatch):
    sample_sizes = []
    monkeypatch.setattr(pipeline, "download", lambda output_dir: tmp_path / "benchmark")
    monkeypatch.setattr(pipeline, "run_training",
                        lambda *args: tmp_path / "checkpoints/epoch_01.pt")
    monkeypatch.setattr(pipeline, "evaluate_checkpoint",
                        lambda *args, **kwargs: sample_sizes.append(kwargs["pairs_per_subtask"]))
    monkeypatch.setattr(pipeline, "plot_losses", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "plot_blimp", lambda *args, **kwargs: None)

    pipeline.run_pipeline(get_config(True), tmp_path, [1], "cpu")
    assert sample_sizes == [16]
