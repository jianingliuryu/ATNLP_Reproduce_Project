"""Check that pipeline reuse never restarts training or mixes experiment modes."""

import json

import pytest
import torch

import run as pipeline
from part3_config import TrainConfig, smoke_config
from part3_data import tokenizer_hashes
from part3_utils import model_source_hash, sha256_file


def checkpoint_metadata(path, epoch, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format_version": 1, "completed_epoch": epoch,
                "config": config.to_dict(), "model_source_sha256": model_source_hash(),
                "data_signature": {"tokenizer_sha256": tokenizer_hashes()}}, path)
    return path


def test_dry_run_does_not_download_train_or_write(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A dry run must not execute a stage")
    for name in ("download", "run_training", "evaluate_checkpoint", "plot_losses", "plot_blimp"):
        monkeypatch.setattr(pipeline, name, forbidden)
    output = tmp_path / "not-created"
    pipeline.run_pipeline(output, dry_run=True)
    assert not output.exists()


def test_existing_epoch_one_is_reused_without_training(tmp_path, monkeypatch):
    cfg = TrainConfig()
    existing = checkpoint_metadata(tmp_path / "checkpoints/epoch_01.pt", 1, cfg)
    def forbidden(*args, **kwargs):
        pytest.fail("Completed epoch one must not be trained again")
    monkeypatch.setattr(pipeline, "run_training", forbidden)
    assert pipeline.ensure_checkpoint(tmp_path, 1, cfg, "cpu") == existing


def test_interrupted_training_resumes_latest_completed_epoch(tmp_path, monkeypatch):
    cfg = TrainConfig()
    last = checkpoint_metadata(tmp_path / "checkpoints/last.pt", 3, cfg)
    calls = []
    def train(config, run_dir, device_name, resume):
        calls.append((config.epochs, device_name, resume))
        checkpoint_metadata(run_dir / "checkpoints/epoch_10.pt", 10, config)
    monkeypatch.setattr(pipeline, "run_training", train)
    result = pipeline.ensure_checkpoint(tmp_path, 10, cfg, "cpu")
    assert result.name == "epoch_10.pt"
    assert calls == [(10, "cpu", last)]


def test_missing_historical_checkpoint_is_not_recreated_from_later_weights(tmp_path):
    cfg = TrainConfig()
    checkpoint_metadata(tmp_path / "checkpoints/last.pt", 3, cfg)
    with pytest.raises(FileNotFoundError, match="historical"):
        pipeline.ensure_checkpoint(tmp_path, 1, cfg, "cpu")


def test_smoke_and_formal_runs_cannot_be_mixed(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(smoke_config().to_dict()))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Run mode differs"):
        pipeline.load_config(tmp_path, smoke_test=False)
    assert path.read_bytes() == before


def test_cached_full_evaluation_is_reused_without_scoring(tmp_path, monkeypatch):
    checkpoint = tmp_path / "epoch_01.pt"
    checkpoint.write_bytes(b"checkpoint-identity")
    output = tmp_path / "blimp/epoch_01"
    output.mkdir(parents=True)
    summary = {"epoch": 1, "checkpoint_sha256": sha256_file(checkpoint),
               "scorer_source_sha256": sha256_file(pipeline.PROJECT_ROOT / "evaluate_blimp.py"),
               "benchmark_file_sha256": {}, "smoke_test": False,
               "complete_benchmark": True, "official_result_candidate": True,
               "overall": {"pairs": 67000}}
    (output / "summary.json").write_text(json.dumps(summary))
    (output / "pairs.csv").write_text("correct\n" + "True\n" * 67000)
    def forbidden(*args, **kwargs):
        pytest.fail("A matching complete evaluation must not be scored again")
    monkeypatch.setattr(pipeline, "evaluate_checkpoint", forbidden)
    assert pipeline.ensure_blimp(tmp_path, 1, checkpoint, tmp_path, {}, "cpu", 16, False) == output / "summary.json"


def test_mismatched_results_are_preserved_and_rejected(tmp_path):
    checkpoint = tmp_path / "epoch_01.pt"
    checkpoint.write_bytes(b"checkpoint-identity")
    output = tmp_path / "blimp/epoch_01"
    output.mkdir(parents=True)
    original = json.dumps({"epoch": 1, "checkpoint_sha256": "a different checkpoint"})
    (output / "summary.json").write_text(original)
    (output / "pairs.csv").write_text("correct\nTrue\n")
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        pipeline.ensure_blimp(tmp_path, 1, checkpoint, tmp_path, {}, "cpu", 16, False)
    assert (output / "summary.json").read_text() == original


def test_epoch_one_is_evaluated_before_continuing_to_ten(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "PROJECT_ROOT", tmp_path / "project")
    monkeypatch.setattr(pipeline, "download", lambda path: calls.append("download"))
    def checkpoint(run_dir, epoch, config, device):
        calls.append(f"train:{epoch}")
        return tmp_path / f"epoch_{epoch}.pt"
    def blimp(run_dir, epoch, checkpoint, data_dir, hashes, device, batch_size, smoke_test):
        calls.append(f"evaluate:{epoch}")
        return tmp_path / f"summary_{epoch}.json"
    monkeypatch.setattr(pipeline, "ensure_checkpoint", checkpoint)
    monkeypatch.setattr(pipeline, "ensure_blimp", blimp)
    monkeypatch.setattr(pipeline, "plot_losses", lambda *a, **k: None)
    plotted = []
    monkeypatch.setattr(pipeline, "plot_blimp", lambda summaries, figures: plotted.append(list(summaries)))
    pipeline.run_pipeline(tmp_path / "run")
    assert calls == ["download", "train:1", "evaluate:1", "train:10", "evaluate:10"]
    assert plotted[-1] == [tmp_path / "summary_1.json", tmp_path / "summary_10.json"]
