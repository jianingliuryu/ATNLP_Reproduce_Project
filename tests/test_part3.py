"""Offline checks of experiment semantics and the existing model interface."""

import csv
import json
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from part2.data_loader import get_tokenizer, make_chunks, make_collate_fn
from part2 import data_loader
from part1.transformer import GPT2
from part3.evaluate_blimp import read_pairs, sample_per_subtask, score_sentences, summarize
from configs.settings import get_config, model_settings
from part3.data import load_token_stream, load_tokenizer, prepare_data, tokenizer_hashes
from part3.utils import load_checkpoint
from part3.train import evaluate, rewind_partial_logs, run_training, token_nll


@pytest.fixture(autouse=True)
def deterministic_small_tests():
    torch.set_num_threads(2)
    torch.manual_seed(42)


def tiny_model():
    return GPT2(vocab_size=24, emb_dim=16, num_layers=2, num_heads=4, dropout=0, max_len=16).eval()


def test_assignment_parameter_count_and_tied_weights():
    model = GPT2(**model_settings(get_config()))
    assert sum(p.numel() for p in model.parameters()) == 16_837_632
    assert model.linear_out.weight is model.token_emb.weight


def test_future_tokens_cannot_change_prefix_logits():
    model = tiny_model()
    x = torch.tensor([[2, 3, 4, 5, 6]])
    changed = x.clone()
    changed[:, 3:] = torch.tensor([12, 13])
    with torch.no_grad():
        assert torch.allclose(model(x)[:, :3], model(changed)[:, :3], atol=1e-6)
    assert model(x).shape == (1, 5, 24)


def test_masked_key_content_cannot_change_real_positions():
    model = tiny_model()
    x = torch.tensor([[2, 0, 4, 5]])
    changed = x.clone()
    changed[0, 1] = 17
    mask = torch.tensor([[[[True, False, True, True]]]])
    with torch.no_grad():
        assert torch.allclose(model(x, mask)[:, [0, 2, 3]], model(changed, mask)[:, [0, 2, 3]], atol=1e-6)


@pytest.mark.parametrize("length,block", [(11, 4), (9, 4), (2, 4), (257, 256)])
def test_existing_chunker_keeps_every_transition_once(length, block):
    ids = torch.arange(4, length + 4, dtype=torch.long)
    x, y = make_chunks(ids, block, pad_id=0)
    assert torch.equal(y.flatten()[y.flatten() != -100], ids[1:])
    assert torch.equal(x.flatten()[:length - 1], ids[:-1])
    assert x.shape == y.shape
    assert (y != -100).sum().item() == length - 1


class ToyTokenizer:
    def token_to_id(self, text):
        return {"<pad>": 0, "<|endoftext|>": 1}[text]

    def encode(self, text):
        return SimpleNamespace(ids=[int(x) for x in text.split()])


class ConstantModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("logits", torch.tensor([.1, .4, .2, .3]).log())

    def forward(self, x, mask=None):
        return self.logits.expand(*x.shape, 4)


class ConditionalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("logits", torch.tensor([[.1, .4, .2, .3], [.1, .1, .7, .1],
                                                       [.1, .1, .2, .6], [.1, .1, .5, .3]]).log())

    def forward(self, x, mask=None):
        return self.logits[x]


def test_loss_counts_tokens_and_ignores_padding():
    logits = ConstantModel()(torch.ones((1, 3), dtype=torch.long))
    targets = torch.tensor([[2, 3, -100]])
    nll, count = token_nll(logits, targets)
    assert count == 2
    assert nll.item() == pytest.approx(-math.log(.2) - math.log(.3), abs=1e-6)
    with pytest.raises(ValueError, match="no supervised"):
        token_nll(logits, torch.full_like(targets, -100))


def test_validation_is_token_weighted_and_restores_training_mode():
    inputs = torch.tensor([[1, 2], [1, 0]])
    targets = torch.tensor([[2, 2], [3, -100]])
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=1, collate_fn=make_collate_fn(0))
    model = ConstantModel().train()
    result = evaluate(model, loader, torch.device("cpu"))
    assert result["tokens"] == 3
    assert result["loss"] == pytest.approx(-(2 * math.log(.2) + math.log(.3)) / 3, abs=1e-6)
    assert model.training


def test_sentence_scoring_sums_instead_of_length_normalizing():
    scores, counts = score_sentences(ConstantModel(), ToyTokenizer(), ["2 2", "3 3 3"], 8, torch.device("cpu"))
    assert counts == [2, 3]
    assert scores == pytest.approx([2 * math.log(.2), 3 * math.log(.3)], abs=1e-6)
    assert scores[0] > scores[1]  # Total probability prefers the shorter sentence.
    assert scores[0] / 2 < scores[1] / 3  # Mean token scores would reverse this.


def test_first_token_and_shifted_targets_are_scored_correctly():
    scores, counts = score_sentences(ConditionalModel(), ToyTokenizer(), ["2 3"], 8, torch.device("cpu"))
    assert counts == [2]
    # EOS -> 2, then 2 -> 3. Initial EOS itself is NOT a target.
    assert scores[0] == pytest.approx(math.log(.7) + math.log(.6), abs=1e-6)


def test_overflow_targets_are_scored_once_with_sliding_context():
    sentence = "2 3 2 3 2 3"
    model, tokenizer = ConditionalModel(), ToyTokenizer()
    full, counts = score_sentences(model, tokenizer, [sentence], 8, torch.device("cpu"))
    sliding, other_counts = score_sentences(model, tokenizer, [sentence], 2, torch.device("cpu"), batch_size=2)
    assert counts == other_counts == [6]
    assert full == pytest.approx(sliding, abs=1e-6)
    assert sliding[0] == pytest.approx(math.log(.7) + 3 * math.log(.6) + 2 * math.log(.5), abs=1e-6)


def test_sentence_batch_padding_does_not_change_scores():
    tokenizer = load_tokenizer()
    model = GPT2(vocab_size=8000, emb_dim=16, num_layers=1, num_heads=4, dropout=0, max_len=8)
    sentences = ["The dog sleeps.", "A little girl reads a book in the garden."]
    together, _ = score_sentences(model, tokenizer, sentences, 8, torch.device("cpu"), batch_size=4)
    separate = [score_sentences(model, tokenizer, [sentence], 8, torch.device("cpu"), batch_size=1)[0][0]
                for sentence in sentences]
    assert together == pytest.approx(separate, abs=2e-5)


def test_tokenizer_identity_is_enforced():
    expected = tokenizer_hashes()
    expected["vocab.json"] = "wrong"
    with pytest.raises(ValueError, match="tokenizer differs"):
        load_tokenizer(expected)


def test_tokenizer_paths_work_outside_the_repository(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sentence = "The dog sleeps."
    assert get_tokenizer().encode(sentence).ids == load_tokenizer().encode(sentence).ids


def test_saved_token_stream_is_reused_without_downloading(tmp_path, monkeypatch):
    ids = torch.tensor([1, 2, 3, 1], dtype=torch.long)
    torch.save({"ids": ids, "tokenizer_sha256": tokenizer_hashes()},
               tmp_path / "babylm_tokens.pt")

    def forbidden(*args):
        pytest.fail("A matching encoded cache must not download or re-encode BabyLM")

    monkeypatch.setattr(data_loader, "get_token_stream", forbidden)
    assert torch.equal(load_token_stream(load_tokenizer(), tmp_path), ids)


def test_saved_token_stream_rejects_a_different_tokenizer(tmp_path):
    torch.save({"ids": torch.tensor([1, 2, 3]), "tokenizer_sha256": {}},
               tmp_path / "babylm_tokens.pt")
    with pytest.raises(ValueError, match="different tokenizer"):
        load_token_stream(load_tokenizer(), tmp_path)


def test_group_accuracy_uses_pair_counts_and_strict_ties():
    rows = [{"linguistics_term": "a", "score_good": 1, "score_bad": 0, "correct": True},
            {"linguistics_term": "a", "score_good": 0, "score_bad": 1, "correct": False},
            {"linguistics_term": "b", "score_good": 0, "score_bad": 0, "correct": False}]
    result = summarize(rows)["overall"]
    assert result == {"correct": 1, "pairs": 3, "ties": 1, "accuracy": 1 / 3}
    assert summarize(rows, "linguistics_term")["a"]["accuracy"] == .5


def test_offline_smoke_split_is_repeatable_and_has_full_coverage():
    cfg = get_config(True)
    train_a, _, _, _, info_a = prepare_data(cfg)
    train_b, _, _, _, info_b = prepare_data(cfg)
    assert info_a == info_b
    assert list(train_a.dataset.indices) == list(train_b.dataset.indices)
    assert info_a["supervised_tokens"] == info_a["stream_tokens"] - 1


def test_epoch_resume_matches_uninterrupted_training(tmp_path):
    cfg = get_config(True)
    cfg.update(emb_dim=16, num_layers=1, epochs=2)
    full = run_training(cfg, tmp_path / "full", "cpu")
    first_config = cfg.copy()
    first_config["epochs"] = 1
    run_training(first_config, tmp_path / "resumed", "cpu")
    continued = run_training(cfg, tmp_path / "resumed", "cpu")
    a, b = load_checkpoint(full), load_checkpoint(continued)
    assert a["completed_epoch"] == b["completed_epoch"] == 2
    assert a["global_step"] == b["global_step"]
    for key in a["model_state"]:
        assert torch.equal(a["model_state"][key], b["model_state"][key]), key
    with (tmp_path / "resumed" / "train_steps.csv").open() as stream:
        steps = [int(row["global_step"]) for row in csv.DictReader(stream)]
    assert steps == list(range(1, b["global_step"] + 1))
    assert (tmp_path / "resumed" / "tokenizer" / "babylm_bpe-vocab.json").exists()


def test_interrupted_epoch_metrics_are_backed_up_before_replay(tmp_path):
    path = tmp_path / "train_steps.csv"
    original = "epoch,global_step,training_loss\n1,1,2.0\n1,2,1.8\n2,3,1.6\n"
    path.write_text(original)
    rewind_partial_logs(tmp_path, 2)
    with path.open() as stream:
        assert [int(row["global_step"]) for row in csv.DictReader(stream)] == [1, 2]
    backups = list(tmp_path.glob("train_steps.before_resume_*.csv"))
    assert len(backups) == 1
    assert backups[0].read_text() == original


def test_diagnostic_sample_covers_subtasks_without_duplicates():
    pairs = [{"UID": uid, "pairID": i} for uid, size in [("a", 5), ("b", 3)] for i in range(size)]
    sample = sample_per_subtask(pairs, 2)
    assert [(p["UID"], p["pairID"]) for p in sample] == [("a", 0), ("a", 4), ("b", 0), ("b", 2)]
    assert sample_per_subtask(pairs, 100) == pairs
    assert len(sample_per_subtask(pairs, 1)) == 2


def test_read_pairs_applies_the_sample_to_every_subtask(tmp_path):
    for uid in ["a", "b"]:
        pairs = [{"UID": uid, "pairID": i} for i in range(5)]
        (tmp_path / f"{uid}.jsonl").write_text("\n".join(json.dumps(p) for p in pairs))
    pairs, files = read_pairs(tmp_path, pairs_per_subtask=2)
    assert len(files) == 2
    assert [(p["UID"], p["pairID"]) for p in pairs] == [("a", 0), ("a", 4), ("b", 0), ("b", 4)]


@pytest.mark.parametrize("count", [0, -1])
def test_diagnostic_sample_requires_positive_count(count):
    with pytest.raises(ValueError, match="positive"):
        sample_per_subtask([], count)
