"""Experiment 2: compare the language model's scores for BLiMP sentence pairs.

Each sentence is scored by summing its actual tokens' log probabilities. Good
and bad sentences use separate model calls; batch entries never share context.
"""

import csv
import json
from pathlib import Path

import torch

from part1.transformer import GPT2
from configs.settings import IGNORE_INDEX, TOKENIZER_DIR, SMOKE_TEST, DEVICE, BLIMP_BATCH_SIZE, BLIMP_DIR
from configs.settings import get_run_dir, model_settings
from part3.data import load_tokenizer
from part3.utils import load_checkpoint, choose_device, sha256_file, write_json
from part3.utils import blimp_result_dir, check_arguments
from part3.download_blimp import download

# These settings are used when running this file directly.
EPOCH_TO_EVALUATE = 1
PAIRS_PER_SUBTASK = None        # None = all 67000 pairs; 16 = a quick diagnostic.


def make_scoring_windows(tokenizer, sentences, max_len):
    """Prepare input/target lists and remember which sentence owns each window.

    Prefix EOS supplies context for the first text token. EOS itself is not a
    target, and we do not append another EOS. Normally one window contains the
    whole sentence. For overflow, score only the final target of each new window
    so every token is counted once with up to max_len preceding input tokens.
    For example: inputs [EOS, a, b] predict targets [a, b, c].
    """
    windows, counts = [], []
    eos = tokenizer.token_to_id("<|endoftext|>")
    for owner, sentence in enumerate(sentences):
        ids = tokenizer.encode(sentence).ids
        if not ids:
            raise ValueError("A sentence must contain at least one token.")
        counts.append(len(ids))
        sequence = [eos] + ids
        length = min(len(ids), max_len)
        windows.append((owner, sequence[:length], ids[:length]))
        for i in range(length, len(ids)):
            context = sequence[i + 1 - max_len:i + 1]
            targets = [IGNORE_INDEX] * (len(context) - 1) + [ids[i]]
            windows.append((owner, context, targets))
    return windows, counts


@torch.no_grad()
def score_sentences(model, tokenizer, sentences, max_len, device, batch_size=16):
    """Return one summed log score and token count per sentence.

    Right-pad each batch, apply vocabulary log-softmax, and gather the score of
    the observed target ID. Ignored positions are zeroed before summation.
    Input/target tensors have shape [batch, length]; model outputs have shape
    [batch, length, vocabulary]. The returned lists follow the sentence order.
    """
    windows, counts = make_scoring_windows(tokenizer, sentences, max_len)
    totals = [0.0] * len(sentences)
    pad = tokenizer.token_to_id("<pad>")
    model.eval()

    for start in range(0, len(windows), batch_size):
        batch = windows[start:start + batch_size]
        length = max(len(context) for _, context, _ in batch)
        inputs = torch.full((len(batch), length), pad, dtype=torch.long, device=device)
        targets = torch.full_like(inputs, IGNORE_INDEX)

        for row, (_, context, labels) in enumerate(batch):
            inputs[row, :len(context)] = torch.tensor(context, device=device)
            targets[row, :len(labels)] = torch.tensor(labels, device=device)

        # [batch, 1, 1, length] masks padding keys in every attention head.
        # The group's transformer supplies the separate causal mask internally.
        mask = (inputs != pad).unsqueeze(1).unsqueeze(2)
        log_probs = model(inputs, mask).float().log_softmax(dim=-1)
        valid = targets != IGNORE_INDEX

        # Use a valid dummy index at ignored positions, then remove their scores.
        selected = log_probs.gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        scores = selected.masked_fill(~valid, 0).sum(dim=-1).cpu().tolist()
        for (owner, _, _), score in zip(batch, scores):
            totals[owner] += score
    return totals, counts


def sample_per_subtask(pairs, count):
    """Choose evenly spaced pairs from every UID for a diagnostic, not a result."""
    if count < 1:
        raise ValueError("The diagnostic sample size must be positive.")
    groups = {}
    for pair in pairs:
        groups.setdefault(pair["UID"], []).append(pair)
    sample = []
    for group in groups.values():
        n = min(count, len(group))
        if n == 1:
            indices = [len(group) // 2]
        else:
            indices = [round(i * (len(group) - 1) / (n - 1)) for i in range(n)]
        sample.extend(group[i] for i in indices)
    return sample


def read_pairs(data_dir, pairs_per_subtask=None):
    """Load the official JSONL files, optionally selecting a diagnostic sample."""
    files = sorted(Path(data_dir).glob("*.jsonl"))
    if not files:
        raise FileNotFoundError("No BLiMP JSONL files found. Run download_blimp.py first.")
    pairs = []
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    pairs.append(json.loads(line))
    if pairs_per_subtask is not None:
        pairs = sample_per_subtask(pairs, pairs_per_subtask)
    return pairs, files


def summarize(rows, key=None):
    """Count correct choices and ties overall, or within a category/subtask."""
    groups = {}
    for row in rows:
        name = row[key] if key else "overall"
        if name not in groups:
            groups[name] = {"correct": 0, "pairs": 0, "ties": 0}
        groups[name]["pairs"] += 1
        groups[name]["correct"] += int(row["correct"])
        groups[name]["ties"] += int(row["score_good"] == row["score_bad"])
    for group in groups.values():
        group["accuracy"] = group["correct"] / group["pairs"]
    return groups


def evaluate_checkpoint(checkpoint_path, data_dir, output_dir=None,
                        device_name="auto", batch_size=16, pairs_per_subtask=None):
    """Load a trained checkpoint, score pairs and save their decisions.

    A finished evaluation for the same checkpoint can be reused. Full and
    sampled evaluations have different folders. Old checkpoint formats remain
    compatible; source-code fingerprints are no longer used as run restrictions.
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint = load_checkpoint(checkpoint_path)
    config = checkpoint["config"]
    epoch = checkpoint["completed_epoch"]
    run_dir = checkpoint_path.parent.parent
    output = Path(output_dir or blimp_result_dir(run_dir, epoch, pairs_per_subtask))
    summary_path, pairs_path = output / "summary.json", output / "pairs.csv"
    identity = sha256_file(checkpoint_path)

    if summary_path.exists() and pairs_path.exists():
        saved = json.loads(summary_path.read_text())
        if saved["checkpoint_sha256"] != identity:
            raise ValueError("Existing scores use different weights; preserve them in another folder.")
        print(f"Reusing BLiMP results: {output}", flush=True)
        return saved
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("This evaluation folder is incomplete; move it aside before rerunning.")

    snapshot = run_dir / "tokenizer"
    tokenizer = load_tokenizer(
        checkpoint["data_signature"]["tokenizer_sha256"],
        snapshot if snapshot.exists() else TOKENIZER_DIR,
    )
    device = choose_device(device_name)
    model = GPT2(**model_settings(config)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    pairs, files = read_pairs(data_dir, pairs_per_subtask)
    rows = []

    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        good, good_lengths = score_sentences(
            model, tokenizer, [p["sentence_good"] for p in batch],
            config["max_len"], device, batch_size,
        )
        bad, bad_lengths = score_sentences(
            model, tokenizer, [p["sentence_bad"] for p in batch],
            config["max_len"], device, batch_size,
        )
        for pair, sg, sb, ng, nb in zip(batch, good, bad, good_lengths, bad_lengths):
            rows.append({
                "UID": pair["UID"], "pairID": pair["pairID"],
                "linguistics_term": pair["linguistics_term"], "field": pair.get("field", ""),
                "sentence_good": pair["sentence_good"], "sentence_bad": pair["sentence_bad"],
                "score_good": sg, "score_bad": sb, "tokens_good": ng, "tokens_bad": nb,
                "score_margin": sg - sb, "correct": sg > sb,
            })
        if start % (batch_size * 100) == 0:
            print(f"Scored {len(rows)}/{len(pairs)} pairs", flush=True)

    categories = summarize(rows, "linguistics_term")
    complete = pairs_per_subtask is None and len(files) == 67 and len(rows) == 67000
    summary = {
        "checkpoint": checkpoint_path.name, "checkpoint_sha256": identity,
        "epoch": epoch, "smoke_test": config["smoke_test"],
        "complete_benchmark": complete,
        "official_result_candidate": complete and not config["smoke_test"],
        "pairs_per_subtask": pairs_per_subtask,
        "scoring": "sum text-token log probabilities; unscored EOS prefix; no terminal EOS; ties incorrect",
        "tokenizer_sha256": checkpoint["data_signature"]["tokenizer_sha256"],
        "overall": summarize(rows)["overall"], "by_linguistics_term": categories,
        "macro_category_accuracy": sum(g["accuracy"] for g in categories.values()) / len(categories),
        "by_subtask": summarize(rows, "UID"),
    }
    output.mkdir(parents=True, exist_ok=True)
    with pairs_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(summary_path, summary)
    print(f"Epoch {epoch}: accuracy {summary['overall']['accuracy']:.2%}; "
          f"pairs {len(rows)}; full benchmark {complete}", flush=True)
    return summary


def main():
    """Evaluate the chosen checkpoint using the shared device and folder settings."""
    check_arguments()
    run_dir = get_run_dir(SMOKE_TEST)
    checkpoint = run_dir / "checkpoints" / f"epoch_{EPOCH_TO_EVALUATE:02d}.pt"
    sample_size = 16 if SMOKE_TEST else PAIRS_PER_SUBTASK
    data_dir = download(BLIMP_DIR)
    evaluate_checkpoint(checkpoint, data_dir, device_name=DEVICE,
                        batch_size=BLIMP_BATCH_SIZE, pairs_per_subtask=sample_size)


if __name__ == "__main__":
    main()
