"""Experiment 2: compare summed sentence log probabilities on BLiMP.

EOS ID 1 supplies initial context; score every actual text token, including
punctuation. Do not score the initial EOS or append a new terminal EOS.
Good and bad sides use separate model calls. Within each call, examples are
independent batch entries; no sentence can attend to another sentence.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch

from transformer import GPT2
from part3_config import IGNORE_INDEX, PROJECT_ROOT, TrainConfig
from part3_data import load_tokenizer
from part3_utils import choose_device, load_checkpoint, model_source_hash, sha256_file, write_json


@torch.no_grad()
def score_sentences(model, tokenizer, sentences, max_len, device, batch_size=16):
    """One sum per sentence; long sentences use sliding full-context windows.

    All targets are scored exactly once. For overflow targets, only the last
    output of each window is scored, retaining up to max_len preceding tokens.
    Position IDs restart at zero in each window, as in training.
    """
    if max_len < 1 or batch_size < 1:
        raise ValueError("max_len and batch_size must be positive")
    pad, eos = tokenizer.token_to_id("<pad>"), tokenizer.token_to_id("<|endoftext|>")
    windows, counts = [], []
    for owner, sentence in enumerate(sentences):
        ids = tokenizer.encode(sentence).ids
        if not ids:
            raise ValueError("Cannot score an empty token sequence")
        counts.append(len(ids))
        seq = [eos] + ids
        initial = min(max_len, len(ids))
        windows.append((owner, seq[:initial], ids[:initial]))
        for i in range(initial, len(ids)):
            context = seq[i + 1 - max_len:i + 1]
            windows.append((owner, context, [IGNORE_INDEX] * (len(context) - 1) + [ids[i]]))
    totals = [0.0] * len(sentences)
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(windows), batch_size):
            batch = windows[start:start + batch_size]
            length = max(len(entry[1]) for entry in batch)
            inputs = torch.full((len(batch), length), pad, dtype=torch.long, device=device)
            targets = torch.full_like(inputs, IGNORE_INDEX)
            for row, (_, context, labels) in enumerate(batch):
                inputs[row, :len(context)] = torch.tensor(context, device=device)
                targets[row, :len(labels)] = torch.tensor(labels, device=device)
            mask = (inputs != pad).unsqueeze(1).unsqueeze(2)
            log_probs = model(inputs, mask).float().log_softmax(dim=-1)
            valid = targets != IGNORE_INDEX
            selected = log_probs.gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            sums = selected.masked_fill(~valid, 0).sum(dim=-1).cpu().tolist()
            for (owner, _, _), value in zip(batch, sums):
                if not torch.isfinite(torch.tensor(value)).item():
                    raise FloatingPointError("Nonfinite sentence score")
                totals[owner] += value
    finally:
        model.train(was_training)
    return totals, counts


def sample_per_subtask(pairs, count):
    """Deterministic diagnostic coverage across UIDs, not a full benchmark."""
    if count < 1:
        raise ValueError("pairs_per_subtask must be positive")
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair["UID"]].append(pair)
    sampled = []
    for group in groups.values():
        n = min(count, len(group))
        indices = [len(group) // 2] if n == 1 else [round(i * (len(group) - 1) / (n - 1)) for i in range(n)]
        sampled.extend(group[i] for i in indices)
    return sampled


def read_pairs(data_dir, max_pairs=None, pairs_per_subtask=None):
    if max_pairs is not None and pairs_per_subtask is not None:
        raise ValueError("Choose either max_pairs or pairs_per_subtask")
    if pairs_per_subtask is not None and pairs_per_subtask < 1:
        raise ValueError("pairs_per_subtask must be positive")
    files = sorted(Path(data_dir).glob("*.jsonl"))
    if not files:
        raise FileNotFoundError("No BLiMP .jsonl files found; pass the data/ directory")
    if max_pairs is not None and max_pairs < 1:
        raise ValueError("max_pairs must be positive")
    pairs, seen = [], set()
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                pair = json.loads(line)
                for key in ("sentence_good", "sentence_bad", "linguistics_term", "UID", "pairID"):
                    if key not in pair:
                        raise ValueError(f"{path.name} is missing {key}")
                identity = (pair["UID"], str(pair["pairID"]))
                if identity in seen:
                    raise ValueError(f"Duplicate pair {identity}")
                seen.add(identity)
                pairs.append(pair)
                if max_pairs and len(pairs) == max_pairs:
                    return pairs, files
    return (sample_per_subtask(pairs, pairs_per_subtask) if pairs_per_subtask is not None else pairs), files


def summarize(rows, key=None):
    groups = defaultdict(lambda: {"correct": 0, "pairs": 0, "ties": 0})
    for row in rows:
        name = row[key] if key else "overall"
        group = groups[name]
        group["pairs"] += 1
        group["correct"] += int(row["correct"])
        group["ties"] += int(row["score_good"] == row["score_bad"])
    return {name: {**group, "accuracy": group["correct"] / group["pairs"]}
            for name, group in sorted(groups.items())}


def evaluate_checkpoint(checkpoint_path, data_dir, output_dir=None, device_name="auto", batch_size=16, max_pairs=None, pairs_per_subtask=None):
    checkpoint_path = Path(checkpoint_path).resolve()
    checkpoint = load_checkpoint(checkpoint_path)
    config = TrainConfig(**checkpoint["config"])
    if checkpoint["model_source_sha256"] != model_source_hash():
        raise ValueError("transformer.py differs from the model implementation used in this checkpoint")
    snapshot = checkpoint_path.parent.parent / "tokenizer"
    tokenizer = load_tokenizer(checkpoint["data_signature"]["tokenizer_sha256"],
                               snapshot if snapshot.exists() else PROJECT_ROOT)
    device = choose_device(device_name)
    model = GPT2(**config.model_kwargs()).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    pairs, files = read_pairs(data_dir, max_pairs, pairs_per_subtask)
    if not pairs:
        raise ValueError("Benchmark contains no pairs")
    rows = []
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        good, good_lengths = score_sentences(model, tokenizer, [p["sentence_good"] for p in batch],
                                             config.max_len, device, batch_size)
        bad, bad_lengths = score_sentences(model, tokenizer, [p["sentence_bad"] for p in batch],
                                           config.max_len, device, batch_size)
        for pair, sg, sb, ng, nb in zip(batch, good, bad, good_lengths, bad_lengths):
            rows.append({"UID": pair["UID"], "pairID": pair["pairID"],
                         "linguistics_term": pair["linguistics_term"], "field": pair.get("field", ""),
                         "sentence_good": pair["sentence_good"], "sentence_bad": pair["sentence_bad"],
                         "score_good": sg, "score_bad": sb, "tokens_good": ng, "tokens_bad": nb,
                         "score_margin": sg - sb, "correct": sg > sb})
        if start % (batch_size * 100) == 0:
            print(f"Scored {len(rows)}/{len(pairs)} pairs", flush=True)
    complete = max_pairs is None and pairs_per_subtask is None and len(files) == 67 and len(rows) == 67000
    category = summarize(rows, "linguistics_term")
    summary = {
        "checkpoint": checkpoint_path.name, "checkpoint_sha256": sha256_file(checkpoint_path),
        "scorer_source_sha256": sha256_file(Path(__file__)),
        "epoch": checkpoint["completed_epoch"], "smoke_test": config.smoke_test,
        "complete_benchmark": complete,
        "official_result_candidate": complete and not config.smoke_test,
        "sample": {"max_pairs": max_pairs, "pairs_per_subtask": pairs_per_subtask,
                   "selection": "evenly spaced within each UID" if pairs_per_subtask is not None else "file order"},
        "scoring": "sum text-token log probabilities; EOS prefix unscored; no added terminal EOS; strict greater-than; ties incorrect",
        "long_sentence_policy": "score each target once, up to max_len preceding tokens; reset window positions",
        "tokenizer_sha256": checkpoint["data_signature"]["tokenizer_sha256"],
        "benchmark_file_sha256": {path.name: sha256_file(path) for path in files},
        "overall": summarize(rows)["overall"], "by_linguistics_term": category,
        "macro_category_accuracy": sum(x["accuracy"] for x in category.values()) / len(category),
        "by_subtask": summarize(rows, "UID"),
    }
    provenance = Path(data_dir) / "source.json"
    if provenance.exists():
        summary["benchmark_provenance"] = json.loads(provenance.read_text())
    label = f"epoch_{checkpoint['completed_epoch']:02d}"
    if max_pairs:
        label += f"_partial_{max_pairs}"
    elif pairs_per_subtask is not None:
        label += f"_per_subtask_{pairs_per_subtask}"
    output_dir = Path(output_dir or checkpoint_path.parent.parent / "blimp" / label)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Evaluation output already exists; select a new --output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output_dir / "summary.json", summary)
    print(f"Accuracy={summary['overall']['accuracy']:.2%}; pairs={len(rows)}; "
          f"complete={complete}; smoke_model={config.smoke_test}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--max-pairs", type=int, help="First N pairs; diagnostic subset, not full BLiMP results")
    sampling.add_argument("--pairs-per-subtask", type=int,
                          help="Diagnostic sample across every UID (e.g. 16 gives 1072 pairs across all 13 categories)")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.pairs_per_subtask is not None and args.pairs_per_subtask < 1:
        parser.error("--pairs-per-subtask must be positive")
    evaluate_checkpoint(args.checkpoint, args.data_dir, args.output_dir, args.device,
                        args.batch_size, args.max_pairs, args.pairs_per_subtask)


if __name__ == "__main__":
    main()
