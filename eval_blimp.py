"""
Task 3, Experiment 2: evaluate a trained model on BLiMP.

BLiMP has 67 paradigms with 1,000 minimal pairs each: a grammatical and an
ungrammatical sentence that differ minimally. The model gets a pair right when
it gives the grammatical sentence the higher total log-probability.

Each sentence is scored as  <|endoftext|> + sentence,  so the first word is
predicted from the same "start of a line" context the model saw in training.

    python eval_blimp.py --checkpoint runs/baseline_10ep/best.pt
    python eval_blimp.py --checkpoint runs/baseline_10ep/best.pt --max-pairs 50   # quick test

Outputs next to the checkpoint (or in --out):
    blimp_summary.json      overall accuracy + accuracy per field and phenomenon
    blimp_paradigms.csv     accuracy for each of the 67 paradigms
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from data_loader import get_tokenizer
from transformer import GPT2

BLIMP_NAME = "nyu-mll/blimp"


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(checkpoint, device):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = GPT2(**ckpt["model_config"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    print(f"Loaded {checkpoint} (step {ckpt.get('step')}, val loss {ckpt.get('val_loss', float('nan')):.4f})")
    return model


def load_blimp(max_pairs=None):
    """{paradigm: list of rows with sentence_good, sentence_bad, field, linguistics_term}"""
    from datasets import get_dataset_config_names, load_dataset

    paradigms = {}
    for name in get_dataset_config_names(BLIMP_NAME):
        rows = load_dataset(BLIMP_NAME, name, split="train")
        if max_pairs:
            rows = rows.select(range(min(max_pairs, len(rows))))
        paradigms[name] = list(rows)
    return paradigms


@torch.no_grad()
def sentence_logprobs(model, tokenizer, sentences, device, batch_size=128):
    """Total log-probability of each sentence, given <|endoftext|> as the first token."""
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    pad_id = tokenizer.token_to_id("<pad>")
    max_len = model.max_len

    scores = []
    for start in range(0, len(sentences), batch_size):
        batch = [[eos_id] + enc.ids for enc in tokenizer.encode_batch(sentences[start:start + batch_size])]
        assert max(len(ids) for ids in batch) - 1 <= max_len, "sentence longer than the context"
        width = max(len(ids) for ids in batch)
        ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        for i, seq in enumerate(batch):
            ids[i, :len(seq)] = torch.tensor(seq)
        ids = ids.to(device)

        inputs, targets = ids[:, :-1], ids[:, 1:]
        # padding is only at the right end; with the causal mask it never affects real positions
        logits = model(inputs)
        logp = F.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)

        lengths = torch.tensor([len(seq) - 1 for seq in batch], device=device)   # number of targets
        real = torch.arange(targets.size(1), device=device)[None, :] < lengths[:, None]
        scores.extend((logp * real).sum(dim=1).tolist())
    return scores


def evaluate(model, tokenizer, paradigms, device, batch_size):
    results = []
    for name, rows in paradigms.items():
        good = sentence_logprobs(model, tokenizer, [r["sentence_good"] for r in rows], device, batch_size)
        bad = sentence_logprobs(model, tokenizer, [r["sentence_bad"] for r in rows], device, batch_size)
        correct = sum(g > b for g, b in zip(good, bad))
        results.append({
            "paradigm": name,
            "field": rows[0].get("field", ""),
            "phenomenon": rows[0].get("linguistics_term", ""),
            "pairs": len(rows),
            "correct": correct,
            "accuracy": correct / len(rows),
        })
        print(f"  {name:<55} {correct / len(rows):6.1%}", flush=True)
    return results


def summarize(results):
    def grouped(key):
        acc = defaultdict(list)
        for r in results:
            acc[r[key]].append(r["accuracy"])
        return {k: round(sum(v) / len(v), 4) for k, v in sorted(acc.items())}

    total_pairs = sum(r["pairs"] for r in results)
    by_phenomenon = grouped("phenomenon")
    return {
        "paradigms": len(results),
        "pairs": total_pairs,
        # mean over the 13 phenomena: the number on the lecture slides (68.2%)
        "accuracy_mean_over_phenomena": round(sum(by_phenomenon.values()) / len(by_phenomenon), 4),
        "accuracy_mean_over_paradigms": round(sum(r["accuracy"] for r in results) / len(results), 4),
        "accuracy_over_all_pairs": round(sum(r["correct"] for r in results) / total_pairs, 4),
        "accuracy_by_field": grouped("field"),
        "accuracy_by_phenomenon": by_phenomenon,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="e.g. runs/baseline_10ep/best.pt")
    parser.add_argument("--out", default=None, help="output folder (default: the checkpoint's folder)")
    parser.add_argument("--max-pairs", type=int, default=None, help="pairs per paradigm (quick test)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = pick_device(args.device)
    tokenizer = get_tokenizer()
    model = load_model(args.checkpoint, device)

    print("Loading BLiMP ...")
    paradigms = load_blimp(args.max_pairs)
    print(f"Evaluating {len(paradigms)} paradigms on {device}")
    results = evaluate(model, tokenizer, paradigms, device, args.batch_size)
    summary = summarize(results)
    summary["checkpoint"] = str(args.checkpoint)

    out = Path(args.out) if args.out else Path(args.checkpoint).parent
    out.mkdir(parents=True, exist_ok=True)
    (out / "blimp_summary.json").write_text(json.dumps(summary, indent=2))
    with open(out / "blimp_paradigms.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\nBLiMP accuracy, mean over {len(summary['accuracy_by_phenomenon'])} phenomena "
          f"(as on the lecture slides): {summary['accuracy_mean_over_phenomena']:.1%}")
    print(f"BLiMP accuracy, mean over {summary['paradigms']} paradigms: "
          f"{summary['accuracy_mean_over_paradigms']:.1%}")
    print("By field:")
    for k, v in summary["accuracy_by_field"].items():
        print(f"  {k:<20} {v:.1%}")
    print("By phenomenon:")
    for k, v in summary["accuracy_by_phenomenon"].items():
        print(f"  {k:<35} {v:.1%}")
    print(f"\nSaved {out}/blimp_summary.json and blimp_paradigms.csv")


if __name__ == "__main__":
    main()
