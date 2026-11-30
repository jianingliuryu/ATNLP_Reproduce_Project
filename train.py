"""Experiment 1: train the existing GPT2 and record train/validation loss.

Targets are ALREADY shifted by the existing data loader. Resume checkpoints
represent completed epochs; an interrupted partial epoch is replayed.
"""

import argparse
import csv
import json
import math
import shutil
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

from transformer import GPT2
from part3_config import IGNORE_INDEX, PROJECT_ROOT, TrainConfig, smoke_config
from part3_data import prepare_data
from part3_utils import (append_csv, capture_rng, choose_device, environment_info,
                         load_checkpoint, model_source_hash, restore_rng,
                         save_checkpoint, seed_everything, write_json)


def token_nll(logits, targets):
    """Return summed NLL and count, so uneven batches get the correct weight."""
    count = int((targets != IGNORE_INDEX).sum().item())
    if not count:
        raise ValueError("Batch contains no supervised targets")
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                          ignore_index=IGNORE_INDEX, reduction="sum")
    return nll, count


@torch.no_grad()
def evaluate(model, loader, device):
    was_training = model.training
    model.eval()
    total_nll, total_tokens = 0.0, 0
    try:
        for inputs, targets, mask in loader:
            inputs, targets, mask = inputs.to(device), targets.to(device), mask.to(device)
            nll, count = token_nll(model(inputs, mask), targets)
            total_nll += nll.item()
            total_tokens += count
    finally:
        model.train(was_training)
    if not total_tokens or not math.isfinite(total_nll):
        raise ValueError("Validation is empty or its loss is nonfinite")
    mean = total_nll / total_tokens
    return {"loss": mean, "nll_sum": total_nll, "tokens": total_tokens,
            "perplexity": math.exp(mean) if mean < 700 else None}


def rewind_partial_logs(run_dir, step):
    """Keep completed-checkpoint metrics; back up interrupted-epoch rows."""
    for name in ("train_steps.csv", "validation.csv", "epochs.csv"):
        path = run_dir / name
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        if any(int(row["global_step"]) > step for row in rows):
            backup = path.with_name(path.stem + f".interrupted-{time.time_ns()}.csv")
            shutil.copy2(path, backup)
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(row for row in rows if int(row["global_step"]) <= step)
            print(f"Replaying partial epoch; backed up {path.name} to {backup.name}", flush=True)


def run_training(config, run_dir, device_name="auto", resume=None, cache_dir=None):
    config.validate()
    run_dir = Path(run_dir).resolve()
    checkpoint = load_checkpoint(resume) if resume else None
    if not checkpoint and (run_dir / "config.json").exists():
        raise FileExistsError("Run already exists. Use --resume or choose a new --run-dir")
    if checkpoint:
        # Only the requested total epoch count and validation frequency may change.
        saved = checkpoint["config"]
        current = config.to_dict()
        if any(saved[k] != current[k] for k in saved if k not in ("epochs", "validate_every")):
            raise ValueError("Resume settings differ from the checkpoint")
        if checkpoint["model_source_sha256"] != model_source_hash():
            raise ValueError("transformer.py changed since this checkpoint")
        if config.epochs <= checkpoint["completed_epoch"]:
            raise ValueError("--epochs is the desired TOTAL and must exceed the completed epoch")
        last_path = run_dir / "checkpoints" / "last.pt"
        if last_path.exists() and load_checkpoint(last_path)["global_step"] > checkpoint["global_step"]:
            raise ValueError("A newer checkpoint exists here; use --resume last.pt or a new run directory")
    device = choose_device(device_name)
    if config.smoke_test:
        torch.set_num_threads(2)
    print(f"Preparing {'SMOKE TEST' if config.smoke_test else 'BabyLM'} data...", flush=True)
    bundle = prepare_data(config, cache_dir)
    if checkpoint and checkpoint["data_signature"] != bundle.signature:
        raise ValueError("Data/tokenizer/split differs from the saved experiment")
    run_dir.mkdir(parents=True, exist_ok=True)
    # Snapshot the tokenizer so the experiment remains self-contained.
    token_dir = run_dir / "tokenizer"
    token_dir.mkdir(exist_ok=True)
    for suffix in ("vocab.json", "merges.txt"):
        shutil.copy2(PROJECT_ROOT / f"babylm_bpe-{suffix}", token_dir)
    seed_everything(config.seed)
    model = GPT2(**config.model_kwargs()).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    start_epoch, global_step = 1, 0
    if checkpoint:
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        bundle.shuffle_generator.set_state(checkpoint["shuffle_state"])
        restore_rng(checkpoint["rng_state"], device)
        start_epoch = checkpoint["completed_epoch"] + 1
        global_step = checkpoint["global_step"]
        rewind_partial_logs(run_dir, global_step)
        # Branching from an old checkpoint into a new output directory is allowed.
    write_json(run_dir / "config.json", config.to_dict())
    write_json(run_dir / "data.json", bundle.signature)
    environment_name = f"environment_resume_epoch_{start_epoch:02d}.json" if checkpoint else "environment.json"
    write_json(run_dir / environment_name, environment_info())
    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"Device={device}; parameters={parameter_count:,}; train batches={len(bundle.train)}; "
          f"validation batches={len(bundle.validation)}", flush=True)

    def validate(epoch):
        result = evaluate(model, bundle.validation, device)
        append_csv(run_dir / "validation.csv", {
            "epoch": epoch, "global_step": global_step, "validation_loss": result["loss"],
            "nll_sum": result["nll_sum"], "tokens": result["tokens"], "perplexity": result["perplexity"],
        })
        print(f"step={global_step} validation loss={result['loss']:.4f}", flush=True)
        return result

    if not checkpoint:
        validate(0)
    for epoch in range(start_epoch, config.epochs + 1):
        model.train()
        nll_sum, tokens, last_validation_step = 0.0, 0, None
        beginning = time.perf_counter()
        for inputs, targets, mask in bundle.train:
            inputs, targets, mask = inputs.to(device), targets.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            nll, count = token_nll(model(inputs, mask), targets)
            loss = nll / count
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite training loss; inspect this run before continuing")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            global_step += 1
            batch_nll = nll.item()
            nll_sum += batch_nll
            tokens += count
            append_csv(run_dir / "train_steps.csv", {
                "epoch": epoch, "global_step": global_step, "training_loss": batch_nll / count,
                "nll_sum": batch_nll, "tokens": count, "gradient_norm_before_clip": float(grad_norm),
            })
            if global_step % 50 == 0:
                print(f"epoch={epoch} step={global_step} training loss={batch_nll / count:.4f}", flush=True)
            if global_step % config.validate_every == 0:
                validation = validate(epoch)
                last_validation_step = global_step
        if last_validation_step != global_step:
            validation = validate(epoch)
        elapsed = time.perf_counter() - beginning
        append_csv(run_dir / "epochs.csv", {
            "epoch": epoch, "global_step": global_step, "training_loss": nll_sum / tokens,
            "training_nll_sum": nll_sum, "training_tokens": tokens,
            "validation_loss": validation["loss"], "elapsed_seconds_including_validation": elapsed,
        })
        payload = {
            "format_version": 1, "completed_epoch": epoch, "global_step": global_step,
            "config": config.to_dict(), "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(), "rng_state": capture_rng(device),
            "shuffle_state": bundle.shuffle_generator.get_state(), "data_signature": bundle.signature,
            "model_source_sha256": model_source_hash(), "device": str(device),
        }
        save_checkpoint(run_dir / "checkpoints" / f"epoch_{epoch:02d}.pt", payload)
        save_checkpoint(run_dir / "checkpoints" / "last.pt", payload)
        print(f"Epoch {epoch}: train={nll_sum / tokens:.4f}, val={validation['loss']:.4f}; checkpoint saved", flush=True)
    return run_dir / "checkpoints" / "last.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--config", type=Path, help="Optional JSON containing TrainConfig fields")
    parser.add_argument("--epochs", type=int, help="TOTAL desired epochs, including completed epochs on resume")
    parser.add_argument("--validate-every", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--resume", type=Path, help="Resume a completed-epoch checkpoint")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--smoke-test", action="store_true", help="Offline tiny model/data diagnostic, not assignment results")
    args = parser.parse_args()
    if args.resume and (args.config or args.smoke_test):
        parser.error("On resume, configuration comes from the checkpoint; do not pass --config or --smoke-test")
    if args.smoke_test and args.config:
        parser.error("Use either --config or --smoke-test")
    if args.resume:
        cfg = TrainConfig(**load_checkpoint(args.resume)["config"])
    elif args.config:
        cfg = TrainConfig(**json.loads(args.config.read_text()))
    else:
        cfg = smoke_config() if args.smoke_test else TrainConfig()
    if args.epochs is not None:
        cfg = replace(cfg, epochs=args.epochs)
    if args.validate_every is not None:
        cfg = replace(cfg, validate_every=args.validate_every)
    run_dir = args.run_dir or (args.resume.resolve().parent.parent if args.resume else
                              PROJECT_ROOT / "runs" / ("smoke" if cfg.smoke_test else "baseline"))
    run_training(cfg, run_dir, args.device, args.resume, args.cache_dir)


if __name__ == "__main__":
    main()
