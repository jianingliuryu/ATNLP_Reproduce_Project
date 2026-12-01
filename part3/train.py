"""Experiment 1: train the group's GPT2 and measure next-token loss.

The data loader has already shifted the targets. This file computes the loss,
updates the parameters, measures validation loss and saves completed epochs.
Run it without arguments; settings are in configs/settings.py.
"""

import csv
import math
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from part1.transformer import GPT2
from configs.settings import IGNORE_INDEX, PROJECT_ROOT, TOKENIZER_DIR, SMOKE_TEST, DEVICE
from configs.settings import get_config, get_run_dir, model_settings
from part3.data import prepare_data
from part3.utils import append_csv, write_json, save_checkpoint, load_checkpoint
from part3.utils import choose_device, capture_rng, restore_rng, sha256_file, check_arguments


def token_nll(logits, targets):
    """Return summed negative log likelihood and the number of real targets.

    Logits have shape [batch, length, vocabulary]. Flattening combines the
    first two dimensions, so each position becomes one classification example.
    Cross-entropy includes log-softmax; targets equal to -100 are ignored.
    """
    count = int((targets != IGNORE_INDEX).sum().item())
    if count == 0:
        raise ValueError("This batch has no supervised targets.")
    nll = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
        ignore_index=IGNORE_INDEX, reduction="sum",
    )
    return nll, count


@torch.no_grad()
def evaluate(model, loader, device):
    """Calculate validation loss without changing any model parameters.

    Sum NLL and token counts separately. Averaging batch means would give a
    smaller final batch too much influence. Restore training mode afterwards
    so dropout is enabled again when the next training batch is processed.
    """
    previous_mode = model.training
    model.eval()
    total_nll, total_tokens = 0.0, 0
    for inputs, targets, mask in loader:
        logits = model(inputs.to(device), mask.to(device))
        nll, count = token_nll(logits, targets.to(device))
        total_nll += nll.item()
        total_tokens += count
    model.train(previous_mode)
    mean = total_nll / total_tokens
    return {"loss": mean, "nll_sum": total_nll, "tokens": total_tokens}


def log_validation(model, loader, device, run_dir, epoch, step):
    """Measure the current model and append one point to validation.csv."""
    result = evaluate(model, loader, device)
    append_csv(run_dir / "validation.csv", {
        "epoch": epoch, "global_step": step, "validation_loss": result["loss"],
        "nll_sum": result["nll_sum"], "tokens": result["tokens"],
        "perplexity": math.exp(result["loss"]),
    })
    print(f"Step {step}: validation loss {result['loss']:.4f}", flush=True)
    return result


def rewind_partial_logs(run_dir, step):
    """Back up and remove metric rows after the checkpoint being resumed.

    Checkpoints are saved at epoch boundaries. If the next epoch was interrupted,
    it will be replayed, so its partial metric rows must not be counted twice.
    """
    for name in ["train_steps.csv", "validation.csv", "epochs.csv"]:
        path = run_dir / name
        if not path.exists():
            continue
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        if any(int(row["global_step"]) > step for row in rows):
            backup = path.with_name(f"{path.stem}.before_resume_{time.time_ns()}.csv")
            shutil.copy2(path, backup)
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(row for row in rows if int(row["global_step"]) <= step)


def check_training_settings(checkpoint, config):
    """Allow more epochs, but prevent changing the experiment halfway through."""
    for name in config:
        if name not in ["epochs", "validate_every"]:
            if config[name] != checkpoint["config"][name]:
                raise ValueError(f"Saved setting {name} differs; use a new run directory.")


def train_one_epoch(model, optimizer, train_loader, val_loader, device,
                    config, run_dir, epoch, global_step):
    """Make one optimizer update per batch and periodically measure validation.

    The batch loss is mean NLL over real targets, excluding padding. Clipping
    bounds the gradient norm before Adam updates the weights. Return the global
    optimizer-step count and token-weighted epoch means for logging.
    """
    model.train()
    total_nll, total_tokens = 0.0, 0
    last_validation_step = None
    beginning = time.perf_counter()

    for inputs, targets, mask in train_loader:
        inputs, targets, mask = inputs.to(device), targets.to(device), mask.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs, mask)
        nll, count = token_nll(logits, targets)
        loss = nll / count

        # Backpropagation computes gradients; Adam then changes the parameters.
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config["grad_clip"], error_if_nonfinite=True,
        )
        optimizer.step()
        global_step += 1
        total_nll += nll.item()
        total_tokens += count
        append_csv(run_dir / "train_steps.csv", {
            "epoch": epoch, "global_step": global_step,
            "training_loss": nll.item() / count, "nll_sum": nll.item(),
            "tokens": count, "gradient_norm_before_clip": float(grad_norm),
        })

        if global_step % 50 == 0:
            print(f"Epoch {epoch}, step {global_step}: training loss {loss.item():.4f}", flush=True)
        if global_step % config["validate_every"] == 0:
            validation = log_validation(model, val_loader, device, run_dir, epoch, global_step)
            last_validation_step = global_step

    # Always measure the final model of the epoch, without duplicating a point.
    if last_validation_step != global_step:
        validation = log_validation(model, val_loader, device, run_dir, epoch, global_step)
    metrics = {
        "epoch": epoch, "global_step": global_step,
        "training_loss": total_nll / total_tokens,
        "training_nll_sum": total_nll, "training_tokens": total_tokens,
        "validation_loss": validation["loss"],
        "elapsed_seconds_including_validation": time.perf_counter() - beginning,
    }
    return global_step, metrics


def run_training(config, run_dir, device_name="auto"):
    """Train up to config['epochs'], or continue from the last completed epoch.

    Existing milestone checkpoints are reused. Older checkpoints from the
    previous implementation remain readable, including your real epoch-one run.
    """
    run_dir = Path(run_dir)
    target = run_dir / "checkpoints" / f"epoch_{config['epochs']:02d}.pt"
    last = run_dir / "checkpoints" / "last.pt"

    if target.exists():
        checkpoint = load_checkpoint(target)
        check_training_settings(checkpoint, config)
        if checkpoint["completed_epoch"] != config["epochs"]:
            raise ValueError("The checkpoint filename and saved epoch disagree.")
        print(f"Reusing {target}", flush=True)
        return target

    checkpoint = load_checkpoint(last) if last.exists() else None
    if checkpoint:
        check_training_settings(checkpoint, config)
        if checkpoint["completed_epoch"] >= config["epochs"]:
            raise FileNotFoundError("A later checkpoint cannot recreate a missing earlier checkpoint.")
    elif (run_dir / "config.json").exists():
        raise FileExistsError("This folder has an unfinished first epoch; use a fresh run directory.")

    device = choose_device(device_name)
    if config["smoke_test"]:
        torch.set_num_threads(2)
    train_loader, val_loader, tokenizer, shuffle, info = prepare_data(config)
    if checkpoint and checkpoint["data_signature"] != info:
        raise ValueError("The data or tokenizer differs from the saved training run.")

    torch.manual_seed(config["seed"])
    model = GPT2(**model_settings(config)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    start_epoch, global_step = 1, 0

    if checkpoint:
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        shuffle.set_state(checkpoint["shuffle_state"])
        restore_rng(checkpoint["rng_state"], device)
        start_epoch = checkpoint["completed_epoch"] + 1
        global_step = checkpoint["global_step"]
        rewind_partial_logs(run_dir, global_step)

    write_json(run_dir / "config.json", config)
    write_json(run_dir / "data.json", info)
    snapshot = run_dir / "tokenizer"
    snapshot.mkdir(exist_ok=True)
    for suffix in ["vocab.json", "merges.txt"]:
        shutil.copy2(TOKENIZER_DIR / f"babylm_bpe-{suffix}", snapshot)

    print(f"Device: {device}; training batches: {len(train_loader)}; "
          f"validation batches: {len(val_loader)}", flush=True)
    if checkpoint is None:
        log_validation(model, val_loader, device, run_dir, 0, 0)

    for epoch in range(start_epoch, config["epochs"] + 1):
        global_step, metrics = train_one_epoch(
            model, optimizer, train_loader, val_loader, device,
            config, run_dir, epoch, global_step,
        )
        append_csv(run_dir / "epochs.csv", metrics)
        saved = {
            "format_version": 1, "completed_epoch": epoch, "global_step": global_step,
            "config": config, "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(), "rng_state": capture_rng(device),
            "shuffle_state": shuffle.get_state(), "data_signature": info,
            "model_source_sha256": sha256_file(PROJECT_ROOT / "part1" / "transformer.py"),
            "device": str(device),
        }
        save_checkpoint(run_dir / "checkpoints" / f"epoch_{epoch:02d}.pt", saved)
        save_checkpoint(last, saved)
        print(f"Epoch {epoch} saved: train {metrics['training_loss']:.4f}, "
              f"validation {metrics['validation_loss']:.4f}", flush=True)
    return target


def main():
    """Read the shared settings, then run or resume Experiment 1."""
    check_arguments()
    config = get_config(SMOKE_TEST)
    run_dir = get_run_dir(SMOKE_TEST)
    run_training(config, run_dir, DEVICE)


if __name__ == "__main__":
    main()
