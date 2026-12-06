"""
Task 3, Experiment 1: train GPT-2 on BabyLM Strict-Small and record the
training and validation loss.

Uses the group's model (transformer.py) and data (data_loader.py) with the
ATNLP-GPT hyperparameters from the assignment. Run from the repo's root folder.

    python train.py --epochs 1                      # full run
    python train.py --max-steps 200                 # quick test / speed check

Outputs in --out (default runs/baseline):
    config.json       all settings of the run
    log.csv           step, epoch, tokens seen, train loss, val loss, time
    loss_curve.png    training and validation loss (Experiment 1)
    best.pt           model with the lowest validation loss (use for BLiMP)
    last.pt           model at the end of training
"""

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from data_loader import IGNORE, get_dataloaders
from transformer import GPT2

# ATNLP-GPT hyperparameters (assignment table); batch size 32 is set in data_loader.py
MODEL_CONFIG = dict(vocab_size=8000, emb_dim=512, num_layers=4, num_heads=8,
                    dropout=0.1, max_len=256)
LEARNING_RATE = 3e-4
GRAD_CLIP = 1.0
SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, val_dl, device, max_batches=None):
    """Average validation loss per (non-padding) target token."""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for i, (x, y, mask) in enumerate(val_dl):
        if max_batches is not None and i >= max_batches:
            break
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        logits = model(x, mask)
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                           ignore_index=IGNORE, reduction="sum")
        total_loss += loss.item()
        total_tokens += (y != IGNORE).sum().item()
    model.train()
    return total_loss / max(1, total_tokens)


def save_checkpoint(path, model, optimizer, step, epoch, val_loss, config):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step, "epoch": epoch, "val_loss": val_loss,
                "model_config": config}, path)


def plot_losses(log_path, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(log_path)))
    train = [(int(r["step"]), float(r["train_loss"])) for r in rows if r["train_loss"]]
    val = [(int(r["step"]), float(r["val_loss"])) for r in rows if r["val_loss"]]

    fig, ax = plt.subplots(figsize=(7, 4))
    if train:
        ax.plot(*zip(*train), color="#2a78d6", linewidth=2, label="Training loss")
    if val:
        ax.plot(*zip(*val), color="#eb6834", linewidth=2, marker="o", markersize=4,
                label="Validation loss")
    ax.set_xlabel("Training step", color="#52514e")
    ax.set_ylabel("Cross-entropy loss (nats per token)", color="#52514e")
    ax.set_title("GPT-2 on BabyLM Strict-Small", loc="left", fontsize=11)
    ax.grid(color="#e8e7e3", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#52514e", labelsize=9)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train(model, train_dl, val_dl, args, model_config):
    """Training loop. Takes any model with the GPT2 interface, so variants can reuse it."""
    device = pick_device(args.device)
    model.to(device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE)

    config = {"model": model_config, "lr": args.lr, "grad_clip": GRAD_CLIP, "seed": SEED,
              "batch_size": train_dl.batch_size, "epochs": args.epochs,
              "max_steps": args.max_steps, "eval_every": args.eval_every,
              "device": str(device),
              "parameters": sum(p.numel() for p in model.parameters())}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Device: {device} | parameters: {config['parameters']:,} | "
          f"steps per epoch: {len(train_dl):,} | output: {out}/")

    log_path = out / "log.csv"
    log_file = open(log_path, "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["step", "epoch", "tokens_seen", "train_loss", "val_loss", "elapsed_s"])

    step, tokens_seen, best_val = 0, 0, math.inf
    running_loss, running_n = 0.0, 0
    start = time.time()
    model.train()

    for epoch in range(1, args.epochs + 1):
        for x, y, mask in train_dl:
            x, y, mask = x.to(device), y.to(device), mask.to(device)

            logits = model(x, mask)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            step += 1
            tokens_seen += (y != IGNORE).sum().item()
            running_loss += loss.item()
            running_n += 1

            last_step = args.max_steps is not None and step >= args.max_steps
            if step % args.log_every == 0 or step % args.eval_every == 0 or last_step:
                train_loss = running_loss / running_n
                running_loss, running_n = 0.0, 0
                val_loss = ""
                if step % args.eval_every == 0 or last_step:
                    val_loss = evaluate(model, val_dl, device, args.val_batches)
                    if val_loss < best_val:
                        best_val = val_loss
                        save_checkpoint(out / "best.pt", model, optimizer, step, epoch,
                                        val_loss, model_config)
                elapsed = time.time() - start
                log.writerow([step, epoch, tokens_seen, f"{train_loss:.4f}",
                              f"{val_loss:.4f}" if val_loss != "" else "", f"{elapsed:.1f}"])
                log_file.flush()
                msg = (f"epoch {epoch} step {step:>6,} | train {train_loss:.4f}"
                       + (f" | val {val_loss:.4f} (ppl {math.exp(val_loss):.1f})"
                          if val_loss != "" else "")
                       + f" | {tokens_seen / elapsed:,.0f} tok/s | {elapsed / 60:.1f} min")
                print(msg, flush=True)

            if last_step:
                break
        if args.max_steps is not None and step >= args.max_steps:
            break

    # final full validation pass
    val_loss = evaluate(model, val_dl, device)
    if val_loss < best_val:
        best_val = val_loss
        save_checkpoint(out / "best.pt", model, optimizer, step, epoch, val_loss, model_config)
    save_checkpoint(out / "last.pt", model, optimizer, step, epoch, val_loss, model_config)
    log.writerow([step, epoch, tokens_seen, "", f"{val_loss:.4f}", f"{time.time() - start:.1f}"])
    log_file.close()

    plot_losses(log_path, out / "loss_curve.png")
    print(f"\nDone: {step:,} steps in {(time.time() - start) / 60:.1f} min. "
          f"Final val loss {val_loss:.4f} (ppl {math.exp(val_loss):.1f}), best {best_val:.4f}.")
    print(f"Saved {out}/log.csv, loss_curve.png, best.pt, last.pt")
    return best_val


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="stop after this many steps (for quick tests)")
    parser.add_argument("--eval-every", type=int, default=500,
                        help="compute validation loss every N steps")
    parser.add_argument("--val-batches", type=int, default=None,
                        help="use only N validation batches during training (full set at the end)")
    parser.add_argument("--log-every", type=int, default=50, help="log training loss every N steps")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    parser.add_argument("--out", default="runs/baseline", help="output folder")
    args = parser.parse_args()

    set_seed(SEED)
    train_dl, val_dl, tokenizer = get_dataloaders()
    assert tokenizer.get_vocab_size() == MODEL_CONFIG["vocab_size"]

    set_seed(SEED)   # same model initialization regardless of what data loading consumed
    model = GPT2(**MODEL_CONFIG)
    train(model, train_dl, val_dl, args, MODEL_CONFIG)


if __name__ == "__main__":
    main()
