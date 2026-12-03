# Trains GPT-2 on BabyLM and logs train/validation loss (Experiment 1).
# Run from the repo root, e.g.:
#   python train.py --separator eos --epochs 1 --name baseline
#   python train.py --separator newline --epochs 1 --name newline
import argparse
import csv
import math
import os
import time

import torch
import torch.nn as nn

from transformer import GPT2
from data_loader_newline import get_dataloaders, IGNORE, SEED

# hyperparameters from the assignment sheet
EMB_DIM = 512
N_LAYERS = 4
N_HEADS = 8
DROPOUT = 0.1
MAX_LEN = 256
LEARNING_RATE = 3e-4
GRAD_CLIP = 1.0

LOG_EVERY = 100    # record the average train loss every 100 steps
EVAL_EVERY = 500   # measure validation loss every 500 steps (and at the end)

parser = argparse.ArgumentParser()
parser.add_argument("--separator", type=str, default="eos", choices=["eos", "newline"])
parser.add_argument("--epochs", type=int, default=1)
parser.add_argument("--name", type=str, default="run")   # used in the output file names
args = parser.parse_args()

# use the fastest hardware available
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print("device:", device)

# data (this also seeds torch, so the run is reproducible)
train_dl, val_dl, tokenizer = get_dataloaders(separator=args.separator)
vocab_size = tokenizer.get_vocab_size()   # 8000 for the baseline tokenizer

# model: vocab_size comes from the tokenizer so the two always match
model = GPT2(
    vocab_size=vocab_size,
    emb_dim=EMB_DIM,
    num_layers=N_LAYERS,
    num_heads=N_HEADS,
    dropout=DROPOUT,
    max_len=MAX_LEN,
).to(device)
print("parameters:", sum(p.numel() for p in model.parameters()))

criterion = nn.CrossEntropyLoss(ignore_index=IGNORE)   # skips the padded targets
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


def evaluate():
    # average loss per real token over the whole validation set
    model.eval()                     # turns dropout off
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():            # no gradients needed, saves memory and time
        for inputs, targets, mask in val_dl:
            inputs = inputs.to(device)
            targets = targets.to(device)
            mask = mask.to(device)

            logits = model(inputs, mask)
            # sum (not mean) so batches with more real tokens count more
            loss_sum = nn.functional.cross_entropy(
                logits.reshape(-1, vocab_size),
                targets.reshape(-1),
                ignore_index=IGNORE,
                reduction="sum",
            )
            total_loss += loss_sum.item()
            total_tokens += (targets != IGNORE).sum().item()
    model.train()                    # back to training mode
    return total_loss / total_tokens


# the log: one row per measurement
log = []              # (step, train_loss, val_loss); val_loss is empty when not measured
step = 0
running_loss = 0.0    # sum of train losses since the last log
start = time.time()

model.train()
for epoch in range(1, args.epochs + 1):
    for inputs, targets, mask in train_dl:
        inputs = inputs.to(device)
        targets = targets.to(device)
        mask = mask.to(device)

        optimizer.zero_grad()                       # clear gradients of the previous batch
        logits = model(inputs, mask)                # the model never sees targets
        loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
        loss.backward()                             # compute gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()                            # update the weights

        step += 1
        running_loss += loss.item()

        if step % LOG_EVERY == 0:
            train_loss = running_loss / LOG_EVERY
            running_loss = 0.0
            val_loss = ""
            if step % EVAL_EVERY == 0:
                val_loss = evaluate()
            log.append((step, train_loss, val_loss))
            elapsed = time.time() - start
            print(f"epoch {epoch} step {step}/{len(train_dl) * args.epochs} | "
                  f"train {train_loss:.4f} | val {val_loss if val_loss == '' else round(val_loss, 4)} | "
                  f"{elapsed / 60:.1f} min")

    # always measure validation loss at the end of each epoch
    val_loss = evaluate()
    log.append((step, "", val_loss))
    print(f"=== epoch {epoch} done | val loss {val_loss:.4f} | "
          f"val perplexity {math.exp(val_loss):.2f}")

# save the loss curves and the weights
os.makedirs("results", exist_ok=True)
log_file = f"results/{args.name}_losses.csv"
with open(log_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["step", "train_loss", "val_loss"])
    writer.writerows(log)

os.makedirs("checkpoints", exist_ok=True)
torch.save(model.state_dict(), f"checkpoints/{args.name}.pt")
print("saved", log_file, "and checkpoints/" + args.name + ".pt")