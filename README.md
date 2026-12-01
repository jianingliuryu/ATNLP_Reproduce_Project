# ATNLP Reproduction Project: GPT-2 on BabyLM

Group project for Advanced Topics in NLP (2026/27). We implement a GPT-2 style
language model, pretrain it on BabyLM Strict-Small (10M words), and evaluate
training/validation loss and BLiMP grammatical acceptability.

## Project structure

| Location | Purpose |
| --- | --- |
| [part1/](part1/) | GPT-2 architecture: attention, transformer blocks, embeddings and output logits. |
| [part2/](part2/) | BPE tokenizer training and BabyLM data-loader functions. Historical code is in `part2/drafts/`. |
| [part3/](part3/) | Training, validation, checkpointing, BLiMP scoring and plotting. |
| [configs/settings.py](configs/settings.py) | Shared paths and plain Python experiment settings. |
| [tokenizer/](tokenizer/) | The exact trained vocabulary and merge rules used by the model. |
| [data/](data/) | Local encoded BabyLM cache and downloaded BLiMP files. |
| [outputs/](outputs/) | Local experiment checkpoints, CSV logs, evaluations and figures. |
| [notebooks/](notebooks/) | Part 1 and Part 2 development notebooks and sanity checks. |
| [run.py](run.py) | Entry point coordinating both Part 3 experiments. |

## Installation

Run these commands from the repository root:

```bash
python3 -m venv ../atnlp-env
source ../atnlp-env/bin/activate
python -m pip install -r requirements.txt
```

If the environment already exists, activate it and install any missing
dependencies. Keep the same environment and device when comparing runs.

## Run the experiments

Edit [configs/settings.py](configs/settings.py):

```python
SMOKE_TEST = False
MILESTONES = [1, 10]
DEVICE = "auto"
TRAIN_EVERY = 1
BLIMP_BATCH_SIZE = 16
```

Then run:

```bash
python run.py
```

On macOS, the following also prevents idle sleep while the command runs:

```bash
caffeinate -i python run.py
```

The pipeline trains to epoch 1, creates the loss plots, evaluates that checkpoint
on full BLiMP, and continues the same model to epoch 10. Completed checkpoints
and matching evaluations are reused. The existing baseline has been moved to
`outputs/baseline/` and can continue from its saved epoch-one checkpoint.

Use `MILESTONES = [1]` to collect only epoch-one results. Use `SMOKE_TEST = True`
for a tiny synthetic-data diagnostic, saved separately in
`outputs/smoke/default/`. Smoke mode evaluates 16 pairs from each BLiMP subtask
and labels its results as diagnostic.

`DEVICE = "auto"` prefers CUDA, then Apple MPS, then CPU. The model and training
hyperparameters are returned by `get_config()`. Use a new run directory when
changing those hyperparameters or the data protocol.

## Part 1: Transformer architecture

[part1/transformer.py](part1/transformer.py) contains:

- `MultiHeadAttention`: causal self-attention with an optional padding mask.
- `TransformerBlock`: pre-LayerNorm attention and feedforward residual branches.
- `initialize_gpt2_weights`: the course-provided initialization procedure.
- `GPT2`: token/position embeddings, stacked blocks, final LayerNorm and a tied output layer.

The assignment configuration uses vocabulary 8000, embedding dimension 512,
4 layers, 8 heads, context length 256 and dropout 0.1: 16,837,632 unique
parameters.

```python
from part1.transformer import GPT2

model = GPT2(
    vocab_size=8000, emb_dim=512, num_layers=4,
    num_heads=8, dropout=0.1, max_len=256,
)
logits = model(inputs, mask)
```

| Tensor | Shape | Meaning |
| --- | --- | --- |
| Input IDs | `[batch, length]` | Integer token IDs. |
| Padding mask | `[batch, 1, 1, length]` | True for real input tokens. |
| Output logits | `[batch, length, vocabulary]` | Scores for predicting the next token. |

The targets are shifted by one token. The model's causal mask blocks attention
to future positions. The development notebook is
[notebooks/part1_transformer.ipynb](notebooks/part1_transformer.ipynb); it includes
the shape check and copy-task sanity check.

## Part 2: Tokenizer and data preparation

[part2/train_tokenizer.py](part2/train_tokenizer.py) fits byte-level BPE with
8000 tokens, minimum frequency 2, PAD ID 0 and EOS ID 1. The trained
`tokenizer/babylm_bpe-vocab.json` and `tokenizer/babylm_bpe-merges.txt` are already
committed. Normal experiments load these files. **Do not retrain the tokenizer
to continue an existing model.**

[part2/data_loader.py](part2/data_loader.py) provides the group's existing
functions for loading BabyLM text, encoding a stream, appending EOS after each
record, creating shifted input/target chunks, and padding/collating batches.
Long inputs are split into chunks; padded targets equal `-100`.

Part 3 reuses those functions and adds a persistent encoded cache plus
independent generators for the random split, batch shuffle and validation
loader. The baseline uses 256-token chunks, batch size 32, seed 42 and a 5%
validation fraction. The existing data produces 64,115 training chunks:
2004 optimizer updates per epoch.

The split is by random chunks after tokenizer fitting, so it measures held-out
chunks rather than wholly unseen documents. Preserve the encoded cache to
retain the exact training stream; the original loader does not pin the upstream
dataset revision.

The development notebook is
[notebooks/part2_tokenizer_data.ipynb](notebooks/part2_tokenizer_data.ipynb).
Its tokenizer file paths work when the kernel starts in the repository root
or `notebooks/`.

## Part 3: Training and BLiMP

[run.py](run.py) coordinates the functions in Part 3. Read
[part3/README.md](part3/README.md) for the detailed workflow and scoring choices.

Training uses Adam with learning rate 0.0003, gradient clipping at 1.0, and
token-weighted cross-entropy that ignores padded targets. Validation runs every
200 updates and at each epoch end. Completed-epoch checkpoints include model,
optimizer, random and shuffle states. Rerunning resumes from the latest
completed epoch; a partial epoch is replayed with its partial CSV rows backed up.

BLiMP compares the summed text-token log probabilities of each good/bad
sentence pair. Good and bad sentences use separate model calls. An unscored
EOS prefix supplies context for the first token; no terminal EOS is added.
A strict higher score for the good sentence counts as correct.

Full BLiMP contains 67,000 pairs across 67 subtasks and 13 linguistic
categories. The category figures show accuracy, a 50% chance line and the
unweighted category mean. Overall accuracy weights every pair equally.

## Outputs and individual commands

All generated baseline results are under `outputs/baseline/`:

| Path | Contents |
| --- | --- |
| `config.json`, `data.json`, `tokenizer/` | Run settings, data identity and tokenizer snapshot. |
| `train_steps.csv`, `validation.csv`, `epochs.csv` | Loss records and epoch timing. |
| `checkpoints/epoch_01.pt` … `epoch_10.pt` | Completed-epoch checkpoints. |
| `checkpoints/last.pt` | Latest checkpoint for resuming. |
| `blimp/epoch_01/`, `blimp/epoch_10/` | `pairs.csv` scores and `summary.json` accuracies. |
| `figures/loss_epoch_01.png`, `loss_all_epochs.png` | First-epoch and full-run loss plots. |
| `figures/blimp_epoch_01.png`, `blimp_epoch_10.png` | Category accuracy at the two milestones. |
| `figures/blimp_comparison.png` | Checkpoints compared within categories. |

`TRAIN_EVERY = 1` displays every training update. Set it to 10 for fewer
displayed points; endpoints and the minimum are retained. The CSV always
contains every update, and the minimum annotations use every recorded value.

Run individual stages from the repository root:

```bash
python -m part3.train
python -m part3.evaluate_blimp
python -m part3.plot_results
python -m part3.download_blimp
```

For standalone scoring, set `EPOCH_TO_EVALUATE` near the top of
`part3/evaluate_blimp.py` to 1 or 10. Keep `PAIRS_PER_SUBTASK = None` for full
BLiMP. The pipeline automatically evaluates both milestones.

Code, settings, notebooks and tokenizer files belong in Git. Downloaded data,
encoded caches and generated runs are excluded. Export selected figures and
summaries separately when sharing the experiment results.

## Verification

The implementation was verified locally with 34 automated checks. The development
test files are kept locally and excluded from the published repository.

The checks cover causal/padding masks, target alignment, token-weighted loss,
sentence scores, long-sentence coverage, sampling, cache reuse, pipeline order
and exact CPU resume equivalence. Hardware-dependent numerical results can vary.

The restructuring preserves the group's model and mathematical data-processing
operations. Existing cached tokens, tokenizer files and saved experiment results
were moved without changing their contents.
