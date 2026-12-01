# Part 3: BabyLM training and BLiMP evaluation

Part 3 uses the group's model and data preparation to run two experiments:
training/validation loss, and BLiMP grammatical acceptability. Results are
collected after **1 and 10 epochs of the same training run**.

The scripts use ordinary functions called from `main()`. Run the commands
below from the repository root. Change experiment settings in
`configs/settings.py`, then run the pipeline without command-line arguments.

## How this builds on Parts 1 and 2

| Existing work | How Part 3 uses it |
| --- | --- |
| Part 1: `part1/transformer.py` | Instantiates the group's `GPT2`; its forward pass returns vocabulary logits for each input position. |
| Part 2: `part2/train_tokenizer.py` | Already produced the committed BPE vocabulary and merges. It is not run again. |
| `tokenizer/babylm_bpe-vocab.json` and `tokenizer/babylm_bpe-merges.txt` | Loads these exact files for both training and BLiMP scoring. |
| Part 2: `part2/data_loader.py` | Reuses `get_token_stream`, `make_chunks` and `make_collate_fn` to encode, shift targets, pad and mask the data. |
| Draft loader and notebooks | Remain reference material; Part 3 does not execute them. |

Part 3 adds the training loop, validation, checkpointing, benchmark scoring and
figures around the group's original algorithms. Restructuring updates paths and
imports; the model, token IDs, loss and scoring conventions are preserved.

## Files and reading order

Start with `configs/settings.py` and `run.py` to see the settings and overall flow.
Then read `part3/train.py` for Experiment 1 and `part3/evaluate_blimp.py` for Experiment 2.

| File | Main responsibility |
| --- | --- |
| `configs/settings.py` | Shared settings and a plain dictionary of model/training hyperparameters. |
| `run.py` | Calls training, plotting and BLiMP evaluation at each milestone. |
| `part3/train.py` | Computes loss, updates weights, validates, saves epochs and resumes training. |
| `part3/data.py` | Loads the tokenizer, caches encoded BabyLM IDs and creates the train/validation loaders. |
| `part3/evaluate_blimp.py` | Scores good/bad sentences separately and summarizes pair accuracy. |
| `part3/download_blimp.py` | Downloads the fixed official BLiMP dataset once, then reuses it. |
| `part3/plot_results.py` | Creates loss and BLiMP figures from saved CSV/JSON results. |
| `part3/utils.py` | Small shared helpers for files, checkpoints, devices and random states. |
| `tests/test_part3.py`, `tests/test_run.py` | Offline checks of scoring, masking, resume behavior and pipeline order. |

Each function has a docstring describing its purpose. Comments explain the
important tensor operations, token alignment and choices that affect results.

## Run the complete experiment

From the repository directory, activate an environment with the dependencies:

```bash
python3 -m venv ../atnlp-env
source ../atnlp-env/bin/activate
python -m pip install -r requirements.txt
```

Check these settings in `configs/settings.py`:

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

For each milestone, `run_pipeline()` does the following:

1. Train or resume until that epoch is complete.
2. Draw the first-epoch and all-epochs training/validation curves.
3. Evaluate that checkpoint on all 67,000 BLiMP pairs.
4. Draw its category-accuracy chart and, once both exist, the comparison chart.

BLiMP data is downloaded before the first stage so it is ready for evaluation.
The existing real epoch-one checkpoint in `outputs/baseline` is reused. Training
then continues from the latest completed epoch towards epoch 10. Completed
BLiMP results for the same checkpoint are also reused on later runs.

Use `MILESTONES = [1]` to stop after the epoch-one results. Change it back to
`[1, 10]` when ready to continue.

## Settings and a quick smoke test

| Setting | Meaning |
| --- | --- |
| `RUN_DIR` | Real experiment folder; defaults to `outputs/baseline`. |
| `SMOKE_RUN_DIR` | Separate diagnostic folder; defaults to `outputs/smoke/default`. |
| `SMOKE_TEST` | Selects tiny synthetic training data, a smaller model and 16 BLiMP pairs per subtask. |
| `MILESTONES` | Epochs at which to collect results; normally `[1, 10]`. |
| `DEVICE` | `"auto"` prefers CUDA, then Apple MPS, then CPU. Can also be set explicitly. |
| `TRAIN_EVERY` | Display every Nth training step, plus endpoints and the minimum; all steps remain logged. |
| `BLIMP_BATCH_SIZE` | Number of independent sentences processed together during scoring. |

Model and training hyperparameters are in `get_config()`: vocabulary 8000,
embedding dimension 512, 4 layers, 8 heads, context length 256, dropout 0.1,
batch size 32, Adam learning rate 0.0003, gradient clipping at 1.0, seed 42,
5% validation chunks, and validation every 200 updates plus each epoch end.

For a quick pipeline check, set `SMOKE_TEST = True` and run `python run.py`.
This uses `SMOKE_RUN_DIR`, so the real training results stay separate.
Diagnostic plots are labeled clearly. Set `SMOKE_TEST = False` for assignment
results. A smoke run does not estimate final BabyLM performance.

Use a new run directory if changing the model, tokenizer, split or training
hyperparameters. Resuming keeps the original experiment settings; changing the
target epoch or validation frequency is allowed.

## Run individual stages

The same shared settings are used when running a script directly:

```bash
python -m part3.train
python -m part3.evaluate_blimp
python -m part3.plot_results
```

- `train.py` trains/resumes up to the last epoch in `MILESTONES`. It only
  produces training results and checkpoints.
- `evaluate_blimp.py` uses `EPOCH_TO_EVALUATE` near the top of that file.
  Set it to `1` or `10`. With `SMOKE_TEST = False`, leave
  `PAIRS_PER_SUBTASK = None` for full BLiMP, or set it to `16` for a
  1072-pair diagnostic using the trained BabyLM checkpoint.
- `plot_results.py` redraws the loss plots and available milestone BLiMP
  summaries. In real mode it selects full benchmark results; in smoke mode
  it selects the 16-pairs-per-subtask diagnostics.
- `python -m part3.download_blimp` can also be run separately to prepare the benchmark.

An optional sampled real-model summary can be plotted by calling
`plot_blimp([summary_path], output_dir)` from `plot_results.py`.

The pipeline, training, scoring and plotting use Python settings. Old flags
for those scripts are rejected with a message pointing to the settings file.
The standalone downloader retains its optional output-directory/revision flags.

## Experiment 1: loss and checkpoints

For each batch, the data loader supplies input IDs, next-token targets and a
padding mask. `train_one_epoch()` runs a forward pass, computes cross-entropy,
backpropagates, clips gradients and makes one Adam update.

Targets have already been shifted by Part 2. Padding targets equal `-100` and
are ignored. Batch loss is summed negative log likelihood divided by the number
of real target tokens. Validation and epoch means use the same token weighting.
Validation disables dropout and gradient tracking, then restores training mode.

The current full data preparation yields 64,115 training chunks and batch size
32, giving **2004 optimizer steps per epoch**. Each batch loss is saved. The
plot displays every step with the current settings. If `TRAIN_EVERY = 10`, it
shows every tenth step plus the first, last and lowest-loss training steps.
The blue line therefore passes through the training-minimum star even when its
step is between the regular display points.
The minimum stars and labeled boxes use **all recorded values**.
Set `TRAIN_EVERY = 1` to display every training update, then run
`python -m part3.plot_results` to redraw the saved results.

Checkpoints contain model weights, optimizer state, completed epoch, optimizer
step, settings, data identity, PyTorch random states and the shuffle-generator
state. Resume starts at the next epoch. If an epoch was interrupted, its partial
CSV rows are backed up before replaying it. If the very first epoch was
interrupted, use a fresh run directory because there is no completed checkpoint.

The existing data protocol is preserved: EOS after every dataset record, a
packed token stream, and a seeded random split of chunks. The tokenizer was
fitted before that split, and related chunks can fall on both sides. Validation
therefore measures held-out chunks rather than wholly unseen documents.
Preserve the encoded cache to retain the exact BabyLM stream: the original
loader does not pin the upstream dataset revision.

## Experiment 2: BLiMP scoring

For each sentence, sum the log probability assigned to every actual text token:

```text
sentence_score = sum(log P(token_t | preceding tokens))
pair_correct = score_good > score_bad
```

An unscored EOS prefix supplies context for the first token. Punctuation is
scored; no extra terminal EOS is added. `score_sentences()` applies vocabulary
log-softmax and gathers the probability of the observed target at each position.
Scores are summed rather than length-normalized. Padding contributes nothing.

Good and bad sentences use separate model calls. Sentences within a batch are
independent. Long sentences use sliding context windows, scoring each overflow
token once. Ties count as incorrect.

The summary reports overall accuracy, accuracy for each subtask and accuracy
for each `linguistics_term`. The category chart includes a 50% chance line and
the **unweighted category mean**. Overall accuracy instead weights every pair
equally.

BLiMP is pinned to revision
`3e56b06fcabca9b30822fc66435fca6b1aa40bb1` of the
[official repository](https://github.com/alexwarstadt/blimp). It contains
67 subtasks with 1000 pairs each, covering 13 linguistic categories.
Cite [Warstadt et al. (2020)](https://aclanthology.org/2020.tacl-1.25/) when
reporting benchmark results.

## Where results are saved

All paths below are relative to the selected run directory, normally
`outputs/baseline`.

| Path | Contents |
| --- | --- |
| `config.json`, `data.json` | Training settings, tokenizer/stream identity and split counts. |
| `tokenizer/` | Copies of the exact vocabulary and merges used for training. |
| `train_steps.csv` | One training-loss row per optimizer update. |
| `validation.csv` | Initial, periodic and end-of-epoch validation results. |
| `epochs.csv` | Token-weighted training/validation results and time per epoch. |
| `checkpoints/epoch_01.pt` … `epoch_10.pt` | Checkpoints after each completed epoch. |
| `checkpoints/last.pt` | Latest completed epoch, used to resume. |
| `blimp/epoch_01/`, `blimp/epoch_10/` | Full evaluation: `pairs.csv` decisions/scores and `summary.json` accuracies. |
| `blimp/epoch_01_per_subtask_16/` | Sampled diagnostic; the same naming applies to epoch 10. |
| `figures/loss_epoch_01.png` | First-epoch training and validation loss. |
| `figures/loss_all_epochs.png` | Loss over all completed training epochs. |
| `figures/blimp_epoch_01.png`, `blimp_epoch_10.png` | Category accuracy for each milestone. |
| `figures/blimp_comparison.png` | Both checkpoints compared within each category. |

Reusable input data is stored in `data/cache/babylm_tokens.pt` and
`data/blimp/`. The existing cached stream was moved here without re-encoding.

## Verification

Run the offline checks with:

```bash
python -m pytest -q tests
```

All 34 automated checks pass. They cover causal masking, padding, cache reuse,
target alignment, summed sentence scoring, long-sentence coverage, sampling,
pipeline order and exact CPU resume equivalence. A separate tiny-model run
completed the epoch-1/epoch-10 pipeline and generated all five figures;
rerunning reused its checkpoints and evaluations.

The real epoch-one weights and metrics are unchanged. The refactored scorer
also reproduces all 134 saved reference sentence scores exactly on CPU.
The real epoch-one full BLiMP evaluation is already saved. The remaining
nine BabyLM epochs and the epoch-ten full evaluation still need to be run.
Use the same software environment and device when comparing runs; exact
numerical equivalence has only been checked on CPU.
