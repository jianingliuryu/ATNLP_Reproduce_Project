# Part 3 training and BLiMP evaluation

These additions build on the existing implementation. No pre-existing file is
edited: the model, tokenizer, notebooks, data loader, README and root gitignore
are preserved.

## What each new file does

| File | Purpose |
| --- | --- |
| `part3_config.py` | Assignment settings and a separate tiny diagnostic configuration |
| `part3_data.py` | Adapter around the existing stream, chunking and collate functions |
| `part3_utils.py` | Checkpoints, random states, hashes and experiment metadata |
| `run.py` | Coordinate both experiments and figures for epochs 1 and 10 |
| `train.py` | Experiment 1: training, validation, logging and epoch-boundary resume |
| `download_blimp.py` | Download the official benchmark at a fixed Git revision |
| `evaluate_blimp.py` | Experiment 2: sentence scores, individual decisions and summaries |
| `plot_results.py` | Plot saved results without repeating training or scoring |
| `tests/test_part3.py` | Offline checks of prediction alignment and reproducibility |

The new `runs/.gitignore` and `cache/.gitignore` exclude generated weights and
data without changing the existing root `.gitignore`. Select final CSVs and
figures can be copied to a separate results directory for submission or Git.

## Run the whole pipeline

After installing the requirements below, use this single entry point:

```bash
python -B run.py --dry-run
python -B run.py
```

The dry run prints the plan without training, scoring, downloading or writing
outputs. The normal command uses `runs/baseline` and performs these stages:

1. Download or verify the pinned BLiMP files.
2. Train to epoch 1, or reuse the existing epoch-one checkpoint.
3. Generate the loss plots and run or reuse full BLiMP evaluation for epoch 1.
4. Resume the same experiment to **10 total epochs**.
5. Generate the final loss plots, epoch-1 and epoch-10 BLiMP category plots, and
   the direct category comparison.

The results are under `runs/baseline/figures/`: `loss_epoch_01.png`,
`loss_all_epochs.png`, `blimp_epoch_01.png`, `blimp_epoch_10.png`, and
`blimp_comparison.png`. Detailed CSVs and metadata remain in the run directory.
The default plotting interval is every 10 updates, with the true recorded
training and validation minima annotated.

For the currently trained baseline, epoch 1 is reused and training continues
for the remaining nine epochs. If interrupted after a later completed epoch,
rerun the same command: it resumes `last.pt`. Matching completed BLiMP stages
are reused after checking checkpoint/scorer/benchmark identities and pair counts.
Partial scoring outputs are preserved before that scoring stage restarts.
Incompatible completed outputs cause an error rather than being overwritten;
move that evaluation folder aside to keep it, then rerun the pipeline.

Useful options:

```bash
# Only complete the epoch-one training and evaluation results.
python -B run.py --until-epoch 1

# Choose an available accelerator explicitly, or use the default auto selection.
python -B run.py --device mps

# Keep a separate experiment in a different directory.
python -B run.py --run-dir runs/another_baseline

# Change only the displayed density of the training-loss line.
python -B run.py --train-every 20

# Test the complete 1-to-10 orchestration with a tiny diagnostic model.
python -B run.py --smoke-test --device cpu --run-dir runs/pipeline-smoke
```

Smoke mode uses synthetic training text and 16 BLiMP pairs per subtask, and all
its figures are labeled diagnostic. It cannot be mixed into a formal baseline
directory. New formal runs use the assignment settings; continued runs use
their recorded configuration. No original implementation file is modified.
The individual scripts documented below remain available for running stages
separately. In `run.py`, start reading at `run_pipeline()` for the execution
order; the smaller helpers above it handle reuse and identity checks.

On 1 December 2026 the full diagnostic runner was executed through epochs 1
and 10, including both sampled BLiMP evaluations and all five figures. The
automated suite has 30 passing tests, covering dry-run behavior, checkpoint
reuse, resume selection, mode separation, cached evaluation reuse and rejection
of mismatched results. This does not constitute a full BabyLM ten-epoch run.

## Install and verify

Run from the project directory. These are macOS/Linux commands; use the Python
environment available on your chosen training machine. Keeping the virtual
environment outside the Git repository avoids committing it accidentally.

```bash
python3 -m venv ../atnlp-env
source ../atnlp-env/bin/activate
python -m pip install -r requirements-part3.txt
python -B -m pytest -q -p no:cacheprovider tests
```

The requirement file lists compatible minimum versions; every run records the
actual installed versions in `environment.json`. Exact results can vary across
PyTorch versions and hardware. Use the same environment for comparisons.

Run an entirely offline end-to-end diagnostic before a full experiment:

```bash
python -B train.py --smoke-test --device cpu --run-dir runs/smoke
python -B plot_results.py --run-dir runs/smoke
```

The smoke test uses a small model and synthetic sentences encoded by the
committed tokenizer. Its configuration and plots explicitly say SMOKE TEST.
These outputs are **not BabyLM reproduction results**. Use a fresh directory
when rerunning a diagnostic; existing experiments are not silently overwritten.

## Experiment 1

The default full configuration is exactly the assignment baseline:

| Model | Value | Training | Value |
| --- | ---: | --- | ---: |
| Vocabulary | 8000 | Batch size | 32 |
| Embedding dimension | 512 | Optimizer | Adam |
| Layers | 4 | Learning rate | 0.0003 |
| Heads | 8 | Gradient norm clipping | 1.0 |
| Input context | 256 | Seed | 42 |
| Dropout | 0.1 | Random validation fraction | 0.05 |

There are 16,837,632 unique parameters. The existing model constructor has
larger defaults; `TrainConfig` explicitly supplies all assignment values.
No scheduler, weight decay, AdamW, or mixed precision is added to the baseline.

Start with one epoch:

```bash
python -B train.py --epochs 1 --run-dir runs/baseline
python -B plot_results.py --run-dir runs/baseline
```

`--device auto` is the default: CUDA, then Apple MPS, then CPU. You can request
`--device cpu`, `--device mps`, or `--device cuda` explicitly. An unavailable
explicitly requested accelerator raises an error instead of quietly changing it.

After inspecting the first-epoch results, continue to **ten total epochs**:

```bash
python -B train.py --resume runs/baseline/checkpoints/last.pt --epochs 10
python -B plot_results.py --run-dir runs/baseline
```

Alternatively, `python -B train.py --epochs 10 --run-dir runs/baseline` starts a
new ten-epoch experiment. Do not use that command to overwrite an existing run.
Model weights, optimizer state, random states and the shuffle generator are
restored on resume. Checkpoints represent completed epochs; if a later epoch
was interrupted, it is replayed from its beginning. Metrics for that partial
epoch are backed up before replay. An interruption before the first completed
epoch requires a fresh run directory. Exact numerical resume equivalence is
tested on CPU in a fixed environment; it is not promised across different
devices or software versions.

`--epochs` means the desired total, not additional epochs. `--validate-every 200`
sets the default validation interval in optimizer steps; validation also runs
before the first update and at the end of each epoch. The final epoch validation
is not duplicated when it coincides with an interval.

The plotting script displays training loss every 10 optimizer steps by default,
plus the first and last points. This changes presentation only: the CSV still
contains every training update, and validation frequency is unchanged. Stars
and annotation boxes identify the lowest recorded training and validation losses
using **all** available records, including steps skipped by the displayed line.
For the first-epoch figure, minima are calculated within that epoch; the full-run
figure uses all recorded epochs. The initial validation measurement is eligible.

```bash
python -B plot_results.py --run-dir runs/baseline --train-every 10
```

Use `--train-every 1` to display every training update, or a larger interval such
as 20 or 50 for a less dense full-run curve. No averaging or smoothing is applied,
and neither replotting nor changing this interval requires retraining.

### Files saved for each run

| Path under `runs/baseline/` | Contents |
| --- | --- |
| `config.json` | Model, training and diagnostic settings |
| `data.json` | Tokenizer/stream hashes, split definition and counts |
| `environment.json` | Package versions, Git commit and source-file hashes |
| `environment_resume_epoch_02.json`, etc. | Separate environment record for each resumed segment |
| `tokenizer/` | Exact vocabulary and merge files used by this run |
| `train_steps.csv` | Training NLL, token count, mean loss and gradient norm at each update |
| `validation.csv` | Full validation token mean at each evaluation |
| `epochs.csv` | Token-weighted epoch loss, validation loss and elapsed time |
| `checkpoints/epoch_01.pt`, etc. | Model and optimizer state at each completed epoch |
| `checkpoints/last.pt` | Most recent completed epoch for resuming |
| `figures/loss_epoch_01.png` | First-epoch curve |
| `figures/loss_all_epochs.png` | All completed epochs |

Checkpoints include optimizer state and are much larger than model weights
alone. Keep sufficient disk space for the chosen number of epochs.

### What happens during an update

1. The existing chunker has already created `inputs = ids[:-1]` and
   `targets = ids[1:]`. **Do not shift targets again.**
2. The existing model returns `[B, T, V]` logits.
3. Cross-entropy receives raw logits, ignores target `-100`, and sums token NLL.
4. Divide that sum by the number of valid targets before backpropagation.
5. Backpropagate, clip the global gradient norm to 1.0, then update using Adam.

Both epoch summaries and validation summaries are total NLL divided by total
supervised tokens. They are not unweighted means of batch means. Training
dropout is enabled; validation uses `eval()` and `no_grad()`.

### Preserved data protocol

`part3_data.py` calls the original `get_token_stream`, `make_chunks` and
`make_collate_fn`. It loads the existing tokenizer using absolute paths, adds a
reusable stream cache and uses a dedicated shuffle generator for reproducible
resume. The baseline still appends EOS after every dataset record, packs the
stream, preserves boundary transitions, pads the final chunk, and randomly
holds out 5% of chunks with seed 42. Position indices restart per window.

The tokenizer was fitted on the full corpus before this split, and related
records or portions of the same record can occur on both sides. This evaluates
held-out chunks, not wholly unseen documents. EOS does not block cross-record
attention within a chunk. These are existing protocol decisions, not silently
changed here. A document-level split would be a separately reported experiment.

The legacy loader follows the dataset's current default revision. The cache
key includes the tokenizer and legacy-loader hashes, while `data.json` records
the exact encoded stream hash. Preserve the cache and tokenizer to reproduce
that content; deleting the cache may fetch changed upstream data. Resume
refuses a different token stream or split. The first uncached encoding retains
the legacy loader's memory requirements because it encodes all records at once.

## Experiment 2

Download the official full benchmark once:

```bash
python -B download_blimp.py
```

The downloader pins upstream Git revision
`3e56b06fcabca9b30822fc66435fca6b1aa40bb1`, checks for 67 JSONL subtasks and
1000 pairs in each, and saves provenance and file hashes in `cache/blimp/source.json`.
Existing matching data is verified and reused. The data is distributed under
CC-BY; cite Warstadt et al. (2020), <https://aclanthology.org/2020.tacl-1.25/>.
Canonical data: <https://github.com/alexwarstadt/blimp>.

First test scoring a small sample across all 67 subtasks and all 13 category
labels. This uses the trained epoch-one checkpoint; it does not retrain the
model or select the tiny training smoke model. It is not a full benchmark result:

```bash
python -B evaluate_blimp.py --checkpoint runs/baseline/checkpoints/epoch_01.pt --data-dir cache/blimp --pairs-per-subtask 16
python -B plot_results.py --run-dir runs/baseline --blimp-summaries runs/baseline/blimp/epoch_01_per_subtask_16/summary.json --output-dir runs/baseline/figures/blimp_check
```

This selects 16 evenly spaced examples within each UID, totaling 1072 pairs.
The chart is labeled DIAGNOSTIC and the summary is marked incomplete. The older
`--max-pairs 64` option still works, but selects the first 64 pairs in file order,
so it covers only the first subtask rather than the whole set of categories.
The two sampling flags are mutually exclusive. Omit both for formal results.

Then evaluate the complete benchmark for the two required checkpoints:

```bash
python -B evaluate_blimp.py --checkpoint runs/baseline/checkpoints/epoch_01.pt --data-dir cache/blimp
python -B evaluate_blimp.py --checkpoint runs/baseline/checkpoints/epoch_10.pt --data-dir cache/blimp
```

The first command can run after epoch 1; the second waits until epoch 10 exists.
`--batch-size 16` and `--device auto` are defaults. Reduce the scoring batch size
if needed for memory. The good and bad sides of each batch use separate model
calls; examples within a batch are independent and never attend to one another.

### Scoring convention

For each sentence compute the **sum** of log probabilities assigned to its text
tokens. Use the checkpoint's exact tokenizer. Prefix EOS ID 1 as initial context,
because the training stream contains EOS before later records. Score every text
token, including the first and punctuation. Exclude the initial EOS from the
targets and do not append or score an extra terminal EOS. The assignment does
not specify a start-token convention; report this choice in the presentation.

Apply log-softmax across vocabulary IDs and gather the actual next-token log
probability at each position. Do not use the highest vocabulary probability,
mean token probability, generated text, or a grammar classifier. Right padding
is masked and contributes no score. If a sentence exceeds the context limit,
each overflow target gets up to a full window of preceding tokens and is scored
once; window positions restart at zero.

A pair is correct iff `score_good > score_bad`; ties count as incorrect.
Preserve the observed `linguistics_term` labels instead of hard-coding category
counts. Overall accuracy is pair-weighted; the figure's mean reference line is
the explicitly labeled unweighted mean of category accuracies.

### Evaluation files and plots

Full evaluation writes `blimp/epoch_01/` or `blimp/epoch_10/` beneath the run.
Each contains `pairs.csv` with individual scores and `summary.json` with total,
per-category and per-subtask accuracy, tie counts, scoring convention and hashes.
Subset runs get a separate `epoch_01_partial_64/` or `epoch_01_per_subtask_16/`
directory. Output directories
are not silently overwritten; use a new `--output-dir` to repeat an evaluation.
Smoke-model and incomplete-benchmark summaries are marked diagnostic.

```bash
python -B plot_results.py --run-dir runs/baseline --blimp-summaries runs/baseline/blimp/epoch_01/summary.json runs/baseline/blimp/epoch_10/summary.json
```

This generates the loss plots, the two category charts and a checkpoint
comparison chart. Each category chart includes a distinct color per category,
one-decimal accuracy labels, a 50% chance line and the labeled category-mean
line. Replotting does not require loading the model.

## Explaining the results

The first-epoch and ten-epoch curves and category charts are the central
deliverables. Describe the data protocol, hyperparameters, tokenization and
scoring convention; compare trends with the assignment's representative plots.
The assignment permits numerical variation. Discuss lower validation loss and
changes in individual categories separately; one does not guarantee the other.
Use `pairs.csv` to examine a few failures instead of attributing all category
differences to one cause. Submit the presentation, slides, code ZIP and run
instructions required by the assignment. No full BabyLM results are bundled
with these implementation additions.

## Verification performed

Verified on CPU on 30 November 2026:

- All 11 pre-existing tracked files remain byte-for-byte unchanged.
- 18 offline tests pass, including target coverage, future masking, masked-key
  isolation, token-weighted validation, summed sentence scores, overflow scoring,
  tokenizer identity, interrupted-log backups and exact epoch-resume equivalence.
- The original notebook's shape check passes, and its 15-epoch copy task reaches
  100% validation token accuracy (final validation loss approximately 0.0041).
- The full BabyLM preparation path produces 17,277,036 stream tokens,
  17,277,035 supervised transitions, 67,489 chunks, 64,115 training chunks and
  3,374 validation chunks, matching the group's recorded notebook counts.
- The pinned benchmark contains 67,000 pairs across the 13 labels actually
  present in its metadata.
- A tiny diagnostic model was trained, resumed, scored on a 64-pair benchmark
  subset, and used to generate the loss and checkpoint-comparison plots.

This verifies the implementation path; the full BabyLM epoch-1 and epoch-10
training and evaluation results still need to be generated on the chosen
training machine. Hardware-dependent CUDA and MPS behavior is not tested here.
