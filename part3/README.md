# Part 3: BabyLM training and BLiMP evaluation

Part 3 uses the model and data preparation to run two experiments:
training/validation loss, and BLiMP grammatical acceptability. Results are
collected after **1 and 10 epochs of the same training run**.

The scripts use ordinary functions called from `main()`. Run the commands
below from the repository root. Change experiment settings in
`configs/settings.py`, then run the pipeline without command-line arguments.

## Map of dependencies

| Script | Usage in experiments |
| --- | --- |
| Part 1: `part1/transformer.py` | Instantiates `GPT2`; its forward pass returns vocabulary logits for each input position. |
| `tokenizer/babylm_bpe-vocab.json` and `tokenizer/babylm_bpe-merges.txt` | These files are loaded for both training and BLiMP scoring. |
| Part 2: `part2/data_loader.py` | Reuses `get_token_stream`, `make_chunks` and `make_collate_fn` to encode, shift targets, pad and mask the data. |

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

An optional sampled real-model summary can be plotted by calling
`plot_blimp([summary_path], output_dir)` from `plot_results.py`.


BLiMP is pinned to revision
`3e56b06fcabca9b30822fc66435fca6b1aa40bb1` of the
[official repository](https://github.com/alexwarstadt/blimp). It contains
67 subtasks with 1000 pairs each, covering 13 linguistic categories.
See [Warstadt et al. (2020)](https://aclanthology.org/2020.tacl-1.25/) 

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
