# Results: training loss and BLiMP (Task 3)

GPT-2 trained on BabyLM Strict-Small with the group's `transformer.py`,
`data_loader.py` and tokenizer, using `train.py` (Experiment 1) and
`eval_blimp.py` (Experiment 2).

**Summary:** best validation loss 2.865 (reference 2.857) and BLiMP 68.4%
(reference 68.2%). Both experiments reproduce the expected results.

## Setup

| Setting | Value |
|---|---|
| Model | 512 dims, 4 layers, 8 heads, context 256, dropout 0.1 (16,837,632 parameters) |
| Training | Adam, learning rate 3e-4 (constant), batch size 32, gradient clipping 1.0, seed 42 |
| Data | 64,115 training chunks / 3,374 validation chunks of 256 tokens (random 5% of chunks) |
| Steps per epoch | 2,004 |
| Hardware | MacBook Pro, Apple M4 Pro (MPS), about 27,600 tokens/s, about 10 min per epoch |

## Results

| | Our result | Reference (lecture slides) |
|---|---|---|
| Validation loss after 1 epoch | **3.516** (step 2,000) | ~3.598 |
| Best validation loss, 10 epochs | **2.865** (step 20,000) | 2.857 (step 20,870) |
| Training time, 10 epochs | 99 min | |

The final result matches the reference within 0.01.

Validation loss at the end of each epoch:

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Val loss | 3.516 | 3.202 | 3.078 | 3.009 | 2.969 | 2.933 | 2.911 | 2.891 | 2.876 | 2.865 |

- The validation loss keeps decreasing, but the gains get small: 0.31 from epoch 1 to 2, about 0.01 per epoch at the end.
- No overfitting: at the end, training loss (about 2.80-2.86, averaged over 50 steps) and validation loss (2.865) are close.

![Training and validation loss, 10 epochs](runs/baseline_10ep/loss_curve.png)

## Files

| Folder | Contents |
|---|---|
| `runs/baseline_10ep/` | `log.csv` (losses every 50 steps, validation every 500), `loss_curve.png`, `config.json` |

The model checkpoints (`best.pt`, `last.pt`, about 200 MB each) are not on GitHub;
ask Jianing if you need them.

## How to reproduce

Run from the repo's root folder:

```bash
python train.py --epochs 10 --out runs/baseline_10ep
```

## Experiment 2: BLiMP

Model: `runs/baseline_10ep/best.pt` (step 20,000, val loss 2.865), evaluated on all
67 paradigms × 1,000 pairs with `eval_blimp.py`. Each sentence is scored as
`<|endoftext|>` + sentence; a pair is correct when the grammatical sentence gets
the higher total log-probability. Chance is 50%.

| | Our result | Reference (lecture slides) |
|---|---|---|
| **Mean over the 13 phenomena** | **68.4%** | 68.2% |
| Mean over the 67 paradigms | 65.6% | |

| Phenomenon | Ours (%) | Reference (%) | Difference |
|---|---|---|---|
| anaphor agreement | 88.8 | 88.4 | +0.4 |
| argument structure | 65.9 | 66.6 | −0.7 |
| binding | 70.4 | 67.1 | +3.3 |
| control raising | 63.9 | 62.9 | +1.0 |
| determiner noun agreement | 83.3 | 83.6 | −0.3 |
| ellipsis | 62.9 | 64.8 | −1.9 |
| filler gap dependency | 68.2 | 67.4 | +0.8 |
| irregular forms | 84.2 | 82.8 | +1.4 |
| island effects | 46.4 | 47.2 | −0.8 |
| npi licensing | 46.4 | 53.6 | −7.2 |
| quantifiers | 72.2 | 66.6 | +5.6 |
| s-selection | 74.4 | 72.4 | +2.0 |
| subject verb agreement | 61.5 | 62.4 | −0.9 |

- The mean matches the reference within 0.2 points; 9 of 13 phenomena are within 2 points.
- The largest differences are in NPI licensing and quantifiers, semantic phenomena where
  small models tend to vary between runs. They go in opposite directions.
- Best: anaphor agreement, irregular forms and determiner-noun agreement (above 83%).
  Worst: island effects and NPI licensing (about 46%, below chance).
- Some paradigms are well below chance, so the model is systematically wrong there, not
  guessing: `wh_vs_that_with_gap` (15.5%, long distance 7.4%) and agreement with a
  distracting noun (`distractor_agreement_relative_clause` 25.7%,
  `distractor_agreement_relational_noun` 32.5%).

Per-paradigm results: `runs/baseline_10ep/blimp_paradigms.csv`; summary:
`runs/baseline_10ep/blimp_summary.json`.

Reproduce: `python eval_blimp.py --checkpoint runs/baseline_10ep/best.pt`
