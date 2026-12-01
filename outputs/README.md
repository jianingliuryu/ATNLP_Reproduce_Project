# Experiment outputs

The pipeline writes real results to `baseline/` and diagnostics to
`smoke/default/`. Earlier diagnostic runs are preserved under `smoke/`.
Generated runs are excluded from Git.

Each run contains:

- `config.json`, `data.json` and `tokenizer/`: settings and data identity.
- `train_steps.csv`, `validation.csv`, `epochs.csv`: recorded losses.
- `checkpoints/`: completed-epoch weights and optimizer state.
- `blimp/epoch_01/`, `blimp/epoch_10/`: sentence decisions and summaries.
- `figures/`: loss plots, BLiMP category plots and their comparison.

The existing baseline was moved from `runs/baseline/` without retraining.
Keep its checkpoints and encoded data to continue the same experiment.
