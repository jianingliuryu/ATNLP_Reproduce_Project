"""Settings shared by the Part 3 scripts.
Change the settings here, then run python run.py from the repository root.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_DIR = PROJECT_ROOT / "tokenizer"
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# The real experiment and a small diagnostic use separate result folders.
RUN_DIR = OUTPUT_DIR / "baseline"
SMOKE_RUN_DIR = OUTPUT_DIR / "smoke" / "default"
SMOKE_TEST = False

# [1, 10] produces the required results. Use [1] to stop after epoch one.
MILESTONES = [1, 10]
DEVICE = "auto"                 # "auto", "cpu", "mps" or "cuda"
TRAIN_EVERY = 1                # Display every update; use 10 for a less dense line.
BLIMP_BATCH_SIZE = 16
BLIMP_DIR = DATA_DIR / "blimp"
IGNORE_INDEX = -100


def get_config(smoke_test=False):
    """Return a plain dictionary containing the assignment hyperparameters.

    Returning a new dictionary lets run.py set the current target epoch without
    changing the settings used elsewhere. Smoke settings are only for testing.
    """
    config = {
        "vocab_size": 8000,
        "emb_dim": 512,
        "num_layers": 4,
        "num_heads": 8,
        "dropout": 0.1,
        "max_len": 256,
        "batch_size": 32,
        "learning_rate": 3e-4,
        "grad_clip": 1.0,
        "seed": 42,
        "val_fraction": 0.05,
        "epochs": MILESTONES[-1],
        "validate_every": 200,
        "smoke_test": smoke_test,
    }
    if smoke_test:
        config.update({
            "emb_dim": 64, "num_layers": 2, "num_heads": 4,
            "max_len": 32, "batch_size": 4, "validate_every": 5,
        })
    return config


def model_settings(config):
    """Select the settings accepted by the group's GPT2 constructor."""
    return {
        "vocab_size": config["vocab_size"],
        "emb_dim": config["emb_dim"],
        "num_layers": config["num_layers"],
        "num_heads": config["num_heads"],
        "dropout": config["dropout"],
        "max_len": config["max_len"],
    }


def get_run_dir(smoke_test=False):
    """Keep diagnostic outputs separate from the real BabyLM experiment."""
    if smoke_test:
        return SMOKE_RUN_DIR
    return RUN_DIR
