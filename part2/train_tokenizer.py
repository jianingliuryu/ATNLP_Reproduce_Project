"""Part 2: train a byte-level BPE tokenizer when creating a new experiment.

The project already includes a trained tokenizer. Normal training and BLiMP
evaluation load those committed files and never call this utility.
"""

from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer
from configs.settings import TOKENIZER_DIR

VOCAB_SIZE = 8000
TOKENIZER_PREFIX = "babylm_bpe"


def train_tokenizer():
    """Fit the group's BPE tokenizer and save its vocabulary and merge rules."""
    ds = load_dataset("BabyLM-community/BabyLM-2026-Strict-Small")
    texts = ds["train"]["text"]

    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train_from_iterator(
        texts,
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=["<pad>", "<|endoftext|>"],
    )

    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save_model(str(TOKENIZER_DIR), TOKENIZER_PREFIX)
    print(f"Saved tokenizer with vocab size {tokenizer.get_vocab_size()}")


def main():
    """Train a new tokenizer; this is separate from the experiment pipeline."""
    train_tokenizer()


if __name__ == "__main__":
    main()
