"""Use the group's Part 2 data functions, with a saved token-stream cache."""

import hashlib
from pathlib import Path

import torch
from tokenizers import ByteLevelBPETokenizer
from torch.utils.data import DataLoader, TensorDataset, random_split

from part2 import data_loader as original
from configs.settings import CACHE_DIR, TOKENIZER_DIR
from part3.utils import sha256_file


def tokenizer_hashes(directory=TOKENIZER_DIR):
    """Identify the two tokenizer files so training and scoring use the same IDs."""
    directory = Path(directory)
    return {
        "vocab.json": sha256_file(directory / "babylm_bpe-vocab.json"),
        "merges.txt": sha256_file(directory / "babylm_bpe-merges.txt"),
    }


def load_tokenizer(expected_hashes=None, directory=TOKENIZER_DIR):
    """Read the already-trained tokenizer; do not train a new vocabulary."""
    directory = Path(directory)
    if expected_hashes is not None and tokenizer_hashes(directory) != expected_hashes:
        raise ValueError("This tokenizer differs from the one used by the checkpoint.")
    tokenizer = ByteLevelBPETokenizer(
        str(directory / "babylm_bpe-vocab.json"),
        str(directory / "babylm_bpe-merges.txt"),
    )
    assert tokenizer.get_vocab_size() == original.VOCAB_SIZE
    return tokenizer


def smoke_stream(tokenizer):
    """Encode a small set of sentences for a quick, clearly labeled diagnostic."""
    texts = [
        "The dogs are sleeping.", "A little girl reads a book.",
        "We are playing in the garden.", "The cat sits on a chair.",
    ] * 32
    ids = []
    for encoding in tokenizer.encode_batch(texts):
        ids.extend(encoding.ids)
        ids.append(tokenizer.token_to_id("<|endoftext|>"))
    return torch.tensor(ids, dtype=torch.long)


def load_token_stream(tokenizer, cache_dir):
    """Reuse saved BabyLM IDs, or call the group's encoder once.

    The existing cache was moved to this stable filename during restructuring.
    Moving source files therefore does not require downloading or encoding the
    corpus again. The saved tokenizer hashes identify the token-ID vocabulary.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    hashes = tokenizer_hashes()
    cache = cache_dir / "babylm_tokens.pt"

    if cache.exists():
        saved = torch.load(cache, map_location="cpu", weights_only=True)
        if saved["tokenizer_sha256"] != hashes:
            raise ValueError("The cached data uses a different tokenizer.")
        return saved["ids"]

    ids = original.get_token_stream(tokenizer)
    temporary = cache.with_suffix(".tmp")
    torch.save({"ids": ids, "tokenizer_sha256": hashes}, temporary)
    temporary.replace(cache)
    return ids


def prepare_data(config, cache_dir=None):
    """Return loaders, tokenizer, shuffle generator and data information.

    Part 2 still creates shifted targets, preserves long inputs and pads the
    final chunk. Here we add the same random chunk split and an independent
    shuffle generator, whose state can be restored when resuming training.

    Returns (train_loader, val_loader, tokenizer, shuffle_generator, info).
    Each loader yields input IDs, shifted targets and an attention padding mask.
    """
    tokenizer = load_tokenizer()
    if config["smoke_test"]:
        ids = smoke_stream(tokenizer)
        source = "offline synthetic text (SMOKE TEST ONLY)"
    else:
        ids = load_token_stream(tokenizer, cache_dir or CACHE_DIR)
        source = "BabyLM-community/BabyLM-2026-Strict-Small"

    pad_id = tokenizer.token_to_id("<pad>")
    inputs, targets = original.make_chunks(ids, config["max_len"], pad_id)
    dataset = TensorDataset(inputs, targets)
    n_val = int(config["val_fraction"] * len(dataset))
    if n_val == 0:
        raise ValueError("There are too few chunks to create a validation split.")

    train_data, val_data = random_split(
        dataset, [len(dataset) - n_val, n_val],
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    shuffle = torch.Generator().manual_seed(config["seed"])
    collate = original.make_collate_fn(pad_id)
    train_loader = DataLoader(
        train_data, batch_size=config["batch_size"], shuffle=True,
        generator=shuffle, collate_fn=collate,
    )
    # A separate generator keeps validation iteration out of the model's RNG.
    val_loader = DataLoader(
        val_data, batch_size=config["batch_size"], shuffle=False,
        generator=torch.Generator().manual_seed(config["seed"]), collate_fn=collate,
    )

    # Keep the existing metadata fields so old checkpoints can continue exactly.
    info = {
        "source": source, "tokenizer_sha256": tokenizer_hashes(),
        "token_stream_sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        "stream_tokens": len(ids), "supervised_tokens": len(ids) - 1,
        "chunks": len(dataset), "train_chunks": len(train_data),
        "validation_chunks": len(val_data),
        "split_unit": "random chunks after tokenizer fitting",
        "seed": config["seed"], "max_len": config["max_len"],
        "val_fraction": config["val_fraction"],
        "eos_convention": "EOS appended after every original dataset record",
    }
    return train_loader, val_loader, tokenizer, shuffle, info
