"""Adapt the existing data functions without editing or monkey-patching them.

The baseline keeps the group's EOS-per-record stream and random chunk split.
Only paths, a reusable cache, and an independent shuffle generator are added.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
from tokenizers import ByteLevelBPETokenizer
from torch.utils.data import DataLoader, TensorDataset, random_split

import data_loader as original
from part3_config import PROJECT_ROOT
from part3_utils import sha256_file


def tokenizer_hashes(directory=PROJECT_ROOT):
    return {suffix: sha256_file(Path(directory) / f"babylm_bpe-{suffix}")
            for suffix in ("vocab.json", "merges.txt")}


def load_tokenizer(expected_hashes=None, directory=PROJECT_ROOT):
    directory = Path(directory)
    hashes = tokenizer_hashes(directory)
    if expected_hashes is not None and expected_hashes != hashes:
        raise ValueError("Tokenizer differs from the one used for this checkpoint")
    tokenizer = ByteLevelBPETokenizer(str(directory / "babylm_bpe-vocab.json"),
                                     str(directory / "babylm_bpe-merges.txt"))
    if tokenizer.get_vocab_size() != original.VOCAB_SIZE:
        raise ValueError("Expected the committed 8000-token vocabulary")
    if tokenizer.token_to_id("<pad>") != 0 or tokenizer.token_to_id("<|endoftext|>") != 1:
        raise ValueError("Expected PAD=0 and EOS=1")
    return tokenizer


def smoke_stream(tokenizer):
    templates = ["The dogs are sleeping.", "A little girl reads a book.",
                 "We are playing in the garden.", "The cat sits on a chair."]
    texts = templates * 32
    ids = []
    for encoding in tokenizer.encode_batch(texts):
        ids.extend(encoding.ids)
        ids.append(tokenizer.token_to_id("<|endoftext|>"))
    return torch.tensor(ids, dtype=torch.long)


@dataclass
class DataBundle:
    train: DataLoader
    validation: DataLoader
    tokenizer: object
    shuffle_generator: torch.Generator
    signature: dict


def prepare_data(config, cache_dir=None):
    tokenizer = load_tokenizer()
    hashes = tokenizer_hashes()
    if config.smoke_test:
        ids = smoke_stream(tokenizer)
        source = "offline synthetic text (SMOKE TEST ONLY)"
    else:
        cache_dir = Path(cache_dir or PROJECT_ROOT / "cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        # Include the original algorithm and tokenizer identity in the cache key.
        key = hashlib.sha256((str(sorted(hashes.items())) + sha256_file(Path(original.__file__))).encode()).hexdigest()[:16]
        cache = cache_dir / f"babylm_{key}.pt"
        if cache.exists():
            payload = torch.load(cache, map_location="cpu", weights_only=True)
            if payload["tokenizer_sha256"] != hashes:
                raise ValueError("Cached token stream has the wrong tokenizer")
            ids = payload["ids"]
        else:
            # This is the group's existing loading + encoding implementation.
            ids = original.get_token_stream(tokenizer)
            temporary = cache.with_suffix(".tmp")
            torch.save({"ids": ids, "tokenizer_sha256": hashes}, temporary)
            temporary.replace(cache)
        source = "BabyLM-community/BabyLM-2026-Strict-Small"
    if ids.ndim != 1 or ids.dtype != torch.long or len(ids) < 2:
        raise ValueError("Token stream must be a nonempty 1-D torch.long tensor")
    if ids.min().item() < 0 or ids.max().item() >= config.vocab_size:
        raise ValueError("Token IDs do not fit the configured vocabulary")
    pad_id = tokenizer.token_to_id("<pad>")
    if (ids == pad_id).any():
        raise ValueError("Raw corpus unexpectedly contains PAD IDs; attention masks would hide real input")
    # Preserve the group's target shift, last-chunk padding, and split algorithm.
    x, y = original.make_chunks(ids, config.max_len, pad_id)
    dataset = TensorDataset(x, y)
    n_val = int(config.val_fraction * len(dataset))
    if not 0 < n_val < len(dataset):
        raise ValueError("Not enough chunks for a nonempty training and validation split")
    training, validation = random_split(dataset, [len(dataset) - n_val, n_val],
                                        generator=torch.Generator().manual_seed(config.seed))
    shuffle = torch.Generator().manual_seed(config.seed)
    collate = original.make_collate_fn(pad_id)
    train_dl = DataLoader(training, batch_size=config.batch_size, shuffle=True,
                          generator=shuffle, collate_fn=collate, num_workers=0)
    # A separate generator keeps validation iterator creation out of the model RNG.
    val_dl = DataLoader(validation, batch_size=config.batch_size, shuffle=False,
                        generator=torch.Generator().manual_seed(config.seed), collate_fn=collate, num_workers=0)
    signature = {
        "source": source, "tokenizer_sha256": hashes,
        "token_stream_sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        "stream_tokens": len(ids), "supervised_tokens": len(ids) - 1,
        "chunks": len(dataset), "train_chunks": len(training), "validation_chunks": len(validation),
        "split_unit": "random chunks after tokenizer fitting", "seed": config.seed,
        "max_len": config.max_len, "val_fraction": config.val_fraction,
        "eos_convention": "EOS appended after every original dataset record",
    }
    return DataBundle(train_dl, val_dl, tokenizer, shuffle, signature)
