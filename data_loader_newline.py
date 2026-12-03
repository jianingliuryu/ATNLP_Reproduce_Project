import math  # for rounding up
import torch
from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer
from torch.utils.data import TensorDataset, random_split, DataLoader

# laid out in the assignment
VOCAB_SIZE = 8000
BLOCK = 256
BATCH_SIZE = 32
SEED = 42
VAL_FRACTION = 0.05

# CrossEntropyLoss skips targets with this value
IGNORE = -100

# we must use the same tokenizer the model was trained on in experiment 2
TOKENIZER_PREFIX = "babylm_bpe"


def load_texts():  # returns the text column of the train split
    ds = load_dataset("BabyLM-community/BabyLM-2026-Strict-Small")
    return ds["train"]["text"]


# files are found relative to where Python is run, so run from the repo's root
def get_tokenizer(prefix=TOKENIZER_PREFIX):  # build tokenizer from saved files
    return ByteLevelBPETokenizer(
        prefix + "-vocab.json",
        prefix + "-merges.txt",
    )


# encoding takes a few seconds
def get_token_stream(tokenizer, separator="eos"):
    # separator decides what is placed between rows:
    #   "eos":     <|endoftext|> after every row (our baseline setup)
    #   "newline": a newline after every row, so neighboring rows (e.g. a
    #              question and its answer) read as one continuing text
    if separator == "eos":
        sep_ids = [tokenizer.token_to_id("<|endoftext|>")]
    elif separator == "newline":
        sep_ids = tokenizer.encode("\n").ids  # one id: the newline byte
    else:
        raise ValueError("separator must be 'eos' or 'newline'")

    texts = load_texts()
    encodings = tokenizer.encode_batch(texts)  # one Encoding object per sentence

    # one long list of token ids: sentence tokens, separator, sentence tokens, separator, ...
    all_ids = []
    for enc in encodings:
        for token_id in enc.ids:
            all_ids.append(token_id)
        for token_id in sep_ids:
            all_ids.append(token_id)

    # 1D tensor of 64-bit integers (nn.Embedding needs integer ids)
    return torch.tensor(all_ids, dtype=torch.long)


def make_chunks(ids, block_size, pad_id):
    # inputs and targets are the stream shifted by one:
    # the target at each position is the next token
    inputs = ids[:-1]   # all but the last token
    targets = ids[1:]   # all but the first token

    num_targets = len(targets)
    num_chunks = math.ceil(num_targets / block_size)  # round up: leftover tokens get one extra chunk
    n_pad = num_chunks * block_size - num_targets

    inputs = torch.cat([inputs, torch.full((n_pad,), pad_id)])
    targets = torch.cat([targets, torch.full((n_pad,), IGNORE)])  # loss skips padded targets

    # from 1D tensor to a table with one row per chunk
    x_all = inputs.view(num_chunks, block_size)
    y_all = targets.view(num_chunks, block_size)
    return x_all, y_all


# build and return a function, so collate_fn knows pad_id without a global
def make_collate_fn(pad_id):
    def collate_fn(batch):
        all_x = []
        all_y = []
        # a batch is 32 (x, y) pairs
        for x, y in batch:
            all_x.append(x)
            all_y.append(y)

        # transforming 32 tensors of shape [256] to one tensor of shape [32, 256]
        x = torch.stack(all_x)
        y = torch.stack(all_y)

        # True for real tokens, False for <pad>
        # shape [B, 1, 1, T] so it broadcasts over heads and positions
        mask = (x != pad_id).unsqueeze(1).unsqueeze(2)
        return x, y, mask
    return collate_fn


def get_dataloaders(prefix=TOKENIZER_PREFIX, block=BLOCK, separator="eos"):
    torch.manual_seed(SEED)  # makes the training shuffle reproducible

    tokenizer = get_tokenizer(prefix)
    pad_id = tokenizer.token_to_id("<pad>")

    # the baseline tokenizer must have exactly 8000 tokens as in the assignment
    # (alternative tokenizers may differ, so build the model with tokenizer.get_vocab_size())
    if prefix == TOKENIZER_PREFIX:
        assert tokenizer.get_vocab_size() == VOCAB_SIZE, "tokenizer/model vocab mismatch"

    ids = get_token_stream(tokenizer, separator)
    x_all, y_all = make_chunks(ids, block, pad_id)
    full_ds = TensorDataset(x_all, y_all)

    n_val = int(VAL_FRACTION * len(full_ds))  # 5% for validation
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED),  # seeded, so the split is identical on every run and machine
    )

    collate_fn = make_collate_fn(pad_id)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)  # reshuffle every epoch
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    return train_dl, val_dl, tokenizer


if __name__ == "__main__":
    # sanity checks for both separators:
    # shapes, targets are inputs shifted by one, ids fit the vocabulary
    for sep in ["eos", "newline"]:
        train_dl, val_dl, tokenizer = get_dataloaders(separator=sep)
        x, y, mask = next(iter(train_dl))
        print(f"separator = {sep}")
        print(x.shape, y.shape, mask.shape)
        print(torch.equal(x[0, 1:], y[0, :-1]))
        print(x.max().item() < tokenizer.get_vocab_size())