# Trained tokenizer

`babylm_bpe-vocab.json` and `babylm_bpe-merges.txt` are the group's trained
8000-token byte-level BPE tokenizer. Keep this pair together.

Training and BLiMP evaluation load these exact files. Each training run also
saves a copy under its output folder. Do not retrain the tokenizer to continue
an existing model: changing token IDs changes the model's input/output meaning.
