# Input data

- `cache/babylm_tokens.pt`: encoded BabyLM stream, reused by Part 3.
- `blimp/`: the 67 official benchmark JSONL files and `source.json`.

These generated files stay local and are excluded from Git. The pipeline
downloads/encodes missing data when needed. The existing cache was moved here
without changing its contents.

The cache records the tokenizer hashes. If you deliberately change the
token-stream encoding algorithm, create a new cache and a separate experiment.
Keep the current cache to reproduce the exact stream in the saved baseline.
