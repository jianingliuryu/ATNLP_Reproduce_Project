"""Small file and reproducibility helpers used by the experiment scripts."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import torch


def check_arguments():
    """Reject old CLI flags, which could otherwise be silently ignored.

    Settings now live in configs/settings.py. For example, an old --smoke-test flag
    must not accidentally start the real experiment after removing argparse.
    """
    if len(sys.argv) > 1:
        raise SystemExit("Run this script without arguments. Edit configs/settings.py for settings.")


def sha256_file(path):
    """Calculate a file fingerprint, used to identify tokenizers and weights."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    """Save a readable dictionary, replacing the file only after writing it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def append_csv(path, row):
    """Append one dictionary as a CSV row; write its column names once."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def save_checkpoint(path, checkpoint):
    """Write a checkpoint safely so an interrupted save leaves last.pt intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    """Load saved tensors onto CPU; the caller moves the model to its device.

    This also reads the checkpoints created before the readability refactor.
    """
    return torch.load(path, map_location="cpu", weights_only=True)


def choose_device(name="auto"):
    """Use a requested device, or prefer CUDA, then MPS, then CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def capture_rng(device):
    """Save the random generators used by model initialization and dropout.

    The DataLoader's shuffle generator is saved separately in the checkpoint.
    Training uses PyTorch randomness, so Python/NumPy random states are not needed.
    """
    state = {"torch": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state_all()
    if device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_rng(state, device):
    """Restore PyTorch randomness when continuing a completed-epoch checkpoint."""
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])
    if device.type == "mps" and "mps" in state:
        torch.mps.set_rng_state(state["mps"])


def blimp_result_dir(run_dir, epoch, pairs_per_subtask=None):
    """Choose separate folders for full results and diagnostic samples."""
    name = f"epoch_{epoch:02d}"
    if pairs_per_subtask is not None:
        name += f"_per_subtask_{pairs_per_subtask}"
    return Path(run_dir) / "blimp" / name
