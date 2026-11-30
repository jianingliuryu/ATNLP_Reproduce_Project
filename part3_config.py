"""Settings for Part 3. The existing model and loader stay unchanged."""

from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
IGNORE_INDEX = -100


@dataclass(frozen=True)
class TrainConfig:
    vocab_size: int = 8000
    emb_dim: int = 512
    num_layers: int = 4
    num_heads: int = 8
    dropout: float = 0.1
    max_len: int = 256
    batch_size: int = 32
    learning_rate: float = 3e-4
    grad_clip: float = 1.0
    seed: int = 42
    val_fraction: float = 0.05
    epochs: int = 10
    validate_every: int = 200
    smoke_test: bool = False

    def validate(self):
        for name in ("vocab_size", "emb_dim", "num_layers", "num_heads", "max_len", "batch_size", "epochs", "validate_every"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.emb_dim % self.num_heads:
            raise ValueError("emb_dim must be divisible by num_heads")
        if not 0 <= self.dropout < 1 or not 0 < self.val_fraction < 1:
            raise ValueError("dropout or val_fraction is outside its valid range")
        if self.learning_rate <= 0 or self.grad_clip <= 0:
            raise ValueError("learning_rate and grad_clip must be positive")

    def model_kwargs(self):
        return {key: getattr(self, key) for key in
                ("vocab_size", "emb_dim", "num_layers", "num_heads", "dropout", "max_len")}

    def to_dict(self):
        return asdict(self)


def smoke_config():
    """A clearly labeled, offline diagnostic, not the assignment experiment."""
    return TrainConfig(emb_dim=64, num_layers=2, num_heads=4, max_len=32,
                       batch_size=4, dropout=0.1, epochs=1, validate_every=5,
                       smoke_test=True)
