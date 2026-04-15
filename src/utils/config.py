"""
config.py — Config dataclass that loads configs/default.yaml.

Responsibilities:
  - Parse and validate the YAML config file
  - Resolve device: "auto" to actual "cuda" / "cpu"
  - Expose all settings as typed attributes (no dict lookups in other files)
"""

from __future__ import annotations

import yaml
import torch
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    """Hyperparameters related to the dataset and vocabulary."""
    dataset_name: str
    max_vocab:    int
    max_seq_len:  int
    num_classes:  int


@dataclass
class ModelConfig:
    """Hyperparameters for the RNNClassifier architecture."""
    embed_dim:     int
    hidden_dim:    int
    n_layers:      int
    dropout:       float
    bidirectional: bool


@dataclass
class TrainingConfig:
    """Hyperparameters controlling the training loop."""
    batch_size:         int
    epochs:             int
    lr:                 float
    clip_grad_norm:     float
    val_every_n_epochs: int


@dataclass
class PathsConfig:
    """File system paths used across the project."""
    checkpoint_dir: Path
    vocab_path:     Path
    log_file:       Path


@dataclass
class Config:
    """
    Top-level config object. Use Config.from_yaml() to construct.

    Example:
        config = Config.from_yaml("configs/default.yaml")
        print(config.model.hidden_dim)   # 256
        print(config.device)             # "cuda" or "cpu"
    """
    data:     DataConfig
    model:    ModelConfig
    training: TrainingConfig
    paths:    PathsConfig
    device:   str

    # ── Factory method ────────────────────────────────────────────
    @staticmethod
    def from_yaml(path: str | Path) -> "Config":
        """Load and parse a YAML config file into a Config object."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, "r") as f:
            raw = yaml.safe_load(f)

        # Resolve device
        device_raw = raw.get("device", "auto")
        device = (
            "cuda" if torch.cuda.is_available() else "cpu"
            if device_raw == "auto"
            else device_raw
        )

        return Config(
            data=DataConfig(**raw["data"]),
            model=ModelConfig(**raw["model"]),
            training=TrainingConfig(**raw["training"]),
            paths=PathsConfig(
                checkpoint_dir=Path(raw["paths"]["checkpoint_dir"]),
                vocab_path=Path(raw["paths"]["vocab_path"]),
                log_file=Path(raw["paths"]["log_file"]),
            ),
            device=device,
        )

    # ── Utility ───────────────────────────────────────────────────
    def to_dict(self) -> dict:
        """Serialize config to a flat dictionary (useful for logging)."""
        return {
            "device": self.device,
            # Data
            "dataset_name":        self.data.dataset_name,
            "max_vocab":           self.data.max_vocab,
            "max_seq_len":         self.data.max_seq_len,
            "num_classes":         self.data.num_classes,
            # Model
            "embed_dim":           self.model.embed_dim,
            "hidden_dim":          self.model.hidden_dim,
            "n_layers":            self.model.n_layers,
            "dropout":             self.model.dropout,
            "bidirectional":       self.model.bidirectional,
            # Training
            "batch_size":          self.training.batch_size,
            "epochs":              self.training.epochs,
            "lr":                  self.training.lr,
            "clip_grad_norm":      self.training.clip_grad_norm,
            "val_every_n_epochs":  self.training.val_every_n_epochs,
            # Paths
            "checkpoint_dir":      str(self.paths.checkpoint_dir),
            "vocab_path":          str(self.paths.vocab_path),
            "log_file":            str(self.paths.log_file),
        }

    def __repr__(self) -> str:
        lines = [f"Config(device={self.device})"]
        for k, v in self.to_dict().items():
            if k != "device":
                lines.append(f"  {k}: {v}")
        return "\n".join(lines)
