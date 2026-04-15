"""
vocabulary.py — Vocabulary class for token-to-index mapping.

Responsibilities:
  - Build a vocabulary from a list of raw text strings
  - Encode text to a list of integer indices
  - Decode a list of indices back to a string
  - Save and load vocabulary to/from a JSON file
  
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


class Vocabulary:
    """
    Manages the mapping between tokens (words) and integer indices.

    Special tokens:
        <pad> = 0  : Used to pad sequences to equal length in a batch
        <unk> = 1  : Used for tokens not seen during vocabulary build

    Example:
        vocab = Vocabulary(max_size=10000)
        vocab.build(["hello world", "world is great"])
        ids = vocab.encode("hello world")   # [2, 3]
        txt = vocab.decode([2, 3])          # "hello world"
    """

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    PAD_IDX   = 0
    UNK_IDX   = 1

    def __init__(self, max_size: int = 20_000):
        """
        Args:
            max_size: Maximum number of tokens to keep (most frequent kept).
        """
        self.max_size: int  = max_size
        self.token2idx: dict[str, int] = {}
        self.idx2token: dict[int, str] = {}
        self._built: bool = False

    # ── Build ─────────────────────────────────────────────────────
    def build(self, texts: list[str]) -> None:
        """
        Build vocabulary from a list of raw text strings.

        Tokenises by whitespace + lowercase, counts frequencies,
        keeps the top (max_size - 2) tokens, then prepends special tokens.

        Args:
            texts: List of raw text strings (e.g. training set reviews).
        """
        counter = Counter()
        for text in texts:
            counter.update(self._tokenize(text))

        # Start fresh with special tokens at fixed indices
        self.token2idx = {self.PAD_TOKEN: self.PAD_IDX,
                          self.UNK_TOKEN: self.UNK_IDX}

        for token, _ in counter.most_common(self.max_size - 2):
            self.token2idx[token] = len(self.token2idx)

        # Build reverse mapping
        self.idx2token = {idx: token for token, idx in self.token2idx.items()}
        self._built = True

    # ── Encode / Decode ───────────────────────────────────────────
    def encode(self, text: str) -> list[int]:
        """
        Convert a raw text string to a list of integer indices.

        Unknown tokens map to UNK_IDX. No truncation applied here —
        truncation is handled by IMDbDataset.

        Args:
            text: A raw text string.

        Returns:
            List of integer token indices.
        """
        self._check_built()
        return [
            self.token2idx.get(token, self.UNK_IDX)
            for token in self._tokenize(text)
        ]

    def decode(self, indices: list[int]) -> str:
        """
        Convert a list of integer indices back to a text string.

        Args:
            indices: List of integer token indices.

        Returns:
            Reconstructed text string (space-separated).
        """
        self._check_built()
        return " ".join(
            self.idx2token.get(idx, self.UNK_TOKEN) for idx in indices
        )

    # ── Save / Load ───────────────────────────────────────────────
    def save(self, path: str | Path) -> None:
        """
        Serialise the vocabulary to a JSON file.

        Args:
            path: Output .json file path.
        """
        self._check_built()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.token2idx, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        """
        Restore a Vocabulary from a saved JSON file.

        Args:
            path: Path to the saved .json vocabulary file.

        Returns:
            A fully built Vocabulary instance.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Vocabulary file not found: {path}")

        vocab = cls()
        with open(path, "r", encoding="utf-8") as f:
            vocab.token2idx = {k: int(v) for k, v in json.load(f).items()}
        vocab.idx2token = {idx: token for token, idx in vocab.token2idx.items()}
        vocab.max_size  = len(vocab.token2idx)
        vocab._built    = True
        return vocab

    # ── Helpers ───────────────────────────────────────────────────
    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Lowercase + whitespace tokenisation."""
        return text.lower().split()

    def _check_built(self) -> None:
        """Raise if vocabulary hasn't been built yet."""
        if not self._built:
            raise RuntimeError(
                "Vocabulary is empty. Call vocab.build(texts) first "
                "or load a saved vocab with Vocabulary.load(path)."
            )

    # ── Dunder helpers ────────────────────────────────────────────
    def __len__(self) -> int:
        """Return current vocabulary size."""
        return len(self.token2idx)

    def __contains__(self, token: str) -> bool:
        """Support: 'hello' in vocab"""
        return token in self.token2idx

    def __repr__(self) -> str:
        status = f"size={len(self)}" if self._built else "not built"
        return f"Vocabulary({status}, max_size={self.max_size})"
