"""Precomputed ESM2 gene embeddings keyed by upper-case symbol."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class Esm2EmbeddingTable:
    """Per-gene ESM2 embedding vectors keyed by upper-case symbol."""

    dim: int
    vectors_by_symbol: dict[str, np.ndarray]


def load_esm2_embeddings(npz: Path) -> Esm2EmbeddingTable:
    """A precomputed ESM2 ``.npz`` (``symbols``, ``vectors``, ``resolved``) without
    its unresolved genes."""
    with np.load(npz, allow_pickle=True) as payload:
        symbols = np.asarray(payload["symbols"], dtype=object)
        vectors = np.asarray(payload["vectors"], dtype=np.float32)
        resolved = np.asarray(payload["resolved"], dtype=bool)
    table: dict[str, np.ndarray] = {}
    for symbol, vector, ok in zip(symbols, vectors, resolved, strict=True):
        if bool(ok):
            table[str(symbol).upper()] = vector
    return Esm2EmbeddingTable(dim=int(vectors.shape[1]), vectors_by_symbol=table)
