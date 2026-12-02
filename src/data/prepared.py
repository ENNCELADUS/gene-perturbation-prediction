"""Prepared inputs (``lines/<ModelID>.npz``, ``response/`` and the
``prepared_inputs.json`` manifest, written last): one line's arrays and the manifest.
Expression is in STATE's log space; only Tx1 embeddings come from raw counts."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from src.data.basal import align_columns
from src.data.expression import library_sizes, log_normalize
from src.data.q_sc import QScFeatures, compute_q_sc

PREPARED_METADATA_FILENAME: Final[str] = "prepared_inputs.json"
EXPRESSION_TRANSFORM: Final[str] = "log1p_normalize_total"


@dataclass(frozen=True)
class PreparedLine:
    """One line's selected basal cells: Tx1 embeddings, log-space HVG, q_sc."""

    controls_tx1: np.ndarray
    basal_hvg: np.ndarray
    q_sc: QScFeatures


def select_context_cells(
    model_id: str, cell_ids: Sequence[object], count: int
) -> np.ndarray:
    """``count`` cell positions ranked by ``sha256(ModelID|cell)``.

    Repeats the ranking when the line has fewer cells than ``count``.
    """
    identifiers = tuple(str(value) for value in cell_ids)
    ranked = sorted(
        range(len(identifiers)),
        key=lambda index: hashlib.sha256(
            f"{model_id}|{identifiers[index]}".encode()
        ).digest(),
    )
    selected = ranked[: min(count, len(ranked))]
    while len(selected) < count:
        selected.append(selected[len(selected) % len(ranked)])
    return np.asarray(selected, dtype=np.int64)


def prepare_line(
    counts: object,
    cell_ids: Sequence[str],
    symbols: Sequence[str],
    embeddings: np.ndarray,
    cached_cells: Sequence[str],
    *,
    model_id: str,
    hvg_order: Sequence[str],
    genes: Sequence[str],
    target_sum: float,
    cells_per_context: int,
) -> PreparedLine:
    """Log-space HVG and q_sc of one line from its raw source matrix.

    ``counts`` holds raw UMI over every gene of the source (``cell_ids`` rows,
    ``symbols`` columns); the library size of each cell is its total over
    all of them. The context cells are the Tx1-cached cells, in
    :func:`select_context_cells` order; q_sc summarises every source cell.
    """
    sizes = library_sizes(counts)
    order = select_context_cells(model_id, cached_cells, cells_per_context)
    rows = pd.Index(cell_ids).get_indexer([cached_cells[i] for i in order])
    if (rows < 0).any():
        raise ValueError(f"{model_id}: Tx1-cached cells are missing from the source")
    hvg, _ = align_columns(counts[rows], symbols, hvg_order)
    panel_symbols = [str(symbol).strip().upper() for symbol in symbols]
    return PreparedLine(
        controls_tx1=np.array(embeddings[order], dtype=np.float32),
        basal_hvg=log_normalize(hvg, sizes[rows], target_sum),
        q_sc=compute_q_sc(counts, panel_symbols, genes, sizes, target_sum),
    )


def write_prepared_line(path: Path, line: PreparedLine) -> None:
    """Atomically write one line's ``.npz``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        np.savez(
            handle,
            controls_tx1=line.controls_tx1,
            basal_hvg=line.basal_hvg,
            q_sc_values=line.q_sc.values,
            q_sc_available=line.q_sc.available,
        )
    os.replace(temporary, path)


def read_prepared_line(path: Path, genes: tuple[str, ...]) -> PreparedLine:
    with np.load(path) as payload:
        return PreparedLine(
            controls_tx1=payload["controls_tx1"],
            basal_hvg=payload["basal_hvg"],
            q_sc=QScFeatures(
                symbols=genes,
                values=payload["q_sc_values"],
                available=payload["q_sc_available"],
            ),
        )


def read_manifest(root: Path) -> dict[str, Any]:
    """The prepared manifest; refuses one prepared before the log expression space."""
    path = Path(root) / PREPARED_METADATA_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}; run preparation first")
    manifest = json.loads(path.read_text())
    if "expression_space" not in manifest:
        raise ValueError(
            f"{path} has no expression_space: it was prepared in raw-count space by "
            "older code and STATE must not read it; prepare a new prepared_root"
        )
    return manifest
