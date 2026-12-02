"""Raw-count helpers and memory-bounded readers of Perturb-seq sources: raw UMI
counts, one row chunk (or parquet shard) at a time; no expression-space transform."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Final, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse
from scipy.sparse import csr_matrix

_LOGGER = logging.getLogger(__name__)

_ENSEMBL_ID_PATTERN = re.compile(r"^ENSG\d+(\.\d+)?$")
_SYMBOL_COLUMNS: Final[tuple[str, ...]] = ("gene_symbol", "gene_symbols", "gene_name")

# X-Atlas-Orion parquet schema: one row per cell, parallel token/value arrays.
_XATLAS_GENE_TOKEN_COL: Final[str] = "gene_token_id"
_XATLAS_EXPRESSION_COL: Final[str] = "gene_expression"
_XATLAS_PERTURBATION_COL: Final[str] = "gene_target"
_XATLAS_PASS_GUIDE_FILTER_COL: Final[str] = "pass_guide_filter"
XATLAS_GENE_METADATA_TOKEN_COL: Final[str] = "gene_token_id"

#: Rows per backed read; one huge fancy index over a dense unchunked HDF5
#: dataset can spin for tens of minutes before reading a byte.
_MATERIALIZE_CHUNK_ROWS: Final[int] = 2000


def require_raw_counts(matrix: object, label: str) -> None:
    """Raise unless ``matrix`` holds finite, non-negative integer UMI counts.

    An already normalised or log-transformed source would otherwise be
    transformed a second time without any error.
    """
    data = matrix.data if sparse.issparse(matrix) else np.asarray(matrix).ravel()
    if data.size and (
        not np.isfinite(data).all()
        or (data < 0).any()
        or not np.equal(data, np.floor(data)).all()
    ):
        raise ValueError(
            f"{label}: expression must be raw integer UMI counts (found non-integer, "
            "negative or non-finite values; the source may already be normalised)"
        )


def symbol_column(var: pd.DataFrame) -> str:
    """The ``var`` gene-symbol column: the one of ``_SYMBOL_COLUMNS`` present."""
    candidates = [name for name in _SYMBOL_COLUMNS if name in var.columns]
    if len(candidates) != 1:
        raise ValueError(
            f"var needs exactly one gene-symbol column of {_SYMBOL_COLUMNS}, "
            f"found {candidates}"
        )
    return candidates[0]


def align_columns(
    matrix: object, symbols: Sequence[str], order: Sequence[str]
) -> tuple[csr_matrix, np.ndarray]:
    """Re-express columns in ``order`` by exact symbol match.

    Columns sharing a symbol are summed; genes of ``order`` absent from
    ``symbols`` are zero columns and ``False`` in the returned mask.
    """
    position = {str(gene): index for index, gene in enumerate(order)}
    target = np.asarray([position.get(str(symbol), -1) for symbol in symbols])
    keep = np.flatnonzero(target >= 0)
    mapper = csr_matrix(
        (np.ones(len(keep), dtype=np.float64), (keep, target[keep])),
        shape=(len(target), len(position)),
    )
    source = (
        csr_matrix(matrix)
        if sparse.issparse(matrix)
        else csr_matrix(np.asarray(matrix))
    )
    present = np.zeros(len(position), dtype=bool)
    present[target[keep]] = True
    return (source @ mapper).tocsr(), present


def assert_tx1_input_contract(adata: ad.AnnData) -> None:
    """Raw non-negative finite ``.X``, Ensembl ``var`` index, ``cell_type`` set."""
    matrix = adata.X
    data = matrix.data if sparse.issparse(matrix) else np.asarray(matrix).ravel()
    if data.size and not np.all(np.isfinite(data)):
        raise ValueError(
            "Tx1 input contract violation: .X contains non-finite values (NaN or inf)"
        )
    if data.size and np.any(data < 0):
        raise ValueError("Tx1 input contract violation: .X contains negative values")
    if "cell_type" not in adata.obs.columns:
        raise ValueError("Tx1 input contract violation: obs is missing 'cell_type'")
    index = adata.var.index.astype(str)
    if not len(index) or not all(_ENSEMBL_ID_PATTERN.match(value) for value in index):
        raise ValueError(
            "Tx1 input contract violation: var.index must be Ensembl gene ids "
            f"matching {_ENSEMBL_ID_PATTERN.pattern!r}"
        )
    if "ensembl_id" not in adata.var.columns:
        raise ValueError(
            "Tx1 input contract violation: var is missing the 'ensembl_id' column "
            "that the Tx1 encoder reads"
        )


def require_ensembl_source(
    var: pd.DataFrame, var_ensembl_col: str, h5ad_path: Path
) -> None:
    """Ensembl ids must be a ``var`` column or the named ``var`` index."""
    if var_ensembl_col in var.columns or var.index.name == var_ensembl_col:
        return
    raise ValueError(
        f"{h5ad_path} var has neither a column nor an index named "
        f"{var_ensembl_col!r}; available columns: {sorted(var.columns)}, "
        f"index name: {var.index.name!r}"
    )


def row_chunks(
    matrix: object,
    sorted_indices: np.ndarray,
    *,
    chunk_size: int = _MATERIALIZE_CHUNK_ROWS,
    sparsify_chunks: bool = False,
) -> Iterator[object]:
    """Rows ``sorted_indices`` (ascending) of a backed matrix, one chunk at a time.

    ``sparsify_chunks`` converts each dense chunk to CSR before the next is read.
    """
    for start in range(0, len(sorted_indices), chunk_size):
        chunk = matrix[sorted_indices[start : start + chunk_size], :]
        if sparsify_chunks and not sparse.issparse(chunk):
            chunk = csr_matrix(chunk)
        yield chunk


def assemble_tahoe_matrix(
    reservoir: list[tuple[np.ndarray, np.ndarray]], metadata: pd.DataFrame
) -> tuple[csr_matrix, pd.DataFrame]:
    """CSR matrix and Ensembl ``var`` for Tahoe-100M token/value cells.

    Tokens absent from ``metadata`` are dropped with a warning; ``ensembl_id``
    becomes ``var.index``.
    """
    valid_tokens = {int(token) for genes, _ in reservoir for token in genes.tolist()}
    tokens = sorted(token for token in valid_tokens if token in metadata.index)
    n_dropped = len(valid_tokens) - len(tokens)
    if n_dropped:
        _LOGGER.warning(
            "dropped %d/%d (%.1f%%) otherwise-valid gene tokens missing from "
            "gene metadata index",
            n_dropped,
            len(valid_tokens),
            100.0 * n_dropped / len(valid_tokens),
        )
    positions = {token: index for index, token in enumerate(tokens)}
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    for row_index, (genes, counts) in enumerate(reservoir):
        for token, count in zip(genes.tolist(), counts.tolist(), strict=True):
            position = positions.get(int(token))
            if position is not None:
                rows.append(row_index)
                columns.append(position)
                values.append(count)
    matrix = csr_matrix((values, (rows, columns)), shape=(len(reservoir), len(tokens)))
    var = metadata.loc[tokens, ["ensembl_id", "gene_symbol"]].copy()
    var.index = var["ensembl_id"].astype(str)
    return matrix, var


def read_xatlas_shard(
    path: Path, control_label: str, pass_guide_filter_value: int
) -> tuple[list[str], np.ndarray, pa.Table, np.ndarray]:
    """Perturbed, guide-QC-passing rows of one shard, token lists left in Arrow.

    Keeps rows whose perturbation label is not ``control_label`` and whose guide
    QC equals ``pass_guide_filter_value``, reading the label and QC columns
    only. Returns ``(labels, rows, table, [total, after_label_filter,
    after_guide_filter])``: ``rows[i]`` is the ``table`` row (token and value
    lists) of ``labels[i]``.
    """
    table = pq.read_table(
        path,
        columns=[
            _XATLAS_PERTURBATION_COL,
            _XATLAS_PASS_GUIDE_FILTER_COL,
            _XATLAS_GENE_TOKEN_COL,
            _XATLAS_EXPRESSION_COL,
        ],
    )
    frame = table.select(
        [_XATLAS_PERTURBATION_COL, _XATLAS_PASS_GUIDE_FILTER_COL]
    ).to_pandas()
    target = frame[_XATLAS_PERTURBATION_COL]
    perturbed = np.flatnonzero((target.astype(str) != control_label).to_numpy())
    guide = frame[_XATLAS_PASS_GUIDE_FILTER_COL].iloc[perturbed].astype(int)
    rows = perturbed[(guide == pass_guide_filter_value).to_numpy()]
    labels = [str(value) for value in target.iloc[rows]]
    counts = np.array([len(frame), len(perturbed), len(rows)], dtype=np.int64)
    return (
        labels,
        rows,
        table.select([_XATLAS_GENE_TOKEN_COL, _XATLAS_EXPRESSION_COL]),
        counts,
    )


def xatlas_token_rows(table: pa.Table, rows: np.ndarray) -> tuple[np.ndarray, ...]:
    """``(cell, token, value)`` of every positive entry of ``table`` rows ``rows``.

    ``cell`` indexes ``rows``; entries keep their order within each cell.
    X-Atlas tokens reserve no special ids; only positive values are kept.
    """
    subset = table.take(pa.array(rows, type=pa.int64()))
    tokens = subset.column(_XATLAS_GENE_TOKEN_COL).combine_chunks()
    values = subset.column(_XATLAS_EXPRESSION_COL).combine_chunks()
    lengths = np.asarray(tokens.value_lengths(), dtype=np.int64)
    if not np.array_equal(lengths, np.asarray(values.value_lengths(), dtype=np.int64)):
        raise ValueError("X-Atlas-Orion token and value lists differ in length")
    cell = np.repeat(np.arange(len(rows)), lengths)
    token = np.asarray(tokens.flatten().to_numpy(zero_copy_only=False), dtype=np.int64)
    value = np.asarray(
        values.flatten().to_numpy(zero_copy_only=False), dtype=np.float32
    )
    positive = value > 0
    return cell[positive], token[positive], value[positive]
