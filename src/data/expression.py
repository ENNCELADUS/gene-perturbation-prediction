"""STATE's expression space, as arc-state's ``preprocess_train``: whole-library
normalize_total, then log1p; and the per-cell scaling and log moments that the cell
summaries share."""

import numpy as np
from scipy import sparse


def library_sizes(matrix) -> np.ndarray:
    """UMI total per cell over every column of the source matrix."""
    return np.asarray(matrix.sum(axis=1), dtype=np.float64).ravel()


def log_normalize(matrix, library_size: np.ndarray, target_sum: float) -> np.ndarray:
    """``log1p(x * target_sum / library_size)``; cells with no UMI stay zero."""
    dense = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    scale = np.zeros_like(library_size, dtype=np.float64)
    nonzero = library_size > 0
    scale[nonzero] = target_sum / library_size[nonzero]
    return np.log1p(dense * scale[:, None]).astype(np.float32)


def scale_to_total(
    counts: sparse.csr_matrix, library: np.ndarray, target_sum: float
) -> sparse.csr_matrix:
    """``x * target_sum / L`` per cell, sparse; cells without UMI stay zero."""
    scale = np.zeros_like(library)
    scale[library > 0] = target_sum / library[library > 0]
    return sparse.csr_matrix(sparse.diags(scale) @ counts)


def log_moments(scaled: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """Mean and population variance over cells of ``log1p`` of a scaled matrix."""
    logged = scaled.copy()
    logged.data = np.log1p(logged.data)
    n_cells = logged.shape[0]
    mean = np.asarray(logged.sum(axis=0)).ravel() / n_cells
    square = np.asarray(logged.multiply(logged).sum(axis=0)).ravel() / n_cells
    return mean, np.maximum(square - mean**2, 0.0)


def median_library_size(*sizes: np.ndarray) -> float:
    """Median library size over the pooled cells of every given source."""
    return float(np.median(np.concatenate(sizes)))
