"""Statistics of the noise diagnosis that the stage-one inputs and report use:
within-gene R² sums, the share of a variable's variance a grouping explains, and
cell-state features. Pure functions; nothing reads labels here."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


def line_sums(
    prediction: np.ndarray, truth: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per line (row), the squared error and the squared truth over the entries
    whose truth is finite: the two sums of a within-gene R² against the training
    gene mean the truth is centred on (that mean scores 0)."""
    finite = np.isfinite(truth)
    if not np.isfinite(prediction[finite]).all():
        raise ValueError("a prediction is missing where the truth is finite")
    truth = np.where(finite, truth, 0.0)
    error = np.where(finite, prediction, 0.0) - truth
    return (error**2).sum(axis=1), (truth**2).sum(axis=1)


def r2_gain(
    sse: np.ndarray,
    reference_sse: np.ndarray,
    total: np.ndarray,
    *,
    repeats: int,
    seed: int,
) -> dict[str, float | list[float]]:
    """Pooled within-gene R² of one prediction minus a reference's on the same
    lines, ``(reference_sse - sse) / total`` summed over lines, with a 95% paired
    line bootstrap (the same resample for both)."""
    draws = np.random.default_rng(seed).integers(0, len(total), (repeats, len(total)))
    resampled = (reference_sse[draws].sum(1) - sse[draws].sum(1)) / total[draws].sum(1)
    return {
        "difference": float((reference_sse.sum() - sse.sum()) / total.sum()),
        "interval": [float(q) for q in np.quantile(resampled, [0.025, 0.975])],
    }


def between_share(
    values: np.ndarray, finite: np.ndarray, onehot: np.ndarray
) -> np.ndarray:
    """Per column, the between-group sum of squares over the total, over the
    finite rows (``values`` is zero where not finite)."""
    count = onehot.T @ finite  # groups x columns
    total = onehot.T @ values
    n = finite.sum(axis=0)
    grand = values.sum(axis=0) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        means = total / count
        between = np.nansum(count * (means - grand) ** 2, axis=0)
        overall = ((values - grand) ** 2 * finite).sum(axis=0)
        return np.where(overall > 0, between / overall, np.nan)


def group_share(
    frame: pd.DataFrame,
    groups: pd.Series,
    strata: pd.Series | None,
    *,
    permutations: int,
    seed: int,
) -> dict:
    """η² of ``groups`` on each column of ``frame`` (lines x columns), macro mean
    over columns, against a null that permutes group labels among the lines of
    each stratum (lineage; None: all lines). Missing values are left out per
    column."""
    lines = list(frame.index)
    labels = groups.loc[lines].astype(str).to_numpy()
    levels = sorted(set(labels))
    finite = np.isfinite(frame.to_numpy(dtype=np.float64)).astype(np.float64)
    values = np.where(finite > 0, frame.to_numpy(dtype=np.float64), 0.0)

    def onehot(assigned: np.ndarray) -> np.ndarray:
        return (assigned[:, None] == np.asarray(levels)[None, :]).astype(np.float64)

    observed = float(np.nanmean(between_share(values, finite, onehot(labels))))
    rng = np.random.default_rng(seed)
    if strata is None:
        blocks = [np.arange(len(lines))]
    else:
        blocks = [
            np.flatnonzero(strata.loc[lines].to_numpy() == stratum)
            for stratum in sorted(set(strata.loc[lines]))
        ]
    null = np.empty(permutations)
    for k in range(permutations):
        shuffled = labels.copy()
        for block in blocks:
            shuffled[block] = labels[rng.permutation(block)]
        null[k] = np.nanmean(between_share(values, finite, onehot(shuffled)))
    return {
        "observed": observed,
        "null_mean": float(null.mean()),
        "null_q95": float(np.quantile(null, 0.95)),
        "p_value": float((1 + (null >= observed).sum()) / (1 + permutations)),
        "groups": len(levels),
        "lines": len(lines),
    }


def weighted_quantile(values: Sequence[np.ndarray], quantile: float) -> np.ndarray:
    """Column quantiles of the rows of every array pooled, each array weighted
    equally (each row by 1 / its array's rows)."""
    pooled = np.vstack(values)
    weights = np.concatenate([np.full(len(v), 1.0 / len(v)) for v in values])
    out = np.empty(pooled.shape[1])
    for j in range(pooled.shape[1]):
        order = np.argsort(pooled[:, j], kind="stable")
        cumulative = np.cumsum(weights[order])
        cut = quantile * cumulative[-1]
        out[j] = pooled[order, j][np.searchsorted(cumulative, cut, side="left")]
    return out


def program_features(
    scores: Mapping[str, np.ndarray],
    training: Sequence[str],
    programs: Sequence[str],
    percentile: float,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Per line, the fraction of its cells above each program's threshold (the
    ``percentile`` of the training lines' pooled scores, each line weighted
    equally) and its mean score; the thresholds."""
    thresholds = weighted_quantile([scores[m] for m in training], percentile / 100)
    lines = list(scores)
    fractions = pd.DataFrame(
        [(scores[m] > thresholds).mean(axis=0) for m in lines],
        index=lines,
        columns=list(programs),
    )
    means = pd.DataFrame(
        [scores[m].mean(axis=0) for m in lines], index=lines, columns=list(programs)
    )
    return fractions, means, thresholds


def cluster_proportions(
    cells: Mapping[str, np.ndarray],
    training: Sequence[str],
    *,
    components: int,
    counts: Sequence[int],
    seed: int,
    assigned: Mapping[str, np.ndarray] | None = None,
) -> dict[int, pd.DataFrame]:
    """Per cluster count ``k``, each line's share of cells nearest each centroid.

    Each line's cells are centred on its own mean (line identity removed),
    projected on the leading principal components of the training lines'
    centred cells, and K-means is fitted on the training cells only. With
    ``assigned`` (other cells of the same lines, e.g. all of them where ``cells``
    holds a sample), the shares are of those cells, each centred on its own
    line's mean, under the same fit."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    centred = {m: x - x.mean(axis=0) for m, x in cells.items()}
    pca = PCA(n_components=components, random_state=seed)
    pca.fit(np.vstack([centred[m] for m in training]))
    fitted_on = np.vstack([pca.transform(centred[m]) for m in training])
    shared = cells if assigned is None else assigned
    projected = {m: pca.transform(x - x.mean(axis=0)) for m, x in shared.items()}
    out = {}
    for k in counts:
        model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(fitted_on)
        out[int(k)] = pd.DataFrame(
            [
                np.bincount(model.predict(projected[m]), minlength=k) / len(shared[m])
                for m in shared
            ],
            index=list(shared),
            columns=[f"cluster_{i}" for i in range(k)],
        )
    return out
