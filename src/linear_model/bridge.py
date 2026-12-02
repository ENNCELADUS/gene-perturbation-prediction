"""The per-gene affine bridge from quantile-normalised pseudo-bulk to bulk, and what
every bridge remedy shares. 3' UMI counts lack TPM's gene-length normalisation, so
offset and slope differ by gene."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Bridge:
    genes: tuple[str, ...]
    slope: np.ndarray
    intercept: np.ndarray

    def apply(self, pseudobulk: pd.DataFrame) -> pd.DataFrame:
        values = pseudobulk.loc[:, list(self.genes)].to_numpy(dtype=np.float64)
        return pd.DataFrame(
            values * self.slope + self.intercept,
            index=pseudobulk.index,
            columns=list(self.genes),
        )


def _aligned(left: pd.DataFrame, right: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if list(left.index) != list(right.index) or list(left.columns) != list(
        right.columns
    ):
        raise ValueError("pseudo-bulk and bulk must be aligned on lines and genes")
    return left.to_numpy(dtype=np.float64), right.to_numpy(dtype=np.float64)


def fit_bridge(pseudobulk: pd.DataFrame, bulk: pd.DataFrame) -> Bridge:
    """Least squares per gene; a gene constant in pseudo-bulk maps to its bulk mean."""
    x, y = _aligned(pseudobulk, bulk)
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    variance = ((x - x_mean) ** 2).mean(axis=0)
    covariance = ((x - x_mean) * (y - y_mean)).mean(axis=0)
    varies = np.ptp(x, axis=0) > 0
    slope = np.where(varies, covariance / np.where(varies, variance, 1.0), 0.0)
    return Bridge(tuple(pseudobulk.columns), slope, y_mean - slope * x_mean)


def bridge_quality(bridged: pd.DataFrame, bulk: pd.DataFrame) -> pd.Series:
    """Per-gene Pearson across lines; NaN where either side is constant."""
    x, y = _aligned(bridged, bulk)
    varies = (np.ptp(x, axis=0) > 0) & (np.ptp(y, axis=0) > 0)
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    denominator = np.sqrt((x**2).sum(axis=0) * (y**2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.where(varies, (x * y).sum(axis=0) / denominator, np.nan)
    return pd.Series(rho, index=bridged.columns, name="bridge_pearson")


#: Per-gene bridge correlations counted at or above each threshold.
THRESHOLDS = (0.3, 0.5, 0.7)


@dataclass(frozen=True)
class BridgeBase:
    """Quantile-normalised sources every remedy starts from, keyed by ModelID.

    Attributes:
        bulk: Training-side bulk rows.
        oracle: Validation lines' bulk rows (off-contract; scored, never fitted).
        pseudobulk: Pseudo-bulk of the 226 lines.
        paired: Labelled single-cell training lines with bulk RNA: the bridge's
            fit lines.
        single_cell_train: Every labelled single-cell training line, with or
            without bulk RNA.
        val: Validation lines.
        test: Test lines.
        folds: Patient-grouped fold of each line of ``single_cell_train``.
    """

    bulk: pd.DataFrame
    oracle: pd.DataFrame
    pseudobulk: pd.DataFrame
    paired: tuple[str, ...]
    single_cell_train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]
    folds: Mapping[str, int]


@dataclass(frozen=True)
class BridgeInputs:
    """What a remedy hands the linear model.

    Attributes:
        expression: Rows the linear model is fitted on (training-side bulk, possibly
            transformed).
        queries: ``val`` and ``test`` (bridged pseudo-bulk) and ``oracle``
            (validation bulk), in the space of ``expression``.
        oof_paired: Out-of-fold bridged rows of the paired lines, for diagnostics;
            anything a remedy learns is refitted without each row's fold.
        oof_bulk: The paired lines' bulk in the space of ``oof_paired``: what the
            diagnostics compare it with.
        gene_space: Expression genes the gene-level blocks may read; None for all.
        gene_rows: Rows the gene-level blocks are fitted on instead of
            ``expression``; None for ``expression``'s fit rows.
    """

    expression: pd.DataFrame
    queries: Mapping[str, pd.DataFrame]
    oof_paired: pd.DataFrame
    oof_bulk: pd.DataFrame
    gene_space: tuple[str, ...] | None = None
    gene_rows: pd.DataFrame | None = None


def oof_bridged(
    pseudobulk: pd.DataFrame,
    bulk: pd.DataFrame,
    paired: Sequence[str],
    lines: Sequence[str],
    folds: Mapping[str, int],
    *,
    reading: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Bridged pseudo-bulk of ``lines``, each from a bridge fitted on the paired
    lines outside its fold; rows in ``lines`` order. With ``reading`` (other
    pseudo-bulk of ``lines``, e.g. another deposit), the bridges fitted on
    ``pseudobulk`` are applied to its rows instead."""
    query = pseudobulk if reading is None else reading
    parts = []
    for fold in sorted({folds[m] for m in lines}):
        fit = [m for m in paired if folds[m] != fold]
        held = [m for m in lines if folds[m] == fold]
        bridge = fit_bridge(pseudobulk.loc[fit], bulk.loc[fit])
        parts.append(bridge.apply(query.loc[held]))
    return pd.concat(parts).loc[list(lines)]


def bridge_diagnostics(
    oof_paired: pd.DataFrame,
    bulk_paired: pd.DataFrame,
    selective: Sequence[str],
    paralogs: pd.DataFrame,
) -> dict:
    """Per-gene Pearson across lines between out-of-fold bridged pseudo-bulk and
    bulk: quartiles over the defined genes, and counts at or above each threshold
    for every gene, the selective genes and the selective genes' paralogs present
    in the space (an undefined correlation counts below every threshold)."""
    quality = bridge_quality(
        oof_paired, bulk_paired.loc[oof_paired.index, oof_paired.columns]
    )
    present = set(quality.index)
    selective_present = [g for g in selective if g in present]
    partner = paralogs.loc[paralogs["gene"].isin(set(selective)), "paralog"]
    paralogs_present = sorted(set(partner) & present)

    def counts(genes: Sequence[str]) -> dict:
        values = quality.loc[list(genes)]
        return {
            "total": len(genes),
            **{str(t): int((values >= t).sum()) for t in THRESHOLDS},
        }

    defined = quality.dropna()
    return {
        "median": float(defined.median()),
        "q25": float(defined.quantile(0.25)),
        "q75": float(defined.quantile(0.75)),
        "all": counts(list(quality.index)),
        "selective": counts(selective_present),
        "selective_paralogs": counts(paralogs_present),
    }


def affine_inputs(base: BridgeBase, setting: Mapping[str, Any]) -> BridgeInputs:
    """Bulk as the linear model's rows; validation and test pseudo-bulk through the
    bridge fitted on every paired line."""
    if setting:
        raise ValueError(f"the affine bridge takes no settings, got {dict(setting)}")
    paired = list(base.paired)
    bridge = fit_bridge(base.pseudobulk.loc[paired], base.bulk.loc[paired])
    return BridgeInputs(
        expression=base.bulk,
        queries={
            "val": bridge.apply(base.pseudobulk.loc[list(base.val)]),
            "test": bridge.apply(base.pseudobulk.loc[list(base.test)]),
            "oracle": base.oracle,
        },
        oof_paired=oof_bridged(base.pseudobulk, base.bulk, paired, paired, base.folds),
        oof_bulk=base.bulk.loc[paired],
    )
