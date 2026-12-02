"""Row correlations, the selective-gene aggregate and the paired line bootstrap on
synthetic frames: undefined units are NaN, never 0."""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr, spearmanr
from src.eval.accuracy import aggregate_geneeffect
from src.eval.metrics import (
    average_precision,
    paired_line_bootstrap,
    row_correlations,
)


def _long_frame(genes: list[str], lines: list[str], truth_fn, pred_fn) -> pd.DataFrame:
    """Build a long-form (model_id, gene_symbol, truth, pred) frame."""
    rows = []
    for line in lines:
        for gene in genes:
            rows.append(
                {
                    "model_id": line,
                    "gene_symbol": gene,
                    "truth": truth_fn(gene, line),
                    "pred": pred_fn(gene, line),
                }
            )
    return pd.DataFrame(rows)


def _unit(correlation, truth: np.ndarray, pred: np.ndarray) -> float:
    """The per-unit reference: scipy's ``correlation`` over the finite pairs; NaN
    with fewer than three pairs or a constant side."""
    finite = np.isfinite(truth) & np.isfinite(pred)
    truth, pred = truth[finite], pred[finite]
    if truth.size < 3 or np.all(truth == truth[0]) or np.all(pred == pred[0]):
        return math.nan
    return float(correlation(truth, pred).statistic)


_EFFECT_LINES = [f"L{i}" for i in range(8)]


def _effect_frame(
    genes: list[str], *, seed: int, predict=None, noise: float = 0.3
) -> pd.DataFrame:
    """Aggregate-input frame; ``predict(truth, mean)`` defaults to a noisy truth."""
    rng = np.random.default_rng(seed)
    rows = []
    for gene_index, gene in enumerate(genes):
        mean = -0.2 - 0.1 * gene_index
        effect = mean + rng.normal(scale=0.8, size=len(_EFFECT_LINES))
        for line, value in zip(_EFFECT_LINES, effect):
            residual = value - mean
            guess = (
                residual + rng.normal(scale=noise)
                if predict is None
                else predict(residual, mean)
            )
            rows.append(
                dict(
                    model_id=line,
                    gene_symbol=gene,
                    gene_effect=value,
                    residual=residual,
                    residual_prediction=guess,
                    geneeffect_prediction=guess + mean,
                )
            )
    return pd.DataFrame(rows)


_AGG_GENES = ["A", "B", "C", "D", "E"]


def _aggregate(frame, *, variable, selective):
    return aggregate_geneeffect(
        frame,
        model_ids=_EFFECT_LINES,
        genes=_AGG_GENES,
        variable_genes=variable,
        selective_genes=selective,
    )


def test_selective_metrics_and_per_gene_table_cover_the_union_in_gene_order() -> None:
    frame = _effect_frame(_AGG_GENES, seed=3)
    # B is selective but not variable; E is variable but not selective.
    metrics, _, per_gene = _aggregate(
        frame, variable=["E", "A", "C"], selective=["C", "B"]
    )
    assert list(per_gene.gene_symbol) == ["A", "B", "C", "E"]
    assert per_gene.set_index("gene_symbol").variable.to_dict() == {
        "A": True,
        "B": False,
        "C": True,
        "E": True,
    }
    assert per_gene.set_index("gene_symbol").selective.to_dict() == {
        "A": False,
        "B": True,
        "C": True,
        "E": False,
    }
    spearman = per_gene.set_index("gene_symbol").spearman
    assert metrics["selective_spearman"] == pytest.approx(
        (spearman["B"] + spearman["C"]) / 2
    )
    assert metrics["selective_spearman_scored"] == 2
    assert metrics["selective_spearman_undefined"] == 0
    assert per_gene.loc[~per_gene.selective, "aupr_lift"].isna().all()


def test_residual_metrics_are_computed_over_variable_genes_only() -> None:
    frame = _effect_frame(_AGG_GENES, seed=5)
    variable = ["A", "B", "C"]
    baseline, _, _ = _aggregate(frame, variable=variable, selective=["A"])
    wider, _, per_gene = _aggregate(frame, variable=variable, selective=["D", "E"])
    # Selective genes outside the variable set must not move any residual metric.
    for key, value in baseline.items():
        if key.startswith(("residual_", "geneeffect_")):
            assert wider[key] == value, key
    # And they match a direct computation over the variable genes.
    sub = frame[frame.gene_symbol.isin(variable)]
    expected = pd.Series(
        [
            _unit(
                spearmanr,
                group.residual.to_numpy(),
                group.residual_prediction.to_numpy(),
            )
            for _, group in sub.groupby("gene_symbol")
        ]
    )
    assert wider["residual_spearman_macro_per_gene"] == pytest.approx(expected.mean())
    assert wider["residual_spearman_per_gene_scored"] == 3


def test_constant_prediction_scores_exactly_zero_aupr_lift_and_undefined_spearman() -> (
    None
):
    frame = _effect_frame(_AGG_GENES, seed=9, predict=lambda residual, mean: 0.25)
    # Make every gene have both dependent and non-dependent lines.
    frame["gene_effect"] = np.where(frame.model_id.isin(_EFFECT_LINES[:3]), -1.0, 0.2)
    metrics, _, per_gene = _aggregate(frame, variable=_AGG_GENES, selective=_AGG_GENES)
    assert (per_gene.aupr_lift == 0.0).all()
    assert metrics["selective_aupr_lift"] == 0.0
    assert metrics["selective_aupr_lift_scored"] == 5
    assert metrics["selective_spearman"] is None
    assert metrics["selective_spearman_scored"] == 0
    assert metrics["selective_spearman_undefined"] == 5


def test_aupr_lift_perfect_ranking_and_single_class_genes_undefined() -> None:
    frame = _effect_frame(_AGG_GENES[:3], seed=1)
    # Gene A: dependent lines are exactly the three predicted lowest.
    # Gene B: no dependent line.  Gene C: every line dependent.
    effect = np.where(frame.model_id.isin(_EFFECT_LINES[:3]), -1.0, 0.2)
    frame["gene_effect"] = np.where(
        frame.gene_symbol == "A", effect, np.where(frame.gene_symbol == "B", 0.2, -1.0)
    )
    frame["geneeffect_prediction"] = frame.gene_effect + 0.01 * frame.model_id.str[
        1:
    ].astype(int)
    metrics, _, per_gene = aggregate_geneeffect(
        frame,
        model_ids=_EFFECT_LINES,
        genes=_AGG_GENES[:3],
        variable_genes=["A"],
        selective_genes=["A", "B", "C"],
    )
    by_gene = per_gene.set_index("gene_symbol").aupr_lift
    assert by_gene["A"] == pytest.approx(1.0 - 3 / 8)
    assert math.isnan(by_gene["B"]) and math.isnan(by_gene["C"])
    assert metrics["selective_aupr_lift"] == pytest.approx(1.0 - 3 / 8)
    assert metrics["selective_aupr_lift_scored"] == 1
    assert metrics["selective_aupr_lift_undefined"] == 2


def test_selective_genes_outside_gene_order_raise() -> None:
    frame = _effect_frame(_AGG_GENES, seed=2)
    with pytest.raises(ValueError, match="outside the gene order"):
        _aggregate(frame, variable=["A"], selective=["NOPE"])


def _reference_bootstrap_macro(frame, genes, lines, draw) -> float:
    """Macro selective Spearman of ``frame`` over the resampled ``draw`` of lines."""
    values = []
    for gene in genes:
        sub = frame[frame.gene_symbol == gene].set_index("model_id")
        sub = sub.reindex(lines)
        truth = sub.residual.to_numpy()[draw]
        pred = sub.residual_prediction.to_numpy()[draw]
        values.append(_unit(spearmanr, truth, pred))
    finite = [value for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else math.nan


def test_paired_line_bootstrap_matches_loop_reference_with_duplicates() -> None:
    genes = ["A", "B", "C", "D"]
    left = _effect_frame(genes, seed=11, noise=0.2)
    right = _effect_frame(genes, seed=11, noise=1.5)
    # D has a constant truth in some resamples (all-but-two lines equal) and a
    # NaN cell, so duplicated draws regularly leave it constant or too short.
    for frame in (left, right):
        mask = (frame.gene_symbol == "D") & ~frame.model_id.isin(["L0", "L1"])
        frame.loc[mask, "residual"] = 0.5
        frame.loc[
            (frame.gene_symbol == "C") & (frame.model_id == "L4"), "residual_prediction"
        ] = np.nan
    result = paired_line_bootstrap(left, right, genes, repeats=300, seed=7)

    lines = sorted(set(left.model_id))
    rng = np.random.default_rng(7)
    draws = rng.integers(0, len(lines), size=(300, len(lines)))
    assert any(len(set(draw)) < len(lines) for draw in draws)
    reference = []
    for draw in draws:
        a = _reference_bootstrap_macro(left, genes, lines, draw)
        b = _reference_bootstrap_macro(right, genes, lines, draw)
        reference.append(a - b)
    reference = np.asarray(reference)
    reference = reference[np.isfinite(reference)]
    identity = np.arange(len(lines))
    observed = _reference_bootstrap_macro(left, genes, lines, identity) - (
        _reference_bootstrap_macro(right, genes, lines, identity)
    )
    assert result["difference"] == pytest.approx(observed)
    assert result["interval"] == pytest.approx(
        list(np.percentile(reference, [2.5, 97.5]))
    )


def test_paired_line_bootstrap_identical_frames_have_zero_difference() -> None:
    genes = ["A", "B", "C"]
    frame = _effect_frame(genes, seed=4)
    result = paired_line_bootstrap(frame, frame.copy(), genes, repeats=50, seed=0)
    assert result == {"difference": 0.0, "interval": [0.0, 0.0]}


def test_paired_line_bootstrap_mismatched_keys_and_undefined_macro() -> None:
    genes = ["A", "B"]
    frame = _effect_frame(genes, seed=6)
    with pytest.raises(ValueError, match="same"):
        paired_line_bootstrap(frame, frame.iloc[1:], genes, repeats=5, seed=0)
    constant = frame.assign(residual_prediction=0.0)
    result = paired_line_bootstrap(constant, constant, genes, repeats=5, seed=0)
    assert math.isnan(result["difference"])
    assert all(math.isnan(value) for value in result["interval"])


def test_paired_line_bootstrap_is_fast_at_production_size() -> None:
    rng = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(3000)]
    lines = [f"L{i}" for i in range(27)]
    index = pd.MultiIndex.from_product(
        [lines, genes], names=["model_id", "gene_symbol"]
    )
    truth = rng.normal(size=len(index))
    frames = [
        pd.DataFrame(
            {
                "residual": truth,
                "residual_prediction": truth + rng.normal(scale=scale, size=len(index)),
            },
            index=index,
        ).reset_index()
        for scale in (0.5, 2.0)
    ]
    start = time.perf_counter()
    result = paired_line_bootstrap(*frames, genes, repeats=1000, seed=0)
    elapsed = time.perf_counter() - start
    assert result["difference"] > 0 and result["interval"][0] > 0
    assert elapsed < 30, elapsed


def test_row_correlations_match_the_per_unit_definitions() -> None:
    rng = np.random.default_rng(3)
    truth = np.round(rng.normal(size=(400, 9)), 1)  # rounding makes ties
    pred = np.round(truth + rng.normal(size=(400, 9)), 1)
    truth[rng.random(truth.shape) < 0.2] = np.nan
    pred[rng.random(pred.shape) < 0.1] = np.inf
    truth[:20] = 0.5  # constant truth
    pred[20:40, 2:] = np.nan  # too few pairs
    count, pearson, spearman = row_correlations(truth, pred)
    for i in range(len(truth)):
        assert count[i] == (np.isfinite(truth[i]) & np.isfinite(pred[i])).sum()
        for got, want in ((pearson[i], pearsonr), (spearman[i], spearmanr)):
            expected = _unit(want, truth[i], pred[i])
            assert (math.isnan(got) and math.isnan(expected)) or got == pytest.approx(
                expected, abs=1e-12
            )


def test_average_precision_matches_sklearn_with_ties() -> None:
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(4)
    for _ in range(200):
        positive = rng.random(12) < 0.4
        if positive.all() or not positive.any():
            continue
        score = np.round(rng.normal(size=12), 0)  # heavy ties
        assert average_precision(positive, score) == pytest.approx(
            average_precision_score(positive, score), abs=1e-12
        )
