"""The Kebabci harness (hpc/paralog/kebabci.py): network features follow the official
notebooks (weighted shared-interactor means, the smallest shared GO term), and held-out
lines can read predicted GeneEffect."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.hpc import load

kebabci = load("kebabci", "paralog/kebabci.py")

PAIRS = pd.DataFrame({"gene_1": ["A", "A"], "gene_2": ["B", "C"]})
VALUES = pd.DataFrame(
    {"I": [1.0, 2.0], "J": [3.0, np.nan], "K": [5.0, 5.0]}, index=["L0", "L1"]
)


def test_weighted_ppi_weights_shared_interactors_by_both_scores():
    interactors = {
        "A": {"I": 2.0, "J": 1.0, "K": 4.0},
        "B": {"I": 3.0, "J": 2.0},
        "C": {"X": 1.0},  # X has no values: nothing shared with a value
    }
    out = kebabci.weighted_ppi(PAIRS, interactors, VALUES)
    # weights I 6, J 2; in L1, J is NaN and adds nothing (pandas sum), weight kept
    assert out[0] == pytest.approx([(6 * 1 + 2 * 3) / 8, (6 * 2) / 8])
    assert np.isnan(out[1]).all()


def test_smallest_go_term_takes_the_smallest_shared_term_and_ties_by_pick():
    terms = {
        "big": {"A", "B", "I", "J", "K"},
        "small1": {"A", "B", "I"},
        "small2": {"A", "B", "K"},
        "other": {"A", "C", "Z"},  # one gene with values: not a valid term
    }
    values = VALUES.assign(A=0.0, B=0.0)
    high = kebabci.smallest_go(PAIRS, terms, values, "max")
    low = kebabci.smallest_go(PAIRS, terms, values, "min")
    # small1 means (0 + 0 + I) / 3, small2 (0 + 0 + K) / 3
    assert high[0] == pytest.approx([5 / 3, 5 / 3])
    assert low[0] == pytest.approx([1 / 3, 2 / 3])
    assert np.isnan(high[1]).all()


def test_gene_effect_gives_held_lines_the_prediction_on_its_genes():
    measured = pd.DataFrame(
        {"A": [1.0, 2.0, 3.0], "B": [4.0, 5.0, 6.0], "C": [7.0, 8.0, 9.0]},
        index=["FIT", "HELD", "HELD_NO_PRED"],
    )
    predicted = pd.DataFrame(
        {"A": [-1.0, -2.0], "B": [-3.0, -4.0]}, index=["HELD", "X"]
    )
    out = kebabci.gene_effect(measured, predicted, ["HELD", "HELD_NO_PRED"])
    # fit lines keep measured values, held lines read the prediction, genes are cut
    assert list(out.columns) == ["A", "B"]
    assert out.loc["FIT"].tolist() == [1.0, 4.0]
    assert out.loc["HELD"].tolist() == [-1.0, -3.0]
    # a held line without a prediction is absent: its rows are not covered
    assert set(out.index) == {"FIT", "HELD"}


def test_mutation_counts_join_by_entrez_id_to_the_current_symbol(tmp_path):
    path = tmp_path / "mutations.csv"
    pd.DataFrame(
        {
            "ModelID": ["L0", "L0", "L1"],
            "HugoSymbol": ["OLDNAME", "TP53", "GONE"],
            "EntrezGeneID": [1234.0, 7157.0, 999.0],
            "LikelyLoF": [True, False, True],
        }
    ).to_csv(path, index=False)
    mut, damaging = kebabci.mutation_counts(path, {"1234": "NEWNAME", "7157": "TP53"})
    # the old symbol flags the gene's current symbol; Entrez 999 has no match
    assert mut.loc["L0"].to_dict() == {"NEWNAME": 1, "TP53": 1}
    assert damaging.loc["L0"].to_dict() == {"NEWNAME": 1, "TP53": 0}
    assert "L1" not in mut.index and "GONE" not in mut.columns


def test_mean_input_gives_held_lines_the_training_mean_and_adds_no_line():
    table = pd.DataFrame(
        {"A": [1, 3, 9, 7], "B": [2.0, np.nan, 5.0, 6.0]},
        index=["FIT_1", "FIT_2", "HELD", "OTHER"],
    )
    out = kebabci.mean_input(
        table, ["FIT_1", "FIT_2", "FIT_ABSENT"], ["HELD", "HELD_ABSENT"]
    )
    # the held line reads the mean of the training-side lines the table has
    assert out.loc["HELD"].tolist() == [2.0, 2.0]
    # every other line is unchanged, and an absent held line stays absent
    assert out.loc["FIT_1"].tolist() == [1.0, 2.0] and out.loc["OTHER"].tolist() == [
        7.0,
        6.0,
    ]
    assert list(out.index) == list(table.index)
