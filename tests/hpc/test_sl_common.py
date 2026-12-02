"""The shared pieces of the published-baseline harnesses (hpc/common/sl_common.py):
rows of the fit and held-out lines, pair labels, and score tables that hold each stored
orientation and tie the rows a model cannot score."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tests.hpc import load

common = load("sl_common", "common/sl_common.py")

# stored orders as in the real labels: some unsorted, and T1 (A, C) and V1 (A, B) in
# both orders
ROWS = pd.DataFrame(
    {
        "model_id": ["T1", "T1", "T2", "V1", "V1", "X1", "V1", "T1", "T2"],
        "gene_a": ["B", "A", "A", "B", "C", "A", "A", "C", "D"],
        "gene_b": ["A", "C", "B", "A", "Z", "B", "B", "A", "E"],
        "label": [1.0, 0.0, 0.0, 1.0, 0.0, None, 0.0, 1.0, 1.0],
        "condition": ["genetic"] * 9,
        "study_id": ["S1"] * 9,
    }
)
SPLIT = {
    "train": ["T1"],
    "bulk_labelled": ["T2"],
    "val": ["V1"],
    "test": [],
    "unlabeled_train": ["X1"],
}


def rows_of(tmp_path) -> pd.DataFrame:
    ROWS.to_parquet(tmp_path / "labels.parquet")
    (tmp_path / "split.json").write_text(json.dumps(SPLIT))
    return common.benchmark_rows(tmp_path / "labels.parquet", tmp_path / "split.json")


def test_rows_keep_labelled_split_lines_and_sort_the_pair(tmp_path):
    rows = rows_of(tmp_path)
    assert list(rows["side"]) == [
        "train", "train", "bulk_labelled", "val", "val", "val", "train", "bulk_labelled"
    ]  # fmt: skip
    assert list(rows["gene_1"] + rows["gene_2"]) == [
        "AB", "AC", "AB", "AB", "CZ", "AB", "AC", "DE"
    ]  # fmt: skip


def test_pair_is_sl_when_half_of_its_fit_rows_are_sl(tmp_path):
    pairs = common.pair_labels(rows_of(tmp_path), common.FIT_SIDES)
    # A-C: one of the two orders' rows is SL
    assert dict(zip(pairs["gene_1"] + pairs["gene_2"], pairs["label"])) == {
        "AB": 1,
        "AC": 1,
        "DE": 1,
    }


def test_line_pair_labels_equal_the_former_adapter_tables(tmp_path):
    rows = rows_of(tmp_path)
    # the copy that PromptCASL, MuSL, MVGCN-iSL and the Kebabci classifier had: on the
    # sorted pair, so both stored orders of a line's pair are one sample
    former = rows.groupby(["model_id", "gene_1", "gene_2"], as_index=False)[
        "label"
    ].mean()
    former["label"] = (former["label"] >= 0.5).astype(int)
    out = common.line_pair_labels(rows)
    pd.testing.assert_frame_equal(out, former)
    assert list(out["model_id"] + out["gene_1"] + out["gene_2"]) == [
        "T1AB", "T1AC", "T2AB", "T2DE", "V1AB", "V1CZ"
    ]  # fmt: skip
    assert list(out["label"]) == [1, 1, 0, 1, 1, 0]


def test_balanced_keeps_all_sl_rows_and_as_many_non_sl_rows():
    pairs = pd.DataFrame(
        {
            "gene_1": list("AAAAAAA"),
            "gene_2": list("BCDEFGH"),
            "label": [1, 1, 0, 0, 0, 0, 0],
        }
    )
    out = common.balanced(pairs, np.random.default_rng(0))
    assert len(out) == 4 and int(out["label"].sum()) == 2


def test_drop_pair_edges_removes_both_orders(tmp_path):
    edges = pd.DataFrame({"gene1": ["A", "B", "A"], "gene2": ["B", "A", "Q"]})
    assert common.drop_pair_edges(edges, rows_of(tmp_path)).values.tolist() == [
        ["A", "Q"]
    ]


def test_pair_scores_cover_each_stored_orientation_and_tie_the_rest(tmp_path):
    rows = rows_of(tmp_path)
    scores = pd.Series(
        {("A", "B"): 0.9, ("A", "C"): 0.1}
    )  # (C, Z): a gene outside the model
    report = common.write_pair_scores(tmp_path, rows, scores)
    table = pd.read_parquet(tmp_path / "scores.parquet").set_index(["gene_a", "gene_b"])
    assert list(table.index) == [
        ("B", "A"),
        ("A", "C"),
        ("C", "Z"),
        ("A", "B"),
        ("C", "A"),
    ]
    assert list(table["score"].iloc[[0, 1, 3, 4]]) == [0.9, 0.1, 0.9, 0.1]
    assert ("D", "E") not in table.index  # stored by a bulk-only line alone: not scored
    assert not table.loc[("C", "Z"), "covered"]
    assert (
        table.loc[("C", "Z"), "score"] == 0.9
    )  # the median of the covered held-out rows
    assert report["held_rows_covered_share"] == 2 / 3


def test_line_scores_keep_the_line(tmp_path):
    rows = rows_of(tmp_path)
    scores = pd.Series({("T1", "A", "B"): 0.2, ("V1", "A", "B"): 0.7})
    common.write_line_scores(tmp_path, rows, scores, name="own")
    table = pd.read_parquet(tmp_path / "own.parquet").set_index(
        ["model_id", "gene_a", "gene_b"]
    )
    assert (
        table.loc[("V1", "B", "A"), "score"] == 0.7
        and table.loc[("V1", "A", "B"), "score"] == 0.7
        and table.loc[("T1", "B", "A"), "score"] == 0.2
    )
    assert (
        not table.loc[("V1", "C", "Z"), "covered"]
        and not table.loc[("T1", "A", "C"), "covered"]
    )


def test_oriented_line_scores_keep_each_stored_order(tmp_path):
    rows = rows_of(tmp_path)
    scores = pd.Series(
        {("T1", "B", "A"): 0.2, ("T1", "C", "A"): 0.4, ("V1", "B", "A"): 0.7,
         ("V1", "A", "B"): 0.6}
    )  # fmt: skip
    report = common.write_line_scores(tmp_path, rows, scores, oriented=True)
    table = pd.read_parquet(tmp_path / "scores.parquet").set_index(
        ["model_id", "gene_a", "gene_b"]
    )
    assert table.loc[("V1", "B", "A"), "score"] == 0.7
    assert table.loc[("V1", "A", "B"), "score"] == 0.6
    assert table.loc[("T1", "C", "A"), "score"] == 0.4
    assert not table.loc[("T1", "A", "C"), "covered"]
    assert report["uncovered_score"] == pytest.approx(0.65)


def test_scores_with_a_repeated_key_are_refused(tmp_path):
    scores = pd.Series(
        [0.1, 0.2],
        index=pd.MultiIndex.from_tuples([("V1", "A", "B"), ("V1", "A", "B")]),
    )
    with pytest.raises(ValueError, match="repeated keys"):
        common.write_line_scores(tmp_path, rows_of(tmp_path), scores)


def test_pairs_are_matched_in_upper_case_and_sorted_again():
    rows = pd.DataFrame({"gene_a": ["C1orf112", "C1QA"], "gene_b": ["C1QA", "A1BG"]})
    out = common.upper_pairs(rows)
    # C1ORF112 sorts before C1QA once both are upper case
    assert out[["gene_1", "gene_2"]].values.tolist() == [
        ["C1ORF112", "C1QA"],
        ["A1BG", "C1QA"],
    ]
    assert out["gene_a"].tolist() == ["C1orf112", "C1QA"]
