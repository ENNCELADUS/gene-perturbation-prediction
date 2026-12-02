"""The MVGCN-iSL harness inputs (hpc/mvgcn_isl/prepare.py): held-out lines read stage
one's prediction, never measured GeneEffect; node features follow the official order
and zero fill."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.hpc import load

prepare = load("mvgcn_prepare", "mvgcn_isl/prepare.py")


def frame(**lines):
    return pd.DataFrame(lines, index=["G1", "G2"]).T


def test_held_out_line_reads_predicted_gene_effect_only():
    measured = pd.DataFrame(
        {"G1": [-1.0, -2.0], "G2": [0.0, 0.5], "G3": [9.0, 9.0]}, index=["FIT", "HELD"]
    )
    predicted = pd.DataFrame({"G1": [-0.3], "G2": [0.1]}, index=["HELD"])
    table = prepare.gene_effect_input(measured, predicted, held_lines=["HELD"])
    assert list(table.columns) == ["G1", "G2"]  # cut to the predicted genes
    assert table.loc["HELD"].tolist() == [-0.3, 0.1]
    assert table.loc["FIT"].tolist() == [-1.0, 0.0]


def test_a_measured_held_out_profile_is_refused():
    measured = pd.DataFrame({"G1": [-1.0, -2.0]}, index=["FIT", "HELD"])
    with pytest.raises(ValueError, match="HELD"):
        prepare.assert_no_held_gene_effect(measured, held_lines=["HELD"])
    prepare.assert_no_held_gene_effect(measured.loc[["FIT"]], held_lines=["HELD"])


def test_node_features_follow_the_official_order_and_zero_fill():
    tables = {
        "exp": frame(L=[3.0, 0.0]),
        "mut": frame(L=[1.0, 0.0]),
        "cnv": frame(L=[1.0, 2.0]),
        "ess": pd.DataFrame({"G1": [-0.5]}, index=["L"]),  # G2 has no GeneEffect
    }
    x = prepare.node_features(tables, "L", pd.Index(["G1", "G2", "G9"]))
    assert x.tolist() == [
        [3.0, 1.0, 1.0, -0.5],
        [0.0, 0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]


def test_a_line_a_table_lacks_reads_zero_for_that_feature():
    tables = {k: frame(L=[1.0, 1.0]) for k in ("exp", "mut", "ess")}
    tables["cnv"] = frame(OTHER=[5.0, 5.0])
    x = prepare.node_features(tables, "L", pd.Index(["G1", "G2"]))
    assert x[:, 2].tolist() == [0.0, 0.0] and x[:, 0].tolist() == [1.0, 1.0]


def test_line_graph_keeps_edges_between_expressed_genes():
    edges = np.array([[0, 1, 2], [1, 2, 0]])
    kept = prepare.line_edges(edges, expressed=np.array([True, True, False]))
    assert kept.tolist() == [[0], [1]]


def test_graph_edges_drop_benchmark_pairs_and_index_genes():
    # the official loader gives each record and its reverse
    edges = pd.DataFrame({"gene1": ["a", "c", "b", "d"], "gene2": ["b", "d", "a", "c"]})
    rows = pd.DataFrame({"gene_1": ["A"], "gene_2": ["B"]})
    index = {"A": 0, "B": 1, "C": 2, "D": 3}
    out = prepare.graph_edges("co-exp", edges, rows, index)
    assert out.tolist() == [[2, 3], [3, 2]]  # upper-case, pair edge gone


def test_a_mixed_case_pair_gene_is_its_upper_case_node_and_its_edge_goes():
    rows = prepare.sl_common.upper_pairs(
        pd.DataFrame({"gene_a": ["TP53"], "gene_b": ["C1orf112"]})
    )
    assert rows[["gene_1", "gene_2"]].values.tolist() == [["C1ORF112", "TP53"]]
    assert rows[["gene_a", "gene_b"]].values.tolist() == [["TP53", "C1orf112"]]
    index = {"C1ORF112": 0, "TP53": 1, "X": 2}  # the graph genes, upper case
    edges = pd.DataFrame(
        {"gene1": ["C1orf112", "TP53", "TP53", "X"],
         "gene2": ["TP53", "C1orf112", "X", "TP53"]}
    )  # fmt: skip
    out = prepare.graph_edges("PPI-physical", edges, rows, index)
    assert out.tolist() == [[1, 2], [2, 1]]  # the pair edge is removed in both orders


def test_only_ppi_genetic_removes_repeated_edges():
    # one interaction in two BioGRID records, each with its reverse
    edges = pd.DataFrame({"gene1": ["A", "A", "B", "B"], "gene2": ["B", "B", "A", "A"]})
    rows = pd.DataFrame({"gene_1": ["C"], "gene_2": ["D"]})
    index = {"A": 0, "B": 1}
    genetic = prepare.graph_edges("PPI-genetic", edges, rows, index)
    assert genetic.tolist() == [[0, 1], [1, 0]]
    for name in ("PPI-physical", "co-exp", "co-ess"):
        assert prepare.graph_edges(name, edges, rows, index).shape == (2, 4)


SPLIT = {
    "train": ["A"],
    "bulk_labelled": ["B"],
    "val": ["V"],
    "test": ["T"],
    "unlabeled_train": ["X"],
}


def test_coessentiality_reads_listed_fit_lines_with_gene_effect_only():
    measured = pd.DataFrame({"G1": range(7)}, index=["A", "B", "V", "T", "X", "Z", "C"])
    table = prepare.coessentiality_input(measured, SPLIT)
    # not the held-out lines, nor a line the split does not list as train or bulk
    assert sorted(table.index) == ["A", "B"]


def test_coessentiality_refuses_a_line_that_is_fit_and_held_out():
    measured = pd.DataFrame({"G1": [0.0]}, index=["A"])
    with pytest.raises(ValueError, match="A"):
        prepare.coessentiality_input(measured, {**SPLIT, "val": ["A"]})
