"""The PromptCASL harness (hpc/promptcasl/prepare.py): omics tables in the official
file format, prompts from the vendored verbalizer, label tables, and the fit-only
statistics. The vendored package is a top-level ``src`` like the repository's own, so
the fixture swaps it in for the duration of the module."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.hpc import load

REPO_ROOT = Path(__file__).resolve().parents[2]
VENDORED = REPO_ROOT / "third_party" / "promptcasl"


@pytest.fixture(scope="module")
def prepare():
    def foreign(name: str) -> bool:
        return name.split(".")[0] in ("src", "scripts")

    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if foreign(k)}
    sys.path.insert(0, str(VENDORED))
    sys.path.insert(0, str(REPO_ROOT / "hpc" / "common"))
    try:
        module = load("promptcasl_prepare", "promptcasl/prepare.py")
        module.verbalizer()  # imports the vendored src.data_prepare now
        yield module
    finally:
        sys.path.remove(str(VENDORED))
        sys.path.remove(str(REPO_ROOT / "hpc" / "common"))
        for k in [k for k in sys.modules if foreign(k)]:
            del sys.modules[k]
        sys.modules.update(saved)


GENES = ["G1", "G2", "G3"]


def tables() -> dict[str, pd.DataFrame]:
    """L1 has everything; L2 lacks copy number; L3 lacks DepMap expression."""
    return {
        "expression": pd.DataFrame(
            [[1.0, 3.0, 0.0], [2.0, 4.0, 6.0]], index=["L1", "L2"], columns=GENES
        ),
        # DepMap copy number is log2(relative copy number + 1): 1 and 2 copies -> 1 and
        # log2 3
        "copy_number": pd.DataFrame(
            [[1.0, np.log2(3.0), 1.0]], index=["L1"], columns=GENES
        ),
        "mutation": pd.DataFrame(
            {"ModelID": ["L1", "L2", "L9"], "HugoSymbol": ["G2", "G1", "G3"]}
        ),
        "pseudo_bulk": pd.DataFrame([[5.0, 5.0, 5.0]], index=["L3"], columns=GENES),
    }


def test_line_without_copy_number_keeps_nan_and_still_gets_a_prompt_per_gene(prepare):
    out = prepare.omics_tables(tables(), ["L1", "L2", "L3"])
    assert out["CNGene"].loc["L1"].tolist() == pytest.approx([1.0, 2.0, 1.0])
    assert out["CNGene"].loc["L2"].isna().all()
    prompts = prepare.prompts(
        "L2", "L2 name", out["GE"], out["CNGene"], out["MU"], GENES
    )
    assert set(prompts) == set(GENES)
    # the cut points of copy number need the line's own values: none, so the verbalizer
    # reads a missing value, which it writes as no alteration
    assert "no copy-number alteration" in prompts["G1"]
    assert prompts["G1"].startswith("In the L2 name cell line, G1 is ")
    assert "mutated" in prompts["G1"] and "wild-type" in prompts["G2"]


def test_line_without_depmap_expression_reads_its_pseudo_bulk(prepare):
    out = prepare.omics_tables(tables(), ["L1", "L3"])
    assert out["GE"].loc["L3"].tolist() == [5.0, 5.0, 5.0]
    assert out["GE"].loc["L1"].tolist() == [1.0, 3.0, 0.0]


def test_mutations_are_the_official_long_table_and_a_missing_line_has_none(prepare):
    out = prepare.omics_tables(tables(), ["L1", "L2", "L3"])
    got = sorted(map(tuple, out["MU"][["ModelID", "HugoSymbol"]].to_numpy()))
    assert got == [("L1", "G2"), ("L2", "G1")]


def test_any_mutation_record_marks_the_gene_by_its_entrez_symbol(prepare):
    table = pd.DataFrame(
        {
            "ModelID": ["L1", "L1", "L1", "L2", "L2"],
            # OLDNAME is a symbol that changed: its Entrez ID maps it to SIRT1
            "HugoSymbol": ["OLDNAME", "OLDNAME", "TP53", "KRAS", "X"],
            "EntrezGeneID": [23411.0, 23411.0, 7157.0, 3845.0, np.nan],
        }
    )
    symbols = {"23411": "SIRT1", "7157": "TP53"}
    out = prepare.mutation_records(table, symbols)
    # KRAS has no Entrez match and the last record no Entrez ID: both are dropped
    assert sorted(map(tuple, out.to_numpy())) == [("L1", "SIRT1"), ("L1", "TP53")]
    assert list(out.columns) == ["ModelID", "HugoSymbol"]


def test_mean_input_line_is_the_mean_of_the_fit_lines(prepare):
    out = prepare.omics_tables(tables(), ["L1", "L2"], fit_lines=["L1", "L2"])
    assert out["GE"].loc[prepare.MEAN_INPUT].tolist() == [1.5, 3.5, 3.0]
    # copy number: the mean of the lines that have it (L2 has none)
    assert out["CNGene"].loc[prepare.MEAN_INPUT].tolist() == pytest.approx(
        [1.0, 2.0, 1.0]
    )
    assert prepare.MEAN_INPUT not in set(out["MU"]["ModelID"])


def test_pseudo_bulk_is_counts_per_million_over_the_given_genes_only(prepare):
    # two cells; MT-CO1 is not a DepMap gene, G1 is repeated, G3 is absent
    counts = np.array([[1, 9, 0, 5, 7], [1, 9, 0, 5, 7]])
    symbols = ["G1", "MT-CO1", "G2", "G1", "G4"]
    out = prepare.pseudo_bulk(counts, symbols, ["G1", "G2", "G3", "G4"])
    assert list(out.index) == ["G1", "G2", "G3", "G4"] and np.isnan(out["G3"])
    # summed: G1 2 (first column), G2 0, G4 14
    assert (2.0 ** out.dropna() - 1).sum() == pytest.approx(1e6)
    assert out["G1"] == pytest.approx(np.log2(2 / 16 * 1e6 + 1))


def test_label_table_has_the_official_columns_and_one_row_per_line_pair(prepare):
    rows = pd.DataFrame(
        {
            "model_id": ["L1", "L1", "L1"],
            "gene_1": ["A", "A", "B"],
            "gene_2": ["B", "B", "C"],
            "label": [1, 0, 0],
        }
    )
    out = prepare.label_table(rows)
    assert list(out["gene_pair"]) == ["A|B", "B|C"]
    assert list(out["SL_or_not"]) == ["SL", "Not SL"]  # A|B: mean 0.5 is SL
    assert set(out.columns) >= {
        "gene_pair",
        "cell_line_origin",
        "gene_1",
        "gene_2",
        "fold",
    }


def test_fit_samples_are_the_sl_pairs_and_as_many_non_sl_pairs_of_each_line(prepare):
    rows = pd.DataFrame(
        {
            "model_id": ["L1"] * 5 + ["L2"] * 3,
            "side": ["train"] * 8,
            "condition": ["genetic"] * 8,
            "label": [1, 0, 0, 0, 0, 1, 1, 0],
            "gene_1": list("AAAAABBB"),
            "gene_2": list("BCDEFCDE"),
        }
    )
    out = prepare.fit_samples(rows, ("train",), np.random.default_rng(0))
    got = out.groupby("model_id")["label"].agg(["sum", "size"]).values.tolist()
    assert got == [[1, 2], [2, 3]]


def test_zscore_reference_is_the_given_lines_with_expression(prepare):
    # F1 has an SL label, UNLABELLED does not, NOEXPR has no DepMap expression;
    # OTHER and HELD are not reference lines
    expression = pd.DataFrame(
        {"G": [1.0, 3.0, 5.0, 100.0]}, index=["F1", "UNLABELLED", "OTHER", "HELD"]
    )
    stats = prepare.zscore_reference(expression, ["F1", "UNLABELLED", "NOEXPR"])
    ge = pd.DataFrame({"G": [1.0, 100.0]}, index=["F1", "HELD"])
    z = prepare.fit_only_zscore(stats)(ge)
    assert z["G"].tolist() == pytest.approx([-0.7071, 69.296], abs=1e-3)


def test_lineage_mean_of_a_line_is_its_fit_lines_and_itself(prepare):
    activity = {
        "F1": np.array([[1.0], [3.0]]),
        "F2": np.array([[3.0], [5.0]]),
        "HELD": np.array([[5.0], [7.0]]),
        "HELD2": np.array([[100.0], [100.0]]),
        "SKIN": np.array([[9.0], [9.0]]),
        "MEAN": np.array([[0.0], [0.0]]),
    }
    lineage = {
        "F1": "lung", "F2": "lung", "HELD": "lung", "HELD2": "lung",
        "SKIN": "skin", "MEAN": "all",
    }  # fmt: skip
    mean = prepare.fit_lineage_means(activity, lineage, ["F1", "F2"])
    assert mean["F1"].tolist() == [2.0, 4.0]
    # a held-out line adds itself; the other held-out line of the lineage does not enter
    assert mean["HELD"].tolist() == [3.0, 5.0]
    # a line alone in its lineage reads its own value, so feature 23 is 0
    assert mean["SKIN"].tolist() == [9.0, 9.0]
    assert mean["MEAN"].tolist() == pytest.approx([4 / 3, 8 / 3])


def test_neighbour_ids_follow_the_official_selection(prepare):
    pytest.importorskip("pykeen")  # the official neighbour functions import it
    # 10 entities in a ring plus a hub: pairs share neighbours through the hub
    adj = {i: {(i - 1) % 10, (i + 1) % 10, 10} for i in range(10)}
    adj[10] = set(range(10))
    ids = prepare.neighbor_ids(adj, 0, 5, min_len=4)
    assert ids is not None and ids.shape == (2, 4)
    assert len(set(ids[0])) == 4 and 5 not in ids[0]  # the partner is not a neighbour
    assert prepare.neighbor_ids(adj, 0, 5, min_len=4).tolist() == ids.tolist()
    # an entity with too few neighbours even after two hops gives no row
    assert prepare.neighbor_ids({0: {1}, 1: {0}, 2: set()}, 0, 2, min_len=4) is None


def test_kg_triples_drop_rev_copies_and_keep_gene_symbols(prepare):
    edges = {
        ("gene/protein", "protein_protein", "gene/protein"): np.array([[0, 1], [1, 0]]),
        ("drug", "drug_protein", "gene/protein"): np.array([[0], [1]]),
        ("gene/protein", "rev_drug_protein", "drug"): np.array([[1], [0]]),
    }
    names = {
        "gene/protein": np.array(["tp53", "MDM2"], dtype=object),
        "drug": np.array(["tp53"]),
    }
    out = prepare.kg_triples(edges, names)
    assert sorted(map(tuple, out.to_numpy())) == [
        ("MDM2", "protein_protein", "TP53"),
        ("TP53", "protein_protein", "MDM2"),
        ("drug:tp53", "drug_protein", "MDM2"),
    ]
