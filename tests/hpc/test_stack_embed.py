"""The Stack-Large cell-embedding cache (hpc/stack/embed_lines.py): the sets of a line,
the fill, one row for each real cell, the gene mapping, the bulk report and the config
of the arm. No test needs Stack's weights."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy import sparse

from tests.hpc import load

stack = load("stack_embed_lines", "stack/embed_lines.py")


@pytest.mark.parametrize("cells", [11, 256, 600])
def test_line_sets_hold_one_line_in_order_and_256_different_cells_if_it_has_them(cells):
    sets = stack.line_sets(cells, np.random.default_rng(0))
    full = cells // 256
    assert sets.shape == (-(-cells // 256), 256)
    assert np.array_equal(sets[:full].ravel(), np.arange(full * 256))
    assert set(sets.ravel()) == set(range(cells))  # only cells of this line
    if cells < 256:  # the line's cells, then draws from them
        assert np.array_equal(sets[0, :cells], np.arange(cells))
    else:  # the rest is read in the last 256 cells of the line
        assert all(len(np.unique(s)) == 256 for s in sets)
        assert np.array_equal(sets[-1], np.arange(cells - 256, cells))
    again = stack.line_sets(cells, np.random.default_rng(0))
    assert np.array_equal(sets, again)


def test_first_copies_keep_the_first_copy_of_each_cell():
    ids = np.array([0, 1, 2, 1, 0])
    rows = np.array([[0.0], [1.0], [2.0], [9.0], [8.0]])
    assert stack.first_copies(rows, ids, 3).ravel().tolist() == [0.0, 1.0, 2.0]


def test_gene_columns_match_upper_case_symbols_and_take_the_last_duplicate():
    target, source = stack.gene_columns(
        ["tp53", "MYC", "EGFR", "myc"], ["MYC", "KRAS", "TP53"]
    )
    assert target.tolist() == [0, 2]
    assert source.tolist() == [3, 0]


class SetModel(torch.nn.Module):
    """Stack's two calls in shape: a cell's embedding is its own value plus the mean
    of its set, so it depends on the set and copies of a cell agree."""

    n_genes = 4

    def _reduce_and_tokenize(self, features):
        b, n, _ = features.shape
        return features.sum(-1)[..., None, None].expand(b, n, 100, 16).clone()

    def _run_attention_layers(self, tokens):
        return tokens + tokens.mean(dim=1, keepdim=True)


def test_embed_line_gives_one_row_for_each_real_cell():
    counts = np.arange(300 * 3, dtype=np.float32).reshape(300, 3) % 7
    var = pd.DataFrame({"gene_name": ["a", "b", "zz"]})  # one of the symbol columns
    adata = ad.AnnData(sparse.csr_matrix(counts), var=var)
    genes = ["A", "B", "C", "D"]
    embeddings, report = stack.embed_line(
        SetModel(), genes, "ACH-1", adata, torch.device("cpu"), 2
    )
    assert embeddings.shape == (300, 1600) and embeddings.dtype == np.float32
    assert report["sets"] == 2 and report["smallest_set_cells"] == 256
    assert report["mapped_genes"] == 2 and "fill_copy_max_difference" not in report
    own = np.log1p(counts[:, :2]).sum(1)
    first, last = own[:256].mean(), own[44:].mean()  # the two sets of the line
    np.testing.assert_allclose(embeddings[:256, 0], own[:256] + first, rtol=1e-5)
    np.testing.assert_allclose(embeddings[256:, 0], own[256:] + last, rtol=1e-5)
    small, report = stack.embed_line(
        SetModel(), genes, "ACH-1", adata[:11], torch.device("cpu"), 2
    )
    assert small.shape == (11, 1600) and report["smallest_set_cells"] == 11
    assert report["fill_copy_max_difference"] == 0.0
    with pytest.raises(ValueError, match="genes mapped"):
        stack.embed_line(
            SetModel(), ["C", "D", "E", "F"], "ACH-1", adata, torch.device("cpu"), 2
        )


def test_bulk_report_compares_the_bulk_and_real_caches(tmp_path):
    rng = np.random.default_rng(0)
    for kind, n in [("bulk", 32), ("real", 50)]:
        for m in ["L1", "L2", "L3"]:
            (tmp_path / kind / m).mkdir(parents=True)
            np.save(tmp_path / kind / m / "embeddings.npy", rng.normal(size=(n, 8)))
    config = {"bulk_tx1": {"cells": 32, "depth": 12500,
                           "inputs": {"tpm": {"expression": "tpm.csv"}}}}  # fmt: skip
    stack.bulk_report(tmp_path, config, ["L1", "L2", "L3", "B1"], ["L1", "L2", "L3"])
    report = json.loads((tmp_path / "bulk" / "report.json").read_text())
    assert report["lines"] == 4 and report["bulk_only_lines"] == 1
    assert report["check"]["lines"] == 3


def test_the_stack_arm_is_the_tx1_alone_arm_with_the_stack_caches():
    from src.experiments.sl.embedding import load_config

    base = load_config(Path("configs/sl/fusion_cell_mean_adapter.yaml"))
    arm = load_config(Path("configs/sl/encoder_stack.yaml"))
    assert arm["cell_embeddings"] == "data/stack_basal_embeddings/v1/real"
    assert arm["bulk_cell_embeddings"] == "data/stack_basal_embeddings/v1/bulk"
    paths = {"cell_embeddings", "bulk_cell_embeddings"}
    assert {k: v for k, v in arm.items() if k not in paths} == {
        k: v for k, v in base.items() if k not in paths
    }
