"""EMBER's two caches (hpc/ember/embed_lines.py): the passes of a line, the gene
mapping, the pooling of gene outputs into the cell table and the gene-in-line table,
and the two model configs that read them (SL protocol §18)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.experiments.sl import embedding
from tests.hpc import load

ember = load("ember_embed_lines", "ember/embed_lines.py")


def test_a_small_line_gets_more_passes_and_every_line_at_least_two():
    assert [ember.passes_for(n) for n in (11, 32, 128, 256, 58324)] == [
        47, 16, 4, 2, 2,
    ]  # fmt: skip
    assert all(n * ember.passes_for(n) >= 512 for n in range(1, 600))


def test_genes_map_to_the_vocabulary_by_exact_symbol():
    columns, ids = ember.vocab_columns(
        np.array(["TP53", "LINC1", "brca1", "BRCA1"]), {"TP53": 7, "BRCA1": 2}
    )
    assert columns.tolist() == [0, 3] and ids.tolist() == [7, 2]


def test_pooling_reads_only_the_non_zero_tokens():
    # two cells, three slots, width 2; column 2 holds a zero-count slot in cell 0
    outputs = torch.tensor(
        [[[1.0, 0.0], [3.0, 2.0], [100.0, 100.0]],
         [[5.0, 4.0], [0.0, 0.0], [7.0, 6.0]]]
    )  # fmt: skip
    columns = torch.tensor([[0, 1, 2], [1, 0, 2]])
    expression = torch.tensor([[0.5, 1.0, 0.0], [2.0, 0.3, 1.0]])
    gene_sum = torch.zeros((3, 2), dtype=torch.float64)
    gene_reads = torch.zeros(3, dtype=torch.int64)
    cells = ember.pool_batch(outputs, columns, expression, gene_sum, gene_reads)
    np.testing.assert_allclose(cells, [[2.0, 1.0], [4.0, 10.0 / 3.0]], rtol=1e-6)
    assert gene_reads.tolist() == [2, 2, 1]
    assert gene_sum.tolist() == [[1.0, 0.0], [8.0, 6.0], [7.0, 6.0]]
    # a second pass adds to the same sums
    ember.pool_batch(outputs, columns, expression, gene_sum, gene_reads)
    assert gene_reads.tolist() == [4, 4, 2]


def test_a_gene_without_a_read_or_a_column_is_a_nan_row():
    gene_sum = np.array([[2.0, 4.0], [0.0, 0.0], [3.0, 3.0]])
    reads = np.array([2, 0, 3])
    share = np.array([0.5, 0.25, 1.0])
    at = np.array([2.0, np.nan, 0.0, 1.0])  # axis genes -> columns
    rows = ember.gene_rows(gene_sum, reads, share, at)
    assert rows.shape == (4, 3)
    np.testing.assert_allclose(rows[0], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(rows[2], [1.0, 2.0, 0.5])
    assert np.isnan(rows[1]).all() and np.isnan(rows[3]).all()


def test_coverage_counts_the_expressed_genes():
    reads = np.array([0, 3, 12, 40, 0])
    share = np.array([0.1, 0.2, 0.5, 1.0, 0.0])
    assert ember.coverage(reads, share) == {
        "expressed_axis_genes": 4,
        "share_with_10_reads": 0.5,
        "median_reads_of_a_read_gene": 12.0,
    }


def test_each_ember_config_is_tx1_alone_with_one_change():
    load_config = embedding.load_config
    base = load_config(Path("configs/sl/fusion_cell_mean_adapter.yaml"))
    assert load_config(Path("configs/sl/encoder_ember_cells.yaml")) == base | {
        "cell_embeddings": "data/ember_basal_embeddings/v1/real",
        "bulk_cell_embeddings": "data/ember_basal_embeddings/v1/bulk",
    }
    gene = {"cache": "data/sl_gene_in_line/v2/ember_gene", "merge": "add"}
    assert load_config(Path("configs/sl/encoder_ember_gene.yaml")) == base | {
        "model": base["model"] | {"gene_context_inputs": {"ember_gene": gene}}
    }
