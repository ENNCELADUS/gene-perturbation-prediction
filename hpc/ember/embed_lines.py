"""EMBER's contextual gene outputs of the basal cells of each line, as two caches
for the gene-knowledge, cell-set model (SL protocol §18, replacement encoders).
EMBER (Ho, Xing, Ma, bioRxiv 2026; github.com/ma-compbio-lab/EMBER) is frozen. One
pass reads one cell with EMBER's own tokeniser (``ember.data.SCDataset``): CP10K and
log1p of the raw counts over the vocabulary genes, 1,024 non-zero genes sampled at
random and 256 zero-count genes. Its output is a 128-D vector of each gene token.
Genes go to the vocabulary by their exact symbol (``var`` gene-symbol column); the
other genes are dropped before the tokeniser, as EMBER's extractor does.

- The cell cache: ``<out>/real/<ModelID>/embeddings.npy`` (cells x 128, float32, the
  cell order of the line's raw-UMI h5ad, the cells of the Tx1 cache): for each cell,
  the mean output of its non-zero gene tokens, averaged over its passes. ``--bulk``
  writes ``<out>/bulk/<ModelID>/embeddings.npy`` for the pseudo-cells of
  ``bulk_pseudo_lines`` (the same draws as Tx1's bulk cache). Each line folder has a
  ``report.json``: cells, passes, genes mapped, read coverage.
- The gene-in-line cache, in the layout of ``tx1_gene`` (``<gene-out>/genes.json``,
  ``<gene-out>/<ModelID>.npy``, axis genes x 129, float16): for each axis gene, the
  mean output over the (cell, pass) reads of the line in which the gene has a
  non-zero count, then the share of the line's cells that hold the gene. A gene
  without a read (not expressed, not sampled, or not in the vocabulary) is a NaN
  row, as in ``tx1_gene``: the model reads it as absent. A line with real cells
  (a folder of ``--lines-from``) gets this file from its real cells only.

Passes: each cell is read ``max(2, ceil(512 / cells))`` times, so a line has at
least 512 cell reads (a line of 32 pseudo-cells: 16 passes; 11 cells: 47). The
sampling of each line is seeded by the line, so two runs agree.

Run from the repo root with the project environment and EMBER's clone on
``PYTHONPATH`` (hpc/README.md), one process for each GPU; the real cells first, as
the record of the pseudo-cells (``<out>/bulk/report.json``) reads them:

    PYTHONPATH=data/models/ember/EMBER:. .venv-tx1/bin/python \
        hpc/ember/embed_lines.py --shard 0/4 [--bulk]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse

WIDTH = 128
MIN_PASSES = 2
MIN_CELL_READS = 512
MIN_READS = 10  # the reads of a gene that the coverage record counts as enough


def passes_for(cells: int) -> int:
    """The passes of each cell of a line: at least ``MIN_CELL_READS`` cell reads."""
    return max(MIN_PASSES, -(-MIN_CELL_READS // cells))


def vocab_columns(
    symbols: np.ndarray, vocab: dict[str, int]
) -> tuple[np.ndarray, np.ndarray]:
    """The columns whose symbol is in EMBER's vocabulary and their vocabulary IDs."""
    columns = np.flatnonzero([s in vocab for s in symbols])
    return columns, np.array([vocab[s] for s in symbols[columns]], np.int64)


def pool_batch(
    outputs: torch.Tensor,
    columns: torch.Tensor,
    expression: torch.Tensor,
    gene_sum: torch.Tensor,
    gene_reads: torch.Tensor,
) -> torch.Tensor:
    """Add the outputs (cells, slots, width) of the non-zero tokens to the sum and the
    read count of their column; return each cell's mean output over them."""
    read = expression > 0
    gene_sum.index_add_(0, columns[read], outputs[read].to(gene_sum.dtype))
    gene_reads.index_add_(0, columns[read], torch.ones_like(columns[read]))
    return (outputs * read.unsqueeze(-1)).sum(1) / read.sum(1, keepdim=True)


def gene_rows(
    gene_sum: np.ndarray, gene_reads: np.ndarray, share: np.ndarray, at: np.ndarray
) -> np.ndarray:
    """Axis genes x (width + 1): the mean output and the share of cells of the column
    ``at`` of each axis gene; a NaN row where ``at`` is NaN or the column has no
    read."""
    rows = np.full((len(at), gene_sum.shape[1] + 1), np.nan, np.float32)
    on = ~np.isnan(at)
    take = at[on].astype(np.int64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = gene_sum[take] / gene_reads[take, None]
    rows[on] = np.column_stack([mean, share[take]])
    rows[on] = np.where(gene_reads[take, None] > 0, rows[on], np.nan)
    return rows


def coverage(reads: np.ndarray, share: np.ndarray) -> dict[str, float | int]:
    """The read coverage of the axis genes in the vocabulary (``reads``, ``share``):
    the expressed ones (a non-zero count in a cell), the share of them with at least
    ``MIN_READS`` reads, and the median reads of a gene with a read."""
    expressed = share > 0
    return {
        "expressed_axis_genes": int(expressed.sum()),
        f"share_with_{MIN_READS}_reads": float((reads[expressed] >= MIN_READS).mean()),
        "median_reads_of_a_read_gene": float(np.median(reads[reads > 0])),
    }


def embed_line(model, data_cfg, adata, vocab, seed: int, device, batch_size: int):
    """EMBER over every cell of ``adata`` (raw counts) for ``passes_for`` passes: the
    cell table (cells x width), the vocabulary columns, each column's output sum,
    reads and share of cells, and the passes."""
    from ember.data import SCDataset

    from src.data.basal import symbol_column

    symbols = adata.var[symbol_column(adata.var)].astype(str).to_numpy()
    columns, ids = vocab_columns(symbols, vocab)
    if len(columns) < len(vocab) / 20:  # a near-zero mapping: wrong symbols
        raise ValueError(f"only {len(columns)} genes are in EMBER's vocabulary")
    adata = adata[:, columns]
    x = sparse.csr_matrix(adata.X, dtype=np.float32)
    tokens = SCDataset(
        adata=adata,
        gene_to_idx=vocab,
        context_length=data_cfg["context_length"],
        zero_genes=data_cfg["zero_genes"],
        prioritize_high_expr=data_cfg["prioritize_high_expr"],
        mask_ratio=0.0,
        log1p=data_cfg["log1p"],
        seed=seed,
    )
    cells, passes = x.shape[0], passes_for(x.shape[0])
    ids = torch.from_numpy(ids).to(device)
    gene_sum = torch.zeros((len(columns), WIDTH), dtype=torch.float64, device=device)
    gene_reads = torch.zeros(len(columns), dtype=torch.int64, device=device)
    cell_sum = torch.zeros((cells, WIDTH), dtype=torch.float64, device=device)
    with torch.inference_mode():
        for _ in range(passes):
            for first in range(0, cells, batch_size):
                picked = [
                    tokens.tokenize(
                        tokens.transform_expr(row) if tokens.log1p_flag else row
                    )
                    for row in x[first : first + batch_size].toarray()
                ]
                at = torch.from_numpy(np.stack([p[0] for p in picked])).to(device)
                expression = torch.from_numpy(
                    np.stack([p[1] for p in picked]).astype(np.float32)
                ).to(device)
                outputs = model(
                    gene_ids=ids[at],
                    expression=expression,
                    mask_positions=torch.zeros(
                        (len(at), 0), dtype=torch.long, device=device
                    ),
                )["embeddings"]
                cell_sum[first : first + len(at)] += pool_batch(
                    outputs, at, expression, gene_sum, gene_reads
                )
    share = np.asarray((x > 0).sum(axis=0)).ravel() / cells
    return (
        (cell_sum / passes).float().cpu().numpy(),
        symbols[columns],
        gene_sum.cpu().numpy(),
        gene_reads.cpu().numpy(),
        share,
        passes,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("data/models/ember/checkpoints/ember_base/ember_base.pt"),
    )
    parser.add_argument(
        "--lines-from", type=Path, default=Path("data/tx1_basal_embeddings/v2_all/real")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("data/ember_basal_embeddings/v1")
    )
    parser.add_argument(
        "--gene-out", type=Path, default=Path("data/sl_gene_in_line/v2/ember_gene")
    )
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--bulk", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    from ember.checkpoint import load_checkpoint

    from src.data.io import write_json, write_npy
    from src.data.ladder_cells import line_rng
    from src.data.tx1_cache import read_basal_source
    from src.experiments.joint_config import load_config as load_joint_config
    from src.experiments.sl import gene_in_line

    config = gene_in_line.load_config(Path("configs/sl/gene_in_line.yaml"))
    genes, _ = gene_in_line.axis_and_lines(config)
    gene_in_line.open_cache(args.gene_out, genes)
    with_cells = {p.name for p in args.lines_from.iterdir() if p.is_dir()}
    index, count = (int(part) for part in args.shard.split("/"))
    root = args.out / ("bulk" if args.bulk else "real")
    if args.bulk:
        lines, check, bulk = gene_in_line.bulk_lines(config, "tpm")
    else:
        lines = sorted(with_cells)

    def finished(model_id: str) -> bool:
        gene_done = args.bulk and model_id in with_cells
        return (root / model_id / "embeddings.npy").is_file() and (
            gene_done or (args.gene_out / f"{model_id}.npy").is_file()
        )

    todo = [m for m in lines[index::count] if not finished(m)]
    if args.bulk:
        sources = gene_in_line.bulk_pseudo_lines(config, "tpm", todo, bulk)
    else:
        joint = load_joint_config(Path(config["joint"]))
        raw = Path(joint["paths"]["basal_raw_umi"])
        sources = (
            (m, read_basal_source(
                raw / f"{m}.h5ad", model_id=m,
                var_ensembl_col=joint["preparation"]["var_ensembl_col"]))
            for m in todo
        )  # fmt: skip
    model, vocab, data_cfg, _ = load_checkpoint(str(args.checkpoint), args.device)
    for model_id, adata in sources:
        if not args.bulk:
            tx1_cells = np.load(
                args.lines_from / model_id / "embeddings.npy", mmap_mode="r"
            ).shape[0]
            if adata.n_obs != tx1_cells:
                raise ValueError(
                    f"{model_id}: {adata.n_obs} cells, {tx1_cells} in the Tx1 cache"
                )
        start = time.monotonic()
        seed = int(line_rng(model_id, int(config["seed"]), "ember").integers(2**32))
        cells, symbols, gene_sum, reads, share, passes = embed_line(
            model, data_cfg, adata, vocab, seed, args.device, args.batch_size
        )
        if not np.isfinite(cells).all():
            raise ValueError(f"{model_id}: an EMBER cell embedding is not finite")
        at = gene_in_line.var_rows(pd.Series(symbols), genes)
        rows = gene_rows(gene_sum, reads, share, at)
        if np.isinf(rows).any():
            raise ValueError(f"{model_id}: an EMBER gene vector is not finite")
        on = ~np.isnan(at)
        on_axis = at[on].astype(np.int64)
        seconds = time.monotonic() - start
        report = {
            "cells": int(adata.n_obs),
            "passes": passes,
            "input_genes": int(adata.n_vars),
            "mapped_genes": len(symbols),
            "mapped_by": "exact gene symbol (var gene-symbol column)",
            "axis_genes_mapped": int(on.sum()),
            **coverage(reads[on_axis], share[on_axis]),
            "gene_in_line": not (args.bulk and model_id in with_cells),
            "seconds": round(seconds, 1),
        }
        if report["gene_in_line"]:
            write_npy(
                args.gene_out / f"{model_id}.npy",
                gene_in_line.as_float16(rows, model_id),
            )
        target = root / model_id / "embeddings.npy"
        write_json(target.parent / "report.json", report)
        write_npy(target, cells)
        print(
            f"{model_id}: {adata.n_obs} cells x {passes} passes, "
            f"{len(symbols)} of {adata.n_vars} genes mapped, "
            f"{adata.n_obs * passes / seconds:.0f} cell reads/s",
            flush=True,
        )
    if args.bulk and all((root / m / "embeddings.npy").is_file() for m in lines):

        def means(cache: Path) -> np.ndarray:
            return np.stack(
                [np.load(cache / m / "embeddings.npy").mean(axis=0) for m in check]
            )

        settings = config["bulk_tx1"]
        write_json(
            root / "report.json",
            {
                "input": "tpm",
                "expression": str(settings["inputs"]["tpm"]["expression"]),
                "lines": len(lines),
                "bulk_only_lines": len(lines) - len(check),
                "cells": int(settings["cells"]),
                "depth": int(settings["depth"]),
                "check": gene_in_line.bulk_tx1_check(
                    means(root), means(args.out / "real")
                ),
            },
        )
    print("EMBER_SHARD_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
