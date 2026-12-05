"""Stack-Large embeddings of the basal cells of each cell line, as a cell-embedding
cache for the gene-knowledge, cell-set model (SL protocol §18): ``<out>/real/<ModelID>/
embeddings.npy`` (cells x 1,600, float32) in the cell order of the line's raw-UMI h5ad,
and ``<out>/bulk/<ModelID>/`` for the 32 pseudo-cells of a bulk-only or check line
(``--bulk``; the draws of ``gene_in_line.bulk_pseudo_lines``). Each line also gets a
``report.json``; when every bulk line is present, ``<out>/bulk/report.json`` compares
the bulk and real caches of the check lines as ``bulk_tx1`` does (so build the real
cache first).

Stack-Large ("Stack: In-Context Learning of Single-Cell Biology", Arc Institute;
github.com/ArcInstitute/stack, package ``arc-stack``) is frozen.
It reads raw counts on its 15,012 genes (matched by upper-case symbol from the
gene-symbol column of ``var``; a duplicated symbol takes its last column, a missing
gene is 0: the raw files hold 8,248 to 60,623 genes and 5,760 to 15,009 of the list),
takes log1p itself, and reads a set of 256 cells in one pass: attention inside a
cell over 100 gene-module tokens and between the cells of the set. The embedding of a
cell is its 100 final tokens (1,600). A set holds the cells of one line: consecutive
chunks of 256 in the stored order. The rest of a line of 256 cells or more is read in
the last 256 cells of the line, so that set also holds 256 different cells (the paper:
the set helps only above 32 different cells; Stack's own loader fills the rest with
copies of itself). A line of fewer than 256 cells is filled as that loader fills it
(``TestSamplerDataset._generate_samples``: the cells, then 256 - r draws with
replacement from them, with ``RandomState(42)``; here with a seed of the line). Each
cell keeps the row of its first copy. The attention between cells has no position, so
the fill copies of a cell get the same row (``report.json``:
``fill_copy_max_difference``).

Run from the repo root with Stack's site directory on ``PYTHONPATH`` (hpc/README.md),
one process for each GPU:

    PYTHONPATH=data/models/stack/site:. .venv-tx1/bin/python hpc/stack/embed_lines.py \
        --shard 0/4 [--bulk]
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from src.data.basal import symbol_column
from src.data.io import write_json, write_npy
from src.data.ladder_cells import line_rng
from src.experiments.sl.gene_in_line import bulk_tx1_check

SET_SIZE = 256
WIDTH = 1600
CHECKPOINT = "bc_large.ckpt"
GENE_LIST = "basecount_1000per_15000max.pkl"


def line_sets(cells: int, rng: np.random.Generator) -> np.ndarray:
    """The sets of a line of ``cells`` cells (sets x 256 cell rows): consecutive chunks
    of 256 in the stored order. The rest of r < 256 cells is read in the last 256
    cells of the line; a line of fewer than 256 cells holds its cells, then 256 - r
    draws with replacement from them."""
    full = cells // SET_SIZE
    sets = list(np.arange(full * SET_SIZE).reshape(full, SET_SIZE))
    rest = np.arange(full * SET_SIZE, cells)
    if len(rest) and full:
        sets.append(np.arange(cells - SET_SIZE, cells))
    elif len(rest):
        fill = rng.choice(rest, size=SET_SIZE - len(rest), replace=True)
        sets.append(np.concatenate([rest, fill]))
    return np.stack(sets)


def gene_columns(symbols, genes) -> tuple[np.ndarray, np.ndarray]:
    """(positions in Stack's gene list, source columns) of the genes matched by
    upper-case symbol; a duplicated symbol takes its last column, as Stack's loader."""
    at = {str(symbol).upper(): column for column, symbol in enumerate(symbols)}
    pairs = [(place, at[gene]) for place, gene in enumerate(genes) if gene in at]
    return np.array(pairs, dtype=np.int64).reshape(-1, 2).T


def first_copies(rows: np.ndarray, ids: np.ndarray, cells: int) -> np.ndarray:
    """One row of each cell (cells x width) from the set rows of ``ids``: the first
    copy of a cell."""
    out = np.empty((cells, rows.shape[1]), rows.dtype)
    out[ids[::-1]] = rows[::-1]  # the last write is the first copy
    return out


def embed_sets(model, x, sets, target, device, batch_size) -> np.ndarray:
    """Stack's embedding of every place of ``sets`` (sets x 256 x 1,600) from the
    raw counts ``x`` (cells x mapped genes, the columns at ``target`` of the gene
    list), as ``get_latent_representation`` computes it."""
    out = np.empty((len(sets), SET_SIZE, WIDTH), np.float32)
    with torch.inference_mode():
        for first in range(0, len(sets), batch_size):
            ids = sets[first : first + batch_size]
            dense = np.zeros((ids.size, model.n_genes), np.float32)
            dense[:, target] = x[ids.ravel()].toarray()
            features = torch.from_numpy(dense).to(device).view(len(ids), SET_SIZE, -1)
            tokens = model._reduce_and_tokenize(torch.log1p(features))
            x_out = model._run_attention_layers(tokens)
            out[first : first + len(ids)] = (
                x_out.reshape(len(ids), SET_SIZE, -1).float().cpu().numpy()
            )
    return out


def embed_line(model, genes, model_id, adata, device, batch_size):
    """(cells x 1,600 embeddings, the line's report) of one line's AnnData."""
    symbols = adata.var[symbol_column(adata.var)].astype(str)
    target, source = gene_columns(symbols, genes)
    if len(target) < len(genes) / 20:  # a near-zero mapping: wrong symbols
        raise ValueError(f"{model_id}: {len(target)} of {len(genes)} genes mapped")
    x = sparse.csr_matrix(adata.X)[:, source]
    sets = line_sets(adata.n_obs, line_rng(model_id, 0, "stack_set_fill"))
    rows = embed_sets(model, x, sets, target, device, batch_size).reshape(-1, WIDTH)
    ids = sets.ravel()
    embeddings = first_copies(rows, ids, adata.n_obs)
    if not np.isfinite(embeddings).all():
        raise ValueError(f"{model_id}: a Stack embedding is not finite")
    report = {
        "cells": adata.n_obs,
        "sets": len(sets),
        "smallest_set_cells": min(len(np.unique(s)) for s in sets),
        "input_genes": adata.n_vars,
        "mapped_genes": len(target),
        "gene_list": len(genes),
    }
    if adata.n_obs < SET_SIZE:
        report["fill_copy_max_difference"] = float(np.abs(rows - embeddings[ids]).max())
    return embeddings, report


def means(root: Path, lines) -> np.ndarray:
    return np.stack(
        [np.load(root / m / "embeddings.npy", mmap_mode="r").mean(axis=0)
         for m in lines]
    )  # fmt: skip


def bulk_report(out: Path, config, lines, check) -> None:
    """``<out>/bulk/report.json`` as ``bulk_tx1`` writes it, the check between this
    encoder's own bulk and real caches of the check lines."""
    settings = config["bulk_tx1"]
    write_json(
        out / "bulk" / "report.json",
        {
            "input": "tpm",
            "expression": str(settings["inputs"]["tpm"]["expression"]),
            "lines": len(lines),
            "bulk_only_lines": len(lines) - len(check),
            "cells": int(settings["cells"]),
            "depth": int(settings["depth"]),
            "check": bulk_tx1_check(
                means(out / "bulk", check), means(out / "real", check)
            ),
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-dir", type=Path, default=Path("data/models/stack"))
    parser.add_argument(
        "--lines-from", type=Path, default=Path("data/tx1_basal_embeddings/v2_all/real")
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("data/sl_dependency_v0/processed/basal_raw_umi"),
    )
    parser.add_argument(
        "--out", type=Path, default=Path("data/stack_basal_embeddings/v1")
    )
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16, help="sets per pass")
    parser.add_argument("--bulk", action="store_true", help="the pseudo-cells")
    args = parser.parse_args()
    from stack.model_loading import load_model_from_checkpoint

    from src.data.tx1_cache import read_basal_source
    from src.experiments.sl import gene_in_line

    index, count = (int(part) for part in args.shard.split("/"))
    root = args.out / ("bulk" if args.bulk else "real")
    if args.bulk:
        config = gene_in_line.load_config(Path("configs/sl/gene_in_line.yaml"))
        lines, check, bulk = gene_in_line.bulk_lines(config, "tpm")
        shard = lines[index::count]
    else:
        shard = sorted(p.name for p in args.lines_from.iterdir() if p.is_dir())
        shard = shard[index::count]
    todo = [m for m in shard if not (root / m / "embeddings.npy").is_file()]
    if args.bulk:
        items = gene_in_line.bulk_pseudo_lines(config, "tpm", todo, bulk)
    else:
        items = (
            (m, read_basal_source(args.raw / f"{m}.h5ad", model_id=m,
                                  var_ensembl_col="ensembl_id"))
            for m in todo
        )  # fmt: skip
    device = torch.device(args.device)
    model = load_model_from_checkpoint(str(args.model_dir / CHECKPOINT), device=device)
    with open(args.model_dir / GENE_LIST, "rb") as handle:
        genes = [str(gene) for gene in pickle.load(handle)]
    for model_id, adata in items:
        if not args.bulk:
            tx1 = np.load(args.lines_from / model_id / "embeddings.npy", mmap_mode="r")
            if tx1.shape[0] != adata.n_obs:
                raise ValueError(
                    f"{model_id}: {adata.n_obs} cells, the Tx1 cache {tx1.shape[0]}"
                )
        start = time.monotonic()
        embeddings, report = embed_line(
            model, genes, model_id, adata, device, args.batch_size
        )
        seconds = time.monotonic() - start
        write_json(root / model_id / "report.json", {**report, "seconds": seconds})
        write_npy(root / model_id / "embeddings.npy", embeddings)
        print(
            f"{model_id}: {adata.n_obs} cells, {report['sets']} sets, "
            f"{report['mapped_genes']} of {report['input_genes']} genes mapped, "
            f"{adata.n_obs / seconds:.0f} cells/s",
            flush=True,
        )
    if args.bulk and all((root / m / "embeddings.npy").is_file() for m in lines):
        bulk_report(args.out, config, lines, check)
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
    print(f"STACK_SHARD_DONE peak GPU memory {peak:.1f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
