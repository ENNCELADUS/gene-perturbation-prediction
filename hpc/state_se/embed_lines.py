"""STATE SE-600M embeddings of every basal cell of a line, as a cell-embedding cache for
the gene-knowledge, cell-set model (SL protocol §18, replacement encoders):
``<out>/real/<ModelID>/embeddings.npy`` (cells x 2,048, float32: the ``[CLS]`` part)
in the cell order of the line's raw-UMI h5ad, ``dataset_part.npy`` (cells x 10: the
dataset part that ``state emb transform`` appends) and ``report.json``. With
``--bulk``, the 32 pseudo-cells of each bulk-only and check line
(``gene_in_line.bulk_pseudo_lines``, the same draws as Tx1's cache) go to
``<out>/bulk/<ModelID>/``, and ``<out>/bulk/report.json`` compares the check lines'
mean pseudo-cell and mean real-cell embeddings (``bulk_tx1_check``).

SE-600M (arcinstitute/SE-600M on Hugging Face; ``model.safetensors`` is the
conversion of ``se600m_epoch16.ckpt``, the last epoch of its config) is frozen and
reads one cell as its 2,047 highest genes, each an ESM-2 protein embedding of
``protein_embeddings.pt``. Genes are matched by exact symbol. The package's
collator (arc-state 0.10.5) takes ``log1p`` of a cell only when it guesses that the
cell holds raw counts (largest value > 35, or a large sum after ``expm1``); every
input here is raw UMI counts, so the guess is replaced by "raw" for every cell. Ties
in the gene ranking and the padding genes of a cell with fewer than 2,047 expressed
genes are random: the generator is seeded at the start of each line.

Run from the repo root with ``.venv-tx1`` and the weights in ``data/models/se600m``
(hpc/README.md), one process for each GPU; the real cells first, as the bulk report
reads them:

    .venv-tx1/bin/python hpc/state_se/embed_lines.py --shard 0/4
    .venv-tx1/bin/python hpc/state_se/embed_lines.py --bulk --shard 0/4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

WIDTH = 2048
SEED = 0
NAME = "line"  # the collator's dataset name; one line at a time


def gene_positions(symbols: np.ndarray, genes: list[str]) -> np.ndarray:
    """The model's index of each symbol (exact match), -1 where it has no gene."""
    at = {gene: i for i, gene in enumerate(genes)}
    return np.array([at.get(str(s), -1) for s in symbols], dtype=np.int64)


def todo(root: Path, lines: list[str], shard: str) -> list[str]:
    """This shard's lines (``index/count`` of the sorted lines) without a finished
    ``embeddings.npy``."""
    index, count = (int(part) for part in shard.split("/"))
    return [m for m in sorted(lines)[index::count]
            if not (root / m / "embeddings.npy").is_file()]  # fmt: skip


def save(path: Path, array: np.ndarray) -> Path:
    """``array`` to ``<path>.partial``; the caller renames it."""
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as handle:
        np.save(handle, array)
    return partial


def write_line(target: Path, cls: np.ndarray, dataset: np.ndarray, report: dict):
    """One line's files; ``embeddings.npy``, the mark of a finished line, last."""
    if not (np.isfinite(cls).all() and np.isfinite(dataset).all()):
        raise ValueError(f"{target.name}: an SE-600M embedding is not finite")
    target.mkdir(parents=True, exist_ok=True)
    save(target / "dataset_part.npy", dataset).replace(target / "dataset_part.npy")
    (target / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    save(target / "embeddings.npy", cls).replace(target / "embeddings.npy")


def load_model(model_dir: Path, device: str):
    """SE-600M in bfloat16 for inference, its config and its gene list."""
    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    from state.emb.nn.model import StateEmbeddingModel
    from state.emb.utils import get_embedding_cfg

    cfg = OmegaConf.load(model_dir / "config.yaml")
    proteins = torch.load(
        model_dir / "protein_embeddings.pt", weights_only=False, map_location="cpu"
    )
    model = StateEmbeddingModel(
        token_dim=get_embedding_cfg(cfg).size, d_model=cfg.model.emsize,
        nhead=cfg.model.nhead, d_hid=cfg.model.d_hid, nlayers=cfg.model.nlayers,
        output_dim=cfg.model.output_dim, dropout=0.0, cfg=cfg,
    )  # fmt: skip
    model.pe_embedding = torch.nn.Embedding(len(proteins), get_embedding_cfg(cfg).size)
    model.load_state_dict(load_file(model_dir / "model.safetensors"))
    # the collator's gene index is the order of protein_embeddings.pt
    if not torch.equal(
        model.pe_embedding.weight, torch.vstack(list(proteins.values()))
    ):
        raise ValueError("protein_embeddings.pt is not the gene table of the weights")
    return cfg, model.to(device, torch.bfloat16).eval(), list(proteins)


def embed(cfg, model, genes: list[str], adata, batch_size: int, device: str):
    """(``[CLS]`` part, dataset part, mapped genes) of every cell of ``adata`` (raw
    UMI counts), in its order."""
    from state.emb.data.loader import VCIDatasetSentenceCollator

    from src.data.basal import symbol_column

    symbols = adata.var[symbol_column(adata.var)].astype(str).to_numpy()
    mapping = gene_positions(symbols, genes)
    # a near-zero match is a wrong symbol column, not a small gene table (8,248 genes
    # in the smallest source still match 7,849)
    if (mapping >= 0).sum() < len(genes) / 20:
        raise ValueError(f"only {(mapping >= 0).sum()} genes match SE-600M's symbols")
    collator = VCIDatasetSentenceCollator(
        cfg, valid_gene_mask={NAME: mapping >= 0},
        ds_emb_mapping_inference={NAME: mapping}, is_train=False,
        precision=torch.bfloat16,
    )  # fmt: skip
    collator.is_raw_integer_counts = lambda counts: True  # the module docstring
    x = sparse.csr_matrix(adata.X, dtype=np.float32)
    cls = np.empty((x.shape[0], WIDTH), np.float32)
    dataset = np.empty((x.shape[0], model.z_dim_ds), np.float32)
    torch.manual_seed(SEED)
    with (
        torch.inference_mode(),
        torch.autocast(torch.device(device).type, torch.bfloat16),
    ):
        for first in range(0, x.shape[0], batch_size):
            rows = range(first, min(first + batch_size, x.shape[0]))
            batch = collator(
                [(torch.from_numpy(x[i].toarray()), i, NAME, 0) for i in rows]
            )
            *_, emb, dataset_token = model._compute_embedding_for_batch(batch)
            cls[rows.start : rows.stop] = emb.float().cpu().numpy()
            dataset[rows.start : rows.stop] = (
                model.dataset_embedder(dataset_token).float().cpu().numpy()
            )
    return cls, dataset, int((mapping >= 0).sum())


def bulk_report(out: Path, lines, check, settings, weights: str) -> None:
    """``<out>/bulk/report.json`` as ``gene_in_line.bulk_tx1`` writes it: the check
    lines' mean pseudo-cell against their mean real cell (``bulk_tx1_check``)."""
    from src.experiments.sl.gene_in_line import bulk_tx1_check

    def means(cache: Path) -> np.ndarray:
        return np.stack(
            [np.load(cache / m / "embeddings.npy", mmap_mode="r").mean(axis=0)
             for m in check]
        )  # fmt: skip

    (out / "bulk" / "report.json").write_text(
        json.dumps(
            {"input": "tpm",
             "expression": str(settings["inputs"]["tpm"]["expression"]),
             "lines": len(lines), "bulk_only_lines": len(lines) - len(check),
             "cells": int(settings["cells"]), "depth": int(settings["depth"]),
             "weights": weights,
             "check": bulk_tx1_check(means(out / "bulk"), means(out / "real"))},
            indent=2,
        )
        + "\n"
    )  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bulk", action="store_true")
    parser.add_argument(
        "--lines-from", type=Path, default=Path("data/tx1_basal_embeddings/v2_all/real")
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("data/sl_dependency_v0/processed/basal_raw_umi"),
    )
    parser.add_argument("--model-dir", type=Path, default=Path("data/models/se600m"))
    parser.add_argument(
        "--out", type=Path, default=Path("data/se600m_basal_embeddings/v1")
    )
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    from src.data.tx1_cache import read_basal_source
    from src.experiments.sl import gene_in_line

    cfg, model, genes = load_model(args.model_dir, args.device)
    weights = str(args.model_dir / "model.safetensors")
    if args.bulk:
        root = args.out / "bulk"
        config = gene_in_line.load_config(Path("configs/sl/gene_in_line.yaml"))
        lines, check, bulk = gene_in_line.bulk_lines(config, "tpm")
        sources = gene_in_line.bulk_pseudo_lines(
            config, "tpm", todo(root, lines, args.shard), bulk
        )
    else:
        root = args.out / "real"
        lines = [p.name for p in args.lines_from.iterdir() if p.is_dir()]
        sources = (
            (m, read_basal_source(args.raw / f"{m}.h5ad", model_id=m,
                                  var_ensembl_col="ensembl_id"))
            for m in todo(root, lines, args.shard)
        )  # fmt: skip
    for model_id, adata in sources:
        if not args.bulk:
            tx1 = np.load(args.lines_from / model_id / "embeddings.npy", mmap_mode="r")
            if tx1.shape[0] != adata.n_obs:
                raise ValueError(
                    f"{model_id}: {adata.n_obs} cells, the Tx1 cache {tx1.shape[0]}"
                )
        start = time.monotonic()
        cls, dataset, mapped = embed(
            cfg, model, genes, adata, args.batch_size, args.device
        )
        seconds = time.monotonic() - start
        write_line(
            root / model_id, cls, dataset,
            {"cells": adata.n_obs, "input_genes": adata.n_vars,
             "mapped_genes": mapped, "weights": weights},
        )  # fmt: skip
        print(
            f"{model_id}: {adata.n_obs} cells, {mapped} of {adata.n_vars} genes "
            f"mapped, {adata.n_obs / seconds:.1f} cells/s",
            flush=True,
        )
    if args.bulk and not todo(root, lines, "0/1"):
        bulk_report(args.out, lines, check, config["bulk_tx1"], weights)
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
    print(f"SE600M_SHARD_DONE (peak GPU memory {peak:.1f} GiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
