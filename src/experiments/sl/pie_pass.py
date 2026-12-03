"""PIE's side of the PIE editor (archived a2bdeca §14), in ``.venv-pie``: the PIE root's
tables for the screened SL lines and the frozen cross-dataset PIE's predicted profile
change after each lost gene in every screened line (DepMap source masked). The
``pie_change`` step of ``sl.gene_in_line`` reads the changes.

Layout under ``pie_root``: ``lines.parquet`` (role train / val / test),
``genes.parquet`` (upper-case symbol; ``in_panel``: a decoded gene, the reader's
expression space with a PIE gene key; ``lost``: a lost gene with a key),
``mean/pie_input.parquet`` and ``pie/change/<gene>.npy`` (lines x panel, float16, the
softmax expectation of PIE's delta-p bins: a change of the mean over cells of
log1p CP10K)."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from src.data.io import write_npy, write_parquet
from src.experiments.config import read_yaml, require_keys
from src.experiments.run_dir import absolute, record_step, shard
from src.experiments.stage_one.ladder_inputs import read_cells

log = logging.getLogger(__name__)

STEPS: Final[tuple[str, ...]] = ("tables", "pass")
ROLES: Final[tuple[str, ...]] = ("train", "val", "test")
KEYS: Final[list[str]] = ["model_id", "design", "gene_a", "gene_b"]
CHANGE: Final[str] = "change"


def load_config(path: Path) -> dict[str, Any]:
    config = read_yaml(path)
    require_keys(
        config,
        {"kind", "pie_root", "ladder_root", "linear_model", "split", "simple_scores",
         "paths", "pie"},
        "config",
    )  # fmt: skip
    if config["kind"] != "sl_pie_editor":
        raise ValueError(f"{path} is a {config['kind']} config")
    return config


def screened(simple_scores: Path) -> tuple[list[str], list[str]]:
    """The screened lines and lost genes of the rows the backbone scores (its
    ``conditional`` table): gene A of every row, gene B of a combinatorial one."""
    table = pd.read_parquet(Path(simple_scores) / "conditional.parquet", columns=KEYS)
    pair = table["design"] != "anchor"
    lost = set(table["gene_a"]) | set(table.loc[pair, "gene_b"])
    return sorted(table["model_id"].unique()), sorted(lost)


def cell_inputs(
    ladder_root: Path, lines: Sequence[str], genes: Sequence[str]
) -> pd.DataFrame:
    """PIE's input (mean over a line's cells of log1p CP10K) of ``genes`` from the
    ladder's cell files; a value the line's cells do not list takes the mean of the
    lines that list it."""
    union = json.loads((Path(ladder_root) / "cells" / "genes.json").read_text())[
        "genes"
    ]
    position = {g: i for i, g in enumerate(union)}
    columns = [position[g] for g in genes]
    values = np.empty((len(lines), len(genes)), dtype=np.float64)
    listed = np.empty((len(lines), len(genes)), dtype=bool)
    for i, model_id in enumerate(lines):
        cells = read_cells(ladder_root, model_id)
        if cells["pie_input"].shape != (len(union),):
            raise ValueError(
                f"{model_id}: {cells['pie_input'].shape[0]} PIE inputs, "
                f"{len(union)} genes in cells/genes.json"
            )
        values[i] = cells["pie_input"][columns]
        listed[i] = cells["listed"][columns]
    frame = pd.DataFrame(values, index=list(lines), columns=list(genes))
    fill = frame.where(listed).mean()
    if fill.isna().any():
        raise ValueError(f"genes no line lists: {list(fill.index[fill.isna()])[:10]}")
    return frame.where(listed, fill, axis=1)


def write_tables(config: Mapping[str, Any]) -> dict[str, Any]:
    """The three tables ``pie.read_tables`` reads, for the screened lines; the panel
    is the reader's expression space (the bulk genes every SL held-out line measures
    in pseudo-bulk) where PIE has a gene key."""
    from src.data.ladder_cells import symbol_key
    from src.data.pseudobulk import read_pseudobulk
    from src.data.splits import load_geneeffect_split
    from src.experiments.joint_config import load_config as load_joint_config
    from src.experiments.stage_one.ladder_inputs import bulk_gene_columns
    from src.linear_model.space import measured_genes

    root = absolute(config["pie_root"])
    split = load_geneeffect_split(absolute(config["split"]))
    lines, lost = screened(absolute(config["simple_scores"]))
    linear_model = read_yaml(absolute(config["linear_model"]))
    joint = load_joint_config(absolute(linear_model["joint_config"]))
    pseudo = read_pseudobulk(absolute(joint["prepared_root"]))
    bulk = bulk_gene_columns(absolute(linear_model["paths"]["bulk_expression"]))
    space = measured_genes(pseudo, bulk, [*split.val, *split.test])
    meta = absolute(config["paths"]["gene_text"]) / "meta.json"
    keys = symbol_key(
        sorted(set(space) | set(lost)), json.loads(meta.read_text())["keys"]
    )
    panel = [g for g in space if g in keys]
    genes = list(dict.fromkeys([*panel, *(g for g in lost if g in keys)]))
    ladder = pd.read_parquet(absolute(config["ladder_root"]) / "genes.parquet")
    selective = set(ladder.index[ladder["selective"]])
    table = pd.DataFrame(
        {
            "gene_text_key": [keys[g] for g in genes],
            "in_panel": [g in set(panel) for g in genes],
            "lost": [g in set(lost) for g in genes],
            "selective": [g in selective for g in genes],
        },
        index=pd.Index(genes, name="gene"),
    )
    role = {m: side for side in ROLES for m in getattr(split, side)}
    rows = pd.DataFrame(
        {"role": [role[m] for m in lines]}, index=pd.Index(lines, name="model_id")
    )
    pie_input = cell_inputs(absolute(config["ladder_root"]), lines, panel)
    (root / "mean").mkdir(parents=True, exist_ok=True)
    write_parquet(root / "genes.parquet", table)
    write_parquet(root / "lines.parquet", rows)
    write_parquet(root / "mean" / "pie_input.parquet", pie_input.astype(np.float32))
    return {
        "lines": len(lines),
        "roles": rows["role"].value_counts().to_dict(),
        "space": len(space),
        "panel": len(panel),
        "lost": len(lost),
        "lost_with_key": int(table["lost"].sum()),
    }


def pie_layout(config: Mapping[str, Any]) -> Any:
    from src.experiments.stage_one.pie import Layout

    return Layout(
        root=absolute(config["pie_root"]),
        checkpoint=absolute(config["paths"]["pie_checkpoint"]),
        context_text=absolute(config["paths"]["context_text"]),
        config=config,
    )


def lost_genes(tables: Any) -> list[str]:
    return list(tables.genes.index[tables.genes["lost"]])


def run_pass(
    config: Mapping[str, Any], shard_of: tuple[int, int], device: str
) -> dict[str, Any]:
    """PIE's predicted change of every screened line after each of this shard's
    lost genes lacking a file: ``forward_tensors``'s ``change`` over the panel."""
    import torch

    from src.experiments.stage_one.pie import (
        build_batch,
        exclusive,
        gene_evidence,
        load_pie,
        pie_environment,
        read_tables,
        shard_genes,
        write_dataset,
    )
    from src.experiments.stage_one.pie_decode import checked_agreement, forward_tensors

    out = pie_layout(config)
    tables = read_tables(out.root)
    with exclusive(out):
        write_dataset(out, tables)
    genes = shard_genes(lost_genes(tables), shard_of)
    directory = out.pie / CHANGE
    directory.mkdir(parents=True, exist_ok=True)
    todo = [g for g in genes if not (directory / f"{g}.npy").is_file()]
    if not todo:
        return {"genes": len(genes), "computed": 0}
    lines = list(tables.lines.index)
    ctrl = tables.pie_input.to_numpy(dtype=np.float32)
    size = int(config["pie"]["lines_per_batch"])
    seconds = []
    with pie_environment(out):
        pie = load_pie(out, tables, device)
        difference = checked_agreement(pie, tables, todo, ROLES)
        for number, gene in enumerate(todo, start=1):
            start = time.monotonic()
            key = tables.genes.at[gene, "gene_text_key"]
            evidence = gene_evidence(pie, key)
            parts = [
                forward_tensors(
                    pie,
                    build_batch(
                        pie, lines[i : i + size], key, ctrl[i : i + size], evidence
                    ),
                    None,
                    heads=True,
                )["change"]
                for i in range(0, len(lines), size)
            ]
            change = torch.cat(parts).float().cpu().numpy().astype(np.float16)
            write_npy(directory / f"{gene}.npy", change)
            seconds.append(time.monotonic() - start)
            if number % 100 == 0 or number == len(todo):
                log.info(
                    "pass: %d of %d genes, %.3f s per gene",
                    number,
                    len(todo),
                    float(np.mean(seconds)),
                )
    return {
        "genes": len(genes),
        "computed": len(todo),
        "lines": len(lines),
        "panel": len(tables.panel),
        "seconds_per_gene": float(np.mean(seconds)),
        "agreement": difference,
    }


def run(config: Mapping[str, Any], steps: Sequence[str], shard_of: tuple[int, int],
        device: str) -> None:  # fmt: skip
    root = absolute(config["pie_root"])
    (root / "pie").mkdir(parents=True, exist_ok=True)
    record = root / "pie" / "run.json"
    for step in steps:
        if step == "tables":
            record_step(record, "tables", write_tables(config))
        elif step == "pass":
            record_step(
                record,
                f"pass_shard_{shard_of[0]}_of_{shard_of[1]}",
                run_pass(config, shard_of, device),
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--steps", required=True)
    parser.add_argument("--shard", type=shard, default=(0, 1))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    steps = [s for s in args.steps.split(",") if s]
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        parser.error(f"unknown steps {unknown}; choose from {STEPS}")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    run(load_config(absolute(args.config)), steps, args.shard, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
