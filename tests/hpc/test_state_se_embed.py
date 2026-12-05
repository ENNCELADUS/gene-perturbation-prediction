"""The SE-600M cell-embedding cache script (hpc/state_se/embed_lines.py): the gene
match by exact symbol, the shard and skip of finished lines, the atomic line files,
and the config that reads the two caches."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.experiments.sl import embedding
from tests.hpc import load

script = load("state_se_embed_lines", "state_se/embed_lines.py")


def test_genes_match_by_exact_symbol():
    genes = ["A1BG", "C1orf112", "TP53"]
    symbols = np.array(["TP53", "C1ORF112", "C1orf112", "ENSG00000141510", "A1BG"])
    assert script.gene_positions(symbols, genes).tolist() == [2, -1, 1, -1, 0]


def test_a_shard_holds_its_lines_without_a_finished_embedding(tmp_path: Path):
    lines = [f"ACH-{i:06d}" for i in range(7)]
    assert script.todo(tmp_path, lines, "1/3") == ["ACH-000001", "ACH-000004"]
    script.write_line(
        tmp_path / "ACH-000004",
        np.zeros((2, script.WIDTH), np.float32),
        np.zeros((2, 10), np.float32),
        {"cells": 2},
    )
    (tmp_path / "ACH-000001").mkdir()  # a line stopped before its last file
    (tmp_path / "ACH-000001" / "embeddings.npy.partial").write_bytes(b"")
    assert script.todo(tmp_path, lines, "1/3") == ["ACH-000001"]
    assert sorted(p.name for p in (tmp_path / "ACH-000004").iterdir()) == [
        "dataset_part.npy", "embeddings.npy", "report.json",
    ]  # fmt: skip
    assert np.load(tmp_path / "ACH-000004" / "embeddings.npy").shape == (2, 2048)
    assert json.loads((tmp_path / "ACH-000004" / "report.json").read_text()) == {
        "cells": 2
    }


def test_a_non_finite_embedding_is_refused(tmp_path: Path):
    cls = np.zeros((2, script.WIDTH), np.float32)
    cls[1, 3] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        script.write_line(tmp_path / "L", cls, np.zeros((2, 10), np.float32), {})
    assert not (tmp_path / "L").exists()


def test_the_bulk_report_compares_the_check_lines_two_caches(tmp_path: Path):
    rng = np.random.default_rng(0)
    check, lines = ["C1", "C2", "C3"], ["B1", "C1", "C2", "C3"]
    for m in lines:
        cells = rng.normal(size=(4, script.WIDTH)).astype(np.float32)
        for kind in ("bulk", "real") if m in check else ("bulk",):
            noise = 0.1 * rng.normal(size=cells.shape) if kind == "real" else 0
            (tmp_path / kind / m).mkdir(parents=True)
            np.save(tmp_path / kind / m / "embeddings.npy", cells + noise)
    settings = {"cells": 4, "depth": 100, "inputs": {"tpm": {"expression": "e.csv"}}}
    script.bulk_report(tmp_path, lines, check, settings, "w.safetensors")
    report = json.loads((tmp_path / "bulk" / "report.json").read_text())
    assert (report["lines"], report["bulk_only_lines"], report["cells"]) == (4, 1, 4)
    assert report["check"]["lines"] == 3
    assert report["check"]["own_line_is_nearest"] == 1.0


def test_the_config_is_the_base_with_the_two_se600m_caches():
    base = embedding.load_config(Path("configs/sl/fusion_cell_mean_adapter.yaml"))
    arm = embedding.load_config(Path("configs/sl/encoder_se600m.yaml"))
    caches = {"cell_embeddings", "bulk_cell_embeddings"}
    assert arm["cell_embeddings"] == "data/se600m_basal_embeddings/v1/real"
    assert arm["bulk_cell_embeddings"] == "data/se600m_basal_embeddings/v1/bulk"
    assert {k: v for k, v in arm.items() if k not in caches} == {
        k: v for k, v in base.items() if k not in caches
    }
