"""Preparation writes every expression quantity once, in STATE's log space."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from src.data.expression import library_sizes, log_normalize
from src.data.prepared import read_manifest, select_context_cells
from src.experiments.prepare import (
    preparation_settings,
    prepare_inputs,
    prepare_pseudobulk,
)
from tests.fixtures.prepare import (
    HCT116,
    HEPG2,
    JURKAT,
    K562,
    ANCHORS,
    CACHED_CELLS,
    CELLS_PER_CONTEXT,
    HVG,
    SOURCE_GENES,
    TEST,
    TRAIN,
    VAL,
    build_world,
    write_basal_source,
    write_line,
)


def _add_extra(root: Path, line: str, *, write: bool = True) -> None:
    """Admit ``line`` as a built single-cell extra: a labelled training line of the
    split, after the 226's."""
    if write:
        write_line(root, line, seed=99)
    path = root / "split.json"
    payload = json.loads(path.read_text())
    payload["train"].append(line)
    path.write_text(json.dumps(payload))
    labels = pd.read_csv(root / "gene_effect.csv", index_col=0)
    labels.loc[line] = np.random.default_rng(99).normal(size=labels.shape[1])
    labels.to_csv(root / "gene_effect.csv")


@pytest.fixture(scope="module")
def prepared(tmp_path_factory) -> dict:
    config = build_world(tmp_path_factory.mktemp("world"))
    prepare_inputs(config)
    return config


def _raw(path: str | Path) -> ad.AnnData:
    adata = ad.read_h5ad(path)
    adata.X = adata.X.toarray()
    return adata


def _manifest(config: dict) -> dict:
    return json.loads(
        (Path(config["prepared_root"]) / "prepared_inputs.json").read_text()
    )


def _target_sum(config: dict) -> float:
    sources = json.loads(Path(config["paths"]["perturbseq_sources"]).read_text())
    sizes = []
    for anchor in (JURKAT, HEPG2):
        adata = _raw(sources[anchor]["h5ad_path"])
        controls = adata.obs["gene"].to_numpy() == "non-targeting"
        sizes.append(adata.X[controls].sum(axis=1))
    return float(np.median(np.concatenate(sizes)))


def _line(config: dict, model_id: str) -> dict[str, np.ndarray]:
    path = Path(config["prepared_root"]) / "lines" / f"{model_id}.npz"
    with np.load(path) as payload:
        return {key: payload[key] for key in payload.files}


def _response(config: dict) -> tuple[list[tuple[str, str]], np.ndarray, np.ndarray]:
    directory = Path(config["prepared_root"]) / "response"
    conditions = pd.read_parquet(directory / "conditions.parquet")
    keys = list(zip(conditions["model_id"], conditions["gene"], strict=True))
    cells = np.load(directory / "target_cells.npy")
    return keys, cells, np.load(directory / "offsets.npy")


def test_target_sum_is_median_of_jurkat_hepg2_controls(prepared):
    space = _manifest(prepared)["expression_space"]
    assert space == {
        "transform": "log1p_normalize_total",
        "target_sum": pytest.approx(_target_sum(prepared)),
        "library_size": "all_genes",
        "target_sum_sources": [JURKAT, HEPG2],
    }


def test_basal_hvg_is_log_space_over_all_genes(prepared):
    target_sum = _target_sum(prepared)
    for model_id in ("ACH-T1", "ACH-V2", K562):
        raw = _raw(Path(prepared["paths"]["basal_raw_umi"]) / f"{model_id}.h5ad")
        cached = [f"{model_id}-c{i}" for i in CACHED_CELLS]
        order = select_context_cells(model_id, cached, CELLS_PER_CONTEXT)
        rows = raw.obs_names.get_indexer([cached[i] for i in order])
        hvg = [SOURCE_GENES.index(gene) for gene in HVG]
        expected = log_normalize(
            raw.X[rows][:, hvg], library_sizes(raw.X)[rows], target_sum
        )
        line = _line(prepared, model_id)
        np.testing.assert_allclose(line["basal_hvg"], expected, rtol=1e-6)
        assert not np.allclose(
            line["basal_hvg"],
            log_normalize(
                raw.X[rows][:, hvg], library_sizes(raw.X[rows][:, hvg]), target_sum
            ),
        )
        cache = np.load(
            Path(prepared["paths"]["tx1_cache"]) / model_id / "embeddings.npy"
        )
        np.testing.assert_array_equal(line["controls_tx1"], cache[order])


def test_response_targets_are_log_space(prepared):
    target_sum = _target_sum(prepared)
    sources = json.loads(Path(prepared["paths"]["perturbseq_sources"]).read_text())
    keys, cells, offsets = _response(prepared)

    def bag(key):
        index = keys.index(key)
        return cells[offsets[index] : offsets[index + 1]]

    for anchor in (JURKAT, HCT116):
        raw = _raw(sources[anchor]["h5ad_path"])
        symbols = list(raw.var["gene_name"])
        rows = np.flatnonzero(raw.obs["gene"].to_numpy() == "GB")
        expected = np.zeros((len(rows), len(HVG)), dtype=np.float32)
        present = [i for i, gene in enumerate(HVG) if gene in symbols]
        expected[:, present] = log_normalize(
            raw.X[rows][:, [symbols.index(HVG[i]) for i in present]],
            library_sizes(raw.X)[rows],
            target_sum,
        )
        np.testing.assert_allclose(bag((anchor, "GB")), expected, rtol=1e-6)
    np.testing.assert_array_equal(bag((HCT116, "GA"))[:, 0], 0.0)


def test_q_sc_mean_variance_in_log_space(prepared):
    target_sum = _target_sum(prepared)
    genes = _manifest(prepared)["common_gene_panel"]
    assert "GE" not in genes  # the copy-baseline donor has no value
    for model_id in ("ACH-T2", "ACH-S1"):
        raw = _raw(Path(prepared["paths"]["basal_raw_umi"]) / f"{model_id}.h5ad")
        line = _line(prepared, model_id)
        values = line["q_sc_values"]
        assert values.shape[0] == len(genes)
        assert line["q_sc_available"].all()
        columns = [SOURCE_GENES.index(gene) for gene in genes]
        logged = log_normalize(raw.X[:, columns], library_sizes(raw.X), target_sum)
        np.testing.assert_allclose(values[:, 0], logged.mean(axis=0), rtol=1e-5)
        np.testing.assert_allclose(values[:, 2], logged.var(axis=0), rtol=1e-4)
        np.testing.assert_array_equal(
            values[:, 1], (raw.X[:, columns] > 0).mean(axis=0).astype(np.float32)
        )


def test_no_condition_holdout_in_manifest(prepared):
    manifest = _manifest(prepared)
    assert not [key for key in manifest if "holdout" in key]
    assert manifest["response_anchors"] == sorted(ANCHORS)
    assert set(_response(prepared)[0]) == {
        (anchor, gene) for anchor in ANCHORS for gene in ("GA", "GB")
    }


def test_read_manifest_refuses_v1_manifest(prepared, tmp_path):
    root = tmp_path / "v1"
    root.mkdir()
    manifest = _manifest(prepared)
    del manifest["expression_space"]
    manifest["schema_version"] = "geneeffect-joint-prepared-v1"
    (root / "prepared_inputs.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="expression_space"):
        read_manifest(root)


def test_prepare_rejects_non_integer_source(tmp_path):
    config = build_world(tmp_path)
    source = tmp_path / "basal_raw_umi" / "ACH-V1.h5ad"
    write_basal_source(source, "ACH-V1", seed=0, scale=0.37)
    with pytest.raises(ValueError, match="integer"):
        prepare_inputs(config)
    assert not (tmp_path / "prepared" / "prepared_inputs.json").exists()


def _files(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_prepare_grows_root_by_new_extra_line_only(tmp_path):
    config = build_world(tmp_path)
    root = Path(config["prepared_root"])
    prepare_inputs(config)
    before = _files(root)
    prepare_inputs(config)  # complete: nothing is rewritten
    assert _files(root) == before

    _add_extra(tmp_path, "ACH-E1")
    prepare_inputs(config)
    after = _files(root)
    assert set(after) - set(before) == {"lines/ACH-E1.npz"}
    changed = {name for name in before if after[name] != before[name]}
    assert changed == {"prepared_inputs.json"}
    grown, earlier = _manifest(config), json.loads(before["prepared_inputs.json"])
    assert grown.pop("lines") == [*TRAIN, "ACH-E1", *VAL, *TEST]
    earlier.pop("lines")
    assert grown == earlier
    with np.load(root / "lines" / "ACH-E1.npz") as line:
        assert line["q_sc_values"].shape[0] == len(grown["common_gene_panel"])


def test_prepare_refuses_membership_line_without_raw_umi_file(tmp_path):
    config = build_world(tmp_path)
    _add_extra(tmp_path, "ACH-E1", write=False)
    with pytest.raises(FileNotFoundError, match="ACH-E1"):
        prepare_inputs(config)
    assert not Path(config["prepared_root"]).exists()


def test_pseudobulk_grows_and_keeps_existing_rows(tmp_path):
    from src.data.pseudobulk import read_pseudobulk

    config = build_world(tmp_path)
    genes = ["GA", "GB", "H1", "NOT_MEASURED"]
    prepare_pseudobulk(config, genes)
    before = read_pseudobulk(Path(config["prepared_root"]))
    _add_extra(tmp_path, "ACH-E1")
    prepare_pseudobulk(config, genes)
    after = read_pseudobulk(Path(config["prepared_root"]))
    assert list(after.index) == [*before.index, "ACH-E1"]
    pd.testing.assert_frame_equal(after.loc[before.index], before)
    assert after.loc["ACH-E1", "NOT_MEASURED"] != after.loc["ACH-E1", "NOT_MEASURED"]
    with pytest.raises(ValueError, match="other genes"):
        prepare_pseudobulk(config, genes[:2])


def test_prepare_refuses_reuse_under_different_settings(tmp_path):
    config = build_world(tmp_path)
    root = Path(config["prepared_root"])
    root.mkdir()
    recorded = json.dumps({"settings": preparation_settings(config)})
    (root / "prepared_inputs.json").write_text(recorded)
    config["features"]["cells_per_context"] += 1
    with pytest.raises(ValueError, match="different settings"):
        prepare_inputs(config)


def test_line_set_paths_do_not_change_preparation_settings(tmp_path):
    """The linear model export is read by training, not preparation, and the split grows
    a root: neither path makes a root unusable, recorded or not."""
    config = build_world(tmp_path)
    moved = json.loads(json.dumps(config))
    moved["paths"]["linear_model"] = "outputs/linear_model/some_export/export"
    moved["paths"]["split"] = "elsewhere.json"
    assert preparation_settings(moved) == preparation_settings(config)
    moved["paths"]["basal_raw_umi"] = "other_cells"
    assert preparation_settings(moved) != preparation_settings(config)
    # A root whose manifest recorded another split path is still this config's.
    prepare_inputs(config)
    manifest = _manifest(config)
    manifest["settings"]["paths"]["split"] = "the_226_split.json"
    path = Path(config["prepared_root"]) / "prepared_inputs.json"
    path.write_text(json.dumps(manifest))
    prepare_inputs(config)
    assert _manifest(config) == manifest
