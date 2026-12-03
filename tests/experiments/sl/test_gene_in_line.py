import numpy as np
import pandas as pd
import pytest

from src.experiments.sl import gene_in_line


def test_components_span_the_training_vectors():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(50, 2)) @ rng.normal(size=(2, 9)) + 3.0
    centre, basis = gene_in_line.fit_components(vectors, 2)
    assert centre.shape == (9,) and basis.shape == (9, 2)
    assert np.allclose(basis.T @ basis, np.eye(2), atol=1e-4)
    assert np.allclose(
        (vectors - centre) @ basis @ basis.T, vectors - centre, atol=1e-3
    )


def test_the_config_loads_and_an_unknown_step_is_refused():
    from pathlib import Path

    config = gene_in_line.load_config(Path("configs/sl/gene_in_line.yaml"))
    assert config["kind"] == "sl_gene_in_line" and config["pie"]["components"] == 64
    assert config["ladder"] == "data/geneeffect_joint/v2/ladder"
    assert set(config["depmap"]) == {"damaging", "hotspot", "copy_number"}
    assert config["bulk_expression"].endswith("HumanProteinCodingGenes.csv")
    with pytest.raises(SystemExit):
        gene_in_line.main(["configs/sl/gene_in_line.yaml", "--steps", "cellnet"])


def pie_root(path, held_out_value=None):
    """A PIE root of two training lines and one validation line; two lost genes
    with change files, one gene that is not lost."""
    import pandas as pd

    (path / "pie" / "change").mkdir(parents=True)
    lines = pd.DataFrame(
        {"role": ["train", "train", "val"]},
        index=pd.Index(["ACH-1", "ACH-2", "ACH-3"], name="model_id"),
    )
    lines.to_parquet(path / "lines.parquet")
    genes = pd.DataFrame(
        {"lost": [True, False, True]},
        index=pd.Index(["ATM", "BRCA1", "C1ORF1"], name="gene"),
    )
    genes.to_parquet(path / "genes.parquet")
    rng = np.random.default_rng(0)
    for gene in ("ATM", "C1ORF1"):
        change = rng.normal(size=(3, 5))
        if held_out_value is not None:
            change[2] = held_out_value
        np.save(path / "pie" / "change" / f"{gene}.npy", change.astype(np.float16))
    return {
        "seed": 0,
        "out": str(path / "out"),
        "pie": {"root": str(path), "components": 2, "sample": 3},
    }


GENES = ["ATM", "BRCA1", "C1orf1"]


def test_pie_change_writes_each_pie_line_in_components(tmp_path):
    import json

    config = pie_root(tmp_path)
    gene_in_line.pie_change(config, GENES, ["ACH-1", "ACH-9"])
    cache = tmp_path / "out" / "pie_change"
    assert json.loads((cache / "genes.json").read_text()) == GENES
    values = np.load(cache / "ACH-3.npy")
    assert values.shape == (3, 2) and values.dtype == np.float16
    assert np.isfinite(values[[0, 2]]).all() and np.isnan(values[1]).all()
    report = json.loads((cache / "report.json").read_text())
    assert report["sample"] == 3 and report["labelled_lines_without_pie"] == ["ACH-9"]
    with pytest.raises(ValueError, match="gene axis"):
        gene_in_line.pie_change(config, ["ATM"], [])


def test_pie_change_writes_every_line_again_when_one_line_is_missing(tmp_path):
    config = pie_root(tmp_path)
    gene_in_line.pie_change(config, GENES, [])
    cache = tmp_path / "out" / "pie_change"
    first = np.load(cache / "ACH-1.npy")
    np.save(cache / "ACH-1.npy", np.zeros_like(first))
    gene_in_line.pie_change(config, GENES, [])  # every file exists: nothing is written
    assert not np.load(cache / "ACH-1.npy").any()
    (cache / "ACH-2.npy").unlink()
    gene_in_line.pie_change(config, GENES, [])  # one basis for all lines
    np.testing.assert_array_equal(np.load(cache / "ACH-1.npy"), first)
    assert (cache / "ACH-2.npy").is_file()


def test_pie_change_fits_its_components_on_the_training_lines_only(tmp_path):
    for name, value in (("plain", None), ("extreme", 1000.0)):
        gene_in_line.pie_change(pie_root(tmp_path / name, value), GENES, [])
    for model_id in ("ACH-1", "ACH-2"):
        plain, extreme = (
            np.load(tmp_path / name / "out" / "pie_change" / f"{model_id}.npy")
            for name in ("plain", "extreme")
        )
        np.testing.assert_array_equal(plain, extreme)


def test_pie_change_refuses_an_unfinished_pie_pass(tmp_path):
    config = pie_root(tmp_path)
    (tmp_path / "pie" / "change" / "C1ORF1.npy").unlink()
    with pytest.raises(FileNotFoundError, match="1 lost genes"):
        gene_in_line.pie_change(config, GENES, [])


def test_a_value_outside_the_float16_range_is_refused():
    assert gene_in_line.as_float16(np.array([1.0, np.nan]), "ACH-1").dtype == np.float16
    with pytest.raises(ValueError, match="ACH-1"):
        gene_in_line.as_float16(np.array([1.0e6]), "ACH-1")


def test_an_axis_gene_takes_the_first_var_row_of_its_upper_cased_symbol():
    import pandas as pd

    symbols = pd.Series(["ATM", "C1orf112", "ATM", "TP53"])
    rows = gene_in_line.var_rows(symbols, ["ATM", "BRCA1", "C1ORF112"])
    np.testing.assert_array_equal(rows, [0.0, np.nan, 1.0])


# The ladder's source genes in their own case; the axis holds upper-cased symbols, and
# KRAS is not a source gene.
SOURCE = ["ATM", "Brca1", "C1orf1", "TP53"]
AXIS = ["ATM", "BRCA1", "C1ORF1", "KRAS", "TP53"]
# ACH-1..3 train, ACH-4 validation (extreme ATM), ACH-5 test without a cell file
PSEUDOBULK = {
    "ACH-1": [1.0, 4.0, 0.5, 2.0],
    "ACH-2": [2.0, 5.0, 1.5, 3.0],
    "ACH-3": [3.0, 6.0, 2.5, 4.0],
    "ACH-4": [-100.0, 7.0, 0.1, 9.0],
}
LINES = ["ACH-1", "ACH-2", "ACH-3", "ACH-4", "ACH-5"]
# DepMap's bulk RNA: for the training lines, twice the pseudo-bulk plus 1 (TP53: one
# value); the validation line would break that fit; ACH-6 is a bulk-only line and
# ACH-5 (no cell file) has no bulk RNA
BULK = {
    "ACH-1": [3.0, 9.0, 2.0, 7.0],
    "ACH-2": [5.0, 11.0, 4.0, 7.0],
    "ACH-3": [7.0, 13.0, 6.0, 7.0],
    "ACH-4": [50.0, -3.0, 9.0, 1.0],
    "ACH-6": [3.0, 12.0, 0.0, 7.0],
}


def cell_world(path):
    """A ladder with cell files of four lines and a split of three training lines,
    one validation line and one test line."""
    import json

    cells = path / "ladder" / "cells"
    cells.mkdir(parents=True)
    (cells / "genes.json").write_text(json.dumps({"genes": SOURCE}))
    for k, (model_id, values) in enumerate(PSEUDOBULK.items()):
        np.savez(
            cells / f"{model_id}.npz",
            pseudobulk=np.array(values, np.float32),
            detected=np.array([0.1, 0.2, 0.3, 0.4], np.float32) + k,
            sd=np.array([1.0, 2.0, 3.0, 4.0], np.float32) * (k + 1),
            detected_expected=np.full(4, 0.5, np.float32),
            sd_expected=np.full(4, 0.5, np.float32),
        )
    split = {
        "train": ["ACH-1", "ACH-2", "ACH-3"],
        "val": ["ACH-4"],
        "test": ["ACH-5"],
    }
    (path / "split.json").write_text(json.dumps(split))
    bulk = pd.DataFrame.from_dict(
        BULK,
        orient="index",
        columns=[f"{g.upper()} ({k})" for k, g in enumerate(SOURCE)],
    )
    bulk.insert(0, "IsDefaultEntryForModel", "Yes")
    bulk.rename_axis("ModelID").reset_index().to_csv(path / "bulk.csv", index=False)
    return {
        "bulk_expression": str(path / "bulk.csv"),
        "seed": 0,
        "out": str(path / "out"),
        "ladder": str(path / "ladder"),
        "split": str(path / "split.json"),
    }


def cache_of(config, step, model_id):
    from pathlib import Path

    return np.load(Path(config["out"]) / step / f"{model_id}.npy").astype(np.float32)


def test_on_axis_matches_upper_cased_symbols_and_leaves_nan_rows():
    values = np.arange(8, dtype=np.float32).reshape(4, 2)
    out = gene_in_line.on_axis(values, ["Atm", "BRCA1", "ATM", "c1orf1"], AXIS)
    np.testing.assert_array_equal(out[[0, 1, 2]], [[0, 1], [2, 3], [6, 7]])
    assert np.isnan(out[[3, 4]]).all()


def test_wide_expression_holds_the_value_and_the_silenced_flag(tmp_path):
    config = cell_world(tmp_path)
    gene_in_line.wide_expression(config, AXIS, LINES)
    # the training 10th percentiles: ATM 1.2, BRCA1 4.2, C1ORF1 0.7, TP53 2.2
    expected = {
        "ACH-1": [[1.0, 1], [4.0, 1], [0.5, 1], [np.nan] * 2, [2.0, 1]],
        "ACH-2": [[2.0, 0], [5.0, 0], [1.5, 0], [np.nan] * 2, [3.0, 0]],
        # had the validation line entered the percentile, ATM's would be -69.7
        "ACH-4": [[-100.0, 1], [7.0, 0], [0.1, 1], [np.nan] * 2, [9.0, 0]],
    }
    for model_id, rows in expected.items():
        np.testing.assert_allclose(
            cache_of(config, "wide_expression", model_id), rows, rtol=1e-3
        )


def test_cell_spread_holds_the_detected_share_and_the_excess_sd(tmp_path):
    from pathlib import Path

    config = cell_world(tmp_path)
    gene_in_line.cell_spread(config, AXIS, LINES)
    cells = np.load(Path(config["ladder"]) / "cells" / "ACH-2.npz")
    values = cache_of(config, "cell_spread", "ACH-2")
    np.testing.assert_allclose(values[[0, 1, 2, 4], 0], cells["detected"], rtol=1e-3)
    np.testing.assert_allclose(
        values[[0, 1, 2, 4], 1], cells["sd"] - cells["sd_expected"], rtol=1e-3
    )
    assert np.isnan(values[3]).all()


def test_a_line_without_a_cell_file_gets_nan_rows(tmp_path):
    import json

    config = cell_world(tmp_path)
    for step in (gene_in_line.wide_expression, gene_in_line.cell_spread):
        step(config, AXIS, LINES)
    for step in ("wide_expression", "cell_spread"):
        values = cache_of(config, step, "ACH-5")
        assert values.shape == (len(AXIS), 2) and np.isnan(values).all()
        report = json.loads((tmp_path / "out" / step / "report.json").read_text())
        # no line of the bulk matrix lacks a cell file: none is mapped
        mapped = {"lines_from_bulk": 0, "bulk_map_lines": 3}
        assert report == {"lines": 5, "lines_with_source": 4, "genes_with_value": 4} | (
            mapped if step == "wide_expression" else {}
        )
        assert json.loads((tmp_path / "out" / step / "genes.json").read_text()) == AXIS


def buffer_world(path):
    """``cell_world`` with a linear-model config whose reference tables say: ATM
    has the paralogs BRCA1 (closest) and C1ORF1; ATM and TP53 share a complex."""
    import pandas as pd

    config = cell_world(path)
    reference = path / "reference"
    reference.mkdir()
    tables = {
        "paralogs.tsv.gz": {
            "gene": ["ATM", "ATM"],
            "paralog": ["BRCA1", "C1ORF1"],
            "identity": [60.0, 40.0],
        },
        "complexes.tsv": {"complex_id": [1, 1], "gene": ["ATM", "TP53"]},
        "hallmark.tsv": {"gene_set": [], "gene": []},
        "progeny.tsv": {"pathway": [], "gene": [], "weight": []},
        "drivers.tsv": {"model_id": ["ACH-4"], "KRAS": [1]},
        "msi.tsv": {"model_id": ["ACH-4"], "msi_score": [0.0]},
    }
    for name, table in tables.items():
        pd.DataFrame(table).to_csv(reference / name, sep="\t", index=False)
    (path / "linear_model.yaml").write_text(f"paths: {{reference: {reference}}}\n")
    return {**config, "linear_model": str(path / "linear_model.yaml")}


def test_the_buffer_caches_hold_the_partner_columns(tmp_path):
    config = buffer_world(tmp_path)
    for step in ("paralog_buffer", "complex_buffer", "partner_low"):
        gene_in_line.buffer_cache(config, AXIS, LINES, step)
    # ACH-1: BRCA1 4.0, C1ORF1 0.5, TP53 2.0, every one at or below its percentile
    np.testing.assert_allclose(
        cache_of(config, "paralog_buffer", "ACH-1")[0], [0.5, 4.5, 4.0], rtol=1e-3
    )
    np.testing.assert_allclose(cache_of(config, "complex_buffer", "ACH-1")[0], [2.0])
    np.testing.assert_allclose(cache_of(config, "partner_low", "ACH-1")[0], [1.0])
    # ACH-4 (validation): of BRCA1 7.0, C1ORF1 0.1 and TP53 9.0 only C1ORF1 is low
    np.testing.assert_allclose(
        cache_of(config, "partner_low", "ACH-4")[0], [1 / 3], rtol=1e-3
    )
    for step in ("paralog_buffer", "complex_buffer", "partner_low"):
        assert np.isnan(cache_of(config, step, "ACH-5")).all()


def test_a_gene_without_a_paralog_is_absent_from_the_paralog_cache_only(tmp_path):
    config = buffer_world(tmp_path)
    for step in ("paralog_buffer", "complex_buffer"):
        gene_in_line.buffer_cache(config, AXIS, LINES, step)
    tp53 = AXIS.index("TP53")
    assert np.isnan(cache_of(config, "paralog_buffer", "ACH-2")[tp53]).all()
    np.testing.assert_allclose(cache_of(config, "complex_buffer", "ACH-2")[tp53], [2.0])


LEADING = (
    "SequencingID,ModelID,ModelConditionID,IsDefaultEntryForModel,IsDefaultEntryForMC"
)


def depmap_world(path):
    """Mutation matrices of the DepMap layout (two sequencings of ACH-1, one the
    default; TP53 twice in the damaging matrix, the first column kept; a row-number
    column and a bare Ensembl ID, which have no symbol) and a copy-number matrix
    with the ModelID as its first column."""
    damaging = path / "damaging.csv"
    damaging.write_text(
        f",{LEADING},ATM (472),Brca1 (672),TP53 (7157),TP53 (999),ENSG00000100101\n"
        "0,CDS-1,ACH-1,MC-1,Yes,Yes,1,0,2,0,5\n"
        "1,CDS-2,ACH-1,MC-2,No,Yes,0,2,0,0,5\n"
        "2,CDS-3,ACH-2,MC-3,Yes,Yes,0,1,0,2,5\n"
    )
    hotspot = path / "hotspot.csv"
    hotspot.write_text(
        f"{LEADING},TP53 (7157)\n"
        "CDS-1,ACH-1,MC-1,Yes,Yes,1\n"
        "CDS-2,ACH-1,MC-2,No,Yes,0\n"
        "CDS-3,ACH-2,MC-3,Yes,Yes,0\n"
    )
    copy_number = path / "copy_number.csv"
    copy_number.write_text(
        ",ATM (472),TP53 (7157),ENSG00000100101\nACH-1,1.0,0.1,9\nACH-2,,0.7,9\n"
    )
    return {
        "out": str(path / "out"),
        "depmap": {
            "damaging": str(damaging),
            "hotspot": str(hotspot),
            "copy_number": str(copy_number),
        },
    }


DEPMAP_LINES = ["ACH-1", "ACH-2", "CVCL_0058"]


def test_the_mutation_matrix_keeps_the_default_entry_of_each_line(tmp_path):
    from pathlib import Path

    config = depmap_world(tmp_path)
    matrix = gene_in_line.read_mutation_matrix(Path(config["depmap"]["damaging"]))
    assert list(matrix.index) == ["ACH-1", "ACH-2"]
    assert list(matrix.columns) == ["ATM", "BRCA1", "TP53"]
    np.testing.assert_array_equal(matrix.loc["ACH-1"], [1, 0, 2])
    np.testing.assert_array_equal(matrix.loc["ACH-2"], [0, 1, 0])


def test_a_gene_outside_the_hotspot_matrix_has_hotspot_zero(tmp_path):
    config = depmap_world(tmp_path)
    gene_in_line.depmap_mutation(config, AXIS, DEPMAP_LINES)
    values = cache_of(config, "depmap_mutation", "ACH-1")
    np.testing.assert_array_equal(values[[0, 1, 4]], [[1, 0], [0, 0], [2, 1]])
    assert np.isnan(values[[2, 3]]).all()  # C1ORF1 and KRAS: in neither matrix


def test_copy_number_holds_the_value_and_the_deep_loss_flag(tmp_path):
    config = depmap_world(tmp_path)
    gene_in_line.depmap_copy_number(config, AXIS, DEPMAP_LINES)
    # 2 ** 0.1 - 1 = 0.07 is below 2 ** -0.8 = 0.57; 2 ** 0.7 - 1 = 0.62 is not
    np.testing.assert_allclose(
        cache_of(config, "depmap_copy_number", "ACH-1")[[0, 4]],
        [[1.0, 0.0], [0.1, 1.0]],
        rtol=1e-3,
    )
    values = cache_of(config, "depmap_copy_number", "ACH-2")
    assert np.isnan(values[0]).all()  # ATM: no value in the matrix
    np.testing.assert_allclose(values[4], [0.7, 0.0], rtol=1e-3)


def test_a_line_without_depmap_data_gets_nan_rows(tmp_path):
    import json

    config = depmap_world(tmp_path)
    gene_in_line.depmap_mutation(config, AXIS, DEPMAP_LINES)
    gene_in_line.depmap_copy_number(config, AXIS, DEPMAP_LINES)
    for step in ("depmap_mutation", "depmap_copy_number"):
        assert np.isnan(cache_of(config, step, "CVCL_0058")).all()
        report = json.loads((tmp_path / "out" / step / "report.json").read_text())
        assert report["lines"] == 3 and report["lines_with_source"] == 2


def test_a_bulk_only_line_gets_its_bulk_rna_mapped_onto_the_pseudo_bulk(tmp_path):
    import json

    config = cell_world(tmp_path)
    lines = [*LINES, "ACH-6"]
    gene_in_line.wide_expression(config, AXIS, lines)
    # the fit on the training lines is pseudo-bulk = (bulk - 1) / 2; a mapped value
    # below 0 is 0; TP53's bulk value is the same in every training line: no fit
    np.testing.assert_allclose(
        cache_of(config, "wide_expression", "ACH-6"),
        [[1.0, 1], [5.5, 0], [0.0, 1], [np.nan] * 2, [np.nan] * 2],
        rtol=1e-3,
    )
    # the lines with a cell file keep their values, and the percentile its lines
    np.testing.assert_allclose(
        cache_of(config, "wide_expression", "ACH-1")[0], [1.0, 1], rtol=1e-3
    )
    assert np.isnan(cache_of(config, "wide_expression", "ACH-5")).all()
    report = json.loads((tmp_path / "out/wide_expression/report.json").read_text())
    assert report == {"lines": 6, "lines_with_source": 5, "genes_with_value": 4,
                      "lines_from_bulk": 1, "bulk_map_lines": 3}  # fmt: skip
    gene_in_line.cell_spread(config, AXIS, lines)
    assert np.isnan(cache_of(config, "cell_spread", "ACH-6")).all()


def test_the_buffer_caches_read_a_bulk_only_lines_mapped_expression(tmp_path):
    config = buffer_world(tmp_path)
    gene_in_line.buffer_cache(config, AXIS, [*LINES, "ACH-6"], "paralog_buffer")
    # ATM's paralogs in ACH-6: BRCA1 5.5 (closest) and C1ORF1 0.0
    np.testing.assert_allclose(
        cache_of(config, "paralog_buffer", "ACH-6")[0], [0.0, 5.5, 5.5], rtol=1e-3
    )


def test_the_bulk_only_lines_are_the_split_files_labelled_ones():
    import json
    from pathlib import Path

    path = Path("configs/benchmarks/cell_line_sl_split.json")
    payload = json.loads(path.read_text())
    split = gene_in_line.split_of({"split": str(path)})
    labelled = {payload["bulk_labelled"][0], payload["bulk_unlabelled"][0],
                payload["train"][0], "ACH-none"}  # fmt: skip
    assert gene_in_line.bulk_only_lines(path, split, labelled) == sorted(
        [payload["bulk_labelled"][0], payload["bulk_unlabelled"][0]]
    )


def test_a_gene_that_one_training_line_lacks_keeps_its_percentile():
    pseudobulk = np.array([[1.0, np.nan], [2.0, 4.0], [3.0, 5.0], [9.0, 0.0]])
    low = gene_in_line.low_threshold(pseudobulk, np.array([True, True, True, False]))
    np.testing.assert_allclose(low, [1.2, 4.1])
    only_first = np.array([True, False, False, False])
    none = gene_in_line.low_threshold(pseudobulk[:, 1:], only_first)
    assert np.isnan(none).all()  # no training line measures the gene


def test_the_line_tables_hold_every_line_of_the_source_and_report_the_sl_lines(
    tmp_path,
):
    import json
    from pathlib import Path

    split_path = Path("configs/benchmarks/cell_line_sl_split.json")
    payload = json.loads(split_path.read_text())
    train, val, test = payload["train"][0], payload["val"][0], payload["test"][0]
    bulk = payload["bulk_unlabelled"][0]
    pd.DataFrame(
        {"model_id": [train, val, test, bulk, payload["train"][1]],
         "gene_a": "A", "gene_b": "B", "label": [1.0, 0.0, 1.0, 0.0, np.nan]}
    ).to_parquet(tmp_path / "labels.parquet")  # fmt: skip
    pd.DataFrame(
        {"ModelID": [train, val, bulk, "ACH-other"],
         "OncotreeLineage": ["Lung", "Skin", "Lung", None]}
    ).to_csv(tmp_path / "Model.csv", index=False)  # fmt: skip
    config = {
        "labels": str(tmp_path / "labels.parquet"),
        "split": str(split_path),
        "out": str(tmp_path / "out"),
        "model": str(tmp_path / "Model.csv"),
    }
    gene_in_line.line_lineage(config)
    out = tmp_path / "out" / "line_inputs"
    lineage = pd.read_parquet(out / "lineage.parquet")
    assert list(lineage.columns) == [
        "Lung",
        "Skin",
    ]  # a model without a lineage: no row
    assert lineage.loc[[train, val, bulk]].to_numpy().tolist() == [
        [1, 0],
        [0, 1],
        [1, 0],
    ]
    report = json.loads((out / "lineage.json").read_text())
    assert report["lines"] == 3 and report["columns"] == 2
    # the labelled lines of each side; a bulk-only line with a label is a training line
    assert report["sl_lines"] == {"train": 2, "val": 1, "test": 1}
    assert report["sl_lines_with_source"] == {"train": 2, "val": 1, "test": 0}


def context_world(tmp_path):
    """Tiny files in the forms of the context sources and a config that reads them:
    the SL split's first training, validation and test lines, each with a label."""
    import json
    from pathlib import Path

    split_path = Path("configs/benchmarks/cell_line_sl_split.json")
    payload = json.loads(split_path.read_text())
    train, val, test = payload["train"][0], payload["val"][0], payload["test"][0]
    pd.DataFrame(
        {"model_id": [train, val, test], "gene_a": "ATM", "gene_b": "TP53",
         "label": [1.0, 0.0, 1.0]}
    ).to_parquet(tmp_path / "labels.parquet")  # fmt: skip
    pd.DataFrame(
        {"ModelID": [train, val, test, "ACH-twin"],
         "CCLEName": ["A_LUNG", "B_SKIN", "C_LUNG", "D_LUNG"],
         "SangerModelID": ["SIDM1", "SIDM2", "SIDM9", "SIDM9"]}
    ).to_csv(tmp_path / "Model.csv", index=False)  # fmt: skip
    files = {
        "signatures": f",MSIScore,WGD\n{train},3.5,1.0\n{val},,0.0\n",
        "rppa": ",AKT,AKT_pS473\nA_LUNG, 0.5,-1.0\nUNKNOWN_LUNG, 9.0, 9.0\n",
        "metabolites": "CCLE_ID,DepMap_ID,lactate\nB_SKIN,ACH-wrong,6.0\n",
        "mirna": "#1.2\t\n2\t2\t\nName\tDescription\tA_LUNG\tC_LUNG\n"
        "n1\thsa-let-7a\t     3.00000\t     0.00000\n"
        "n2\thsa-let-7b\t     1.0\t     7.0\n",
        "histone": "CellLineName,BroadID,H3K4me1\n"
        f"A_LUNG,{train},0.25\nB_SKIN,{val},NA\n",
        # SIDM9 is the Sanger ID of two models: its row has no ModelID
        "proteins": "Project_Identifier\tP1;ATM_HUMAN\tP2;P53_HUMAN\tP9;OTHER_HUMAN\n"
        "SIDM1;a\t7.5\t\t1.0\nSIDM9;c\t2.0\t2.0\t2.0\n",
        "methylation": "locus_id\tCpG_sites_hg19\tavg_coverage\tA_LUNG\tB_SKIN\n"
        "ATM_11_100_1100\t11:5\t  9.00\t0.20000\t    NaN\n"
        "ATM_11_300_1300\t11:6\t  8.00\t0.60000\t     NA\n"
        "TP53_17_10_1010\t17:7\t  7.00\t    NaN\t0.50000\n",
    }
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    np.savez(
        tmp_path / "accessions.npz",
        symbols=np.array(["ATM", "TP53"]),
        accessions=np.array(["P1", "P2"]),
    )
    context = {name: str(tmp_path / name) for name in files}
    context["protein_accessions"] = str(tmp_path / "accessions.npz")
    config = {
        "labels": str(tmp_path / "labels.parquet"),
        "split": str(split_path),
        "out": str(tmp_path / "out"),
        "model": str(tmp_path / "Model.csv"),
        "context": context,
    }
    return config, (train, val, test)


def test_the_context_tables_are_keyed_by_model_id(tmp_path):
    config, (train, val, test) = context_world(tmp_path)
    tables = {
        name: read() for name, read in gene_in_line.context_tables(config).items()
    }
    assert set(tables) == {"dna_signatures", "rppa", "metabolites", "mirna", "histone"}
    assert list(tables["dna_signatures"].index) == [train, val]
    assert np.isnan(tables["dna_signatures"].loc[val, "MSIScore"])
    # a CCLE name is mapped through Model.csv; a name without a model is dropped
    assert tables["rppa"].to_dict("index") == {train: {"AKT": 0.5, "AKT_pS473": -1.0}}
    assert tables["metabolites"].to_dict("index") == {val: {"lactate": 6.0}}
    # miRNAs are rows in the file: lines x miRNA names here, log2(1 + count)
    assert list(tables["mirna"].index) == [train, test]
    assert tables["mirna"].loc[train].to_dict() == {
        "hsa-let-7a": 2.0,
        "hsa-let-7b": 1.0,
    }
    assert tables["mirna"].loc[test, "hsa-let-7b"] == 3.0
    assert tables["histone"].loc[train, "H3K4me1"] == 0.25
    assert np.isnan(tables["histone"].loc[val, "H3K4me1"])


def test_protein_and_methylation_caches_hold_one_value_for_each_gene(tmp_path):
    import json

    config, (train, val, test) = context_world(tmp_path)
    lines = [train, val, test]
    gene_in_line.protein_abundance(config, AXIS, lines)
    gene_in_line.promoter_methylation(config, AXIS, lines)
    atm, tp53 = AXIS.index("ATM"), AXIS.index("TP53")
    protein = cache_of(config, "protein_abundance", train)
    assert protein.shape == (len(AXIS), 1) and protein[atm, 0] == 7.5
    assert np.isnan(protein[tp53, 0])  # an empty field
    # the line whose Sanger ID two models share has no protein value
    assert np.isnan(cache_of(config, "protein_abundance", test)).all()
    report = json.loads(
        (tmp_path / "out" / "protein_abundance" / "report.json").read_text()
    )
    assert report["sl_lines_with_source"] == {"train": 1, "val": 0, "test": 0}
    # the mean of a gene's windows with a value
    methylation = cache_of(config, "promoter_methylation", train)
    np.testing.assert_allclose(methylation[atm, 0], 0.4, rtol=1e-3)
    assert np.isnan(methylation[tp53, 0])
    other = cache_of(config, "promoter_methylation", val)
    assert np.isnan(other[atm, 0]) and other[tp53, 0] == 0.5


def test_pseudo_cells_are_integer_draws_in_proportion_to_tpm():
    """SL protocol §28: a pseudo-cell of a bulk profile has ``depth`` counts, drawn
    with the gene probabilities of the profile's TPM."""
    tpm = np.array([0.0, 10.0, 30.0, 60.0])
    cells = gene_in_line.bulk_pseudo_cells(tpm, 200, 1000, np.random.default_rng(0))
    assert cells.shape == (200, 4) and np.issubdtype(cells.dtype, np.integer)
    assert (cells.sum(axis=1) == 1000).all() and not cells[:, 0].any()
    assert np.allclose(cells.mean(axis=0) / 1000, tpm / 100, atol=0.01)
    again = gene_in_line.bulk_pseudo_cells(tpm, 200, 1000, np.random.default_rng(0))
    assert (cells == again).all()
    for bad in (np.zeros(4), np.array([1.0, np.nan]), np.array([1.0, -1.0])):
        with pytest.raises(ValueError, match="TPM"):
            gene_in_line.bulk_pseudo_cells(bad, 2, 10, np.random.default_rng(0))


def test_the_check_of_the_two_inputs_finds_the_own_line():
    rng = np.random.default_rng(0)
    single_cell = rng.normal(size=(20, 64))
    # the same lines through another input: an offset, a scale and some noise
    bulk = 3.0 + 0.5 * single_cell + 0.1 * rng.normal(size=(20, 64))
    near = gene_in_line.bulk_tx1_check(bulk, single_cell)
    assert near["lines"] == 20 and near["own_line_is_nearest"] == 1.0
    assert near["own_line_correlation"] > 0.9
    assert abs(near["other_line_correlation"]) < 0.2
    far = gene_in_line.bulk_tx1_check(rng.normal(size=(20, 64)), single_cell)
    assert abs(far["own_line_correlation"]) < 0.2 and far["own_line_is_nearest"] < 0.5


def test_a_depmap_gene_column_maps_to_a_source_row_by_symbol_or_ensembl_id():
    symbols = pd.Series(["Tspan6", "DPM1", "LINC1", "TSPAN6"])
    ensembl = pd.Series(["ENSG01", "ENSG02", "ENSG03", "ENSG04"])
    columns = ["TSPAN6 (7105)", "ENSG03", "ENSG02_PAR_Y", "NOGENE (1)", "DPM1 (8813)"]
    at = gene_in_line.source_rows(columns, symbols, ensembl)
    # the first row of a symbol; an Ensembl column by its ID; a PAR copy has no row
    assert at[[0, 1, 4]].tolist() == [0.0, 2.0, 1.0] and np.isnan(at[[2, 3]]).all()
