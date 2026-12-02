"""The SLIdR port: R's Irwin-Hall CDF, and a planted SL pair on a synthetic world."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.experiments.sl.slidr import (
    UNTESTED,
    irwin_hall_cdf,
    lineage_scores,
    load_config,
    pair_pvalues,
    run,
)


def test_irwin_hall_cdf_matches_the_closed_form_for_one_and_two_uniforms():
    x = np.array([0.0, 0.3, 0.9, 1.0])
    assert irwin_hall_cdf(x, 1) == pytest.approx(x)
    x = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    two = np.where(x <= 1, x**2 / 2, 1 - (2 - x) ** 2 / 2)
    assert irwin_hall_cdf(x, 2) == pytest.approx(two)
    # above 20 lines R switches to N(n/2, n/12): the median stays at 0.5
    assert irwin_hall_cdf(np.array([15.0]), 30) == pytest.approx([0.5])


def depmap(frame: pd.DataFrame, omics: bool) -> pd.DataFrame:
    """A DepMap file layout: ``SYMBOL (Entrez)`` columns; omics tables with a
    ModelID column and default entries."""
    out = frame.rename(columns={g: f"{g} ({i})" for i, g in enumerate(frame.columns)})
    if not omics:
        return out
    return out.rename_axis("ModelID").reset_index().assign(IsDefaultEntryForModel="Yes")


def world(tmp_path, own_line: str) -> pd.DataFrame:
    """The scores of a run on a synthetic world with ``own_line`` as that config
    value. E0 has no measured GeneEffect and no mutation call."""
    rng = np.random.default_rng(0)
    fit = [f"F{i}" for i in range(40)]
    lines = fit + ["V0", "E0", "B0", "B1"]
    genes = ["DRV", "SLP"] + [f"G{i}" for i in range(30)]
    effect = pd.DataFrame(
        rng.normal(size=(len(lines), len(genes))), index=lines, columns=genes
    )
    mutated = pd.DataFrame(0, index=effect.index, columns=["DRV", "G0", "G1"])
    mutated.loc[fit[:10], "DRV"] = 1
    mutated.loc[fit[10:], "G0"] = 1  # every line has an alteration
    effect.loc[fit[:10], "SLP"] -= 4  # SLP is lethal only where DRV is mutated
    # G1 is never altered, G2 lost (0 copies) in one line only: neither is a driver
    copy_number = pd.DataFrame(1.0, index=effect.index, columns=genes)
    copy_number.loc["F0", "G2"] = 0.0
    depmap(effect.drop(index="E0"), False).to_csv(tmp_path / "ge.csv", index=True)
    depmap(mutated.drop(index="E0"), True).to_csv(tmp_path / "mut.csv", index=False)
    # stage one's prediction of E0: SLP lethal; the cache: DRV silenced in E0
    effect.loc[["E0", "V0"]].assign(SLP=-9.0).to_parquet(tmp_path / "predicted.parquet")
    (tmp_path / "wide").mkdir()
    (tmp_path / "wide" / "genes.json").write_text(json.dumps(["DRV", "G0", "G9"]))
    flags = np.array([[0.2, 1.0], [3.0, 0.0], [np.nan, np.nan]], np.float16)
    np.save(tmp_path / "wide" / "E0.npy", flags)
    # DepMap's copy number: lines in the index, and columns with an Ensembl ID only
    depmap(copy_number, False).assign(ENSG00000100101=1.0).to_csv(tmp_path / "cn.csv")
    pairs = [("DRV", "SLP"), ("SLP", "DRV"), ("DRV", "G5"), ("G0", "G5"), ("G1", "G2")]
    pd.DataFrame(
        [{"model_id": m, "gene_a": a, "gene_b": b, "label": 1}
         for m in ("V0", "E0", "B0", "N0", "F0") for a, b in pairs]
    ).to_parquet(tmp_path / "labels.parquet")  # fmt: skip
    # lineage A: the 40 fitted lines, V0 and E0; lineage B: B0 and one fitted line;
    # N0 has no lineage
    split = {"train": fit[:30] + ["B1"], "bulk_labelled": fit[30:], "val": ["V0"],
             "test": ["E0", "B0", "N0"]}  # fmt: skip
    (tmp_path / "split.json").write_text(json.dumps(split))
    pd.DataFrame(
        {"model_id": ["V0", "E0", "B0", "N0"], "lineage": ["A", "A", "B", None]}
    ).to_csv(tmp_path / "split.csv", index=False)
    pd.DataFrame(
        {"ModelID": fit + ["B1"], "OncotreeLineage": ["A"] * 40 + ["B"]}
    ).to_csv(tmp_path / "Model.csv", index=False)
    (tmp_path / "config.yaml").write_text(
        f"kind: sl_slidr\nlabels: {tmp_path}/labels.parquet\n"
        f"split: {tmp_path}/split.json\nmodel: {tmp_path}/Model.csv\n"
        f"gene_effect: {tmp_path}/ge.csv\n"
        f"mutations: [{tmp_path}/mut.csv]\ncopy_number: {tmp_path}/cn.csv\n"
        f"output_root: {tmp_path}\ntask: slidr\nmin_lines: 5\nmin_mutated: 2\n"
        f"wt_pvalue: 0.1\nown_line: {own_line}\n"
    )
    return run(load_config(tmp_path / "config.yaml"), "r0")


def test_a_planted_pair_gets_the_best_score_and_untestable_pairs_tie(tmp_path):
    out = world(tmp_path, "null")
    table = pd.read_parquet(out / "scores.parquet")
    scores = table[table["model_id"] == "E0"].set_index(["gene_a", "gene_b"])
    # both orientations of the planted pair read DRV as the driver
    assert scores.loc[("DRV", "SLP"), "score"] == scores.loc[("SLP", "DRV"), "score"]
    assert scores.loc[("DRV", "SLP"), "score"] > 3 * scores.loc[("DRV", "G5"), "score"]
    assert scores["covered"].tolist() == [True, True, True, True, False]
    assert scores.loc[("G1", "G2"), "score"] == pytest.approx(UNTESTED)
    # lineage B has one fitted line, fewer than min_lines, and N0 has no lineage:
    # nothing is tested there
    assert not table.loc[table["model_id"].isin(["B0", "N0"]), "covered"].any()
    # the training line F0 is scored too, in sample
    assert len(table) == 25 and table["model_id"].eq("F0").sum() == 5
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["lineages"]["A"]["fit_lines"] == 40
    assert metrics["lineages"]["B"]["tests"] == 0


def test_a_held_out_line_joins_its_lineage_with_predicted_data(tmp_path):
    own = f"{{predicted_gene_effect: {tmp_path}/predicted.parquet, "
    out = world(tmp_path, own + f"silenced: {tmp_path}/wide}}")
    tests = pd.read_parquet(out / "tests.parquet")
    planted = tests[(tests["driver"] == "DRV") & (tests["partner"] == "SLP")]
    lines = planted.set_index(planted["model_id"].fillna("lineage"))["mutated_lines"]
    # E0 has no measured data: its predicted GeneEffect and its silenced DRV make it
    # the 11th line with DRV altered. V0 has measured data and no alteration, so it
    # drops out of its own test as R drops a line without alterations.
    assert lines.to_dict() == {"lineage": 10, "E0": 11, "V0": 10}
    table = pd.read_parquet(out / "scores.parquet")
    score = table[table["gene_a"].eq("DRV") & table["gene_b"].eq("SLP")].set_index(
        "model_id"
    )["score"]
    # the measured GeneEffect of V0 is read, not its predicted row (SLP = -9)
    assert score["V0"] == pytest.approx(score["F0"])
    assert score["E0"] > score["V0"]
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["lineages"]["A"]["own_line_tests"] == 2


def test_the_own_line_config_is_the_published_form_with_one_change():
    published = load_config(Path("configs/sl/slidr.yaml"))
    own = load_config(Path("configs/sl/slidr_own_line.yaml"))
    assert published["own_line"] is None and own["own_line"] is not None
    assert published | {"own_line": own["own_line"]} == own


def test_a_gene_missing_in_every_line_ranks_last_as_in_r():
    rng = np.random.default_rng(0)
    lines = [f"L{i}" for i in range(12)]
    viability = pd.DataFrame(
        rng.normal(size=(12, 20)), index=lines, columns=[f"G{i}" for i in range(20)]
    )
    viability.iloc[0, 3] = np.nan  # one missing value: the gene's mean fills it
    altered = pd.DataFrame({"G0": [True] * 5 + [False] * 7}, index=lines)
    pairs = pd.DataFrame({"driver": "G0", "partner": [f"G{i}" for i in range(1, 19)]})
    missing = pair_pvalues(viability.assign(G19=np.nan), altered, pairs)
    largest = pair_pvalues(viability.assign(G19=100.0), altered, pairs)
    pd.testing.assert_frame_equal(missing, largest)
    assert (missing["wt_pvalue"] > 0).all()


def test_the_queried_pairs_do_not_change_the_p_values_of_a_pair():
    rng = np.random.default_rng(0)
    lines = [f"L{i}" for i in range(12)]
    genes = ["DRV", "SLP", "G7", "G8"]
    effect = pd.DataFrame(rng.normal(size=(12, 4)), index=lines, columns=genes)
    # L0-L3 carry DRV, L4-L5 only G7: with the queried genes as the drivers, L4 and L5
    # dropped out unless a G7 pair was queried
    mutated = pd.DataFrame(0, index=lines, columns=genes)
    mutated.loc[lines[:4], "DRV"] = 1
    mutated.loc[lines[4:6], "G7"] = 1
    copy_number = pd.DataFrame(1.0, index=lines, columns=genes)
    config = {"min_lines": 5, "min_mutated": 2, "wt_pvalue": 0.1}
    pair = pd.DataFrame({"gene_a": ["DRV"], "gene_b": ["SLP"]})
    both = pd.DataFrame({"gene_a": ["DRV", "G7"], "gene_b": ["SLP", "G8"]})

    def planted(pairs):
        tests, _ = lineage_scores(pairs, lines, effect, [mutated], copy_number, config)
        drv = tests[tests["driver"].eq("DRV") & tests["partner"].eq("SLP")]
        return drv.reset_index(drop=True)

    pd.testing.assert_frame_equal(planted(pair), planted(both))
