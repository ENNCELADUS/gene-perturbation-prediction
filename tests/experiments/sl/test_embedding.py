"""The gene-knowledge, cell-set model's experiment on a synthetic world: GeneEffect is
gene vector times basal state, a pair is SL where both genes are dependencies in the
line; stage one lowers the loss on the SL training lines, stage two ranks held-out
lines' pairs above random, and the inputs' readers fail closed."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.experiments.sl import embedding
from src.experiments.sl.benchmark_baselines import HEADLINE, sl_metrics
from src.experiments.sl.conditional import training_rows

CONFIG = {
    "seed": 0,
    "top_k": 20,
    "model": {"hidden": 16, "head_hidden": 16, "head": "full", "fusion": "hadamard",
              "mean_token_fusion": None, "state_norm": False,
              "cell_token_zero_start": True, "pair_features": None,
              "input_norm": False, "gene_context_inputs": {},
              "context_inputs": {}, "knowledge_context": None},
    "cells": {"per_step": 6, "dropout": 0.2},
    "stage_one": {"max_epochs": 12, "patience": 3, "learning_rate": 1.0e-2,
                  "weight_decay": 0.0, "clip_norm": None, "warmup_steps": 0,
                  "basal_weight_decay": None, "basal_part": None, "lines_per_step": 16,
                  "genes_per_step": 30},
    "stage_two": {"max_epochs": 6, "patience": 3, "steps_per_epoch": 30,
                  "lines_per_step": 4, "rows_per_line": 64, "learning_rate": 1.0e-2,
                  "backbone_learning_rate": 1.0e-3, "weight_decay": 0.0,
                  "clip_norm": None, "ema_decay": None, "cross_line": None,
                  "geneeffect_weights": [1.0]},
    "eval": {"rows_per_chunk": 64, "genes_per_chunk": 16, "other_lines": 1},
    "line_term": None,
}  # fmt: skip
SIDES = {"train": 8, "val": 4, "test": 4}
LINE_CONFIG = CONFIG | {
    "line_term": {"reference_lines": 3, "max_epochs": 4, "patience": 2,
                  "learning_rate": 1.0e-2, "own_expression": True, "gene_in_line": {},
                  "joint": False, "input": "model", "cross_line": None,
                  "pair_in_line": False}
}  # fmt: skip

CROSS_CONFIG = LINE_CONFIG | {
    "line_term": LINE_CONFIG["line_term"]
    | {"cross_line": {"weight": 0.5, "examples_per_step": 32}}
}

JOINT_CONFIG = CROSS_CONFIG | {"line_term": CROSS_CONFIG["line_term"] | {"joint": True}}


def world(seed: int = 0) -> tuple[embedding.Data, np.ndarray, np.ndarray]:
    """40 fit lines with cells, 40 bulk-only fit lines and 16 SL lines; 30 genes.
    GeneEffect is ``z`` plus a gene offset that is the same in every line; the SL
    labels read ``z``. Returns the data, the true GeneEffect and the offset."""
    rng = np.random.default_rng(seed)
    genes = [f"G{i}" for i in range(30)]
    sl = [f"{side}{i}" for side, n in SIDES.items() for i in range(n)]
    with_cells = [f"C{i}" for i in range(40)] + sl
    lines = with_cells + [f"B{i}" for i in range(40)]
    state = rng.normal(size=(len(lines), 2))
    gene = rng.normal(size=(len(genes), 2))
    z = state @ gene.T
    expression = state @ rng.normal(size=(2, 6)) + 0.1 * rng.normal(size=(96, 6))
    to_cell = rng.normal(size=(2, 8))
    counts = np.array([rng.integers(5, 13) for _ in with_cells] + [0] * 40)
    cells = np.concatenate(
        [state[i] @ to_cell + 0.3 * rng.normal(size=(n, 8))
         for i, n in enumerate(counts) if n]
    )  # fmt: skip
    measured = np.full(z.shape, np.nan)
    labelled = [i for i, m in enumerate(lines) if not m.startswith(("val", "test"))]
    measured[labelled] = z[labelled] + 0.1 * rng.normal(size=(len(labelled), 30))
    records = []
    for name in sl:
        line = lines.index(name)
        a, b = rng.integers(0, 30, size=(2, 150))
        keep = a != b
        total = z[line, a[keep]] + z[line, b[keep]]
        records.append(
            pd.DataFrame(
                {"split": name.rstrip("0123456789"), "design": "combinatorial",
                 "condition": HEADLINE, "study_id": "S", "list_id": f"S:{name}",
                 "model_id": name, "gene_a": [genes[i] for i in a[keep]],
                 "gene_b": [genes[i] for i in b[keep]],
                 "label": (total < np.quantile(total, 0.2)).astype(int),
                 "line": line, "a": a[keep], "b": b[keep]}
            )
        )  # fmt: skip
    present = np.ones(30, dtype=bool)
    present[7] = False
    knowledge = gene @ rng.normal(size=(2, 5)) * present[:, None]
    offset = 3 * rng.normal(size=30)  # drawn last: the earlier draws do not change
    measured += offset
    fit = [i for i, m in enumerate(lines) if m[0] in "CB"]
    # the SL lines' one gene-in-line source: z itself and a presence flag
    sl_at = [lines.index(m) for m in sl]
    own = np.concatenate([z[sl_at][:, :, None], np.ones((16, 30, 1))], axis=2)
    own = np.concatenate([own, np.zeros((16, 1, 2))], axis=1)
    in_line_at = torch.full((len(lines),), -1)
    in_line_at[sl_at] = torch.arange(16)
    centre, scale = embedding.target_scale(pd.DataFrame(measured[fit]))
    data = embedding.Data(
        genes=genes,
        lines=lines,
        expression=torch.tensor(expression, dtype=torch.float32),
        cells=torch.tensor(cells, dtype=torch.float16),
        offsets=torch.tensor(np.concatenate([[0], np.cumsum(counts)])),
        targets=torch.tensor((measured - centre) / scale, dtype=torch.float32),
        fit=torch.tensor(fit),
        stop=torch.tensor([i for i, m in enumerate(lines) if m.startswith("train")]),
        rows=pd.concat(records, ignore_index=True),
        sources={"knowledge": (torch.tensor(knowledge, dtype=torch.float32),
                               torch.tensor(present))},
        m_g=measured[fit].mean(axis=0),
        centre=centre,
        scale=scale,
        in_line={"own": torch.tensor(own, dtype=torch.float16)},
        in_line_at=in_line_at,
    )  # fmt: skip
    return data, z + offset, offset


def test_the_target_is_geneeffect_itself_on_one_scale():
    frame = pd.DataFrame(
        {"A": [0.0, -2.0], "B": [1.0, 1.0], "C": [np.nan, 3.0]}, index=["L1", "L2"]
    )
    centre, scale = embedding.target_scale(frame)
    assert np.isclose(centre, 0.6) and np.isclose(scale, 2.64**0.5)


def test_the_model_learns_geneeffect_and_ranks_held_out_pairs():
    data, effect, offset = world()
    torch.manual_seed(0)
    model = embedding.build_model(CONFIG, data)
    result = embedding.train(model, data, CONFIG)
    history = result["stage_one"]
    assert history[0]["epoch"] == 0 and history[0]["train_loss"] is None
    assert min(r["stop_loss"] for r in history) < 0.5 * history[0]["stop_loss"]
    # the kept checkpoint is a trained one, so the frozen head reads embeddings (on an
    # untrained model it reads a constant, and its recall is about 0.1); the gene
    # offset makes the untrained model's loss high
    assert min(history, key=lambda r: r["stop_loss"])["epoch"] >= 1
    assert result["phases"][0]["val_auprc_corrected"] > 0.2
    phases = result["phases"]
    assert [p["phase"] for p in phases] == ["frozen", "trained further"]
    assert result["chosen"] == embedding.choose_phase(phases)
    assert np.isfinite(result["scores"]).all()
    assert result["line_term"] is None
    # the controls: with the fit lines' mean input a pair has one score in every line
    controls = result["controls"]
    assert set(controls) == {"mean_input", "other_line", "no_cells"}
    assert all(np.isfinite(c).all() for c in controls.values())
    pair = ["design", "gene_a", "gene_b"]
    spread = {
        name: data.rows.assign(score=score).groupby(pair)["score"].agg(np.ptp).max()
        for name, score in {**controls, "own": result["scores"]}.items()
    }
    assert spread["mean_input"] < 1e-4 < spread["own"]
    assert not np.allclose(controls["other_line"], result["scores"])
    # the second test set: the test lines without measured GeneEffect
    measured = [m for m in data.lines if m not in ("test0", "test1")]
    metrics = sl_metrics(data.rows, result["scores"], 20, measured)
    assert {s: metrics[s]["lines"] for s in SIDES} == SIDES
    assert metrics["test_without_geneeffect"]["lines"] == 2
    assert "test_without_geneeffect" not in sl_metrics(data.rows, result["scores"], 20)
    # a random score has a recall in the top 10% near 0.1 and an AUROC near 0.5
    assert metrics["val"]["recall_top10"] > 0.3
    assert metrics["test"]["recall_top10"] > 0.3 and metrics["test"]["auroc"] > 0.7
    # the held-out lines' GeneEffect, never a target, is predicted from their inputs
    held = [m for m in data.lines if m.startswith(("val", "test"))]
    table = embedding.geneeffect_table(model, data, held, CONFIG)
    truth = effect[[data.lines.index(m) for m in held]]
    assert np.corrcoef(table.to_numpy().ravel(), truth.ravel())[0, 1] > 0.9
    # the model holds the gene mean: the offset that is the same in every line
    assert np.corrcoef(table.to_numpy().mean(axis=0), offset)[0, 1] > 0.9
    # and the line-specific part: each gene centred over the held-out lines
    centred = table.to_numpy() - table.to_numpy().mean(axis=0)
    assert (
        np.corrcoef(centred.ravel(), (truth - truth.mean(axis=0)).ravel())[0, 1] > 0.5
    )
    report_metrics = {
        "run_id": "synthetic", "sl": metrics, "phases": phases,
        "chosen_phase": result["chosen"], "stage_one_history": history,
        "stage_one": {s: {"lines": n, "line_spearman": 0.1} for s, n in SIDES.items()},
        "stage_one_base": {s: {"lines": n} for s, n in SIDES.items()},
        "counts": {"fit_lines": 80, "fit_lines_with_cells": 40, "stop_lines": 8,
                   "sl_lines_left_out": 8, "patient_mates_left_out": 0, "cells": 1,
                   "genes": 30, "gene_source_coverage": {"knowledge": 29},
                   "training_rows": 1, "bulk_training_lines": 0,
                   "held_rows_seen_only_in_bulk_training_lines": {"val": 0, "test": 0}},
        "sl_line_term": None, "line_term": None,
        "stage_one_no_context": None, "knowledge_history": None,
        "basal_history": None,
        "stage_one_by_input": None, "alignment": None,
        "line_dependence": {s: {"lines": 4, "spearman": 0.9, "equal_lines": 0}
                            for s in ("val", "test")},
    }  # fmt: skip
    report = embedding.results_markdown(report_metrics)
    assert "**Table 1.**" in report and "trained further" in report
    assert "Table 6" not in report and "context token" not in report
    with_knowledge = embedding.results_markdown(
        report_metrics | {"stage_one_no_context": report_metrics["stage_one"],
                          "knowledge_history": history}
    )  # fmt: skip
    assert "**Table 6.**" in with_knowledge
    assert "| The model without its context token |" in with_knowledge
    assert "Test, lines without GeneEffect" in report
    assert "No line term" in report
    with_line_term = embedding.results_markdown(
        report_metrics
        | {"sl_line_term": {n: metrics for n in ("mean_input", "line_term",
                                                 "line_term_other_line")},
           "line_term": {"val_auprc_corrected": 0.3, "history": phases[0]["history"]}}
    )  # fmt: skip
    assert "The model with the line term" in with_line_term
    assert "| line term |" in with_line_term


INPUT_CONFIG = CONFIG | {
    "model": CONFIG["model"]
    | {"head": "factorization",
       "gene_context_inputs": {"expression": {"cache": None, "merge": "add"}},
       "context_inputs": {"state": {"table": "-", "components": None, "merge": "film"}}}
}  # fmt: skip


def test_the_model_trains_with_a_context_input_and_a_gene_context_input():
    data, *_ = world()
    generator = torch.Generator().manual_seed(1)
    lines, genes = len(data.lines), len(data.genes)
    table = torch.zeros(lines, genes + 1, 2)
    table[:, :-1, 0] = torch.randn(lines, genes, generator=generator)
    table[:, :-1, 1] = 1.0
    state = torch.cat(
        [torch.randn(lines, 3, generator=generator), torch.ones(lines, 1)], 1
    )
    data = dataclasses.replace(
        data,
        gene_context_inputs={"expression": table.to(torch.float16)},
        context_inputs={"state": state},
    )
    torch.manual_seed(0)
    model = embedding.build_model(INPUT_CONFIG, data)
    assert model.head_form == "factorization"
    assert model.gene_merge == {"expression": "add"}
    assert model.context_merge == {"state": "film"}
    result = embedding.train(model, data, INPUT_CONFIG)
    assert np.isfinite(result["scores"]).all()
    # both inputs trained (stage one reads them)
    assert model.gene_input["expression"].weight.abs().sum() > 0
    assert model.line_token["state"][-1].weight.abs().sum() > 0
    # the mean input holds no line and no gene-level context input: one score for a pair
    controls = result["controls"]
    pair = ["design", "gene_a", "gene_b"]
    spread = data.rows.assign(score=controls["mean_input"]).groupby(pair)["score"]
    assert spread.agg(np.ptp).max() < 1e-4
    assert not np.allclose(controls["other_line"], result["scores"])
    held = [m for m in data.lines if m.startswith("val")]
    assert np.isfinite(embedding.geneeffect_table(model, data, held, INPUT_CONFIG)).all(
        axis=None
    )


def test_a_context_input_is_scaled_and_reduced_on_the_fit_lines(tmp_path: Path):
    frame = pd.DataFrame(
        {"value": [0.0, 2.0, 4.0, 10.0, 6.0], "flag": [0.0, 1.0, 0.0, 1.0, 1.0],
         "constant": [5.0, 5.0, 5.0, 9.0, 9.0],
         "holes": [1.0, np.nan, 3.0, np.nan, 5.0]},
        index=["L1", "L2", "L3", "L4", "L5"],
    )  # fmt: skip
    path = tmp_path / "input.parquet"
    frame.to_parquet(path)
    fit, lines = ["L1", "L2", "L3", "LX"], ["L4", "L1", "L9"]
    got = embedding.read_context_input(path, lines, fit, None)
    # value, flag, holes, the presence flag: `constant` is constant in the fit lines
    assert got.shape == (3, 4) and got.dtype == np.float32
    sd = np.std([0.0, 2.0, 4.0])
    assert np.allclose(got[0], [(10 - 2) / sd, 1.0, 0.0, 1.0])  # a hole is the fit mean
    assert np.allclose(got[1], [(0 - 2) / sd, 0.0, -1.0, 1.0])  # a flag is not scaled
    assert np.all(got[2] == 0)  # a line outside the table
    reduced = embedding.read_context_input(path, fit[:3], fit, 2)
    assert reduced.shape == (3, 3)
    assert np.allclose(reduced[:, :2].std(axis=0), 1.0)
    with pytest.raises(ValueError, match="components"):
        embedding.read_context_input(path, lines, fit, 4)
    with pytest.raises(ValueError, match="fit lines"):
        embedding.read_context_input(path, lines, ["L1", "LX"], None)


def test_the_config_names_a_known_head_and_known_merge_layers(tmp_path: Path):
    base = embedding.read_yaml(Path("configs/sl/embedding_direct_bulk_lines.yaml"))

    def load(**model) -> dict:
        path = tmp_path / "config.yaml"
        path.write_text(json.dumps(base | {"model": base["model"] | model}))
        return embedding.load_config(path)

    text = {"table": "t.parquet", "components": 64, "merge": "film"}
    loaded = load(head="set", context_inputs={"context_text": text})
    assert loaded["model"]["head"] == "set"
    with pytest.raises(ValueError, match="model.head"):
        load(head="deep")
    with pytest.raises(ValueError, match="merge"):
        load(context_inputs={"context_text": text | {"merge": "concat"}})
    with pytest.raises(ValueError, match="merge"):
        load(gene_context_inputs={"depmap_mutation": {"cache": "c", "merge": "token"}})
    with pytest.raises(ValueError, match="input_norm"):
        load(input_norm=None)
    path = tmp_path / "clip.yaml"
    for limit in (0.0, True, "1.0", float("inf"), float("nan")):
        path.write_text(json.dumps(base | {"stage_two": base["stage_two"]
                                           | {"clip_norm": limit}}))  # fmt: skip
        with pytest.raises(ValueError, match="stage_two.clip_norm"):
            embedding.load_config(path)
    with pytest.raises(ValueError, match="expression"):
        load(gene_context_inputs={"expression": {"cache": "c", "merge": "add"}})
    with pytest.raises(ValueError, match="missing"):
        load(gene_context_inputs={"depmap_mutation": {"cache": "c"}})


def test_line_term_is_a_deviation_from_the_training_lines():
    data, *_ = world()
    torch.manual_seed(0)
    model = embedding.build_model(LINE_CONFIG, data)
    pairs = embedding.pair_rows(data, LINE_CONFIG)
    every = np.arange(len(data.rows))
    torch.nn.init.normal_(model.mean_token[-1].weight, std=0.5)
    model_scores = embedding.pair_scores(model, data, pairs, every, LINE_CONFIG)
    controls = embedding.basal_input_controls(model, data, pairs, LINE_CONFIG)
    assert not np.allclose(
        model_scores, controls["mean_input"]
    )  # the model reads the line
    # an untrained line head gives 0: the score is the model's own score in the line
    start = embedding.line_term_scores(model, data, pairs, every, LINE_CONFIG)
    assert np.allclose(start, model_scores, atol=1e-5)
    # read in another line, the model's score is the other-line control
    other = embedding.other_lines(data, LINE_CONFIG)[0]
    moved = embedding.line_term_scores(
        model, data, pairs, every, LINE_CONFIG, other.__getitem__
    )
    assert np.allclose(moved, controls["other_line"], atol=1e-5)
    torch.nn.init.normal_(model.line_head[-1].weight, std=0.5)
    own = embedding.line_term_scores(model, data, pairs, every, LINE_CONFIG)
    assert np.isfinite(own).all() and not np.allclose(own, model_scores)
    # a line head whose input is the same in every line gives no deviation
    data.expression[:] = data.expression[0]
    data.offsets[:] = 0  # no line has a cell
    data.in_line["own"][:] = data.in_line["own"][0]
    same = embedding.line_term_scores(model, data, pairs, every, LINE_CONFIG)
    base = embedding.pair_scores(model, data, pairs, every, LINE_CONFIG)
    assert np.allclose(same, base, atol=1e-4)


def test_line_term_scores_follow_the_definition_row_by_row():
    data, *_ = world()
    data.rows.loc[[0, 1], "a"] = -1  # anchors without a gene vector
    torch.manual_seed(0)
    model = embedding.build_model(LINE_CONFIG, data)
    torch.nn.init.normal_(model.mean_token[-1].weight, std=0.5)
    torch.nn.init.normal_(model.line_head[-1].weight, std=0.5)
    pairs = embedding.pair_rows(data, LINE_CONFIG)
    rows = np.array([0, 1, 5, 400, len(data.rows) - 1])
    got = embedding.line_term_scores(model, data, pairs, rows, LINE_CONFIG)
    other = embedding.other_lines(data, LINE_CONFIG)[0]
    got_other = embedding.line_term_scores(
        model, data, pairs, rows, LINE_CONFIG, other.__getitem__
    )
    assert np.isfinite(got).all() and np.isfinite(got_other).all()
    with torch.no_grad():
        u = model.gene_vectors()

        def features(line: int, gene: int) -> dict[str, torch.Tensor]:
            at = int(data.in_line_at[line])
            return {  # gene -1 reads zeros
                n: (torch.zeros(t.shape[2]) if gene < 0 else t[at, gene].float())[None]
                for n, t in data.in_line.items()
            }

        def deviation(line: int, a: int, b: int, c: torch.Tensor) -> torch.Tensor:
            tokens = embedding.one_line(model, data, line, None, None)
            return model.line_term(
                u[[a]], u[[b]], c, features(line, a), features(line, b),
                torch.zeros(1, 0), tokens,
            )[0]  # fmt: skip

        def score(line: int, a: int, b: int, c: torch.Tensor) -> torch.Tensor:
            tokens = embedding.one_line(model, data, line, None, None)
            return model.pair(u[[a]], u[[b]], c, tokens)[0]

        for k, i in enumerate(rows):
            a, b, c = int(pairs.a[i]), int(pairs.b[i]), pairs.combinatorial[[i]]
            reference = torch.stack(
                [deviation(r, a, b, c) for r in sorted(pairs.draws)]
            ).mean()
            for line, value in ((int(pairs.line[i]), got[k]),
                                (other[int(pairs.line[i])], got_other[k])):  # fmt: skip
                want = score(line, a, b, c) + deviation(line, a, b, c) - reference
                assert abs(value - float(want)) < 1e-5


def test_the_line_term_trains_alone_and_train_reports_it():
    data, *_ = world()
    torch.manual_seed(0)
    model = embedding.build_model(LINE_CONFIG, data)
    result = embedding.train(model, data, LINE_CONFIG)
    line = result["line_term"]
    assert set(line) == {"val_auprc_corrected", "history", "scores", "other_line"}
    assert np.isfinite(line["scores"]).all()
    assert not np.allclose(line["scores"], line["other_line"])
    assert not np.allclose(line["scores"], result["scores"])
    assert not np.allclose(line["scores"], result["controls"]["mean_input"])
    before = copy.deepcopy(model.state_dict())
    state, _, history = embedding.fit_line_term(
        model, data, embedding.pair_rows(data, LINE_CONFIG), LINE_CONFIG,
        torch.Generator().manual_seed(1),
    )  # fmt: skip
    moved = {k for k in before if not torch.equal(before[k], state[k])}
    assert moved and all(k.startswith(("line_head.", "in_line.")) for k in moved)
    assert all(p.requires_grad for p in model.parameters())
    assert history and all("val_auprc_corrected" in r for r in history)


def test_the_phase_has_the_highest_validation_normalized_auprc():
    def phase(score):
        return {"val_auprc_corrected": score}

    assert embedding.choose_phase([phase(0.50), phase(0.49)]) == 0
    assert embedding.choose_phase([phase(0.45), phase(0.49)]) == 1
    # a tie goes to the earlier phase
    assert embedding.choose_phase([phase(0.50), phase(0.50)]) == 0


def test_training_reads_only_training_rows_of_two_class_genetic_screens():
    data, *_ = world()
    rows = data.rows.copy()
    one_class = rows["model_id"] == "train0"
    rows.loc[one_class, "label"] = 0
    treated = rows["model_id"] == "train1"
    rows.loc[treated, "condition"] = "drug"
    keep = training_rows(rows)
    assert set(rows.loc[keep, "split"]) == {"train"}
    assert not keep[one_class.to_numpy()].any() and not keep[treated.to_numpy()].any()
    data.rows = rows
    draws = embedding.pair_rows(data, CONFIG).draws
    assert sorted(draws) == sorted(data.lines.index(f"train{i}") for i in range(2, 8))
    totals = [float(rates.sum()) for _, rates in draws.values()]
    assert np.allclose(totals, totals[0])  # every line weighs the same


def test_cross_line_examples_pair_two_lines_of_one_study_for_one_pair():
    def screen(study, line, rows, split="train"):
        return [
            {"split": split, "design": "combinatorial", "condition": HEADLINE,
             "study_id": study, "list_id": f"{study}:{line}", "model_id": line[:2],
             "gene_a": a, "gene_b": b, "label": label}
            for a, b, label in rows
        ]  # fmt: skip

    records = [
        *screen("S1", "L1", [("A", "B", 1), ("X1", "Y", 0)]),
        *screen("S1", "L2", [("A", "B", 0), ("X2", "Y", 1)]),
        *screen("S1", "L3", [("A", "B", 0), ("X3", "Y", 1)]),
        # one line, both calls in two screens: never an example with itself
        *screen("S1", "L4a", [("A", "B", 1), ("X4", "Y", 0)]),
        *screen("S1", "L4b", [("A", "B", 0), ("X5", "Y", 1)]),
        # not training rows: a validation line and a screen with one class
        *screen("S1", "L5", [("A", "B", 0), ("X6", "Y", 1)], split="val"),
        *screen("S1", "L6", [("A", "B", 0), ("X7", "Y", 0)]),
        # a study whose lines never differ on a pair
        *screen("S2", "L1", [("A", "B", 0), ("X8", "Y", 1)]),
        *screen("S2", "L2", [("A", "B", 0), ("X9", "Y", 1)]),
    ]
    rows = pd.DataFrame(records)
    examples = embedding.cross_line_examples(rows)
    assert len(examples) == 1  # S2 has no example
    positive, negative = examples[0]
    got = {
        (rows.at[p, "list_id"], rows.at[n, "list_id"])
        for p, n in zip(positive.tolist(), negative.tolist())
    }
    assert got == {
        ("S1:L1", "S1:L2"), ("S1:L1", "S1:L3"), ("S1:L1", "S1:L4b"),
        ("S1:L4a", "S1:L2"), ("S1:L4a", "S1:L3"),
    }  # fmt: skip
    assert len(positive) == len(got)
    assert (rows.loc[positive, "gene_a"] == "A").all()


def test_a_score_that_ignores_the_line_gives_log_two():
    data, *_ = world()
    torch.manual_seed(0)
    model = embedding.build_model(CROSS_CONFIG, data)  # untrained
    pairs = embedding.pair_rows(data, CROSS_CONFIG)
    assert pairs.cross and all(p.dtype == torch.long for p, _ in pairs.cross)
    u, line_u = model.gene_vectors(), model.line_vectors()
    loss = embedding.cross_line_loss(
        model, data, pairs, CROSS_CONFIG, torch.Generator().manual_seed(0), 32,
        lambda rows, line, tokens: embedding.line_score(
            model, data, u, line_u, pairs.a[rows], pairs.b[rows],
            pairs.combinatorial[rows], line, tokens,
        ),
    )  # fmt: skip
    assert abs(float(loss.detach()) - math.log(2)) < 1e-6


def test_the_cross_line_loss_trains_only_the_line_term_when_the_model_is_frozen():
    data, *_ = world()
    torch.manual_seed(0)
    model = embedding.build_model(CROSS_CONFIG, data)
    torch.nn.init.normal_(model.mean_token[-1].weight, std=0.5)
    before = copy.deepcopy(model.state_dict())
    state, _, history = embedding.fit_line_term(
        model, data, embedding.pair_rows(data, CROSS_CONFIG), CROSS_CONFIG,
        torch.Generator().manual_seed(1),
    )  # fmt: skip
    moved = {k for k in before if not torch.equal(before[k], state[k])}
    assert any(k.startswith("line_head.") for k in moved)
    assert all(k.startswith(("line_head.", "in_line.")) for k in moved)
    assert history


def test_cross_line_without_an_example_is_refused():
    data, *_ = world()
    train = data.rows["split"] == "train"
    # the call depends on the pair alone, so two training lines never differ on it
    data.rows.loc[train, "label"] = (
        (data.rows.loc[train, "a"] + data.rows.loc[train, "b"]) % 5 == 0
    ).astype(int)
    assert training_rows(data.rows).any()
    embedding.pair_rows(data, LINE_CONFIG)  # no cross_line: no example needed
    with pytest.raises(ValueError, match="cross_line"):
        embedding.pair_rows(data, CROSS_CONFIG)


def test_joint_training_moves_the_model_and_the_line_term_together():
    data, *_ = world()
    torch.manual_seed(0)
    model = embedding.build_model(JOINT_CONFIG, data)
    before = copy.deepcopy(model.state_dict())
    state, _, history = embedding.fit_pairs(
        model, data, embedding.pair_rows(data, JOINT_CONFIG), JOINT_CONFIG,
        torch.Generator().manual_seed(1), 1.0, with_line_term=True,
    )  # fmt: skip
    moved = {k for k in before if not torch.equal(before[k], state[k])}
    for part in ("line_head.", "head.", "mean_token.", "gene_encoder.", "deviation"):
        assert any(k.startswith(part) for k in moved), part
    assert history and all(p.requires_grad for p in model.parameters())


def test_joint_training_has_no_separate_line_term_phase(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("fit_line_term runs in joint training")

    monkeypatch.setattr(embedding, "fit_line_term", refuse)
    data, *_ = world()
    torch.manual_seed(0)
    model = embedding.build_model(JOINT_CONFIG, data)
    result = embedding.train(model, data, JOINT_CONFIG)
    line = result["line_term"]
    chosen = result["phases"][result["chosen"]]
    assert line["history"] == chosen["history"]
    assert line["val_auprc_corrected"] == chosen["val_auprc_corrected"]
    every = np.arange(len(data.rows))
    pairs = embedding.pair_rows(data, JOINT_CONFIG)
    assert np.allclose(
        line["scores"],
        embedding.line_term_scores(model, data, pairs, every, JOINT_CONFIG),
    )


def with_other_lines(config: dict, count: int) -> dict:
    return config | {"eval": config["eval"] | {"other_lines": count}}


def test_each_other_line_is_another_line_and_the_first_is_the_old_control():
    data, *_ = world()
    maps = embedding.other_lines(data, with_other_lines(CONFIG, 3))
    assert len(maps) == 3
    order = np.random.default_rng(0).permutation(np.unique(data.rows["line"]))
    assert maps[0] == dict(zip(order.tolist(), np.roll(order, 1).tolist()))
    for line in order.tolist():
        others = [m[line] for m in maps]
        assert line not in others and len(set(others)) == 3


def test_more_other_lines_than_benchmark_lines_is_refused():
    data, *_ = world()
    lines = data.rows["line"].nunique()
    embedding.other_lines(data, with_other_lines(CONFIG, lines - 1))
    with pytest.raises(ValueError, match="other_lines"):
        embedding.other_lines(data, with_other_lines(CONFIG, lines))


def test_a_run_writes_one_table_for_each_other_line():
    data, *_ = world()
    config = with_other_lines(LINE_CONFIG, 2)
    torch.manual_seed(0)
    model = embedding.build_model(config, data)
    torch.nn.init.normal_(model.mean_token[-1].weight, std=0.5)
    pairs = embedding.pair_rows(data, config)
    controls = embedding.basal_input_controls(model, data, pairs, config)
    assert set(controls) == {"mean_input", "other_line", "other_line_2", "no_cells"}
    assert not np.allclose(controls["other_line"], controls["other_line_2"])
    result = embedding.train(model, data, config)
    assert set(result["controls"]) == set(controls)
    line = result["line_term"]
    assert set(line) == {
        "val_auprc_corrected", "history", "scores", "other_line", "other_line_2"
    }  # fmt: skip
    assert not np.allclose(line["other_line"], line["other_line_2"])


def test_cell_batch_caps_drops_and_pads():
    data, *_ = world()
    generator = torch.Generator().manual_seed(0)
    lines = torch.tensor([0, 1, len(data.lines) - 1])  # two with cells, one bulk-only
    counts = (data.offsets[lines + 1] - data.offsets[lines]).tolist()
    cells, mask, prior = embedding.cell_batch(data, lines, None, None)
    assert prior is None  # raw cells have no weights
    assert mask.sum(dim=1).tolist() == counts and counts[2] == 0
    assert torch.equal(cells[0, : counts[0]], data.cells[: counts[0]])
    capped, mask, _ = embedding.cell_batch(data, lines, 3, generator)
    assert capped.shape[1] == 3 and mask.sum(dim=1).tolist() == [3, 3, 0]
    nothing = (None, None, None)
    assert embedding.cell_batch(data, lines, 3, generator, dropout=1.0) == nothing
    assert embedding.cell_batch(data, lines[2:], None, None) == nothing


def test_a_line_with_cells_loses_its_basal_mean_token_at_the_rate():
    """SL protocol §25: at a training step a line with cells loses the token at the
    rate, never with its cells; scoring keeps it, but not at a rate of 1."""
    data, *_ = world()
    lines = torch.tensor([0, 1, len(data.lines) - 1])  # two with cells, one bulk-only
    _, mask, _ = embedding.cell_batch(data, lines, None, None)
    generator = torch.Generator().manual_seed(0)
    state = generator.get_state()
    kept = embedding.mean_token_kept
    # no rate, no cells in the block, scoring below a rate of 1: no change, no draw
    assert kept(mask, 0.0, generator) is None and kept(None, 0.5, generator) is None
    assert kept(mask, 0.5, None) is None
    assert torch.equal(generator.get_state(), state)
    assert kept(mask, 1.0, None).tolist() == [False, False, True]
    drawn = kept(mask[[0, 2]].repeat(500, 1), 0.5, generator)
    assert drawn[1::2].all()  # the bulk-only line always keeps its token
    assert 0.4 < 1 - drawn[0::2].float().mean().item() < 0.6
    # the model: a line that lost the token has a zero token and reads its cells
    torch.manual_seed(0)
    model = embedding.build_model(CONFIG, data)
    torch.nn.init.normal_(model.mean_token[-1].weight, std=0.5)
    full = embedding.line_tokens(model, data, lines, None, None)
    alone = dataclasses.replace(data, mean_token_dropout=1.0)
    block = embedding.line_tokens(model, alone, lines, None, None)
    assert full.mean[:2].any() and not block.mean[:2].any()
    assert torch.equal(block.mean[2], full.mean[2])
    assert torch.equal(block.cells, full.cells)


def test_the_no_cells_control_scores_each_line_without_its_cells():
    data, *_ = world()
    torch.manual_seed(0)
    model = embedding.build_model(CONFIG, data)
    for layer in (model.mean_token[-1], model.cell_token[-1]):
        torch.nn.init.normal_(layer.weight, std=0.5)
    pairs = embedding.pair_rows(data, CONFIG)
    every = np.arange(len(data.rows))
    own = embedding.pair_scores(model, data, pairs, every, CONFIG)
    control = embedding.basal_input_controls(model, data, pairs, CONFIG)["no_cells"]
    assert not np.allclose(control, own)
    # the same model on the same lines without any cell: the control is its score
    bare = dataclasses.replace(data, offsets=torch.zeros_like(data.offsets))
    assert np.allclose(
        control, embedding.pair_scores(model, bare, pairs, every, CONFIG), atol=1e-6
    )


SUBGROUP_CONFIG = CONFIG | {
    "model": CONFIG["model"] | {"head": "linear"},
    "cells": {"per_step": 12, "dropout": 0.0,
              "subgroups": {"count": 12, "hidden": 16, "heads": 4}},
}  # fmt: skip


def subgroup_world() -> embedding.Data:
    """``world`` with the cells of each line read as its soft subgroups, of equal
    weight, and no basal mean token on a line with cells."""
    data, *_ = world()
    counts = (data.offsets[1:] - data.offsets[:-1]).clamp(min=1)
    prior = torch.repeat_interleave(1.0 / counts, data.offsets[1:] - data.offsets[:-1])
    return dataclasses.replace(data, prior=prior, mean_token_dropout=1.0)


def test_soft_subgroups_replace_the_cells_of_a_line(tmp_path: Path):
    """SL protocol §27: a line with two groups of cells has two subgroups whose
    weighted mean is the line's mean cell; a line with few cells has one."""
    rng = np.random.default_rng(0)
    centres = np.array([[4.0] * 8, [-4.0] * 8])
    two = np.repeat(centres, 30, axis=0) + rng.normal(size=(60, 8))
    few = rng.normal(size=(10, 8))
    cells = np.concatenate([two, few]).astype(np.float16)
    for line, n in (("L1", 60), ("L2", 10)):
        (tmp_path / line).mkdir()
        hvg = rng.poisson(1.0, size=(n, 20)).astype(np.float32)
        np.save(tmp_path / line / "hvg.npy", hvg)
    lines, counts = ["L1", "L2"], np.array([60, 10])
    centroids, weights, sizes, sharp = embedding.subgroup_tokens(
        tmp_path, lines, cells, counts, 8
    )
    assert sizes.tolist() == [2, 1] and centroids.dtype == np.float16
    assert np.allclose(weights, [0.5, 0.5, 1.0], atol=0.02) and sharp[0] > 0.99
    assert sharp[1] == 1.0
    found = centroids[:2].astype(np.float64)
    assert np.allclose(found[np.argsort(-found[:, 0])], centres, atol=0.8)
    assert np.allclose(weights[:2] @ found, two.mean(axis=0), atol=0.02)
    assert np.allclose(centroids[2], few.mean(axis=0), atol=0.01)
    # one subgroup: every line is its mean cell, and no HVG count is read
    mean, weights, sizes, _ = embedding.subgroup_tokens(
        tmp_path / "absent", lines, cells, counts, 1
    )
    assert sizes.tolist() == [1, 1] and weights.tolist() == [1.0, 1.0]
    assert np.allclose(mean[0], two.mean(axis=0), atol=0.01)
    np.save(tmp_path / "L1" / "hvg.npy", np.ones((59, 20), np.float32))
    with pytest.raises(ValueError, match="HVG"):
        embedding.subgroup_tokens(tmp_path, lines, cells, counts, 8)


def test_the_pooled_control_scores_each_line_on_the_mean_of_its_subgroups():
    data = subgroup_world()
    lines = torch.tensor([0, 1, len(data.lines) - 1])  # two with cells, one bulk-only
    cells, mask, prior = embedding.cell_batch(data, lines, None, None)
    assert torch.allclose(prior.sum(dim=1), torch.tensor([1.0, 1.0, 0.0]))
    assert not prior[~mask].any()
    torch.manual_seed(0)
    model = embedding.build_model(SUBGROUP_CONFIG, data)
    for layer in (model.mean_token[-1], model.cell_token[-1]):
        torch.nn.init.normal_(layer.weight, std=0.5)
    block = embedding.line_tokens(model, data, lines, None, None, pooled=True)
    assert block.cells.shape[1] == 1 and block.prior.tolist() == [[1.0], [1.0], [0.0]]
    assert not block.mean[:2].any() and block.mean[2].any()  # the token: bulk-only
    assert torch.allclose(
        block.cells[0, 0],
        model.cell_token(data.cells[: mask[0].sum()].float().mean(dim=0)),
        atol=1e-5,
    )
    pairs = embedding.pair_rows(data, SUBGROUP_CONFIG)
    every = np.arange(len(data.rows))
    own = embedding.pair_scores(model, data, pairs, every, SUBGROUP_CONFIG)
    controls = embedding.basal_input_controls(model, data, pairs, SUBGROUP_CONFIG)
    assert np.isfinite(controls["pooled_cells"]).all()
    assert not np.allclose(controls["pooled_cells"], own)


def test_the_subgroup_readout_learns_geneeffect_and_ranks_held_out_pairs():
    data = subgroup_world()
    torch.manual_seed(0)
    model = embedding.build_model(SUBGROUP_CONFIG, data)
    result = embedding.train(model, data, SUBGROUP_CONFIG)
    history = result["stage_one"]
    assert min(r["stop_loss"] for r in history) < 0.5 * history[0]["stop_loss"]
    assert set(result["controls"]) == {
        "mean_input", "other_line", "no_cells", "pooled_cells"
    }  # fmt: skip
    metrics = sl_metrics(data.rows, result["scores"], 20)
    assert metrics["val"]["recall_top10"] > 0.3 and metrics["test"]["auroc"] > 0.7


def test_pseudo_cells_move_to_the_space_of_the_real_cells(tmp_path: Path):
    """SL protocol §9: the offset between the two cell inputs is fitted on the fit
    lines that have both, and a bulk-only line's pseudo-cells are moved by it."""
    rng = np.random.default_rng(0)
    offset = np.full(8, 5.0)
    state = {m: rng.normal(size=8) for m in ("C1", "C2", "V1", "B1")}
    real, pseudo = tmp_path / "real", tmp_path / "pseudo"
    for cache, lines, shift in ((real, ("C1", "C2", "V1"), 0.0),
                                (pseudo, ("C1", "V1", "B1"), offset)):  # fmt: skip
        for m in lines:
            (cache / m).mkdir(parents=True)
            cells = state[m] + shift + 0.01 * rng.normal(size=(40, 8))
            np.save(cache / m / "embeddings.npy", cells.astype(np.float32))
    cell_lines, fit = ["C1", "C2", "V1"], {"C1", "C2", "B1"}
    cells, counts = embedding.read_cells(real, cell_lines, fit)
    # C1 alone is a fit line with both inputs: V1 is held out, C2 has no pseudo-cell
    centre, lines = embedding.bulk_cell_centre(pseudo, cell_lines, cells, counts, fit)
    assert lines == 1
    more, _ = embedding.read_cells(pseudo, ["B1"], fit, centre)
    real_centre = (state["C1"] + state["C2"]) / 2
    assert np.allclose(more.mean(axis=0), state["B1"] - real_centre, atol=0.05)
    with pytest.raises(FileNotFoundError, match="both|offset"):
        embedding.bulk_cell_centre(pseudo, cell_lines, cells, counts, {"C2"})


def test_gene_sources_align_to_the_genes_and_cells_need_their_cache(tmp_path: Path):
    path = tmp_path / "source.npz"
    np.savez(
        path,
        axis=np.array(["B", "A", "X"]),
        present=np.array([True, True, False]),
        vectors=np.array([[1.0, 3.0], [3.0, 5.0], [9.0, 9.0]]),
    )
    sources = embedding.read_sources({"s": str(path)}, ["A", "B", "X", "Y"])
    vectors, present = sources["s"]
    assert present.tolist() == [True, True, False, False]
    assert np.allclose(vectors, [[1, 1], [-1, -1], [0, 0], [0, 0]])
    with pytest.raises(ValueError, match="covers no gene"):
        embedding.read_sources({"s": str(path)}, ["Y"])
    for name, values in (("L1", [[1.0, 1.0], [3.0, 3.0]]), ("L2", [[10.0, 10.0]])):
        (tmp_path / name).mkdir()
        np.save(tmp_path / name / "embeddings.npy", np.array(values, np.float32))
    cells, counts = embedding.read_cells(tmp_path, ["L1", "L2"], {"L1"})
    assert counts.tolist() == [2, 1] and cells.dtype == np.float16
    assert np.allclose(cells, [[-1, -1], [1, 1], [8, 8]])  # centred on L1's mean cell
    with pytest.raises(FileNotFoundError, match="L3"):
        embedding.read_cells(tmp_path, ["L1", "L3"], {"L1"})
    cells, counts = embedding.read_cells(
        None, ["L1", "L3"], {"L1"}
    )  # no basal cell tokens
    assert cells.shape == (0, 1) and counts.tolist() == [0, 0]


def test_gene_in_line_features_align_scale_on_the_fit_lines_and_fail_closed(
    tmp_path: Path,
):
    (tmp_path / "genes.json").write_text(json.dumps(["B", "A", "X"]))
    nan = [np.nan, np.nan]
    for name, values in (
        ("L1", [[1.0, 10.0], [3.0, 30.0], nan]),
        ("L2", [[3.0, 30.0], [5.0, 50.0], [9.0, 90.0]]),
        ("L3", [[5.0, 50.0], nan, [0.0, 0.0]]),
    ):
        np.save(tmp_path / f"{name}.npy", np.array(values, np.float16))
    out = embedding.read_in_line(
        tmp_path, ["L1", "L2", "L3"], ["A", "B", "Y"], fit=["L1", "L2"]
    )
    assert out.shape == (3, 4, 3) and out.dtype == np.float16
    root = 2**0.5  # the fit lines' values of the model's genes: 3, 1, 5, 3
    assert np.allclose(out[:, 0, 0], [0, root, 0], atol=1e-3)  # A; L3 has no value
    assert np.allclose(out[:, 1, 0], [-root, 0, root], atol=1e-3)  # B
    assert out[:, :, 2].tolist() == [[1, 1, 0, 0], [1, 1, 0, 0], [0, 1, 0, 0]]
    assert not out[:, 2:].any()  # a gene off the cache's axis, and the zero row
    with pytest.raises(FileNotFoundError, match="L4"):
        embedding.read_in_line(tmp_path, ["L1", "L4"], ["A"], fit=["L1"])
    huge = tmp_path / "huge"
    huge.mkdir()
    (huge / "genes.json").write_text(json.dumps(["A", "B"]))
    for name, values in (("L1", [[0.0], [np.nan]]), ("L2", [[1.0], [np.nan]])):
        np.save(huge / f"{name}.npy", np.array(values, np.float16))
    np.save(huge / "L3.npy", np.array([[60000.0], [np.nan]], np.float16))
    with pytest.raises(ValueError, match="huge"):  # (60000 - 0.5) / 0.5 > float16
        embedding.read_in_line(huge, ["L1", "L3"], ["A", "B"], fit=["L1", "L2"])


def test_own_expression_is_the_lines_value_of_the_gene():
    frame = pd.DataFrame({"A": [0.5, -1.0], "C": [2.0, 3.0]}, index=["L1", "L2"])
    out = embedding.own_expression(frame, ["L2", "L1"], ["A", "B"])
    assert out.shape == (2, 3, 2)
    assert out[:, 0].tolist() == [[-1.0, 1.0], [0.5, 1.0]]
    assert not out[:, 1:].any()  # B is not an expression gene; the zero row
    frame.loc["L1", "A"] = 1.0e6
    with pytest.raises(ValueError, match="the expression"):
        embedding.own_expression(frame, ["L2", "L1"], ["A", "B"])


def test_the_config_loads_and_a_missing_key_is_refused(tmp_path: Path):
    config = embedding.load_config(Path("configs/sl/embedding.yaml"))
    assert config["kind"] == "sl_embedding" and len(config["gene_sources"]) == 3
    for name, cache in (
        ("embedding_mean_token", None),
        ("embedding_cellnet", "data/cellnet_basal_embeddings/v1"),
    ):
        variant = embedding.load_config(Path(f"configs/sl/{name}.yaml"))
        assert variant["cell_embeddings"] == cache
        assert {k: v for k, v in variant.items() if k != "cell_embeddings"} == {
            k: v for k, v in config.items() if k != "cell_embeddings"
        }
    slow = embedding.load_config(
        Path("configs/sl/embedding_mean_token_slow_stage_one.yaml")
    )
    assert slow["stage_one"]["learning_rate"] == 1.0e-4
    assert slow["cell_embeddings"] is None
    text = Path("configs/sl/embedding.yaml").read_text().replace("top_k: 20\n", "")
    (tmp_path / "bad.yaml").write_text(text)
    with pytest.raises(ValueError, match="top_k"):
        embedding.load_config(tmp_path / "bad.yaml")


def test_a_line_term_without_the_new_keys_is_refused(tmp_path: Path):
    text = Path("configs/sl/embedding_direct.yaml").read_text()
    assert (
        embedding.load_config(Path("configs/sl/embedding_direct.yaml"))["eval"][
            "other_lines"
        ]
        == 1
    )
    for line, key in (("  joint: false\n", "joint"), ("  input: model\n", "input"),
                      ("  cross_line: null\n", "cross_line"),
                      ("  pair_in_line: false\n", "pair_in_line"),
                      ("space_measured_share: null\n", "space_measured_share"),
                      ("bulk_training_lines: false\n", "bulk_training_lines"),
                      ):  # fmt: skip
        assert line in text
        (tmp_path / "bad.yaml").write_text(text.replace(line, ""))
        with pytest.raises(ValueError, match=key):
            embedding.load_config(tmp_path / "bad.yaml")
    bad = {
        "input": text.replace("  input: model\n", "  input: cells\n"),
        "cross_line": text.replace(
            "  cross_line: null\n", "  cross_line: {weight: 0.5}\n"
        ),
        "other_lines": text.replace("other_lines: 1", "other_lines: 0"),
        # the pair-in-line features need the wide expression cache
        "pair_in_line": text.replace(
            "  pair_in_line: false\n", "  pair_in_line: true\n"
        ),
    }
    for key, wrong in bad.items():
        (tmp_path / "bad.yaml").write_text(wrong)
        with pytest.raises(ValueError, match=key):
            embedding.load_config(tmp_path / "bad.yaml")


def test_the_study_configs_differ_only_where_the_plan_says():
    base = embedding.load_config(Path("configs/sl/embedding_direct.yaml"))
    finished = embedding.load_config(Path("configs/sl/embedding.yaml"))
    assert {k: v for k, v in base.items() if k != "line_term"} == {
        k: v for k, v in finished.items() if k != "line_term"
    }
    assert finished["line_term"] is None
    assert base["line_term"] == {
        "reference_lines": 8, "max_epochs": 30, "patience": 5, "learning_rate": 1.0e-3,
        "own_expression": True, "gene_in_line": {}, "joint": False, "input": "model",
        "cross_line": None, "pair_in_line": False,
    }  # fmt: skip
    changes = {
        # four other-line controls: the reference of the cross-line study (§20)
        "embedding_direct_mean_token": {("cell_embeddings",): None,
                                        ("eval", "other_lines"): 4},
        # four other-line controls since the selection rule of §8 (2026-11-26)
        "embedding_direct_pie_change": {("eval", "other_lines"): 4,
                                        ("line_term", "gene_in_line"): {
            "pie_change": "data/sl_gene_in_line/v1/pie_change"}},
        "embedding_direct_tx1_gene": {("line_term", "gene_in_line"): {
            "tx1_gene": "data/sl_gene_in_line/v1/tx1_gene"}},
    }  # fmt: skip
    for name, change in changes.items():
        expected = copy.deepcopy(base)
        for keys, value in change.items():
            target = expected
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
        assert embedding.load_config(Path(f"configs/sl/{name}.yaml")) == expected


def test_the_cross_line_configs_change_one_thing_for_each_row():
    """SL protocol §20: each config is the row above with one change."""
    cache = "data/sl_gene_in_line/v1/"
    wide = {n: cache + n for n in ("wide_expression", "cell_spread", "paralog_buffer",
                                   "complex_buffer", "partner_low")}  # fmt: skip
    dna = {n: cache + n for n in ("depmap_mutation", "depmap_copy_number")}
    rows = [
        ("embedding_direct_mean_token", {}),
        ("cross_line_frozen", {("line_term", "cross_line"): {
            "weight": 0.5, "examples_per_step": 256}}),
        ("cross_line_joint", {("line_term", "joint"): True}),
        ("cross_line_genes_input", {("line_term", "input"): "genes"}),
        ("cross_line_wide", {("line_term", "own_expression"): False,
                             ("line_term", "gene_in_line"): wide}),
        ("cross_line_depmap_dna", {("line_term", "gene_in_line"): wide | dna}),
    ]  # fmt: skip
    expected = None
    for name, change in rows:
        config = embedding.load_config(Path(f"configs/sl/{name}.yaml"))
        if expected is not None:
            for (section, key), value in change.items():
                expected[section][key] = value
            assert config == expected, name
        expected = copy.deepcopy(config)


def test_stage_one_fits_no_sl_line_and_no_line_of_an_sl_lines_patient():
    from src.data.splits import FixedSplit

    split = FixedSplit(
        train=("T1", "T2", "T3", "S1", "U1"), val=("V1",), test=("X1",),
        unlabeled_train=("U1",),
    )  # fmt: skip
    patient = pd.Series(
        {"T1": "p1", "T2": "p2", "T3": "p3", "S1": "p4", "U1": "p5", "V1": "p6",
         "X1": "p7", "B1": "p8", "B2": "p4", "B3": "p9", "B4": "p6", "S9": "p2"}
    )  # fmt: skip
    labelled = {"T1", "T2", "T3", "S1", "V1", "X1", "B1", "B2", "B4"}
    fit, stop, left_out = embedding.stage_one_lines(
        split,
        ["B1", "B2", "B3", "B4"],
        patient,
        sl_lines={"S1", "V1", "X1", "S9"},  # S9: an SL line outside the split
        sl_train={"S1"},
        with_geneeffect=labelled,
    )
    # T2 shares a patient with S9, B2 with S1, B4 with V1; B3 has no GeneEffect
    assert fit == ["T1", "T3", "B1"] and stop == ["S1"]
    assert left_out == {"sl_lines_left_out": 1, "patient_mates_left_out": 3}
    with pytest.raises(ValueError, match="nothing to stop on"):
        embedding.stage_one_lines(
            split, [], patient, {"S1"}, sl_train=set(), with_geneeffect=labelled
        )


def test_the_context_rows_change_one_thing_from_the_wide_row():
    """SL protocol §21: the wide row on the v2 caches, then each config is that row
    with one change."""
    old = embedding.load_config(Path("configs/sl/cross_line_wide.yaml"))
    wide = embedding.load_config(Path("configs/sl/cross_line_wide_v2.yaml"))
    caches = old["line_term"]["gene_in_line"]
    assert wide["line_term"]["gene_in_line"] == {
        n: p.replace("/v1/", "/v2/") for n, p in caches.items()
    }
    old["line_term"]["gene_in_line"] = wide["line_term"]["gene_in_line"]
    assert old == wide
    assert wide["space_measured_share"] is None and not wide["bulk_training_lines"]
    assert wide["line_term"]["pair_in_line"] is False
    for name, keys, value in (
        ("cross_line_80_lines", ("bulk_training_lines",), True),
        ("cross_line_wide_token", ("space_measured_share",), 0.5),
        ("cross_line_pair_in_line", ("line_term", "pair_in_line"), True),
    ):
        expected = copy.deepcopy(wide)
        target = expected
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
        assert embedding.load_config(Path(f"configs/sl/{name}.yaml")) == expected, name


def test_the_default_model_is_the_direct_model_with_the_bulk_training_lines():
    """SL protocol §22: the bulk-RNA lines are training lines by default."""
    expected = embedding.load_config(Path("configs/sl/embedding_direct.yaml"))
    expected["bulk_training_lines"] = True
    expected["eval"]["other_lines"] = 4
    default = Path("configs/sl/embedding_direct_bulk_lines.yaml")
    assert embedding.load_config(default) == expected


def test_the_pair_tables_follow_the_reference():
    from types import SimpleNamespace

    reference = SimpleNamespace(
        paralogs=pd.DataFrame({"gene": ["A", "A"], "paralog": ["C", "B"],
                               "identity": [60.0, 40.0]}),
        complexes=pd.DataFrame({"complex_id": [1, 1, 2, 2],
                                "gene": ["A", "D", "B", "D"]}),
    )  # fmt: skip
    index = embedding.pair_index(["A", "B", "C", "D"], reference)
    assert index["paralogs"][0].tolist() == [2, 1]  # closest first
    assert (index["paralogs"][1:] == 4).all()  # padded with the row of "no gene"
    member = index["member"]
    assert member.shape == (5, 5) and (member == member.T).all()
    assert not member.diagonal().any() and not member[4].any()
    # B is a paralog of A in the table, so A is a partner of B; D joins A and B
    assert np.flatnonzero(member[1]).tolist() == [0, 3]
    assert index["partners"][1].tolist() == [0, 3, 4]
    assert index["partners"][0].tolist() == [1, 2, 3]


def test_the_pair_in_line_features_reach_the_line_term():
    """With the pair tables, the line head has the wider input and the line term of
    a pair changes when the line's expression of a paralog of one gene changes."""
    data, *_ = world()
    rng = np.random.default_rng(0)
    wide = np.concatenate([rng.normal(size=(16, 30, 2)), np.ones((16, 30, 1))], axis=2)
    wide = np.concatenate([wide, np.zeros((16, 1, 3))], axis=1)
    data.in_line["wide_expression"] = torch.tensor(wide, dtype=torch.float16)
    from types import SimpleNamespace

    reference = SimpleNamespace(
        paralogs=pd.DataFrame({"gene": ["G0"], "paralog": ["G2"], "identity": [50.0]}),
        complexes=pd.DataFrame({"complex_id": [1, 1], "gene": ["G0", "G1"]}),
    )
    data.pair_index = {
        k: torch.from_numpy(v)
        for k, v in embedding.pair_index(data.genes, reference).items()
    }
    config = LINE_CONFIG | {
        "line_term": LINE_CONFIG["line_term"] | {"pair_in_line": True}
    }
    torch.manual_seed(0)
    model = embedding.build_model(config, data)
    plain = embedding.build_model(
        LINE_CONFIG, dataclasses.replace(data, pair_index=None)
    )
    assert (
        model.line_head[0].in_features
        == plain.line_head[0].in_features + embedding.PAIR_WIDTH
    )
    torch.nn.init.normal_(model.mean_token[-1].weight, std=0.5)
    torch.nn.init.normal_(model.line_head[-1].weight, std=0.5)
    line = data.lines.index("train0")
    a, b, flag = torch.tensor([0, 3]), torch.tensor([1, 4]), torch.tensor([True, True])

    def term() -> torch.Tensor:
        with torch.no_grad():
            u, tokens = (
                model.gene_vectors(),
                embedding.one_line(model, data, line, None, None),
            )
            return embedding.line_term_of(
                model, data, u, model.line_vectors(), a, b, flag, line, tokens
            )

    before = term()
    at = int(data.in_line_at[line])
    data.in_line["wide_expression"][at, 2, 0] += 3.0  # G2, the other paralog of G0
    after = term()
    assert before[0] != after[0] and before[1] == after[1]
    pairs = embedding.pair_rows(data, config)
    scores = embedding.line_term_scores(model, data, pairs, np.arange(40), config)
    assert np.isfinite(scores).all()


def test_rows_seen_only_in_the_bulk_training_lines_are_counted():
    rows = pd.DataFrame(
        {"split": ["train", "train", "train", "val", "val", "test"],
         "model_id": ["T", "B", "B", "V", "V", "X"], "study_id": "S",
         "gene_a": ["A", "A", "C", "A", "C", "C"],
         "gene_b": ["B", "B", "D", "B", "D", "D"]}
    )  # fmt: skip
    # (A, B) is also in the training line T; (C, D) is in the bulk line B alone
    assert embedding.seen_only_in(rows, ["B"]) == {"val": 1, "test": 1}
    assert embedding.seen_only_in(rows, []) == {"val": 0, "test": 0}


def test_the_queue_takes_its_shard_and_skips_a_finished_run(tmp_path: Path):
    from src.experiments.sl import embedding_queue

    base = embedding.read_yaml(Path("configs/sl/embedding_direct_bulk_lines.yaml"))
    base["output_root"] = str(tmp_path / "out")
    paths = []
    for name in ("first", "second", "third", "fourth"):
        paths.append(tmp_path / f"{name}.yaml")
        paths[-1].write_text(json.dumps(base))
    done = tmp_path / "out" / "embedding" / "third_seed0"
    done.mkdir(parents=True)
    (done / "metrics.json").write_text("{}")
    jobs = embedding_queue.pending(paths, (0, 2), None)
    assert [run_id for _, run_id, _ in jobs] == ["first_seed0"]
    # another seed is another run
    jobs = embedding_queue.pending(paths, (1, 2), 1)
    assert [run_id for _, run_id, _ in jobs] == ["second_seed1", "fourth_seed1"]
    assert jobs[0][2] == tmp_path / "out" / "embedding" / "second_seed1"
    # a tag is another run too: the finished third run does not hide it
    jobs = embedding_queue.pending(paths, (0, 2), None, "auprc")
    assert [run_id for _, run_id, _ in jobs] == [
        "first_seed0_auprc",
        "third_seed0_auprc",
    ]
    (tmp_path / "wrong.yaml").write_text(json.dumps(base | {"kind": "other"}))
    with pytest.raises(ValueError, match="config"):
        embedding_queue.pending([*paths, tmp_path / "wrong.yaml"], (0, 1), None)


def test_the_head_study_changes_the_head_and_drops_the_line_term():
    """SL protocol §23: each arm is the default model with one pair head, no line
    term and, in the second arm of each head, the line's own expression of the gene."""
    from src.model.sl_embedding import CENTERED, HEADS

    default = embedding.load_config(Path("configs/sl/embedding_direct_bulk_lines.yaml"))
    own = {"expression": {"cache": None, "merge": "add"}}
    for head in set(HEADS) - {"decoupled", *CENTERED}:  # SL protocol §§16-17 heads
        for suffix, gene_context_inputs in (("", {}), ("_own_expression", own)):
            arm = embedding.load_config(Path(f"configs/sl/head_{head}{suffix}.yaml"))
            expected = copy.deepcopy(default) | {"line_term": None}
            expected["model"] |= {
                "head": head,
                "gene_context_inputs": gene_context_inputs,
            }
            assert arm == expected


def test_each_basal_input_arm_is_the_default_with_the_stated_change(tmp_path: Path):
    """SL protocol §25: the arms of the basal input gate differ from the default (the
    linear head) only in the stated keys; a rate that no line can use is refused."""
    base = embedding.load_config(Path("configs/sl/head_linear.yaml"))
    assert base["cells"]["mean_token_dropout"] == 0.0
    sc_lines = {"bulk_training_lines": False}
    arms = {
        "basal_mean_token_dropout": {
            "cells": base["cells"] | {"mean_token_dropout": 0.5}
        },
        "basal_sc_lines_both": sc_lines,
        "basal_sc_lines_mean_token": sc_lines | {"cell_embeddings": None},
        "basal_sc_lines_cells": sc_lines
        | {"cells": base["cells"] | {"dropout": 0.0, "mean_token_dropout": 1.0}},
    }
    for name, change in arms.items():
        arm = embedding.load_config(Path(f"configs/sl/{name}.yaml"))
        assert arm == base | change
    text = Path("configs/sl/basal_sc_lines_mean_token.yaml").read_text()
    for rate, message in (("0.5", "cell_embeddings"), ("1.5", "from 0 to 1")):
        (tmp_path / "bad.yaml").write_text(
            text.replace("mean_token_dropout: 0.0", f"mean_token_dropout: {rate}")
        )
        with pytest.raises(ValueError, match=message):
            embedding.load_config(tmp_path / "bad.yaml")


def test_each_cell_embedding_arm_is_the_cells_alone_arm_with_soft_subgroups(
    tmp_path: Path,
):
    """SL protocol §27: the two arms differ from the cells-alone arm of the basal
    input gate only in ``cells.subgroups``, and from each other only in the count."""
    base = embedding.load_config(Path("configs/sl/basal_sc_lines_cells.yaml"))
    assert base["cells"]["subgroups"] is None
    for name, count in (("cell_embedding_mean", 1), ("cell_embedding_subgroups", 8)):
        arm = embedding.load_config(Path(f"configs/sl/{name}.yaml"))
        subgroups = {"count": count, "hidden": 256, "heads": 4}
        assert arm == base | {"cells": base["cells"] | {"subgroups": subgroups}}
    text = Path("configs/sl/cell_embedding_subgroups.yaml").read_text()
    for old, new in (("head: linear", "head: full"), ("count: 8", "count: 0"),
                     ("count: 8, ", "")):  # fmt: skip
        assert old in text
        (tmp_path / "bad.yaml").write_text(text.replace(old, new))
        with pytest.raises(ValueError, match="subgroups"):
            embedding.load_config(tmp_path / "bad.yaml")


def test_each_fusion_arm_is_the_default_on_its_backbone_with_one_fusion(
    tmp_path: Path,
):
    """SL protocol §9: an arm differs from the default (the linear head) only in the
    keys of its backbone and in ``model.fusion``."""
    from src.model.sl_embedding import FUSIONS

    base = embedding.load_config(Path("configs/sl/head_linear.yaml"))
    assert base["model"]["fusion"] == "hadamard"
    assert base["bulk_cell_embeddings"] is None
    one = {"count": 1, "hidden": 256, "heads": 4}
    backbones = {
        "token": {"cell_embeddings": None},
        "cell_mean": {
            "bulk_cell_embeddings": "data/tx1_basal_embeddings/v2_bulk/real",
            "cells": base["cells"]
            | {"dropout": 0.0, "mean_token_dropout": 1.0, "subgroups": one},
        },
    }
    for backbone, change in backbones.items():
        for fusion in FUSIONS[:6]:  # the fusions of §9
            arm = embedding.load_config(
                Path(f"configs/sl/fusion_{backbone}_{fusion}.yaml")
            )
            model = {"model": base["model"] | {"fusion": fusion}}
            assert arm == base | change | model
    text = Path("configs/sl/fusion_cell_mean_film.yaml").read_text()
    for old, new, message in (
        ("fusion: film", "fusion: sum", "fusion"),
        ("count: 1", "count: 8", "bulk_cell_embeddings"),
        ("cell_embeddings: data/tx1_basal_embeddings/v2_all/real",
         "cell_embeddings: null", "cell_embeddings"),
    ):  # fmt: skip
        assert old in text
        (tmp_path / "bad.yaml").write_text(text.replace(old, new))
        with pytest.raises(ValueError, match=message):
            embedding.load_config(tmp_path / "bad.yaml")


def test_a_fusion_learns_geneeffect_and_ranks_held_out_pairs():
    data, *_ = world()
    config = CONFIG | {"model": CONFIG["model"] | {"head": "linear", "fusion": "film"}}
    torch.manual_seed(0)
    model = embedding.build_model(config, data)
    assert model.fusion_form == "film"
    result = embedding.train(model, data, config)
    history = result["stage_one"]
    assert min(r["stop_loss"] for r in history) < 0.5 * history[0]["stop_loss"]
    metrics = sl_metrics(data.rows, result["scores"], 20)
    assert metrics["val"]["recall_top10"] > 0.3 and metrics["test"]["auroc"] > 0.7


def knowledge_config(form: str, joint: bool = False, table: str | None = "-") -> dict:
    second = form != "pair_attention" and not joint
    spec = {"table": table, "components": None, "form": form, "joint": joint,
            "weight_decay": 0.0 if second else None}  # fmt: skip
    return CONFIG | {
        "model": CONFIG["model"] | {"head": "linear", "knowledge_context": spec}
    }


@pytest.mark.parametrize(
    ("form", "joint"),
    [("adapter", False), ("bilinear", False), ("attention", False),
     ("attention", True), ("pair_attention", False)],
)  # fmt: skip
def test_a_knowledge_context_trains_on_its_schedule(form: str, joint: bool):
    """SL protocol §11. After the backbone: the first part of stage one is the
    stage one of the model without the form, and the second part starts from its
    best epoch. Joint, and the pair-level form: one part."""
    plain_data, *_ = world()
    lines = len(plain_data.lines)
    text = torch.cat([plain_data.expression[:, :3], torch.ones(lines, 1)], dim=1)
    data = dataclasses.replace(plain_data, knowledge=text)
    config = knowledge_config(form, joint)
    torch.manual_seed(0)
    plain = embedding.build_model(knowledge_config(form) | {"model": CONFIG["model"]
                                  | {"head": "linear"}}, plain_data)  # fmt: skip
    torch.manual_seed(0)
    model = embedding.build_model(config, data)
    assert model.knowledge_form == form
    result = embedding.train(model, data, config)
    assert np.isfinite(result["scores"]).all()
    first, second = result["stage_one"], result["knowledge_history"]
    if not joint:
        generator = torch.Generator().manual_seed(0)
        expected = embedding.fit_dependency(plain, plain_data, CONFIG, generator)
        assert [r["stop_loss"] for r in first] == pytest.approx(
            [r["stop_loss"] for r in expected]
        )
    if form == "pair_attention" or joint:
        assert second is None
    else:
        best = min(r["stop_loss"] for r in first)
        assert second[0]["stop_loss"] == pytest.approx(best)
        assert min(r["stop_loss"] for r in second) <= best + 1e-6
    # the control without the context token: the score, unless the form trained
    last = (model.knowledge["adapter"][-1] if form == "adapter"
            else model.knowledge["out"]).weight  # fmt: skip
    same = np.allclose(result["controls"]["no_context"], result["scores"])
    assert same == bool(last.abs().sum() == 0)
    held = [m for m in data.lines if m.startswith("val")]
    with_text = embedding.geneeffect_table(model, data, held, config)
    without = embedding.geneeffect_table(model, data, held, config, context=False)
    assert np.isfinite(without).all(axis=None)
    if form == "pair_attention":
        assert with_text.equals(without)


def test_the_control_form_trains_without_a_table():
    data, *_ = world()
    config = knowledge_config("pair_attention", table=None)
    torch.manual_seed(0)
    model = embedding.build_model(config, data)
    assert model.context_token is None
    result = embedding.train(model, data, config)
    assert np.isfinite(result["controls"]["no_context"]).all()


def test_each_knowledge_arm_is_the_default_with_one_knowledge_context(
    tmp_path: Path,
):
    """SL protocol §11: an arm differs from the default (the linear head) only in
    ``model.knowledge_context``."""
    base = embedding.load_config(Path("configs/sl/head_linear.yaml"))
    assert base["model"]["knowledge_context"] is None
    table = "data/sl_gene_in_line/v2/line_inputs/cellosaurus_text.parquet"
    arms = {
        "adapter": ("adapter", table, 64, False, 0.01),
        "bilinear": ("bilinear", table, 64, False, 0.01),
        "attention": ("attention", table, 64, False, 0.01),
        "attention_joint": ("attention", table, 64, True, None),
        "attention_full_text": ("attention", table, None, False, 0.1),
        "pair_attention": ("pair_attention", table, 64, False, None),
        "pair_attention_no_text": ("pair_attention", None, None, False, None),
    }
    keys = ("form", "table", "components", "joint", "weight_decay")
    for name, values in arms.items():
        arm = embedding.load_config(Path(f"configs/sl/knowledge_{name}.yaml"))
        spec = dict(zip(keys, values))
        assert arm == base | {"model": base["model"] | {"knowledge_context": spec}}
    text = Path("configs/sl/knowledge_attention.yaml").read_text()
    for old, new in (
        ("form: attention", "form: film"),
        ("form: attention", "form: pair_attention"),
        ("weight_decay: 0.01", "weight_decay: null"),
        ("joint: false", "joint: true"),
        (f"table: {table}", "table: null, more: 1"),
        ("form: attention", "form: adapter, table: null"),
        ("line_term: null", "line_term: {}"),
    ):
        assert old in text
        (tmp_path / "bad.yaml").write_text(text.replace(old, new))
        with pytest.raises(ValueError, match="knowledge_context|line_term"):
            embedding.load_config(tmp_path / "bad.yaml")


def test_each_input_arm_is_the_base_with_one_more_input():
    """SL protocol §23: an arm of the context input study differs from the base
    (the linear head) only in one context input or one gene-level context input."""
    from src.model.sl_embedding import GENE_MERGES, CONTEXT_MERGES

    base = embedding.load_config(Path("configs/sl/head_linear.yaml"))
    tables = "data/sl_gene_in_line/v2/line_inputs"
    for name, file, components in (("context_text", "cellosaurus_text", 64),
                                   ("lineage", "lineage", None)):  # fmt: skip
        for merge in CONTEXT_MERGES:
            arm = embedding.load_config(Path(f"configs/sl/{name}_{merge}.yaml"))
            spec = {"table": f"{tables}/{file}.parquet", "components": components,
                    "merge": merge}  # fmt: skip
            expected = copy.deepcopy(base)
            expected["model"]["context_inputs"] = {name: spec}
            assert arm == expected
    for name in ("depmap_mutation", "depmap_copy_number"):
        for merge in GENE_MERGES:
            arm = embedding.load_config(Path(f"configs/sl/{name}_{merge}.yaml"))
            spec = {"cache": f"data/sl_gene_in_line/v2/{name}", "merge": merge}
            expected = copy.deepcopy(base)
            expected["model"]["gene_context_inputs"] = {name: spec}
            assert arm == expected
    # the seven context sources: a context input as a gated sum, a gene-level context
    # input added
    tables = {"dna_signatures": None, "rppa": 32, "metabolites": 32, "mirna": 32,
              "histone": 32}  # fmt: skip
    for name, components in tables.items():
        arm = embedding.load_config(Path(f"configs/sl/{name}_gate.yaml"))
        assert arm["model"]["context_inputs"][name]["components"] == components
        assert arm["model"]["context_inputs"][name]["merge"] == "gate"
        assert arm | {"model": base["model"]} == base
    for name in ("protein_abundance", "promoter_methylation"):
        arm = embedding.load_config(Path(f"configs/sl/{name}_add.yaml"))
        spec = {"cache": f"data/sl_gene_in_line/v2/{name}", "merge": "add"}
        assert arm["model"]["gene_context_inputs"] == {name: spec}
        assert arm | {"model": base["model"]} == base


def test_scoring_runs_the_model_in_evaluation_mode_and_sets_the_mode_again():
    """SL protocol §12: a scoring function has no gradient and no dropout, also
    when it is called in the middle of a training loop or raises."""
    layer = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.5))

    @embedding.scoring
    def score(model: torch.nn.Module, fail: bool = False) -> tuple[bool, bool]:
        if fail:
            raise RuntimeError("stop")
        return model.training, torch.is_grad_enabled()

    assert layer.training and score(layer) == (False, False)
    assert layer.training and torch.is_grad_enabled()
    with pytest.raises(RuntimeError):
        score(layer, fail=True)
    assert layer.training
    layer.eval()
    score(layer)
    assert not layer.training
    for name in ("predict_dependency", "pair_scores", "basal_input_controls",
                 "line_term_scores"):  # fmt: skip
        assert getattr(embedding, name).__wrapped__ is not None


def test_each_review_arm_is_the_default_with_one_change():
    """SL protocol §12: the two training arms change only the gradient norm limit
    and the input norm; the pair-level arm only the components of the text."""
    base = embedding.load_config(Path("configs/sl/head_linear.yaml"))
    clipped = {stage: base[stage] | {"clip_norm": 1.0}
               for stage in ("stage_one", "stage_two")}  # fmt: skip
    assert embedding.load_config(Path("configs/sl/review_clip.yaml")) == (
        base | clipped
    )
    one = embedding.load_config(Path("configs/sl/review_clip_stage_one.yaml"))
    assert one == base | {"stage_one": clipped["stage_one"]}
    both = embedding.load_config(Path("configs/sl/review_clip_input_norm.yaml"))
    assert both == base | clipped | {"model": base["model"] | {"input_norm": True}}
    pair = embedding.load_config(Path("configs/sl/knowledge_pair_attention.yaml"))
    small = embedding.load_config(Path("configs/sl/review_pair_attention_8pc.yaml"))
    spec = pair["model"]["knowledge_context"] | {"components": 8}
    assert small == pair | {"model": pair["model"] | {"knowledge_context": spec}}


def test_a_clip_norm_limits_the_gradient_of_each_step(monkeypatch):
    """SL protocol §12: stage one, stage two and the line term clip to their
    ``clip_norm``; ``null`` clips nothing."""
    data, *_ = world()
    seen = []
    clip = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(
        torch.nn.utils, "clip_grad_norm_",
        lambda parameters, norm, **options: seen.append(norm)
        or clip(parameters, norm, **options),
    )  # fmt: skip
    short = {"max_epochs": 1}
    plain = LINE_CONFIG | {"stage_one": CONFIG["stage_one"] | short,
                           "stage_two": CONFIG["stage_two"] | short}  # fmt: skip
    torch.manual_seed(0)
    embedding.train(embedding.build_model(plain, data), data, plain)
    assert not seen
    config = plain | {"stage_one": plain["stage_one"] | {"clip_norm": 0.5},
                      "stage_two": plain["stage_two"] | {"clip_norm": 2.0}}  # fmt: skip
    torch.manual_seed(0)
    model = embedding.build_model(config, data)
    result = embedding.train(model, data, config)
    assert {0.5, 2.0} == set(seen)
    assert np.isfinite(result["line_term"]["scores"]).all()
    # one step of stage one: the gradient norm is at the limit or below it
    generator = torch.Generator().manual_seed(0)
    loss = embedding.dependency_loss(
        model, data, torch.arange(len(data.genes), device=data.device), data.fit,
        config, generator,
    )  # fmt: skip
    loss.backward()
    backbone = model.backbone()
    embedding.clip(backbone, 1.0e-3)
    norm = torch.cat([p.grad.flatten() for p in backbone if p.grad is not None]).norm()
    assert float(norm) <= 1.0e-3 * 1.001


def test_stage_two_keeps_the_weight_decay_of_the_knowledge_context():
    """SL protocol §12: when the whole model trains, the context token map and the
    form are a parameter group with the knowledge context's weight decay."""
    plain_data, *_ = world()
    lines = len(plain_data.lines)
    text = torch.cat([plain_data.expression[:, :3], torch.ones(lines, 1)], dim=1)
    data = dataclasses.replace(plain_data, knowledge=text)
    config = knowledge_config("attention")
    config["model"]["knowledge_context"]["weight_decay"] = 0.1
    model = embedding.build_model(config, data)
    own = {id(p) for p in model.knowledge_parameters()}

    def ids(group: dict) -> set[int]:
        return {id(p) for p in group["params"]}

    head, knowledge, backbone = embedding.pair_groups(model, config, True, False)
    assert ids(knowledge) == own and knowledge["weight_decay"] == 0.1
    assert "weight_decay" not in head and "weight_decay" not in backbone
    assert not ids(backbone) & own
    assert ids(head) | own | ids(backbone) == {id(p) for p in model.head_parameters()
                                               + model.backbone()}  # fmt: skip
    assert len(embedding.pair_groups(model, config, False, False)) == 1
    # joint training and the pair-level form have no weight decay of their own
    for form, joint in (("attention", True), ("pair_attention", False)):
        config = knowledge_config(form, joint)
        model = embedding.build_model(config, data)
        assert len(embedding.pair_groups(model, config, True, False)) == 2


def test_a_gradient_over_the_limit_is_finite_and_bounded_or_an_error():
    """SL protocol §12: the optimizer gets a finite gradient at the limit; an
    infinite entry, or a norm that overflows, stops the step."""
    weight = torch.nn.Parameter(torch.zeros(2))
    weight.grad = torch.tensor([300.0, 400.0])
    embedding.clip([weight], 1.0)
    assert torch.isfinite(weight.grad).all()
    assert float(weight.grad.norm()) == pytest.approx(1.0, rel=1e-4)
    for gradient in ([1.0, float("inf")], [3e30, 4e30], [float("nan"), 0.0]):
        weight.grad = torch.tensor(gradient)
        with pytest.raises(RuntimeError, match="non-finite"):
            embedding.clip([weight], 1.0)
    with pytest.raises(FloatingPointError, match="stage one, epoch 2"):
        embedding.finite_loss(torch.tensor(float("nan")), "stage one, epoch 2")


def test_a_score_that_is_not_finite_stops_the_selection(monkeypatch):
    """SL protocol §12: the metrics leave a row without a finite score out, so a
    NaN in one validation line would select an epoch on the other lines. The model's
    scoring refuses it and names the line."""
    data, *_ = world()
    torch.manual_seed(0)
    model = embedding.build_model(CONFIG, data)
    pairs = embedding.pair_rows(data, CONFIG)
    every = np.arange(len(data.rows))
    assert np.isfinite(embedding.pair_scores(model, data, pairs, every, CONFIG)).all()
    line = int(pairs.line[0])
    real = model.pair

    def broken(u_a, u_b, combinatorial, tokens, *rest):
        out = real(u_a, u_b, combinatorial, tokens, *rest)
        return out + float("nan") if tokens is bad else out

    bad = embedding.one_line(model, data, line, None, None)
    monkeypatch.setattr(model, "pair", broken)
    with pytest.raises(FloatingPointError, match=data.lines[line]):
        embedding.pair_scores(
            model, data, pairs, every, CONFIG,
            lambda at: bad if at == line else embedding.one_line(
                model, data, at, None, None
            ),
        )  # fmt: skip


def test_the_no_cells_control_keeps_the_mean_token_decision_of_the_line():
    """SL protocol §12: a line that reads its cells alone (a mean token dropout of
    1) has no basal mean token; without its cells it still has none, and the
    control draws no random number."""
    data, *_ = world()
    alone = dataclasses.replace(data, mean_token_dropout=1.0)
    torch.manual_seed(0)
    model = embedding.build_model(CONFIG, alone)
    torch.nn.init.normal_(model.mean_token[-1].weight, std=0.5)
    counts = (alone.offsets[1:] - alone.offsets[:-1]).tolist()
    line = next(i for i, count in enumerate(counts) if count)
    state = torch.random.get_rng_state()
    control = embedding.one_line(model, alone, line, None, None, with_cells=False)
    assert torch.equal(state, torch.random.get_rng_state())
    assert control.cells is None and control.mean.abs().sum() == 0
    own = embedding.one_line(model, alone, line, None, None)
    assert own.cells is not None and own.mean.abs().sum() == 0
    # the default keeps the token with and without the cells
    kept = embedding.one_line(model, data, line, None, None, with_cells=False)
    assert kept.cells is None and kept.mean.abs().sum() > 0


def test_the_reference_input_has_no_mean_token_when_no_line_reads_one():
    """SL protocol §16: in a model whose lines all read their cells alone, the
    reference input of the head in two parts is the ``no_cells`` control, and the
    basal mean token map gets no gradient from stage two."""
    data, *_ = world()
    lines = len(data.lines)
    cells = torch.randn(lines, 8, generator=torch.Generator().manual_seed(0))
    alone = dataclasses.replace(
        data, cells=cells, offsets=torch.arange(lines + 1), mean_token_dropout=1.0
    )
    config = TWO_PART_CONFIG | {
        "model": TWO_PART_CONFIG["model"] | {"fusion": "adapter"},
        "cells": {"per_step": 6, "dropout": 0.0},
    }
    torch.manual_seed(0)
    model = embedding.build_model(config, alone)
    for layer in (model.mean_token[-1], model.cell_token[-1],
                  model.fusion["adapter"][-1]):  # fmt: skip
        torch.nn.init.normal_(layer.weight, std=0.5)
    assert not embedding.reference_line(model, alone).mean.any()
    pairs = embedding.pair_rows(alone, config)
    controls = embedding.basal_input_controls(model, alone, pairs, config)
    assert np.array_equal(controls["mean_input"], controls["no_cells"])
    assert not np.allclose(
        controls["mean_input"],
        embedding.pair_scores(model, alone, pairs, np.arange(len(alone.rows)), config),
        atol=1e-3,
    )
    embedding.pair_loss(
        model, alone, pairs, config, torch.Generator().manual_seed(0)
    ).backward()
    assert model.head[1].weight.grad.abs().max() > 1e-4
    assert not model.mean_token[-1].weight.grad.any()
    # a model in which a line reads the token keeps it on the reference input: the
    # default, and a mean token dropout of 1 with bulk-only lines (native routing)
    for kept in (data, dataclasses.replace(data, mean_token_dropout=1.0)):
        assert embedding.reference_line(model, kept).mean.any()


def test_each_part_of_the_training_has_its_own_generator(monkeypatch):
    """SL protocol §12: the draws of stage two do not change with the number of
    epochs of stage one."""
    data, *_ = world()
    firsts = []
    fit = embedding.fit_pairs

    def recorded(model, data, pairs, config, generator, *rest):
        firsts.append(int(torch.randint(1 << 30, (), generator=generator)))
        return fit(model, data, pairs, config, generator, *rest)

    monkeypatch.setattr(embedding, "fit_pairs", recorded)
    for epochs in (1, 3):
        one = CONFIG["stage_one"] | {"max_epochs": epochs}
        two = CONFIG["stage_two"] | {"max_epochs": 1}
        config = CONFIG | {"stage_one": one, "stage_two": two}
        torch.manual_seed(0)
        embedding.train(embedding.build_model(config, data), data, config)
    assert firsts[:2] == firsts[2:] and firsts[0] != firsts[1]


def test_a_covariate_without_rank_removes_no_direction():
    """SL protocol §12: a constant depth removes nothing from the cells, and a
    repeated covariate removes what one copy removes."""
    values = np.random.default_rng(0).normal(size=(40, 6))
    values = values - values.mean(axis=0)
    constant = np.ones((40, 2))
    assert np.allclose(embedding.without_covariates(values, constant), values)
    depth = np.random.default_rng(1).normal(size=(40, 1))
    once = embedding.without_covariates(values, depth)
    twice = embedding.without_covariates(values, np.hstack([depth, 2 * depth]))
    assert np.allclose(once, twice)
    assert np.abs((depth - depth.mean()).T @ once).max() < 1e-9
    assert not np.allclose(once, values)


def test_context_components_without_variance_are_refused(tmp_path: Path):
    """SL protocol §12: as many components as fit lines leaves one direction
    without variance; scaling it to an SD of 1 would give values that are not
    finite."""
    lines = [f"L{i}" for i in range(4)]
    frame = pd.DataFrame(
        np.random.default_rng(0).normal(size=(4, 6)), index=lines,
        columns=[f"c{i}" for i in range(6)],
    )  # fmt: skip
    path = tmp_path / "input.parquet"
    frame.to_parquet(path)
    assert np.isfinite(embedding.read_context_input(path, lines, lines, 3)).all()
    with pytest.raises(ValueError, match="have a variance"):
        embedding.read_context_input(path, lines, lines, 4)


ROUTED_CONFIG = CONFIG | {
    "model": CONFIG["model"]
    | {"head": "linear", "fusion": "adapter", "mean_token_fusion": "film"},
    "cells": {"per_step": 6, "dropout": 0.0},
}


def routed_world(weight: float) -> embedding.Data:
    """``world`` with the native routing (a line with cells reads its cells alone)
    and the alignment: 30 fit lines with cells have the two inputs, the 8 SL
    training lines are the check lines, 10 more fit lines with cells are held out
    of the loss, and no bulk-only SL training line."""
    data, *_ = world()
    return dataclasses.replace(
        data,
        mean_token_dropout=1.0,
        alignment=weight,
        paired=torch.arange(30),
        paired_held=torch.arange(30, 40),
        paired_check=data.stop,
        bulk_stop=torch.tensor([], dtype=torch.long),
    )


def test_the_alignment_loss_starts_at_zero_and_trains_the_bulk_read_alone():
    """SL protocol §13: the two reads start equal; the loss sends a gradient to the
    basal mean token map and its fusion, and to nothing the cells' read holds."""
    lines, genes = torch.arange(20, 50), torch.arange(30)  # 10 lines with both
    torch.manual_seed(0)
    model = embedding.build_model(ROUTED_CONFIG, routed_world(1.0))

    def loss(weight: float) -> torch.Tensor:
        generator = torch.Generator().manual_seed(0)
        return embedding.dependency_loss(
            model, routed_world(weight), genes, lines, ROUTED_CONFIG, generator
        )

    assert torch.equal(loss(1.0), loss(0.0))  # untrained: the part of the line is 0
    for layer in (model.mean_token[-1], model.cell_token[-1],
                  model.fusion["adapter"][-1]):  # fmt: skip
        torch.nn.init.normal_(layer.weight, std=0.5)
    alignment = loss(1.0) - loss(0.0)
    assert 0 < alignment < 2  # the loss has no unit: from 0 to 2
    alignment.backward()
    moved = {name for name, p in model.named_parameters()
             if p.grad is not None and p.grad.abs().sum() > 0}  # fmt: skip
    assert moved and all(
        name.startswith(("mean_token.", "mean_fusion.")) for name in moved
    )
    assert {"mean_token.0.weight", "mean_fusion.scale.weight"} <= moved
    # a block without a line with the two inputs has no alignment loss
    bulk_only = torch.arange(56, 96)
    generator = torch.Generator().manual_seed(0)
    plain = embedding.dependency_loss(
        model, routed_world(0.0), genes, bulk_only, ROUTED_CONFIG, generator
    )
    generator = torch.Generator().manual_seed(0)
    assert torch.equal(plain, embedding.dependency_loss(
        model, routed_world(1.0), genes, bulk_only, ROUTED_CONFIG, generator
    ))  # fmt: skip


def test_the_alignment_loss_moves_the_bulk_read_to_the_read_of_the_cells():
    """The check lines are never in the loss: with it, the bulk read of such a line
    is nearer to the read of its own cells than without it."""
    own = {}
    for weight in (0.0, 1.0):
        data = routed_world(weight)
        torch.manual_seed(0)
        model = embedding.build_model(ROUTED_CONFIG, data)
        history = embedding.fit_dependency(
            model, data, ROUTED_CONFIG, torch.Generator().manual_seed(0)
        )
        assert history[0]["alignment"]["fit"]["lines"] == 30
        assert history[0]["alignment"]["held"]["lines"] == 10
        assert history[0]["bulk_stop_loss"] is None
        record = embedding.alignment_telemetry(model, data, data.paired_check)
        assert record["lines"] == 8 and all(
            math.isfinite(value) for value in record.values()
        )
        assert record["cells_constant"] == record["bulk_constant"] == 0.0
        own[weight] = record["own"] - record["other"]
        tables = embedding.alignment_tables(
            {"alignment": history[-1]["alignment"], "stage_one_history": history,
             "stage_one_by_input": {"cells": {"lines": 8, "line_spearman": 0.1},
                                    "bulk_only": {"lines": 0}}}
        )  # fmt: skip
        assert any(line.startswith("| Fit lines") for line in tables)
    assert own[1.0] > own[0.0] + 0.1
    assert embedding.alignment_telemetry(model, data, data.paired_check[:1]) is None
    assert embedding.alignment_tables({"alignment": None}) == []


def test_each_native_routing_arm_is_the_arm_before_with_one_change(tmp_path: Path):
    """SL protocol §13: the first arm is Tx1 alone with the adapter, without the
    pseudo-cells and with the input norm; each next arm changes one key."""
    load = embedding.load_config
    parent = load(Path("configs/sl/fusion_cell_mean_adapter.yaml"))
    shared = load(Path("configs/sl/native_routing_shared_adapter.yaml"))
    assert shared == parent | {
        "bulk_cell_embeddings": None,
        "alignment": {"weight": 0.0, "components": 64},
        "model": parent["model"] | {"input_norm": True, "state_norm": True},
    }
    both = load(Path("configs/sl/native_routing_shared_adapter_alignment.yaml"))
    assert both == shared | {"alignment": {"weight": 1.0, "components": 64}}
    default = load(Path("configs/sl/head_linear.yaml"))
    assert load(Path("configs/sl/head_linear_state_norm.yaml")) == default | {
        "model": default["model"] | {"state_norm": True}
    }
    normed = load(Path("configs/sl/fusion_cell_mean_adapter_state_norm.yaml"))
    assert normed == parent | {"model": parent["model"] | {"state_norm": True}}
    plain = load(Path("configs/sl/native_routing_no_alignment.yaml"))
    film = {"model": shared["model"] | {"mean_token_fusion": "film"}}
    assert plain == shared | film
    aligned = load(Path("configs/sl/native_routing.yaml"))
    assert aligned == plain | {"alignment": {"weight": 1.0, "components": 64}}
    text = load(Path("configs/sl/native_routing_text.yaml"))
    knowledge = load(Path("configs/sl/knowledge_adapter.yaml"))["model"]
    assert text == aligned | {
        "model": aligned["model"]
        | {"knowledge_context": knowledge["knowledge_context"]}
    }
    source = Path("configs/sl/native_routing.yaml").read_text()
    for old, new, message in (
        ("mean_token_dropout: 1.0", "mean_token_dropout: 0.5", "one basal input"),
        ("weight: 1.0", "weight: -1", "alignment.weight"),
        ("components: 64", "components: 0", "alignment.components"),
        ("mean_token_fusion: film", "mean_token_fusion: sum", "mean_token_fusion"),
    ):
        assert old in source
        (tmp_path / "bad.yaml").write_text(source.replace(old, new))
        with pytest.raises(ValueError, match=message):
            load(tmp_path / "bad.yaml")


def test_the_averaged_weights_are_scored_and_kept(tmp_path: Path):
    """SL protocol §14: with ``stage_two.ema_decay`` the epoch kept holds the
    average of the trained weights, validation scored it, and the model goes on
    from the weights of the last step."""
    data, *_ = world()
    stage_two = CONFIG["stage_two"] | {"ema_decay": 0.9, "max_epochs": 2}
    config = CONFIG | {"stage_two": stage_two}
    torch.manual_seed(0)
    model = embedding.build_model(config, data)
    pairs = embedding.pair_rows(data, config)
    generator = torch.Generator().manual_seed(0)
    state, best, history = embedding.fit_pairs(
        model, data, pairs, config, generator, None
    )
    last = copy.deepcopy(model.state_dict())
    assert any(not torch.equal(state[k], last[k]) for k in state)
    model.load_state_dict(state)
    val = np.flatnonzero((data.rows["split"] == "val").to_numpy())
    scores = embedding.pair_scores(model, data, pairs, val, config)
    held = sl_metrics(data.rows.iloc[val], scores, 20)["val"]
    assert (
        held[embedding.SELECT]
        == best
        == max(r[f"val_{embedding.SELECT}"] for r in history)
    )
    # the arm is the default with the one key; a decay of 1 or more is refused
    base = embedding.load_config(Path("configs/sl/head_linear.yaml"))
    arm = embedding.load_config(Path("configs/sl/ema_stage_two.yaml"))
    assert arm == base | {"stage_two": base["stage_two"] | {"ema_decay": 0.999}}
    text = Path("configs/sl/ema_stage_two.yaml").read_text()
    assert "ema_decay: 0.999" in text
    (tmp_path / "bad.yaml").write_text(text.replace("decay: 0.999", "decay: 1.5"))
    with pytest.raises(ValueError, match="ema_decay"):
        embedding.load_config(tmp_path / "bad.yaml")


def test_line_dependence_counts_the_lines_the_score_does_not_read():
    """A line whose score is the same on another line's input is an equal line."""
    rows = pd.DataFrame({"split": ["val"] * 6 + ["test"] * 3,
                         "model_id": list("AAABBBCCC")})  # fmt: skip
    own = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 3.0, 1.0, 2.0])
    other = np.array([1.0, 2.0, 3.0, 3.0, 2.0, 1.0, 3.0, 1.0, 2.5])
    out = embedding.line_dependence(rows, own, other)
    assert out["val"] == {"lines": 2, "spearman": 0.0, "equal_lines": 1}
    assert out["test"]["equal_lines"] == 0 and out["test"]["spearman"] == 1.0


def test_principal_components_are_fitted_and_scaled_on_the_named_lines():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        rng.normal(size=(12, 6)) @ rng.normal(size=(6, 6)),
        index=[f"L{i}" for i in range(12)], columns=list("ABCDEF"),
    )  # fmt: skip
    lines = list(frame.index[:8])
    out = embedding.principal_components(frame, lines, 3)
    assert out.shape == (12, 3) and list(out.index) == list(frame.index)
    assert np.allclose(out.loc[lines].std(axis=0, ddof=0), 1.0)
    assert np.allclose(out.loc[lines].mean(axis=0), 0.0, atol=1e-9)
    # a line outside the named lines does not change the components of the others
    moved = frame.copy()
    moved.loc["L11"] += 100.0
    again = embedding.principal_components(moved, lines, 3)
    assert np.allclose(again.loc[lines], out.loc[lines])
    with pytest.raises(ValueError, match="components"):
        embedding.principal_components(frame, lines, 9)


TX1_CONFIG = CONFIG | {
    "model": CONFIG["model"] | {"head": "linear", "fusion": "gated", "state_norm": True,
                                "cell_token_zero_start": False},
    "stage_one": CONFIG["stage_one"] | {"basal_weight_decay": 0.1, "max_epochs": 2},
}  # fmt: skip


def test_the_basal_part_trains_the_basal_read_alone():
    """SL protocol §15: in its own part of stage one the basal read trains on the
    gene vectors as they are; the weight decay of the basal read is its own, with
    none on a bias or a norm gain, in the two stages."""
    data, *_ = world()
    torch.manual_seed(0)
    model = embedding.build_model(TX1_CONFIG, data)
    before = copy.deepcopy(model.state_dict())
    basal = {id(p) for p in model.basal_parameters()}
    history = embedding.fit_dependency(
        model, data, TX1_CONFIG, torch.Generator().manual_seed(0),
        model.basal_parameters(), learning_rate=1.0e-2,
    )  # fmt: skip
    assert history[-1]["epoch"] >= 1
    after = model.state_dict()
    names = {name for name, p in model.named_parameters() if id(p) in basal}
    moved = {name for name in before if not torch.equal(before[name], after[name])}
    assert moved and moved <= names
    assert {"cell_token.1.weight", "fusion.out.weight"} <= moved
    assert all(p.requires_grad for p in model.parameters())
    # the groups: the basal read's weights at 0.1, its biases and gains at 0
    groups = embedding.basal_groups(model, model.backbone(), 0.1, lr=1.0e-4)
    assert [g.get("weight_decay") for g in groups] == [None, 0.1, 0.0]
    assert all(g["lr"] == 1.0e-4 for g in groups)
    assert all(p.ndim > 1 and id(p) in basal for p in groups[1]["params"])
    assert all(p.ndim <= 1 and id(p) in basal for p in groups[2]["params"])
    assert not {id(p) for p in groups[0]["params"]} & basal
    assert len(embedding.basal_groups(model, model.backbone(), None)) == 1
    stage_two = embedding.pair_groups(model, TX1_CONFIG, True, False)
    assert [g.get("weight_decay") for g in stage_two] == [None, None, 0.1, 0.0]


def test_the_warm_up_raises_the_learning_rate_in_a_line(monkeypatch):
    data, *_ = world()
    rates = []
    step = torch.optim.AdamW.step

    def recorded(self, *args, **kwargs):
        rates.append(self.param_groups[0]["lr"])
        return step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", recorded)
    stage_one = CONFIG["stage_one"] | {"warmup_steps": 4, "max_epochs": 1}
    config = CONFIG | {"stage_one": stage_one}
    torch.manual_seed(0)
    model = embedding.build_model(config, data)
    embedding.fit_dependency(model, data, config, torch.Generator().manual_seed(0))
    assert np.allclose(rates[:5], [0.0025, 0.005, 0.0075, 0.01, 0.01])
    assert set(rates[4:]) == {0.01}


def test_each_tx1_arm_is_tx1_alone_with_the_changes_of_the_study(tmp_path: Path):
    """SL protocol §15: every arm has the same changes of the basal read; the arms
    differ in the fusion and in the part of the basal read."""
    load = embedding.load_config
    parent = load(Path("configs/sl/fusion_cell_mean_adapter.yaml"))
    common = {
        "cells": parent["cells"] | {"components": 64},
        "model": parent["model"] | {"state_norm": True,
                                    "cell_token_zero_start": False},
        "stage_one": parent["stage_one"] | {"warmup_steps": 500,
                                            "basal_weight_decay": 0.1},
    }  # fmt: skip
    assert load(Path("configs/sl/tx1_adapter.yaml")) == parent | common
    for fusion in ("film", "bilinear", "gated", "loading"):
        arm = load(Path(f"configs/sl/tx1_{fusion}.yaml"))
        assert arm == parent | common | {"model": common["model"] | {"fusion": fusion}}
    gated = load(Path("configs/sl/tx1_gated.yaml"))
    for name, rate in (("tx1_gated_basal_part", 3.0e-4),
                       ("tx1_gated_basal_part_fast", 1.0e-3)):  # fmt: skip
        part = gated["stage_one"] | {"basal_part": {"learning_rate": rate}}
        assert load(Path(f"configs/sl/{name}.yaml")) == gated | {"stage_one": part}
    text = Path("configs/sl/tx1_gated.yaml").read_text()
    for old, new, message in (
        ("components: 64", "components: 0", "cells.components"),
        ("warmup_steps: 500", "warmup_steps: -1", "warmup_steps"),
        ("basal_weight_decay: 0.1", "basal_weight_decay: -1", "basal_weight_decay"),
        ("fusion: gated", "fusion: gate", "fusion"),
        ("cell_token_zero_start: false", "cell_token_zero_start: true", "gated"),
    ):
        assert old in text
        (tmp_path / "bad.yaml").write_text(text.replace(old, new))
        with pytest.raises(ValueError, match=message):
            load(tmp_path / "bad.yaml")


TWO_PART_CONFIG = CONFIG | {"model": CONFIG["model"] | {"head": "decoupled"}}
TWO_PART_CROSS_CONFIG = TWO_PART_CONFIG | {
    "stage_two": CONFIG["stage_two"]
    | {"cross_line": {"weight": 0.1, "examples_per_step": 32}}
}


def test_the_head_in_two_parts_scores_the_pair_alone_on_the_mean_input():
    """SL protocol §16: the untrained head in two parts is the linear head; after a
    training, the ``mean_input`` control is one score for each pair in every line,
    and the score itself changes with the line."""
    data, *_ = world()
    linear = CONFIG | {"model": CONFIG["model"] | {"head": "linear"}}
    pairs = embedding.pair_rows(data, TWO_PART_CONFIG)
    every = np.arange(len(data.rows))
    scores = []
    for config in (linear, TWO_PART_CONFIG):
        torch.manual_seed(0)
        model = embedding.build_model(config, data)
        torch.nn.init.normal_(model.mean_token[-1].weight, std=0.5)
        scores.append(embedding.pair_scores(model, data, pairs, every, config))
    assert np.allclose(scores[0], scores[1], atol=1e-5)
    assert embedding.head_parts(model) == pytest.approx(
        {"line_part_ratio": 1.0, "cosine": 1.0}
    )
    assert embedding.head_parts(embedding.build_model(linear, data)) is None
    result = embedding.train(model, data, TWO_PART_CONFIG)
    rows = data.rows.assign(
        own=result["scores"], prior=result["controls"]["mean_input"]
    )
    by_pair = rows.groupby(["a", "b"])
    assert (by_pair["model_id"].nunique() > 1).any()
    spread = by_pair["prior"].agg(lambda x: x.max() - x.min())
    assert spread.max() < 1e-4
    assert by_pair["own"].agg(lambda x: x.max() - x.min()).max() > 1e-2
    metrics = sl_metrics(rows, result["scores"], 20)
    assert metrics["test"]["auroc"] > 0.6


def test_the_cross_line_loss_of_stage_two_reads_the_line_part_alone():
    """With the head in two parts, the cross-line loss is log 2 for a model that
    does not read the line, and its gradient does not reach the first part."""
    data, *_ = world()
    torch.manual_seed(0)
    model = embedding.build_model(TWO_PART_CROSS_CONFIG, data)  # untrained: V = 0
    pairs = embedding.pair_rows(data, TWO_PART_CROSS_CONFIG)
    assert pairs.cross and not embedding.pair_rows(data, TWO_PART_CONFIG).cross

    def loss(config: dict) -> torch.Tensor:
        return embedding.pair_loss(
            model, data, pairs, config, torch.Generator().manual_seed(0)
        )

    gap = float(loss(TWO_PART_CROSS_CONFIG) - loss(TWO_PART_CONFIG))
    assert abs(gap - 0.1 * math.log(2)) < 1e-6
    torch.nn.init.normal_(model.mean_token[-1].weight, std=0.5)
    (loss(TWO_PART_CROSS_CONFIG) - loss(TWO_PART_CONFIG)).backward()
    # the two binary cross-entropy terms cancel but for the rounding
    assert model.head[0].weight.grad.abs().max() < 1e-6
    assert model.head[1].weight.grad.abs().max() > 1e-4
    state, _, history = embedding.fit_pairs(
        model, data, pairs, TWO_PART_CROSS_CONFIG, torch.Generator().manual_seed(1),
        None,
    )  # fmt: skip
    assert history and all(torch.isfinite(v).all() for v in state.values())


def test_the_pair_features_are_a_difference_from_the_reference_input():
    """SL protocol §16: the features are zero on the reference input, change with
    the line's expression of a paralog, and train a term that starts at zero."""
    from types import SimpleNamespace

    data, *_ = world()
    rng = np.random.default_rng(0)
    wide = np.concatenate([rng.normal(size=(16, 30, 2)), np.ones((16, 30, 1))], axis=2)
    wide = np.concatenate([wide, np.zeros((16, 1, 3))], axis=1)
    reference = SimpleNamespace(
        paralogs=pd.DataFrame({"gene": ["G0"], "paralog": ["G2"], "identity": [50.0]}),
        complexes=pd.DataFrame({"complex_id": [1, 1], "gene": ["G0", "G1"]}),
    )
    data = dataclasses.replace(
        data,
        pair_wide=torch.tensor(wide, dtype=torch.float16),
        pair_index={k: torch.from_numpy(v) for k, v in
                    embedding.pair_index(data.genes, reference).items()},
    )  # fmt: skip
    config = TWO_PART_CONFIG | {
        "model": TWO_PART_CONFIG["model"] | {"pair_features": {"wide_expression": "-"}}
    }
    torch.manual_seed(0)
    model = embedding.build_model(config, data)
    torch.manual_seed(0)
    plain = embedding.build_model(TWO_PART_CONFIG, data)
    for name, value in plain.state_dict().items():  # no layer starts another way
        assert torch.equal(value, model.state_dict()[name]), name
    assert not model.pair_term.weight.any()
    torch.nn.init.normal_(model.mean_token[-1].weight, std=0.5)
    line = data.lines.index("train0")
    a, b, flag = torch.tensor([0, 3]), torch.tensor([1, 4]), torch.tensor([True, True])

    def features(tokens) -> torch.Tensor:
        with torch.no_grad():
            u = model.gene_vectors()
            return embedding.line_features(model, data, u, tokens, config)(a, b, flag)

    own = embedding.one_line(model, data, line, None, None)
    assert own.reference is not None and "wide_expression" in own.genes
    assert not features(embedding.reference_line(model, data)).any()
    before = features(own)
    data.pair_wide[int(data.in_line_at[line]), 2, 0] += 3.0  # G2, a paralog of G0
    after = features(embedding.one_line(model, data, line, None, None))
    assert (before[0] != after[0]).any() and torch.equal(before[1], after[1])
    with pytest.raises(ValueError, match="wide expression"):
        embedding.one_line(model, data, data.lines.index("C0"), None, None)
    pairs = embedding.pair_rows(data, config)
    every = np.arange(len(data.rows))
    start = embedding.pair_scores(model, data, pairs, every, config)
    controls = embedding.basal_input_controls(model, data, pairs, config)
    torch.nn.init.normal_(model.pair_term.weight, std=0.5)
    moved = embedding.pair_scores(model, data, pairs, every, config)
    assert not np.allclose(start, moved, atol=1e-3)
    # the reference input reads no feature: its score does not change with w_x
    again = embedding.basal_input_controls(model, data, pairs, config)
    assert np.allclose(controls["mean_input"], again["mean_input"], atol=1e-6)
    state, _, history = embedding.fit_pairs(
        model, data, pairs, config, torch.Generator().manual_seed(1), None
    )
    assert history and not torch.equal(
        state["pair_term.weight"], model.pair_term.weight * 0
    )


def test_each_pair_head_arm_is_its_parent_with_the_stated_change(tmp_path: Path):
    """SL protocol §16: the head in two parts on three backbones, and on the default
    with the cross-line loss or with the pair features."""
    load = embedding.load_config

    def two_parts(config: dict) -> dict:
        return config | {"model": config["model"] | {"head": "decoupled"}}

    base = two_parts(load(Path("configs/sl/head_linear.yaml")))
    assert load(Path("configs/sl/head_decoupled.yaml")) == base
    assert load(Path("configs/sl/head_decoupled_cross_line.yaml")) == base | {
        "stage_two": base["stage_two"]
        | {"cross_line": {"weight": 0.1, "examples_per_step": 256}}
    }
    wide = {"wide_expression": "data/sl_gene_in_line/v2/wide_expression"}
    assert load(Path("configs/sl/head_decoupled_pair_features.yaml")) == base | {
        "model": base["model"] | {"pair_features": wide}
    }
    for arm, parent in (("tx1", "fusion_cell_mean_adapter"),
                        ("state_norm", "head_linear_state_norm")):  # fmt: skip
        assert load(Path(f"configs/sl/head_decoupled_{arm}.yaml")) == two_parts(
            load(Path(f"configs/sl/{parent}.yaml"))
        )
    cross = {"weight": 0.1, "examples_per_step": 256}
    tx1_decoupled = load(Path("configs/sl/head_decoupled_tx1.yaml"))
    assert load(Path("configs/sl/head_decoupled_tx1_cross_line.yaml")) == (
        tx1_decoupled
        | {"stage_two": tx1_decoupled["stage_two"] | {"cross_line": cross}}
    )
    assert load(Path("configs/sl/head_decoupled_tx1_pair_features.yaml")) == (
        tx1_decoupled | {"model": tx1_decoupled["model"] | {"pair_features": wide}}
    )
    text_spec = load(Path("configs/sl/knowledge_adapter.yaml"))["model"][
        "knowledge_context"
    ]
    tx1_base = load(Path("configs/sl/fusion_cell_mean_adapter.yaml"))
    tx1_text = tx1_base | {
        "model": tx1_base["model"] | {"knowledge_context": text_spec}
    }
    assert load(Path("configs/sl/head_linear_tx1_text.yaml")) == tx1_text
    tx1_text_decoupled = two_parts(tx1_text)
    assert load(Path("configs/sl/head_decoupled_tx1_text.yaml")) == tx1_text_decoupled
    assert load(Path("configs/sl/head_decoupled_tx1_text_cross_line.yaml")) == (
        tx1_text_decoupled
        | {"stage_two": tx1_text_decoupled["stage_two"] | {"cross_line": cross}}
    )
    assert load(Path("configs/sl/head_decoupled_tx1_text_pair_features.yaml")) == (
        tx1_text_decoupled
        | {"model": tx1_text_decoupled["model"] | {"pair_features": wide}}
    )
    text = Path("configs/sl/head_decoupled_cross_line.yaml").read_text()
    line_term = Path("configs/sl/embedding_direct.yaml").read_text()
    for source, old, new, message in (
        (text, "{weight: 0.1, examples_per_step: 256}", "{weight: 0.1}", "cross_line"),
        (text, "  pair_features: null\n", "", "pair_features"),
        (text, "  pair_features: null", "  pair_features: {cache: x}",
         "pair_features"),
        (line_term, "  ema_decay: null\n  cross_line: null",
         "  ema_decay: null\n  cross_line: {weight: 0.1, examples_per_step: 8}",
         "line_term: null"),
    ):  # fmt: skip
        assert old in source
        (tmp_path / "bad.yaml").write_text(source.replace(old, new, 1))
        with pytest.raises(ValueError, match=message):
            load(tmp_path / "bad.yaml")


def test_decoupled_head_with_tx1_subgroups_text_cross_line_and_pair_features():
    """SL protocol §16 mirror on Tx1 alone and Tx1 + Cellosaurus text: one subgroup
    with mean_token_dropout=1, adapter fusion, conditional-adapter knowledge context,
    decoupled pair head, cross-line loss and pair features work together cleanly."""
    from types import SimpleNamespace

    data, *_ = world()
    rng = np.random.default_rng(7)
    n_lines = len(data.lines)
    # 1 subgroup per line (mean cell embedding), matching Tx1-alone + pseudo-cells
    cells = torch.tensor(rng.normal(size=(n_lines, 5)), dtype=torch.float32)
    offsets = torch.arange(n_lines + 1, dtype=torch.long)
    prior = torch.ones(n_lines, dtype=torch.float32)
    knowledge = torch.cat(
        [torch.tensor(rng.normal(size=(n_lines, 6)), dtype=torch.float32),
         torch.ones(n_lines, 1)],
        dim=1,
    )
    wide = np.concatenate(
        [rng.normal(size=(16, 30, 2)), np.ones((16, 30, 1))], axis=2
    )
    wide = np.concatenate([wide, np.zeros((16, 1, 3))], axis=1)
    reference = SimpleNamespace(
        paralogs=pd.DataFrame({"gene": ["G0"], "paralog": ["G2"], "identity": [50.0]}),
        complexes=pd.DataFrame({"complex_id": [1, 1], "gene": ["G0", "G1"]}),
    )
    data = dataclasses.replace(
        data,
        cells=cells,
        offsets=offsets,
        prior=prior,
        mean_token_dropout=1.0,
        knowledge=knowledge,
        pair_wide=torch.tensor(wide, dtype=torch.float16),
        pair_index={
            k: torch.from_numpy(v)
            for k, v in embedding.pair_index(data.genes, reference).items()
        },
    )
    base_cfg = CONFIG | {
        "model": CONFIG["model"]
        | {
            "head": "decoupled",
            "fusion": "adapter",
            "pair_features": {"wide_expression": "-"},
            "knowledge_context": {
                "table": "-", "components": 6, "form": "adapter",
                "joint": False, "weight_decay": 0.01,
            },
        },
        "cells": {
            "per_step": 4, "dropout": 0.0, "mean_token_dropout": 1.0,
            "subgroups": {"count": 1, "hidden": 16, "heads": 4}, "components": None,
        },
    }
    cross_cfg = base_cfg | {
        "stage_two": base_cfg["stage_two"]
        | {"cross_line": {"weight": 0.1, "examples_per_step": 32}}
    }
    torch.manual_seed(0)
    model = embedding.build_model(cross_cfg, data)
    pairs = embedding.pair_rows(data, cross_cfg)
    # Wake up zero-initialized adapters/tokens to check gradient routing of cross_line
    for p in (
        model.cell_token[-1].weight,
        model.fusion["adapter"][-1].weight,
        model.knowledge["adapter"][-1].weight,
    ):
        torch.nn.init.normal_(p, std=0.3)
    loss_cross = embedding.pair_loss(
        model, data, pairs, cross_cfg, torch.Generator().manual_seed(0)
    )
    loss_plain = embedding.pair_loss(
        model, data, pairs, base_cfg, torch.Generator().manual_seed(0)
    )
    model.zero_grad()
    (loss_cross - loss_plain).backward()
    # s_prior cancels in the cross-line loss; w_d, Tx1 cell map and text adapter train
    assert model.head[0].weight.grad.abs().max() < 1e-5
    assert model.head[1].weight.grad.abs().max() > 1e-4
    assert model.cell_token[-1].weight.grad.abs().max() > 1e-5
    assert model.knowledge["adapter"][-1].weight.grad.abs().max() > 1e-5
    # End-to-end training gives finite scores, knowledge_history, head_parts, controls
    torch.manual_seed(0)
    trained = embedding.build_model(cross_cfg, data)
    result = embedding.train(trained, data, cross_cfg)
    assert result["knowledge_history"] is not None
    expected_controls = {
        "mean_input", "other_line", "no_cells", "pooled_cells", "no_context"
    }
    assert expected_controls <= set(result["controls"])
    parts = embedding.head_parts(trained)
    assert parts is not None and len(parts["pair_features"]) == 12
    # mean_input control is constant per pair across lines (s_prior alone)
    rows = data.rows.assign(prior=result["controls"]["mean_input"])
    spread = rows.groupby(["a", "b"])["prior"].agg(lambda x: x.max() - x.min())
    assert spread.max() < 1e-4


def test_the_centered_head_averages_to_s_pair_over_the_training_lines():
    """SL protocol §17: the mean of a centred head's score over the SL training lines
    equals the ``mean_input`` control (``s_pair``), while different lines differ."""
    data, *_ = world()
    lines = len(data.lines)
    cells = torch.randn(lines, 8, generator=torch.Generator().manual_seed(0))
    alone = dataclasses.replace(
        data,
        cells=cells,
        offsets=torch.arange(lines + 1),
        prior=torch.ones(lines),
        mean_token_dropout=1.0,
    )
    config = CONFIG | {
        "model": CONFIG["model"] | {"head": "centered", "fusion": "adapter"},
        "cells": {
            "per_step": 6, "dropout": 0.0, "mean_token_dropout": 1.0,
            "subgroups": {"count": 1, "hidden": 16, "heads": 4}, "components": None,
        },
    }
    pairs = embedding.pair_rows(alone, config)
    assert alone.training_lines.tolist() == sorted(pairs.draws)
    torch.manual_seed(0)
    model = embedding.build_model(config, alone)
    assert embedding.head_parts(model) == pytest.approx(
        {"line_part_ratio": 1.0, "cosine": 1.0, "residual_ratio": 0.0}
    )
    for layer in (model.mean_token[-1], model.cell_token[-1],
                  model.fusion["adapter"][-1], model.head[1]):  # fmt: skip
        torch.nn.init.normal_(layer.weight, std=0.5)
    parts = embedding.head_parts(model)
    assert parts is not None and parts["residual_ratio"] > 0
    controls = embedding.basal_input_controls(model, alone, pairs, config)
    rows = np.arange(0, len(alone.rows), 10)
    per_line = [
        embedding.pair_scores(
            model, alone, pairs, rows, config,
            lambda _line, r=r: embedding.one_line(model, alone, r, None, None),
        )
        for r in alone.training_lines.tolist()
    ]
    assert np.allclose(np.mean(per_line, axis=0), controls["mean_input"][rows],
                       atol=1e-4)  # fmt: skip
    assert not np.allclose(per_line[0], per_line[1], atol=1e-3)


def test_the_centered_head_freezes_r_in_the_frozen_phase_and_trains_it_jointly():
    """SL protocol §17: ``fit_pairs`` leaves ``r`` at zero when the backbone is
    frozen and trains it in a whole-model phase."""
    data, *_ = world()
    config = CONFIG | {
        "model": CONFIG["model"] | {"head": "centered"},
        "stage_two": CONFIG["stage_two"]
        | {"max_epochs": 2, "patience": 2, "steps_per_epoch": 3},
    }
    pairs = embedding.pair_rows(data, config)
    torch.manual_seed(0)
    model = embedding.build_model(config, data)
    for parameter in (model.mean_token[-1].weight, model.cell_token[-1].weight):
        torch.nn.init.normal_(parameter, std=0.5)
    before = model.head[0].weight.detach().clone()
    frozen, _, _ = embedding.fit_pairs(
        model, data, pairs, config, torch.Generator().manual_seed(0), None
    )
    assert not frozen["head.1.weight"].any()
    assert not torch.equal(frozen["head.0.weight"], before)
    assert model.head[1].weight.requires_grad
    model.load_state_dict(frozen)
    joint, _, _ = embedding.fit_pairs(
        model, data, pairs, config, torch.Generator().manual_seed(1), 1.0
    )
    assert joint["head.1.weight"].abs().sum() > 0


@pytest.mark.parametrize("head", ("centered_detached", "centered"))
def test_centered_detached_gives_no_backbone_gradient_from_r_alone(head):
    """SL protocol §17: with ``head[0]`` zeroed and random ``r``, ``centered_detached``
    trains ``r`` without sending a gradient to the backbone, while ``centered`` sends
    one."""
    data, *_ = world()
    config = CONFIG | {"model": CONFIG["model"] | {"head": head}}
    pairs = embedding.pair_rows(data, config)
    torch.manual_seed(0)
    model = embedding.build_model(config, data)
    with torch.no_grad():
        for parameter in (model.mean_token[-1].weight, model.cell_token[-1].weight,
                          model.deviation):  # fmt: skip
            torch.nn.init.normal_(parameter, std=0.5)
        model.head[0].weight.zero_()
        model.head[0].bias.zero_()
        torch.nn.init.normal_(model.head[1].weight, std=0.5)
    embedding.pair_loss(
        model, data, pairs, config, torch.Generator().manual_seed(0)
    ).backward()
    assert model.head[1].weight.grad is not None
    assert model.head[1].weight.grad.abs().sum() > 0
    has_backbone_grad = any(
        p.grad is not None and p.grad.any() for p in model.backbone()
    )
    assert has_backbone_grad == (head == "centered")


def test_each_centered_head_config_matches_tx1_and_refuses_unsupported_options(
    tmp_path: Path,
):
    """SL protocol §17: the two centred configs match ``head_decoupled_tx1.yaml``
    except for ``model.head``, and ``load_config`` refuses ``model.pair_features``
    with a centred head."""
    load = embedding.load_config
    base = load(Path("configs/sl/head_decoupled_tx1.yaml"))
    for head in ("centered", "centered_detached"):
        arm = load(Path(f"configs/sl/head_{head}_tx1.yaml"))
        assert arm == base | {"model": base["model"] | {"head": head}}
    text = Path("configs/sl/head_centered_tx1.yaml").read_text()
    wide = "  pair_features: {wide_expression: data/sl_gene_in_line/v2/wide_expression}"
    for old, new in (
        ("  pair_features: null", wide),
        ("count: 1", "count: 8"),
        ("  gene_context_inputs: {}",
         "  gene_context_inputs: {expression: {cache: null, merge: add}}"),
        ("  context_inputs: {}",
         "  context_inputs: {text: {table: -, components: null, merge: head_film}}"),
    ):
        assert old in text
        (tmp_path / "bad.yaml").write_text(text.replace(old, new, 1))
        with pytest.raises(ValueError, match="centred"):
            load(tmp_path / "bad.yaml")
