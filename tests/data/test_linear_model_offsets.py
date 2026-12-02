"""The linear model offset: export checks and identity."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.data.prepared import load_inputs
from src.data.linear_model_offsets import (
    LinearModelOffsets,
    check_linear_model_identity,
    checked_linear_model,
    read_linear_model_offsets,
)
from tests.fixtures.joint import (
    GENES,
    TRAIN,
    VAL,
    make_inputs,
)
from tests.fixtures.prepared import make_prepared_fixture


def write_export(path, lines, genes, scale, *, run_id="linear_model_run", value=0.5):
    path.mkdir(parents=True)
    np.savez(
        path / "linear_model.npz",
        values=np.full((len(lines), len(genes)), value, dtype=np.float32),
        lines=np.asarray(lines, dtype=str),
        genes=np.asarray(genes, dtype=str),
        residual_scale=np.asarray(scale, dtype=np.float64),
    )
    (path / "linear_model.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "reference": {"experiment": "affine", "block_set": "selected"},
                "units": "residual SD",
                "lines": {"train": list(lines), "val": [], "test": []},
                "scores": {},
            }
        )
    )
    return path


def test_read_and_check_an_export(tmp_path):
    inputs = make_inputs()
    lines = [*TRAIN, *VAL]
    path = write_export(tmp_path / "export", lines, GENES, inputs.residual_scale)
    linear_model = read_linear_model_offsets(path)
    assert linear_model.identity == {
        "run_id": "linear_model_run",
        "reference": {"experiment": "affine", "block_set": "selected"},
    }
    checked_linear_model(
        linear_model, genes=GENES, residual_scale=inputs.residual_scale, lines=lines
    )
    with pytest.raises(ValueError, match="lacks lines"):
        checked_linear_model(
            linear_model,
            genes=GENES,
            residual_scale=inputs.residual_scale,
            lines=["ACH-X0"],
        )


def test_load_inputs_refuses_a_linear_model_with_another_gene_order_or_scale(tmp_path):
    inputs = make_inputs()
    lines = [*TRAIN, *VAL]
    reordered = write_export(
        tmp_path / "a", lines, GENES[::-1], inputs.residual_scale.loc[list(GENES[::-1])]
    )
    with pytest.raises(ValueError, match="gene order"):
        checked_linear_model(
            read_linear_model_offsets(reordered),
            genes=GENES,
            residual_scale=inputs.residual_scale,
            lines=lines,
        )
    rescaled = write_export(tmp_path / "b", lines, GENES, inputs.residual_scale * 1.01)
    with pytest.raises(ValueError, match="residual scale"):
        checked_linear_model(
            read_linear_model_offsets(rescaled),
            genes=GENES,
            residual_scale=inputs.residual_scale,
            lines=lines,
        )


def test_restore_refuses_a_checkpoint_trained_on_another_linear_model():
    recorded = {"run_id": "old", "reference": {}}
    current = LinearModelOffsets(
        {"run_id": "new", "reference": {}}, pd.DataFrame(), pd.Series()
    )
    with pytest.raises(ValueError, match="old.*new"):
        check_linear_model_identity(recorded, current)
    with pytest.raises(ValueError, match="without a linear model"):
        check_linear_model_identity(None, current)
    with pytest.raises(ValueError, match="no linear_model is configured"):
        check_linear_model_identity(recorded, None)
    check_linear_model_identity(None, None)
    check_linear_model_identity(dict(current.identity), current)


def test_load_inputs_attaches_the_export_and_records_its_identity(tmp_path):
    config = make_prepared_fixture(tmp_path)
    fitted = load_inputs(config)
    assert (
        fitted.linear_model is None
        and fitted.preprocessing_state()["linear_model"] is None
    )
    lines = [*fitted.split.supervised_train, *fitted.split.val]
    config["paths"]["linear_model"] = str(
        write_export(tmp_path / "export", lines, fitted.genes, fitted.residual_scale)
    )
    attached = load_inputs(config)
    assert attached.linear_model.identity["run_id"] == "linear_model_run"
    state = attached.preprocessing_state()
    assert state["linear_model"] == attached.linear_model.identity
    load_inputs(config, preprocessing=state)  # same linear model: accepted
    with pytest.raises(ValueError, match="lacks lines"):
        load_inputs(config, include_test=True)  # the export has no test lines
