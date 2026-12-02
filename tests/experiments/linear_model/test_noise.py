"""The noise statistics that the stage-one inputs and report use, and the noise
config that the stage-one setup loads."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.linear_model import noise
from src.experiments.linear_model.config import validate_noise_config

CONFIG = yaml.safe_load(Path("configs/linear_model/noise_diagnosis.yaml").read_text())


def test_group_share_finds_a_planted_deposit_effect_and_not_a_null_one():
    rng = np.random.default_rng(1)
    lines = [f"L{i}" for i in range(60)]
    deposit = pd.Series(np.repeat(["d0", "d1", "d2"], 20), index=lines)
    lineage = pd.Series(np.tile(["x", "y"], 30), index=lines)
    frame = pd.DataFrame(rng.normal(size=(60, 30)), index=lines)
    plain = noise.group_share(frame, deposit, lineage, permutations=200, seed=0)
    shifted = frame.add(deposit.map({"d0": 0.0, "d1": 1.0, "d2": -1.0}), axis=0)
    shifted.iloc[3, 2] = np.nan  # a missing value is left out of its column
    planted = noise.group_share(shifted, deposit, lineage, permutations=200, seed=0)
    assert plain["p_value"] > 0.05
    assert planted["p_value"] < 0.01 and planted["observed"] > 0.3
    assert planted["groups"] == 3 and planted["lines"] == 60


def test_thresholds_weight_lines_equally_and_ignore_held_out_lines():
    rng = np.random.default_rng(0)
    scores = {
        "T0": rng.normal(size=(1000, 2)),
        "T1": rng.normal(loc=3.0, size=(10, 2)),  # few cells, equal weight
        "V0": rng.normal(size=(50, 2)),
    }
    fractions, means, thresholds = noise.program_features(
        scores, ["T0", "T1"], ["P", "Q"], 50.0
    )
    # Half the weight sits at 0 and half at 3: the median lies between them.
    assert 0.5 < thresholds[0] < 3.0
    moved = {**scores, "V0": scores["V0"] + 100.0}
    _, _, again = noise.program_features(moved, ["T0", "T1"], ["P", "Q"], 50.0)
    assert np.array_equal(again, thresholds)
    assert list(fractions.index) == ["T0", "T1", "V0"]
    assert np.allclose(means.loc["V0"], scores["V0"].mean(axis=0))


def test_cluster_proportions_ignore_line_identity_and_held_out_lines():
    rng = np.random.default_rng(0)
    states = rng.normal(size=(3, 6)) * 4

    def line(offset: float, n: int = 90) -> np.ndarray:
        labels = np.arange(n) % 3
        return states[labels] + offset + 0.1 * rng.normal(size=(n, 6))

    cells = {"T0": line(0.0), "T1": line(5.0), "T2": line(-3.0), "V0": line(50.0)}
    result = noise.cluster_proportions(
        cells, ["T0", "T1", "T2"], components=3, counts=[3], seed=0
    )[3]
    assert np.allclose(result.sum(axis=1), 1.0)
    # Every line holds the three states equally, whatever its offset.
    assert np.allclose(result.to_numpy(), 1 / 3, atol=0.02)


def test_noise_config_is_strict():
    validate_noise_config(CONFIG)
    unknown = copy.deepcopy(CONFIG)
    unknown["cell_states"]["extra"] = 1
    with pytest.raises(ValueError, match="unknown"):
        validate_noise_config(unknown)
    whole = copy.deepcopy(CONFIG)
    whole["learning_curve"]["fractions"] = [
        0.5,
        1.0,
    ]  # the full linear model is a row anyway
    with pytest.raises(ValueError, match="fractions"):
        validate_noise_config(whole)
    empty = copy.deepcopy(CONFIG)
    empty["learning_curve"]["cilantro_predictions"] = ""
    with pytest.raises(ValueError, match="cilantro_predictions"):
        validate_noise_config(empty)
    repeated = copy.deepcopy(CONFIG)
    repeated["cell_states"]["programs"] = ["S", "S"]
    with pytest.raises(ValueError, match="programs"):
        validate_noise_config(repeated)


def test_within_gene_r2_sums_and_paired_gain():
    truth = np.array([[1.0, -1.0, np.nan], [2.0, 0.0, 1.0]])
    perfect = noise.line_sums(np.nan_to_num(truth), truth)[0]
    sse_zero, total = noise.line_sums(np.zeros_like(truth), truth)
    assert np.allclose(perfect, 0.0)
    assert np.allclose(sse_zero, total) and np.allclose(total, [2.0, 5.0])
    result = noise.r2_gain(perfect, sse_zero, total, repeats=50, seed=0)
    assert result["difference"] == pytest.approx(1.0)
    assert result["interval"] == pytest.approx([1.0, 1.0])
    with pytest.raises(ValueError, match="missing"):
        noise.line_sums(np.full_like(truth, np.nan), truth)
