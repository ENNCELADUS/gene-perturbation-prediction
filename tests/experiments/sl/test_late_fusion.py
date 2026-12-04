"""Late fusion of finished SL runs: the mean of two runs' scores, scaled in a line."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.experiments.sl import benchmark_baselines, late_fusion
from src.experiments.sl.benchmark_baselines import MEAN_OF_FOUR, METRICS, sl_metrics
from src.experiments.sl.late_fusion import KEYS, scaled
from tests.experiments.sl.test_benchmark_baselines import write_harness


def test_a_score_is_scaled_in_each_line():
    line = np.array(["a", "a", "a", "b", "b"])
    out = scaled(np.array([1.0, 2.0, 3.0, 10.0, 30.0]), line)
    assert out[:3] == pytest.approx([-1.0, 0.0, 1.0])
    assert out[3:].mean() == pytest.approx(0.0)
    with pytest.raises(ValueError, match="not finite"):
        scaled(np.array([1.0, np.nan]), line[:2])


def test_the_report_has_each_run_each_mean_of_two_and_their_difference(tmp_path):
    twins = [("V1", (1, 0, 0)), ("E1", (0, 1, 0))]
    harness = benchmark_baselines.run(
        benchmark_baselines.load_config(write_harness(tmp_path, twins=twins)), "r0"
    )
    held = pd.read_parquet(harness / "scores.parquet")
    held = held[held["scorer"] == "labels"].reset_index(drop=True)
    right = held["label"] * 10 + np.arange(len(held)) * 0.01
    other = pd.Series(np.random.default_rng(0).random(len(held)))

    def write(name: str, score: pd.Series) -> str:
        # a run's file has its own row order
        held[KEYS].assign(score=score).iloc[::-1].to_parquet(tmp_path / name)
        return str(tmp_path / name)

    config = {
        "kind": "sl_late_fusion", "seed": 0, "output_root": str(tmp_path),
        "task": "late", "rows": str(harness / "scores.parquet"),
        "split": str(tmp_path / "split.json"), "top_k": 2, "bootstrap": 10,
        "reference": "right",
        "runs": {"right": [write("a.parquet", right), write("b.parquet", 2 * right)],
                 "other": [write("c.parquet", other), write("d.parquet", -other)]},
    }  # fmt: skip
    out = late_fusion.run(config, "f0")
    metrics = pd.read_json(out / "metrics.json", typ="series")
    expected = sl_metrics(held, right.to_numpy(), 2, with_geneeffect=["V0", "E0"])
    for key in ("val", "test", "test_without_geneeffect"):
        row = metrics["sets"][key]["right"]
        assert row["lines"] == expected[key]["lines"]
        assert [row[m] for m in METRICS] == pytest.approx(
            [expected[key][m] for m in METRICS]
        )
        # two seeds with one ranking: the mean of the two is that ranking
        assert metrics["sets"][key]["right + right"][MEAN_OF_FOUR] == pytest.approx(
            row[MEAN_OF_FOUR]
        )
        assert metrics["agreement"][key]["right + right"] == pytest.approx(1.0)
        assert metrics["agreement"][key]["other + other"] == pytest.approx(-1.0)
    assert metrics["members"] == {"right": 2, "other": 2, "right + right": 1,
                                  "other + other": 1, "right + other": 4}  # fmt: skip
    rows = {(d["row"], d["control"]) for d in metrics["differences"]}
    assert ("right + other", "right + right and other + other") in rows
    assert ("right + other", "right") in rows
    assert {("other", "right"), ("other + other", "right + right")} <= rows
    assert "Table 5" in (out / "results.md").read_text()


def test_a_line_with_one_score_for_every_row_keeps_its_rows():
    """SL protocol §12: a constant line has no SD; its scaled score is 0, not NaN."""
    score = np.array([1.0, 3.0, 5.0, 2.0, 2.0, 2.0])
    line = np.array(["a", "a", "a", "b", "b", "b"])
    out = late_fusion.scaled(score, line)
    assert np.isfinite(out).all() and (out[3:] == 0).all()
    assert out[:3].std(ddof=1) == pytest.approx(1.0)
