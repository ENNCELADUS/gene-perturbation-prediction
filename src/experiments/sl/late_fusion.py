"""Late fusion of finished SL runs, with no training (architecture review, Gate 2, the
two basal inputs together, first step): is the mean of the scores of two runs that
read different basal inputs above the mean of two seeds of one run?

Each run's score is scaled to zero mean and unit SD in a line; a fused score is the
mean of two scaled scores. For each arm of ``runs`` (its runs at several seeds): the
single runs, and the mean of each two of its seeds. For each two arms: the mean of
each run of the one with each run of the other. A row of the report is the mean, over
those members, of each line's metrics (the harness's ``line_records``: screens, then
studies, then lines). Differences are per line, with the harness's line bootstrap;
each arm is also compared with the ``reference`` arm, at one run and at the mean of
two seeds.
The agreement of two runs is the Spearman correlation of their scores in a line.

``rows``: a harness run's ``scores.parquet`` (it gives the held-out rows and labels).
Outputs in ``<output_root>/<task>/<run-id>/``: ``metrics.json`` and ``results.md``.

    python -m src.experiments.sl.late_fusion configs/sl/late_fusion.yaml --run-id ID
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from itertools import combinations, product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.io import write_json, write_text
from src.eval.metrics import line_mean_interval
from src.experiments.config import read_yaml, require_keys
from src.experiments.run_dir import bind
from src.experiments.sl.benchmark_baselines import (
    LIST_KEYS,
    MEAN_OF_FOUR,
    METRICS,
    line_records,
    list_records,
)

KEYS = ["model_id", "design", "gene_a", "gene_b"]
SETS = {
    "val": "Validation (17 lines)",
    "test": "Test (16 lines)",
    "test_without_geneeffect": "Test lines without measured GeneEffect (5)",
}
SHORT = {"auprc_corrected": "Normalized AUPRC", "auroc": "AUROC",
         "recall_top10": "Recall @ top 10%", "ndcg_top10": "NDCG @ top 10%",
         MEAN_OF_FOUR: "Mean of the four"}  # fmt: skip


def load_config(path: Path) -> dict[str, Any]:
    config = read_yaml(path)
    require_keys(
        config,
        {"kind", "seed", "output_root", "task", "rows", "split", "top_k", "bootstrap",
         "reference", "runs"},
        "config",
    )  # fmt: skip
    if config["kind"] != "sl_late_fusion":
        raise ValueError(f"{path} is a {config['kind']} config")
    if config["reference"] not in config["runs"]:
        raise ValueError("reference: one of the arms of runs")
    return config


def scaled(score: np.ndarray, line: np.ndarray) -> np.ndarray:
    """``score`` with zero mean and unit SD in each line; a line with one score
    for every row is 0 (it ranks nothing). The scale is that of the line's own
    scores, without a label: an analysis of finished runs, not a model (SL protocol
    §10)."""
    if not np.isfinite(score).all():
        raise ValueError("a score is not finite")
    grouped = pd.Series(score).groupby(line)
    spread = grouped.transform("std").fillna(0.0)
    centred = score - grouped.transform("mean")
    return (centred / spread.where(spread > 0, 1.0)).to_numpy()


def agreement(a: np.ndarray, b: np.ndarray, rows: pd.DataFrame) -> pd.Series:
    """The Spearman correlation of two scores in each line, by (split, model_id)."""
    frame = rows[["split", "model_id"]].assign(a=a, b=b)
    return frame.groupby(["split", "model_id"])[["a", "b"]].apply(
        lambda g: g["a"].corr(g["b"], method="spearman")
    )


def members(runs: Mapping[str, Sequence[str]]) -> dict[str, list[tuple]]:
    """Each row of the report and its members: one run, or two runs to fuse."""
    out: dict[str, list[tuple]] = {}
    for arm, paths in runs.items():
        out[arm] = [((arm, k),) for k in range(len(paths))]
    for arm, paths in runs.items():
        out[f"{arm} + {arm}"] = [
            ((arm, i), (arm, j)) for i, j in combinations(range(len(paths)), 2)
        ]
    for a, b in combinations(runs, 2):
        out[f"{a} + {b}"] = [
            ((a, i), (b, j))
            for i, j in product(range(len(runs[a])), range(len(runs[b])))
        ]
    return out


def run(config: Mapping[str, Any], run_id: str) -> Path:
    run_dir = Path(config["output_root"]) / config["task"] / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    bind(run_dir, config)
    rows = pd.read_parquet(config["rows"])
    rows = rows[rows["scorer"] == "labels"].reset_index(drop=True)
    index = pd.MultiIndex.from_frame(rows[KEYS])
    line = rows["model_id"].to_numpy()
    scores = {}
    for arm, paths in config["runs"].items():
        for k, path in enumerate(paths):
            table = pd.read_parquet(path).set_index(KEYS)["score"]
            scores[arm, k] = scaled(table.reindex(index).to_numpy(np.float64), line)
    top_k = int(config["top_k"])

    def lines_of(score: np.ndarray) -> pd.DataFrame:
        frame = rows[[*LIST_KEYS, "label"]].assign(scorer="model", score=score)
        records = line_records(list_records(frame, top_k))
        return records.set_index(["split", "model_id"])[[*METRICS, MEAN_OF_FOUR]]

    def mean(tables: Sequence[pd.DataFrame | pd.Series]) -> Any:
        return pd.concat(tables).groupby(level=[0, 1]).mean()

    rows_of = members(config["runs"])
    per_line = {
        name: mean([lines_of(np.mean([scores[m] for m in member], axis=0))
                    for member in group])
        for name, group in rows_of.items()
    }  # fmt: skip
    agree = {
        name: mean([agreement(scores[a], scores[b], rows) for a, b in group])
        for name, group in rows_of.items() if len(group[0]) == 2
    }  # fmt: skip
    split = pd.read_csv(Path(config["split"]).with_suffix(".csv"), dtype=str)
    without = set(split.loc[split["group"] == "without_geneeffect", "model_id"])

    def of(table: Any, name: str) -> Any:
        """The lines of the set ``name`` of a table indexed by (split, model_id)."""
        if name != "test_without_geneeffect":
            return table.loc[name]
        side = table.loc["test"]
        return side[side.index.isin(without)]

    arms = list(config["runs"])
    reference = config["reference"]
    contrasts = [(f"{a} + {a}", a) for a in arms]
    for a in arms:  # an arm against the reference: one run, then the mean of two seeds
        contrasts += [(a, reference), (f"{a} + {a}", f"{reference} + {reference}")]
    for a, b in combinations(arms, 2):
        cross = f"{a} + {b}"
        contrasts += [
            (cross, (f"{a} + {a}", f"{b} + {b}")),
            (cross, (a, b)),
            (cross, reference),
            (cross, f"{reference} + {reference}"),
        ]
    reps, seed = int(config["bootstrap"]), int(config["seed"])
    differences = []
    for name, control in dict.fromkeys(contrasts):
        controls = (control,) if isinstance(control, str) else control
        if name in controls:
            continue
        base = sum(per_line[c][MEAN_OF_FOUR] for c in controls) / len(controls)
        gap = per_line[name][MEAN_OF_FOUR] - base
        entry = {"row": name, "control": " and ".join(controls)}
        for key in SETS:
            values = of(gap, key).dropna().to_numpy()
            entry[key] = {
                "difference": float(values.mean()),
                "interval": line_mean_interval(values, repeats=reps, seed=seed),
            }
        differences.append(entry)
    metrics = {
        "run_id": run_id,
        "members": {name: len(group) for name, group in rows_of.items()},
        "sets": {
            key: {name: {"lines": len(of(table, key))} | of(table, key).mean().to_dict()
                  for name, table in per_line.items()}
            for key in SETS
        },
        "differences": differences,
        "agreement": {
            key: {name: float(of(series, key).mean()) for name, series in agree.items()}
            for key in SETS
        },
    }  # fmt: skip
    write_json(run_dir / "metrics.json", metrics)
    write_text(run_dir / "results.md", results_markdown(metrics))
    return run_dir


def results_markdown(metrics: Mapping[str, Any]) -> str:
    columns = [*METRICS, MEAN_OF_FOUR]
    out = [f"# Late fusion of finished SL runs: {metrics['run_id']}", ""]
    for number, (key, title) in enumerate(SETS.items(), start=1):
        table = metrics["sets"][key]
        best = {c: max(row[c] for row in table.values()) for c in columns}
        out += [
            f"**Table {number}.** {title}: the four ranking metrics of the SL "
            "benchmark, mean over lines (higher is better). A row with `+` is the "
            "mean of two runs' scores, each scaled in a line; a row is the mean over "
            "its members (seeds, or pairs of runs).",
            "",
            "| Score | Members | " + " | ".join(SHORT[c] for c in columns) + " |",
            "| --- | ---: |" + " ---: |" * len(columns),
            *("| " + name + f" | {metrics['members'][name]} | " + " | ".join(
                f"**{row[c]:.3f}**" if row[c] == best[c] else f"{row[c]:.3f}"
                for c in columns) + " |"
              for name, row in table.items()),
            "",
        ]  # fmt: skip
    out += [
        "**Table 4.** Difference in the mean of the four metrics, mean over lines, "
        "with a 95% interval from a bootstrap of the lines.",
        "",
        "| Score − control | " + " | ".join(SETS.values()) + " |",
        "| --- |" + " ---: |" * len(SETS),
        *(f"| ({entry['row']}) − ({entry['control']}) | " + " | ".join(
            "{:+.3f} [{:+.3f}, {:+.3f}]".format(
                entry[key]["difference"], *entry[key]["interval"])
            for key in SETS) + " |"
          for entry in metrics["differences"]),
        "",
        "**Table 5.** Agreement of two runs: the Spearman correlation of their "
        "scores in a line, mean over lines and over the pairs of runs.",
        "",
        "| Two runs | " + " | ".join(SETS.values()) + " |",
        "| --- |" + " ---: |" * len(SETS),
        *(f"| {name} | " + " | ".join(
            f"{metrics['agreement'][key][name]:.3f}" for key in SETS) + " |"
          for name in metrics["agreement"]["val"]),
        "",
    ]  # fmt: skip
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    print(run(load_config(args.config), args.run_id))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
