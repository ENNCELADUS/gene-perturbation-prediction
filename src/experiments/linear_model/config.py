"""The linear model's configs: the linear model itself and the noise diagnosis
(the stage-one setup reads its ``cell_states`` block). Every key explicit,
unknown keys rejected."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.experiments.config import read_yaml, require_keys

_LINEAR_MODEL_GROUPS = {
    "paths": "reference model bulk_expression",
    "training_side": "exclude_lineages",
    "linear_model": "components folds bootstrap_repeats selected_genes",
    "penalties": "components gene",
}
_LINEAR_MODEL_TOP_LEVEL = (
    "seed joint_config output_root reference block_sets experiments"
)
_EXPERIMENT_KEYS = "kind settings block_sets"
#: The pinned row every gain is measured against: the experiment's first setting.
_REFERENCE_KEYS = "experiment block_set components_penalty gene_penalty"
GENE_BLOCKS = ("own_expression", "partners", "data_selected")


def validate_linear_model_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Keys of a linear model experiment config; experiments and block
    sets are named by the config, their shape is checked."""
    require_keys(
        config, {*_LINEAR_MODEL_GROUPS, *_LINEAR_MODEL_TOP_LEVEL.split()}, "config"
    )
    for name, keys in _LINEAR_MODEL_GROUPS.items():
        require_keys(config[name], set(keys.split()), name)
    for name, blocks in config["block_sets"].items():
        if (
            not blocks
            or blocks[0] != "expression_components"
            or any(b not in GENE_BLOCKS for b in blocks[1:])
        ):
            raise ValueError(
                f"block set {name}: expression_components first, then gene-level blocks"
            )
    for name, experiment in config["experiments"].items():
        require_keys(experiment, set(_EXPERIMENT_KEYS.split()), f"experiments.{name}")
        if experiment["kind"] != "affine":
            raise ValueError(
                f"experiments.{name}: kind {experiment['kind']!r}; the only bridge "
                "is affine"
            )
        unknown = set(experiment["block_sets"]) - set(config["block_sets"])
        if unknown:
            raise ValueError(
                f"experiments.{name}: unknown block sets {sorted(unknown)}"
            )
    reference = config["reference"]
    require_keys(reference, set(_REFERENCE_KEYS.split()), "reference")
    if reference["experiment"] not in config["experiments"]:
        raise ValueError("reference must name an experiment")
    if reference["block_set"] not in config["block_sets"]:
        raise ValueError("reference must name a block set")
    components_only = config["block_sets"][reference["block_set"]] == [
        "expression_components"
    ]
    if components_only != (reference["gene_penalty"] is None):
        raise ValueError(
            "reference gene_penalty: null for expression components alone, "
            "a number otherwise"
        )
    return dict(config)


def load_linear_model_config(path: Path) -> dict[str, Any]:
    return validate_linear_model_config(read_yaml(path))


_NOISE_GROUPS = {
    "cell_sampling": "cells",
    "learning_curve": "fractions cilantro_predictions",
    "deposit": "min_lines permutations second_source_root",
    "cell_states": (
        "programs threshold_percentile cluster_components cluster_counts penalties"
    ),
}
_NOISE_TOP_LEVEL = "seed output_root linear_model_run bootstrap_repeats"


def validate_noise_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Keys of a noise-diagnosis config: the linear model run it reads, and one group
    per measurement; the shapes of the grids are checked."""
    require_keys(config, {*_NOISE_GROUPS, *_NOISE_TOP_LEVEL.split()}, "config")
    for name, keys in _NOISE_GROUPS.items():
        require_keys(config[name], set(keys.split()), name)
    if not all(isinstance(n, int) and n > 0 for n in config["cell_sampling"]["cells"]):
        raise ValueError("cell_sampling.cells must be positive integers")
    if not all(0 < f < 1 for f in config["learning_curve"]["fractions"]):
        raise ValueError("learning_curve.fractions must lie in (0, 1)")
    cilantro = config["learning_curve"]["cilantro_predictions"]
    if not (isinstance(cilantro, str) and cilantro):
        raise ValueError("learning_curve.cilantro_predictions must be a path")
    states = config["cell_states"]
    if not states["programs"] or len(set(states["programs"])) != len(
        states["programs"]
    ):
        raise ValueError("cell_states.programs must name distinct programs")
    if not 0 < states["threshold_percentile"] < 100:
        raise ValueError("cell_states.threshold_percentile must lie in (0, 100)")
    if not all(isinstance(k, int) and k > 1 for k in states["cluster_counts"]):
        raise ValueError("cell_states.cluster_counts must be integers above 1")
    if not all(0 < p < float("inf") for p in states["penalties"]):
        raise ValueError("cell_states.penalties must be positive and finite")
    return dict(config)


def load_noise_config(path: Path) -> dict[str, Any]:
    return validate_noise_config(read_yaml(path))
