"""The joint config: every key explicit, unknown keys rejected. Every track reads its
data paths, features and preparation through its ``joint_config`` key."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.experiments.config import read_yaml, require_keys

_GROUPS = {
    "features": (
        "cells_per_context variable_gene_min_observations variable_gene_percentile "
        "selective_min_lines selective_max_fraction residual_sd_floor_percentile"
    ),
    "model": (
        "cell_sentence_len esm2_adapter_hidden head_blocks factor_rank "
        "context_components dropout"
    ),
    "preparation": (
        "response_max_cells_per_gene response_sampling_seed tx1_batch_size "
        "tx1_max_length var_ensembl_col"
    ),
    "paths": (
        "split gene_effect basal_raw_umi tx1_model_dir tx1_cache esm2_embeddings "
        "state_checkpoint state_model_dir perturbseq_sources linear_model"
    ),
}
_TOP_LEVEL = "output_root prepared_root"
_HEAD_BLOCKS = "use_delta_proj use_s"


def validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Reject missing and unknown keys; values as written."""
    require_keys(config, {*_GROUPS, *_TOP_LEVEL.split()}, "config")
    for name, keys in _GROUPS.items():
        require_keys(config[name], set(keys.split()), name)
    require_keys(
        config["model"]["head_blocks"], set(_HEAD_BLOCKS.split()), "model.head_blocks"
    )
    return dict(config)


def load_config(path: Path) -> dict[str, Any]:
    return validate_config(read_yaml(path))
