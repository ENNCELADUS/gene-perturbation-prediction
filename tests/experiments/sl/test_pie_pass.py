"""PIE's input of the PIE root's tables, read from the ladder's cell files."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.experiments.sl.pie_pass import cell_inputs


def test_pies_input_fills_an_unlisted_value_and_refuses_another_gene_list(tmp_path):
    cells = tmp_path / "cells"
    cells.mkdir()
    (cells / "genes.json").write_text(json.dumps({"genes": ["A", "B", "C"]}))
    for model_id, values, listed in (("L0", [1.0, 2.0, 3.0], [1, 1, 0]),
                                     ("L1", [3.0, 4.0, 9.0], [1, 1, 1])):  # fmt: skip
        np.savez(cells / f"{model_id}.npz", pie_input=np.array(values),
                 listed=np.array(listed, dtype=bool))  # fmt: skip
    frame = cell_inputs(tmp_path, ["L0", "L1"], ["C", "A"])
    assert frame.loc["L0", "C"] == 9.0  # the mean of the lines listing C
    assert frame.loc["L1", "A"] == 3.0
    np.savez(cells / "L2.npz", pie_input=np.zeros(2), listed=np.ones(2, dtype=bool))
    with pytest.raises(ValueError, match="genes in cells/genes.json"):
        cell_inputs(tmp_path, ["L2"], ["A"])
