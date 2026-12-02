"""The KG4SL harness (hpc/kg4sl/train.py): one label for each unordered pair, and the
official epoch rule (the mean AUROC over the complete validation batches)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.hpc import load

kg4sl = load("kg4sl_train", "kg4sl/train.py")


def test_labelled_pairs_give_both_stored_orders_one_label():
    rows = pd.DataFrame(
        {
            "ia": [1, 2, 2, 3],
            "ib": [2, 1, 1, 4],
            "label": [1, 0, 0, 1],
            "side": ["train"] * 4,
            "condition": ["genetic"] * 4,
            "covered": [True] * 4,
        }
    )
    out = kg4sl.labelled_pairs(rows, ("train",))
    # pair {1, 2}: 1 SL row of 3, so both stored orders are non-SL
    assert out.tolist() == [[1, 2, 0], [2, 1, 0], [3, 4, 1]]


def test_mean_batch_auroc_ignores_the_last_batch_and_stops_on_one_class():
    labels = np.array([0, 1, 1, 0, 1])
    scores = np.array([0.1, 0.9, 0.2, 0.8, 0.5])
    # batch 0 AUROC 1, batch 1 AUROC 0; the last row is not a complete batch
    assert kg4sl.mean_batch_auroc(labels, scores, 2) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="batch 1 has one class"):
        kg4sl.mean_batch_auroc(np.array([0, 1, 1, 1]), scores[:4], 2)
