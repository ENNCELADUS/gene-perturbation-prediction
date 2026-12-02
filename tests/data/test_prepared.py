"""One prepared line on disk, and the context PCA."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.prepared import PreparedLine, read_prepared_line, write_prepared_line
from src.data.q_sc import QScFeatures


def test_prepared_line_round_trip(tmp_path):
    genes = ("G1", "G0", "G2")
    line = PreparedLine(
        controls_tx1=np.arange(10, dtype=np.float32).reshape(5, 2),
        basal_hvg=np.log1p(np.arange(15, dtype=np.float32).reshape(5, 3)),
        q_sc=QScFeatures(
            symbols=genes,
            values=np.array([[np.nan] * 3, [1, 0.5, 1], [2, 0.2, 3]], dtype=np.float32),
            available=np.array([False, True, True]),
        ),
    )
    path = tmp_path / "lines" / "ACH-1.npz"
    write_prepared_line(path, line)
    read = read_prepared_line(path, genes)
    np.testing.assert_array_equal(read.controls_tx1, line.controls_tx1)
    np.testing.assert_array_equal(read.basal_hvg, line.basal_hvg)
    np.testing.assert_array_equal(read.q_sc.values, line.q_sc.values)
    np.testing.assert_array_equal(read.q_sc.available, line.q_sc.available)
    assert read.q_sc.symbols == genes
    assert [p.name for p in path.parent.iterdir()] == ["ACH-1.npz"]


def test_context_pca_is_eigen_scaled_and_signed():
    from src.data.context_pca import ContextPCA, fit_context_pca

    rng = np.random.default_rng(1)
    latent = rng.normal(size=(40, 6)) * np.array([5.0, 3.0, 2.0, 1.0, 0.5, 0.2])
    contexts = latent @ rng.normal(size=(6, 30)) + rng.normal(size=30)
    contexts[:, 7] = 4.0  # a constant dimension is guarded, not divided by zero
    pca = fit_context_pca(contexts, 5)
    scores = pca.transform(contexts)
    sd = scores.std(axis=0)
    assert sd[0] == pytest.approx(1.0)
    assert np.all(np.diff(sd) < 0) and sd[-1] < 0.5
    np.testing.assert_allclose(scores.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(pca.components @ pca.components.T, np.eye(5), atol=1e-10)
    peak = np.abs(pca.components).argmax(axis=1)
    assert (pca.components[np.arange(5), peak] > 0).all()
    assert np.isfinite(scores).all() and pca.scale[7] == 1.0
    restored = ContextPCA.from_state(pca.to_state())
    np.testing.assert_array_equal(restored.transform(contexts), scores)
    with pytest.raises(ValueError, match="rank 3"):
        fit_context_pca(contexts[:4], 4)
