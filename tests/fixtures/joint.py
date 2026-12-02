"""A synthetic world: ten lines over a 2000-HVG panel and their ``PreparedInputs``
built in memory."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.context_pca import fit_context_pca, pooled_context
from src.data.prepared import PreparedInputs, PreparedLine
from src.data.q_sc import QScFeatures
from src.data.splits import FixedSplit

HVG = 2000
TX1 = 8
ESM2 = 4
CELLS = 8
ANCHORS = ("ACH-A0", "ACH-A1", "ACH-A2", "ACH-A3")
TRAIN = (*ANCHORS, "ACH-T0", "ACH-T1")
VAL = ("ACH-V0", "ACH-V1", "ACH-V2")  # three: Spearman needs three lines
TEST = ("ACH-X0",)
GENES = ("G0", "G1", "G2", "G3", "G4", "G5")
SELECTIVE = ("G0", "G2", "G3", "G5")
HVG_ORDER = ("G0", "G1", *(f"H{i}" for i in range(HVG - 2)))
RESPONSE_GENES = ("G0", "G2", "G4")
CONTEXT_COMPONENTS = 4


class FakeResponseTargets:
    """The prepared response cache's interface: ordered keys and one bag per key."""

    def __init__(self, bags: dict[tuple[str, str], np.ndarray]) -> None:
        self.keys = tuple(bags)
        self._bags = list(bags.values())

    def target_bag(self, index: int) -> np.ndarray:
        return self._bags[index]


def make_inputs(seed: int = 0) -> PreparedInputs:
    rng = np.random.default_rng(seed)
    lines = (*TRAIN, *VAL, *TEST)
    labels = pd.DataFrame(
        [(m, g, float(rng.normal(-0.3, 0.5))) for m in lines for g in GENES],
        columns=["model_id", "gene_symbol", "gene_effect"],
    )
    means = (
        labels[labels.model_id.isin(TRAIN)].groupby("gene_symbol").gene_effect.mean()
    )
    labels["residual"] = labels.gene_effect - labels.gene_symbol.map(means)
    scale = (
        labels[labels.model_id.isin(TRAIN)].groupby("gene_symbol").residual.std(ddof=0)
    )
    prepared_lines = {
        m: PreparedLine(
            controls_tx1=rng.normal(size=(CELLS, TX1)).astype(np.float32),
            basal_hvg=np.log1p(rng.poisson(1.0, size=(CELLS, HVG))).astype(np.float32),
            q_sc=QScFeatures(
                symbols=GENES,
                values=rng.random((len(GENES), 3)),
                available=np.array([True, True, True, False, True, True]),
            ),
        )
        for m in lines
    }
    bags = {
        (anchor, gene): np.log1p(rng.poisson(1.5, size=(5, HVG))).astype(np.float32)
        for anchor in ANCHORS
        for gene in RESPONSE_GENES
    }
    return PreparedInputs(
        split=FixedSplit(train=TRAIN, val=VAL, test=TEST),
        labels=labels,
        genes=GENES,
        train_gene_means=means.reindex(list(GENES)),
        variable_genes=frozenset(GENES),
        selective_genes=frozenset(SELECTIVE),
        residual_scale=scale.reindex(list(GENES)),
        context_pca=fit_context_pca(
            np.stack([pooled_context(prepared_lines[m].controls_tx1) for m in TRAIN]),
            CONTEXT_COMPONENTS,
        ),
        hvg_order=HVG_ORDER,
        esm2_symbols=GENES,
        esm2_vectors=rng.normal(size=(len(GENES), ESM2)).astype(np.float32),
        lines=prepared_lines,
        response_targets=FakeResponseTargets(bags),
        response_anchors=ANCHORS,
        target_sum=1000.0,
    )
