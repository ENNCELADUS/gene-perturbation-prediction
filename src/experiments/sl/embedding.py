"""The gene-knowledge, cell-set model on the multi-study SL benchmark (SL protocol
§5; docs/specs/2026-11-19-embedding-transfer-plan.md). One model
(``src/model/sl_embedding.py``), two stages:

1. Stage one, pretraining: GeneEffect itself of the fit lines, which are the labelled
   training-side lines without any SL label (and not of an SL line's patient), on one
   scale for every gene: ``(GeneEffect - centre) / scale``, with the mean and the SD of
   all the fit lines' values (``target_scale``). Thus the untrained model predicts one
   value for every gene, and a trained epoch can lower the loss. The epoch kept has
   the lowest loss on the SL training lines with GeneEffect, which are out of sample.
   Thus the model reads every SL line, training or held out, out of sample.
2. Stage two: the pair head on the frozen stage-one model, then the whole model with
   the GeneEffect loss kept at each weight of ``stage_two.geneeffect_weights``. Rows
   are the SL training lines' genetic screens with both classes, drawn as the benchmark
   weighs them (each line equal, then its studies, a study's screens, a screen's two
   classes). The validation normalized AUPRC (``SELECT``) selects the epoch of each
   phase and the phase (``choose_phase``). Test is scored once.

The pair head has the form ``model.head`` (``src.model.sl_embedding.HEADS``). Two config
sections add context inputs (design
docs/specs/2026-12-01-line-context-inputs-design.md). ``model.context_inputs`` maps a
name to a table of the lines (``table``: a parquet, ModelID x values; hpc/run.sh
sl-gene-in-line, the ``line_*`` steps), the number of principal ``components`` it is
read as (``null``: its columns) and its ``merge`` layer; ``read_context_input`` fits the
scale and the components on stage one's fit lines. ``model.gene_context_inputs`` maps a
name to a gene-in-line ``cache`` and its ``merge``; the name ``expression`` (``cache:
null``) is the line's own expression of the gene. A gene-level context input is read for
every line of the model, scaled on the fit lines; both kinds train in stage one and in
stage two. A line without a source reads zeros and a presence flag of 0.

A line with cells reads its basal mean token (bridged pseudo-bulk, as the SL backbone)
and one token for each cell (its cached Tx1-3B embedding): a random subset at each
training step (or none, at ``cells.dropout``), all of them at scoring. A bulk-only line
has the basal mean token alone. With ``cells.mean_token_dropout`` a line that has cells
at a training step loses its basal mean token at that rate and reads its cells alone
(at 1, at scoring too): the token cannot stand in for the cells (SL protocol §7).
``cell_embeddings`` names the cache of the cells'
embeddings (``<ModelID>/embeddings.npy``): Tx1-3B's, or another frozen model's
(CellNet's, ``hpc/cellnet/embed_lines.py``). The run stops if a line with cells is not
in it. With ``cell_embeddings: null`` no line reads a cell: the same model on the basal
mean token alone. With ``cells.subgroups`` (``count``, ``hidden``, ``heads``) the cells
of a line are replaced at load by its soft subgroups (``subgroup_tokens``: at most
``count`` centroids with weights; one subgroup is the mean cell embedding) and the
model reads them with the subgroup readout (``src/model/sl_embedding.py``; SL protocol
§8). ``bulk_cell_embeddings`` names a second cache, of the bulk-only lines (Tx1-3B on
pseudo-cells drawn from the line's bulk RNA; ``hpc/run.sh sl-gene-in-line --steps
bulk_tx1``): with it every bulk-only line of the model reads cells too, moved by the
constant offset between the two inputs on the fit lines that have both
(``bulk_cell_centre``; SL protocol §9). ``model.fusion`` is the
form of the fusion of a gene vector with the basal state
(``src.model.sl_embedding.FUSIONS``).

``model.knowledge_context`` (``null`` for none; SL protocol §11) is a context input that
changes the gene vector and not the basal state (``src.model.sl_embedding``,
``KNOWLEDGE_FORMS``): its ``table`` and ``components`` (as a context input; ``table:
null`` with an attention form: no input, a constant token, the trained control), its
``form``, and its schedule. ``joint: true``: the form trains with the backbone from the
first step of stage one. ``joint: false``: stage one has two parts, the model without
the form, then the context token map and the form alone on the frozen backbone, with
the weight decay ``weight_decay`` and the same early stop; the knowledge context keeps
that weight decay when the whole model trains in stage two. The pair-level form is a
part of the pair head: it trains in stage two alone (``joint: false``, ``weight_decay:
null``). A knowledge context needs ``line_term: null``.

Native basal routing (SL protocol §13): with ``cells.mean_token_dropout: 1``, no
``bulk_cell_embeddings`` and no cell dropout, a line with cells reads its cells alone
and a bulk-only line its bulk RNA alone. ``model.mean_token_fusion`` (``null``: one
fusion) gives the bulk-only lines a fusion of their own. ``alignment`` (``null`` for
none) holds the ``weight`` of the alignment loss and ``components``. With it, the
expression row of a line with cells and bulk RNA is that bulk RNA (its bulk read: the
line itself never reads the row), and the rows are scaled on the fit lines with bulk
RNA. ``components`` (``null``: the genes): the rows are read as that number of
principal components, fitted on the same lines (``principal_components``): a map from
6,523 genes learns the lines of the loss and not the map (SL protocol §13). Stage
one's loss adds, on the lines of a block that are in ``Data.paired`` (two or more),

    weight * sum || B - T ||^2 / (sum || T ||^2 + sum || sg(B) ||^2)
    T = sg(D_cells) - its mean over those lines      B = D_bulk - its mean over them

``D = V - u_g(c)`` is the part of ``V`` that the line gives (``GeneLineModel.read``);
the sums are over the genes and those lines. The loss has no unit: 0 when the two
reads give a line the same part, 1 when one of them gives the lines nothing, so its
weight does not change with the size of ``D``. ``sg`` stops the gradient, and the bulk
read's ``u_g(c)`` has none: the loss trains the bulk read alone (the basal mean token
map, its fusion and the gain of the state norm) to the coordinates of the cells' read.
The bulk read of such a line has no GeneEffect term. ``Data.paired`` holds the fit
lines with the two inputs but every ``HELD_PAIRED``-th (``Data.paired_held``): those
are never in the loss, and their two reads show if the alignment holds on a line
outside it. A weight of 0 gives no loss and keeps the telemetry
(``alignment_telemetry``, by epoch of stage one and at the chosen model; the
GeneEffect loss of the bulk-only SL training lines by epoch).

The basal read of a model that reads Tx1 alone (SL protocol §15).
``cells.components`` (``null``: the embedding; with one subgroup): the line's mean
cell embedding is read as that number of principal components, fitted on the fit
lines and scaled on them (``principal_components``). ``model.cell_token_zero_start:
false``: the cell token map does not end in a zero layer. ``stage_one.warmup_steps``:
the learning rate of each part of stage one rises in a line over its first steps (0:
none). ``stage_one.basal_weight_decay`` (``null``: the stage's): the weight decay of
the basal read (``GeneLineModel.basal_parameters``; none on a bias or a norm gain), in
stage one and when the whole model trains in stage two. ``stage_one.basal_part``
(``null``: none): after the backbone, the basal read trains alone on the same
GeneEffect loss, with every other weight frozen (the gene vectors stay as the
backbone's part left them, so the loss can fall only by the part of the line), at its
``learning_rate`` and with the same early stop; a knowledge context that trains after
the backbone trains after it.

``model.input_norm`` puts an RMSNorm before the basal mean token map and the context
token map. ``model.state_norm``: the fusion reads the basal state through an RMSNorm
with ``eps = 1`` (``src.model.sl_embedding``). ``stage_one.clip_norm`` and
``stage_two.clip_norm`` (``null`` for none)
limit the gradient norm of each step of the stage (the line term reads stage two's).
``stage_two.ema_decay`` (``null`` for none; SL protocol §14): each phase of stage two
keeps an exponential moving average of the weights it trains, over its steps; the
validation metric of an epoch is that of the averaged weights, and the epoch kept
holds them (``fit_epochs``).
Each scoring function runs the model in evaluation mode (``scoring``).

The line term (config section ``line_term``; ``null`` for none) trains last, on the
chosen phase; with ``line_term.joint`` it trains with the whole model in each
whole-model phase of stage two instead. The score of a row (line c, pair A, B) is

    s(c, A, B) = f(c, A, B) + D(c, A, B) - mean over r in R of D(r, A, B)

``f(c, A, B)``: the model's own score, the pair head of the chosen phase read in line
c (``pair_scores``). ``D(r, A, B)``: the line head on the pair read in line r (its
tokens) and on the gene-in-line features of A and B in line r (the line's own
expression with ``own_expression``, and the caches of ``gene_in_line``). ``R``: the SL
training lines with training rows (genetic screens with both classes); at a training
step, a draw of ``reference_lines`` of them. ``f`` and ``D`` of a line read the same
tokens. In the line-term phase only the line head and its input maps train, so ``f``
does not change, and the gene pair alone cannot fill the line term. Validation recall
in the top 10% of ``s`` selects the epoch (``max_epochs``, ``patience``,
``learning_rate``). ``line_term.input`` names what the line head reads: ``model``,
the pair head's input; ``genes``, the gene vectors of the frozen sources alone, so the
line term changes with the line only through the gene-in-line features. With
``line_term.cross_line``, the loss adds ``weight`` times a loss between two training
lines of one study for one pair, one with the SL call and one without it:
``softplus(-(s(c+) - s(c-)))``. A score that is the same in every line gives log 2.

The pair head in two parts and the stage-two objective (SL protocol §16).
``model.head: decoupled``: the score is the linear head on the reference input (the
fit lines' mean expression, no cells, no context input; ``reference_line``) plus a
line part with weights of its own (``src.model.sl_embedding``). The
``mean_input`` control of such a run is the first part exactly. ``stage_two.cross_line``
(``null`` for none; ``weight``, ``examples_per_step``): the pair loss of stage two
adds ``weight`` times the cross-line loss above on the model's own score
(``cross_line_loss``); with the head in two parts the first part is the same in the
two lines, so the loss trains the line part alone. ``model.pair_features`` (``null``
for none; ``wide_expression``, that gene-in-line cache): the score adds a linear term
on the pair-in-line features of the line minus the same features on the reference
input (``line_features``: there the scaled expression is 0, no gene is silenced and
the predicted dependency is the model's on the reference input). Both need
``line_term: null``.

The centred pair head (SL protocol §17). ``model.head: centered`` adds a centred
line-deviation term ``r . (phi2(c) - centre)`` to the linear head, where ``centre``
is the mean of ``phi2`` over the SL training lines (``Data.training_lines``, every
cell and no draw; ``reference_line``), and ``r`` starts at zero and stays frozen in
the frozen phase of stage two. The mean of the score over the SL training lines
equals ``s_pair``, which is the ``mean_input`` control. ``centered_detached``
detaches ``phi2(c) - centre`` in the ``r`` term, so that term trains ``r`` alone
and gives no gradient to the backbone.

Three options widen what the model reads of a line (design
docs/specs/2026-11-24-context-specific-sl-architecture-design.md, §5.4 and §6).
``space_measured_share``: the basal mean token reads the bulk genes that at least that
share of the labelled single-cell training lines measure (an unmeasured value takes the
training mean), not only the genes that every held-out line measures (``null``).
``bulk_training_lines``: the split file's bulk-only lines with a labelled row join stage
two's training lines; such a line reads its DepMap bulk RNA as the basal mean token's
input and has no cells, and stage one's fit lines do not change (they hold no line with
an SL label). ``line_term.pair_in_line``: the line head also reads the pair-in-line
features (``src.model.sl_embedding.pair_in_line``), from the line's wide expression (the
``wide_expression`` gene-in-line cache), the paralog and complex tables of the linear
model's reference and the model's own predicted dependency of each gene in the line (no
gradient).

Outputs: ``scores/embedding.parquet`` for the benchmark harness (``extra_scores``);
the basal-input controls ``scores/embedding_mean_input.parquet`` (the fit lines' mean
input), ``scores/embedding_other_line.parquet`` (another line's input; with
``eval.other_lines`` above 1 also ``embedding_other_line_2.parquet`` and on, one for
each other line) and ``scores/embedding_no_cells.parquet`` (the line's own input
without its cells); with ``cells.subgroups``,
``scores/embedding_pooled_cells.parquet`` (the subgroups of each line pooled to their
weighted mean); with a knowledge context, ``scores/embedding_no_context.parquet`` (the
line's own input without its context token); with a line term,
``scores/embedding_line_term.parquet`` (``s``) and
``scores/embedding_line_term_other_line.parquet`` (``s`` with ``f`` and ``D`` read in
another line; also ``_2`` and on); ``predictions.parquet`` (the model's GeneEffect of
the SL lines), ``best.pt``, ``metrics.json`` and ``results.md``."""

from __future__ import annotations

import argparse
import copy
import functools
import json
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from torch import Tensor
from torch.nn import functional as F

from src.data.io import jsonable, write_json, write_text
from src.eval.accuracy import wide_accuracy
from src.experiments.config import read_yaml, require_keys
from src.experiments.run_dir import bind
from src.experiments.sl.benchmark_baselines import (
    METRICS,
    sl_metrics,
)
from src.experiments.sl.conditional import (
    KEYS,
    soft_weights,
    training_rows,
    write_scores,
)
from src.linear_model.targets import Definitions, residual_frame
from src.model.sl_embedding import (
    CENTERED,
    FUSIONS,
    GENE_MERGES,
    HEADS,
    CONTEXT_MERGES,
    KNOWLEDGE_FORMS,
    PAIR_WIDTH,
    GeneLineModel,
    Line,
    pair_in_line,
)
from src.training.stage_one_trainer import masked_mse

#: The validation metric that selects the epoch and the phase (SL protocol §3).
SELECT = "auprc_corrected"
log = logging.getLogger(__name__)

SCORER = "embedding"
SECTIONS = {
    "model": {"hidden", "head_hidden", "head", "fusion", "mean_token_fusion",
              "input_norm", "state_norm", "cell_token_zero_start",
              "gene_context_inputs", "context_inputs", "knowledge_context",
              "pair_features"},
    "cells": {"per_step", "dropout", "mean_token_dropout", "subgroups", "components"},
    "stage_one": {"max_epochs", "patience", "learning_rate", "weight_decay",
                  "clip_norm", "warmup_steps", "basal_weight_decay", "basal_part",
                  "lines_per_step", "genes_per_step"},
    "stage_two": {"max_epochs", "patience", "steps_per_epoch", "lines_per_step",
                  "rows_per_line", "learning_rate", "backbone_learning_rate",
                  "weight_decay", "clip_norm", "ema_decay", "cross_line",
                  "geneeffect_weights"},
    "eval": {"rows_per_chunk", "genes_per_chunk", "other_lines"},
}  # fmt: skip
#: The name of the wide expression among a line's gene-level tables (``Line.genes``).
WIDE = "wide_expression"
#: The cells of one soft subgroup, on average, at the least (``subgroup_tokens``).
SUBGROUP_CELLS = 25
LINE_TERM = {"reference_lines", "max_epochs", "patience", "learning_rate",
             "own_expression", "gene_in_line", "joint", "input",
             "cross_line", "pair_in_line"}  # fmt: skip


def load_config(path: Path) -> dict[str, Any]:
    config = read_yaml(path)
    require_keys(
        config,
        {"kind", "seed", "output_root", "task", "linear_model", "labels", "split",
         "gene_sources", "cell_embeddings", "bulk_cell_embeddings", "top_k",
         "line_term", "alignment",
         "space_measured_share", "bulk_training_lines", *SECTIONS},
        "config",
    )  # fmt: skip
    if config["kind"] != "sl_embedding":
        raise ValueError(f"{path} is a {config['kind']} config")
    for name, keys in SECTIONS.items():
        require_keys(config[name], keys, name)
    term = config["line_term"]
    if term is not None:
        require_keys(term, LINE_TERM, "line_term")
        if term["input"] not in ("model", "genes"):
            raise ValueError(f"line_term.input: model or genes, not {term['input']!r}")
        if term["cross_line"] is not None:
            require_keys(
                term["cross_line"], {"weight", "examples_per_step"},
                "line_term.cross_line",
            )  # fmt: skip
        if term["pair_in_line"] and "wide_expression" not in term["gene_in_line"]:
            raise ValueError(
                "line_term.pair_in_line reads the wide_expression gene-in-line cache"
            )
    model = config["model"]
    if model["head"] not in HEADS:
        raise ValueError(f"model.head: one of {HEADS}, not {model['head']!r}")
    if model["fusion"] not in FUSIONS:
        raise ValueError(f"model.fusion: one of {FUSIONS}, not {model['fusion']!r}")
    if model["mean_token_fusion"] not in (None, *FUSIONS):
        raise ValueError(f"model.mean_token_fusion: null or one of {FUSIONS}")
    for key in ("input_norm", "state_norm", "cell_token_zero_start"):
        if not isinstance(model[key], bool):
            raise ValueError(f"model.{key}: true or false")
    for stage in ("stage_one", "stage_two"):
        limit = config[stage]["clip_norm"]
        if limit is not None and not (
            isinstance(limit, (int, float))
            and not isinstance(limit, bool)
            and 0 < limit < float("inf")
        ):
            raise ValueError(f"{stage}.clip_norm: null or a finite number above 0")
    decay = config["stage_two"]["ema_decay"]
    if decay is not None and not (
        isinstance(decay, float) and 0 < decay < 1
    ):  # fmt: skip
        raise ValueError("stage_two.ema_decay: null or a number between 0 and 1")
    cross, features = config["stage_two"]["cross_line"], model["pair_features"]
    if cross is not None:
        require_keys(cross, {"weight", "examples_per_step"}, "stage_two.cross_line")
    if features is not None:
        require_keys(features, {WIDE}, "model.pair_features")
    if term is not None and (cross is not None or features is not None):
        raise ValueError(
            "stage_two.cross_line and model.pair_features need line_term: null (the "
            "line term has its own cross-line loss and pair-in-line features)"
        )
    for name, spec in model["gene_context_inputs"].items():
        require_keys(spec, {"cache", "merge"}, f"model.gene_context_inputs.{name}")
        if spec["merge"] not in GENE_MERGES:
            raise ValueError(
                f"model.gene_context_inputs.{name}.merge: one of {GENE_MERGES}"
            )
        if (spec["cache"] is None) != (name == "expression"):
            raise ValueError(
                "model.gene_context_inputs: `expression` (the line's own expression) "
                "has no cache; every other input names its gene-in-line cache"
            )
    for name, spec in model["context_inputs"].items():
        require_keys(
            spec, {"table", "components", "merge"}, f"model.context_inputs.{name}"
        )
        if spec["merge"] not in CONTEXT_MERGES:
            raise ValueError(
                f"model.context_inputs.{name}.merge: one of {CONTEXT_MERGES}"
            )
    knowledge = model["knowledge_context"]
    if knowledge is not None:
        require_keys(
            knowledge, {"table", "components", "form", "joint", "weight_decay"},
            "model.knowledge_context",
        )  # fmt: skip
        form = knowledge["form"]
        if form not in KNOWLEDGE_FORMS:
            raise ValueError(
                f"model.knowledge_context.form: one of {KNOWLEDGE_FORMS}, not {form!r}"
            )
        two_parts = form != "pair_attention" and not knowledge["joint"]
        if (
            term is not None
            or (knowledge["table"] is None and form not in ("attention",
                                                            "pair_attention"))
            or (form == "pair_attention" and knowledge["joint"])
            or (knowledge["weight_decay"] is None) == two_parts
        ):  # fmt: skip
            raise ValueError(
                "model.knowledge_context needs no line term; a table, but for an "
                "attention form; joint: false for the pair-level form; and a "
                "weight_decay (of the knowledge context, in the second part of stage "
                "one and in stage two) only when stage one has that part (a per-gene "
                "form with joint: false)"
            )
    if int(config["eval"]["other_lines"]) < 1:
        raise ValueError("eval.other_lines: 1 or more")
    rate = float(config["cells"]["mean_token_dropout"])
    if not 0.0 <= rate <= 1.0:
        raise ValueError("cells.mean_token_dropout: a rate from 0 to 1")
    if rate and config["cell_embeddings"] is None:
        raise ValueError(
            "cells.mean_token_dropout above 0 needs cell_embeddings: only a line "
            "with cells loses its basal mean token"
        )
    alignment = config["alignment"]
    if alignment is not None:
        require_keys(alignment, {"weight", "components"}, "alignment")
        count = alignment["components"]
        if count is not None and (
            not isinstance(count, int) or isinstance(count, bool) or count < 1
        ):
            raise ValueError("alignment.components: null or a number, 1 or above")
        if count is not None and (
            term is not None or "expression" in model["gene_context_inputs"]
        ):
            raise ValueError(
                "alignment.components: no line term and no `expression` gene-level "
                "context input (they read the genes of the expression row)"
            )
        weight = alignment["weight"]
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not 0 <= weight < float("inf")
        ):
            raise ValueError("alignment.weight: a finite number, 0 or above")
    if (alignment is not None or model["mean_token_fusion"] is not None) and (
        rate != 1.0
        or float(config["cells"]["dropout"])
        or config["bulk_cell_embeddings"] is not None
    ):
        raise ValueError(
            "alignment and model.mean_token_fusion need a model in which a line "
            "reads one basal input: cells.mean_token_dropout: 1, cells.dropout: 0 "
            "and no bulk_cell_embeddings"
        )
    subgroups = config["cells"]["subgroups"]
    if subgroups is not None:
        require_keys(subgroups, {"count", "hidden", "heads"}, "cells.subgroups")
        if (
            config["cell_embeddings"] is None
            or term is not None
            or model["head"] not in ("linear", "decoupled", *CENTERED)
            or not 1 <= int(subgroups["count"]) <= int(config["cells"]["per_step"])
        ):
            raise ValueError(
                "cells.subgroups needs cell_embeddings, the linear, decoupled or "
                "centred head, no line term, and a count from 1 to cells.per_step"
            )
    # shortcut: the centre of the pair spread term and of a gene-level input is not
    # computed; upgrade when the default backbone runs with this head
    if model["head"] in CENTERED and (
        term is not None
        or features is not None
        or model["gene_context_inputs"]
        or knowledge is not None
        or any(
            spec["merge"] == "head_film"
            for spec in model["context_inputs"].values()
        )
        or (subgroups is not None and int(subgroups["count"]) != 1)
    ):
        raise ValueError(
            "a centred head needs line_term: null, model.pair_features: null, no "
            "model.gene_context_inputs, model.knowledge_context: null, no context "
            "input with merge head_film, and cells.subgroups null or count 1"
        )
    if model["fusion"] in ("gated", "loading") and (
        model["cell_token_zero_start"] or rate != 1.0
    ):  # fmt: skip
        raise ValueError(
            "model.fusion: gated and loading need model.cell_token_zero_start: false "
            "and cells.mean_token_dropout: 1 (a zero basal state gives them no "
            "gradient, and the basal mean token starts at zero)"
        )
    if model["fusion"] == "loading" and term is not None:
        raise ValueError("model.fusion: loading needs line_term: null")
    one = config["stage_one"]
    warm, decay = one["warmup_steps"], one["basal_weight_decay"]
    part = one["basal_part"]
    if isinstance(warm, bool) or not isinstance(warm, int) or warm < 0:
        raise ValueError("stage_one.warmup_steps: a whole number, 0 or above")
    if decay is not None and (
        isinstance(decay, bool) or not isinstance(decay, (int, float))
        or not 0 <= decay < float("inf")
    ):  # fmt: skip
        raise ValueError("stage_one.basal_weight_decay: null or a number, 0 or above")
    if part is not None:
        require_keys(part, {"learning_rate"}, "stage_one.basal_part")
        if not 0 < float(part["learning_rate"]) < float("inf"):
            raise ValueError("stage_one.basal_part.learning_rate: a number above 0")
    count = config["cells"]["components"]
    if count is not None and (
        isinstance(count, bool) or not isinstance(count, int) or count < 1
        or subgroups is None or int(subgroups["count"]) != 1
    ):  # fmt: skip
        raise ValueError(
            "cells.components: null, or a number of components of the mean cell "
            "embedding (cells.subgroups.count: 1)"
        )
    if config["bulk_cell_embeddings"] is not None and (
        config["cell_embeddings"] is None
        or (subgroups is not None and int(subgroups["count"]) != 1)
    ):
        raise ValueError(
            "bulk_cell_embeddings needs cell_embeddings, and raw cells or one "
            "subgroup: the soft subgroups read the HVG counts of real cells"
        )
    if not config["gene_sources"]:
        raise ValueError("gene_sources: one source or more")
    return config


@dataclass
class Data:
    """Everything the model reads, on one device. ``lines`` orders the line-level
    tensors; a line's cells are ``cells[offsets[i] : offsets[i + 1]]`` (none for a
    bulk-only line). ``targets`` (lines x genes) holds GeneEffect on one scale
    (``(GeneEffect - centre) / scale``) of the fit lines and of the early-stop lines
    only, NaN elsewhere. ``rows`` are the benchmark's rows with ``line`` (position in
    ``lines``), ``a`` and ``b`` (positions in ``genes``; -1 for an anchor without a gene
    vector). ``in_line`` holds each source's gene-in-line features (feature lines x
    genes + 1 x width, float16; the last column is the presence flag, the last gene row
    is zero); the feature lines are the lines with benchmark rows, and ``in_line_at``
    gives each line's row in them (-1 for a line without rows). ``pair_index``
    (``pair_index``; None without ``line_term.pair_in_line`` and without
    ``model.pair_features``) holds the paralog and partner tables on the gene axis.
    ``pair_wide`` (None without ``model.pair_features``) holds the wide expression of
    the feature lines, as an entry of ``in_line``.
    ``gene_context_inputs`` holds each gene input of
    the model (lines x genes + 1 x width, float16, as ``in_line`` but for every line);
    ``context_inputs`` each context input (lines x width; the last value is the presence
    flag). ``mean_token_dropout`` is the config's ``cells.mean_token_dropout``
    (``mean_token_kept``). With ``cells.subgroups``, ``cells`` holds each line's
    subgroup centroids and ``prior`` their weights (``subgroup_tokens``).
    ``knowledge`` (lines x width; the last value is the presence flag) is the input of
    the knowledge context (None: none, or the form reads no input). With the config's
    ``alignment``: its weight (``alignment``); ``paired``, the fit lines with cells
    and bulk RNA that are in the loss, ``paired_held``, those that are not, and
    ``paired_check``, the SL training lines with both (never in the
    loss), whose ``expression`` row is the bulk RNA; ``bulk_stop``, the bulk-only SL
    training lines with GeneEffect (``targets`` holds theirs too). ``training_lines``
    (sorted CPU ``LongTensor``): the positions in ``lines`` of the SL training lines
    (those with a row of ``training_rows``)."""

    genes: list[str]
    lines: list[str]
    expression: Tensor
    cells: Tensor
    offsets: Tensor
    targets: Tensor
    fit: Tensor
    stop: Tensor
    rows: pd.DataFrame
    sources: dict[str, tuple[Tensor, Tensor]]
    m_g: np.ndarray
    centre: float
    scale: float
    in_line: dict[str, Tensor]
    in_line_at: Tensor
    pair_index: dict[str, Tensor] | None = None
    pair_wide: Tensor | None = None
    gene_context_inputs: dict[str, Tensor] = field(default_factory=dict)
    context_inputs: dict[str, Tensor] = field(default_factory=dict)
    mean_token_dropout: float = 0.0
    prior: Tensor | None = None
    knowledge: Tensor | None = None
    alignment: float = 0.0
    paired: Tensor | None = None
    paired_held: Tensor | None = None
    paired_check: Tensor | None = None
    bulk_stop: Tensor | None = None

    @property
    def device(self) -> torch.device:
        return self.expression.device

    @functools.cached_property
    def training_lines(self) -> Tensor:
        """The positions in ``lines`` of the SL training lines (those with a row of
        ``training_rows``), sorted, on the CPU."""
        lines = sorted(set(self.rows.loc[training_rows(self.rows), "line"].tolist()))
        return torch.tensor(lines, dtype=torch.long)


def build_model(config: Mapping[str, Any], data: Data) -> GeneLineModel:
    term, knowledge = config["line_term"], config["model"]["knowledge_context"]
    return GeneLineModel(
        data.sources,
        expression_dim=data.expression.shape[1],
        cell_dim=data.cells.shape[1],
        hidden=int(config["model"]["hidden"]),
        head_hidden=int(config["model"]["head_hidden"]),
        head=config["model"]["head"],
        gene_context_inputs={
            name: (t.shape[2], config["model"]["gene_context_inputs"][name]["merge"])
            for name, t in data.gene_context_inputs.items()
        },
        context_inputs={
            name: (t.shape[1], config["model"]["context_inputs"][name]["merge"])
            for name, t in data.context_inputs.items()
        },
        gene_in_line={name: t.shape[2] for name, t in data.in_line.items()},
        line_input="model" if term is None else term["input"],
        pair_in_line=PAIR_WIDTH if term is not None and term["pair_in_line"] else 0,
        pair_features=data.pair_wide is not None,
        fusion=config["model"]["fusion"],
        mean_fusion=config["model"]["mean_token_fusion"],
        input_norm=config["model"]["input_norm"],
        state_norm=config["model"]["state_norm"],
        cell_token_zero_start=config["model"]["cell_token_zero_start"],
        knowledge=None if knowledge is None else (
            knowledge["form"],
            None if data.knowledge is None else data.knowledge.shape[1],
        ),
        cell_readout=None if data.prior is None else (
            int(config["cells"]["subgroups"]["hidden"]),
            int(config["cells"]["subgroups"]["heads"]),
        ),
    ).to(data.device)  # fmt: skip


def cell_batch(
    data: Data,
    lines: Tensor,
    per_line: int | None,
    generator: torch.Generator | None,
    dropout: float = 0.0,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    """The padded cells of ``lines`` (lines, k, cell_dim), their mask and, when the
    cells are soft subgroups, their weights (0 at a pad; else None): all of a line's
    cells, or ``per_line`` of them drawn without replacement; with ``dropout``, a
    line loses all its cells at that rate. (None, None, None) when no line of the
    block has a cell left."""
    lines = lines.cpu()
    starts = data.offsets[lines].tolist()
    counts = (data.offsets[lines + 1] - data.offsets[lines]).tolist()
    picks = []
    for start, count in zip(starts, counts):
        if dropout and torch.rand((), generator=generator).item() < dropout:
            count = 0
        if per_line is None or count <= per_line:
            picks.append(start + torch.arange(count))
        else:
            picks.append(start + torch.randperm(count, generator=generator)[:per_line])
    width = max(len(pick) for pick in picks)
    if width == 0:
        return None, None, None
    index = torch.zeros(len(picks), width, dtype=torch.long)
    mask = torch.zeros(len(picks), width, dtype=torch.bool)
    for i, pick in enumerate(picks):
        index[i, : len(pick)] = pick
        mask[i, : len(pick)] = True
    index, mask = index.to(data.device), mask.to(data.device)
    prior = None if data.prior is None else data.prior[index] * mask
    return data.cells[index], mask, prior


def scoring(function: Callable[..., Any]) -> Callable[..., Any]:
    """A function that scores with a model, its first argument: no gradient, and the
    model in evaluation mode for the call (a dropout layer is off); the mode of each
    of its modules before the call is set again."""

    @functools.wraps(function)
    def scored(model: GeneLineModel, *args: Any, **kwargs: Any) -> Any:
        modes = [(module, module.training) for module in model.modules()]
        model.eval()
        try:
            with torch.no_grad():
                return function(model, *args, **kwargs)
        finally:
            for module, training in modes:
                module.training = training

    return scored


def clip(parameters: Sequence[torch.nn.Parameter], norm: float | None) -> None:
    """Limits the gradient norm of one step to ``norm`` (None: no limit). A gradient
    norm that is not finite (a NaN or infinite entry, or a norm that overflows) is
    an error: a clipped step from it would be 0 or NaN."""
    if norm is not None:
        torch.nn.utils.clip_grad_norm_(parameters, float(norm), error_if_nonfinite=True)


def finite_loss(loss: Tensor, where: str) -> Tensor:
    """``loss``, or an error that names the part of the training when it is not
    finite: no optimizer step is made from it."""
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError(f"{where}: the training loss is {float(loss)}")
    return loss


def finite_scores(scores: np.ndarray, lines: np.ndarray, what: str) -> np.ndarray:
    """``scores``, or an error that names the lines (``lines``: the line of each
    score) with a score that is not finite. The benchmark's metrics leave such a row
    out (a baseline that does not cover it), so a model with a NaN in one line would
    be scored, and its epoch selected, on the other lines."""
    bad = ~np.isfinite(scores)
    if bad.any():
        raise FloatingPointError(
            f"{what}: {int(bad.sum())} of {len(scores)} scores are not finite, in "
            f"the lines {sorted(set(np.asarray(lines)[bad].tolist()))[:10]}"
        )
    return scores


def mean_token_kept(
    mask: Tensor | None, rate: float, generator: torch.Generator | None
) -> Tensor | None:
    """The lines of a block that keep their basal mean token (lines, bool); None
    when every line keeps it. At a training step (``generator`` is given) a line
    that has cells in ``mask`` loses the token at ``rate``, so no line loses the
    token and its cells together. At scoring every line keeps it; but at a rate of 1
    a line with cells never reads it, in training and at scoring. No random draw at
    a rate of 0."""
    if not rate or mask is None or (rate < 1 and generator is None):
        return None
    lost = mask.any(dim=1)
    if rate < 1:
        draws = torch.rand(len(lost), generator=generator)
        lost = lost & (draws < rate).to(lost.device)
    return ~lost


def line_tokens(
    model: GeneLineModel,
    data: Data,
    lines: Tensor,
    per_line: int | None,
    generator: torch.Generator | None,
    dropout: float = 0.0,
    pooled: bool = False,
    with_cells: bool = True,
    bulk_read: bool = False,
) -> Line:
    """What the model reads of the block ``lines``: their tokens, with the line
    inputs merged, and their gene-level context inputs. ``pooled``: the soft
    subgroups of each line are replaced by their weighted mean before the cell
    token map, one subgroup (a control of the pooled input: with a cell token map
    that is not linear, the mapped mean changes with the spread). ``with_cells``
    false: the lines read no cell, and each keeps or loses its basal mean token as
    it does with its cells (a control). ``bulk_read``: the lines read no cell and
    each keeps its basal mean token (the bulk read of a line with the two inputs)."""
    cells = mask = prior = kept = None
    if not bulk_read:
        cells, mask, prior = cell_batch(data, lines, per_line, generator, dropout)
        kept = mean_token_kept(mask, data.mean_token_dropout, generator)
    if not with_cells:
        cells = mask = prior = None
    if pooled and prior is not None:
        cells = (prior.unsqueeze(-1) * cells.float()).sum(dim=1, keepdim=True)
        mask = mask.any(dim=1, keepdim=True)
        prior = mask.to(prior.dtype)
    at = lines.to(data.device)
    block = model.tokens(
        data.expression[at], cells, mask,
        {name: table[at] for name, table in data.context_inputs.items()},
        kept,
        prior,
        None if data.knowledge is None else data.knowledge[at],
    )  # fmt: skip
    return block._replace(genes={n: t[at] for n, t in data.gene_context_inputs.items()})


def one_line(
    model: GeneLineModel,
    data: Data,
    line: int,
    per_line: int | None,
    generator: torch.Generator | None,
    dropout: float = 0.0,
    pooled: bool = False,
    with_cells: bool = True,
) -> Line:
    """What the model reads of one line; with ``model.pair_features``, also its wide
    expression (among the gene-level tables); with the head in two parts or a centred
    head, also the reference input."""
    tokens = line_tokens(
        model, data, torch.tensor([line]), per_line, generator, dropout, pooled,
        with_cells,
    ).one(0)  # fmt: skip
    if data.pair_wide is not None:
        at = int(data.in_line_at[line])
        if at < 0:
            raise ValueError(f"line {data.lines[line]} has no wide expression")
        tokens = tokens._replace(genes={**tokens.genes, WIDE: data.pair_wide[at]})
    if model.head_form in ("decoupled", *CENTERED):
        tokens = tokens._replace(reference=reference_line(model, data))
    return tokens


def reference_line(model: GeneLineModel, data: Data) -> Line:
    """The reference input: the fit lines' mean expression (a zero row of the scaled
    expression), no cells, and no context input, gene-level input or wide expression
    (zeros with a presence flag of 0). The score on it reads the genes alone. With
    the head in two parts it is its own reference. In a model in which no line reads
    the basal mean token (a mean token dropout of 1 and cells for every line) the
    reference has none either: it is the ``no_cells`` control of every line, and
    the token map has no gradient. For a centred head, it is instead the block of
    the SL training lines (``Data.training_lines``) with every cell and no draw."""
    if model.head_form in CENTERED:
        return line_tokens(model, data, data.training_lines, None, None)

    def absent(tables: Mapping[str, Tensor]) -> dict[str, Tensor]:
        return {name: torch.zeros_like(table[:1]) for name, table in tables.items()}

    # else the token map trains through the reference alone, on an input no line has
    cells_alone = data.mean_token_dropout == 1.0 and bool(
        (data.offsets[1:] > data.offsets[:-1]).all()
    )
    line = model.tokens(
        torch.zeros_like(data.expression[:1]), None, None, absent(data.context_inputs),
        torch.zeros(1, dtype=torch.bool, device=data.device) if cells_alone else None,
    )  # fmt: skip
    genes = absent(data.gene_context_inputs)
    if data.pair_wide is not None:
        genes[WIDE] = torch.zeros_like(data.pair_wide[:1])
    line = line._replace(genes=genes).one(0)
    return line._replace(reference=line) if model.head_form == "decoupled" else line


def line_features(
    model: GeneLineModel,
    data: Data,
    u: Tensor,
    tokens: Line,
    config: Mapping[str, Any],
) -> Callable[[Tensor, Tensor, Tensor], Tensor] | None:
    """With ``model.pair_features``: the function of rows (``a``, ``b``: gene
    positions; ``combinatorial``) that gives ``pair_in_line`` of the line of
    ``tokens`` minus ``pair_in_line`` on the reference input (rows, ``PAIR_WIDTH``).
    On the reference the scaled expression is 0, no gene is silenced, the presence
    flags are the line's own and the predicted dependency is the model's on
    ``reference_line``; so the difference is zero for the reference input itself.
    The predicted dependency (on the rows ``u`` of ``gene_vectors``) has no
    gradient. None without the features."""
    if data.pair_wide is None:
        return None
    wide = tokens.genes[WIDE].float()
    # value, silenced flag (the scaled flag is above 0 only where it is 1), presence
    value, silenced, present = wide[:, 0], (wide[:, 1] > 0).float(), wide[:, -1].bool()
    chunk = int(config["eval"]["genes_per_chunk"])

    def dependency(line: Line) -> Tensor:
        block = line.block()
        with torch.no_grad():
            return torch.cat([
                model.dependency(u[part], block, block.of(part))[0]
                for part in torch.arange(len(u), device=u.device).split(chunk)
            ])  # fmt: skip

    own, base = dependency(tokens), dependency(reference_line(model, data))
    none = torch.zeros_like(value)

    def features(a: Tensor, b: Tensor, combinatorial: Tensor) -> Tensor:
        return pair_in_line(
            a, b, combinatorial, value, silenced, present, own, **data.pair_index
        ) - pair_in_line(a, b, combinatorial, none, none, present, base,
                         **data.pair_index)  # fmt: skip

    return features


def row_scores(
    model: GeneLineModel,
    pairs: PairRows,
    u: Tensor,
    at: Tensor,
    tokens: Line,
    features: Callable[[Tensor, Tensor, Tensor], Tensor] | None,
) -> Tensor:
    """The SL logit of the row positions ``at`` read on ``tokens``; ``features``:
    ``line_features`` of those tokens."""
    a, b, flag = pairs.a[at], pairs.b[at], pairs.combinatorial[at]
    return model.pair(
        u[a], u[b], flag, tokens, tokens.of(a), tokens.of(b),
        None if features is None else features(a, b, flag),
    )  # fmt: skip


def dependency_loss(
    model: GeneLineModel,
    data: Data,
    genes: Tensor,
    lines: Tensor,
    config: Mapping[str, Any],
    generator: torch.Generator,
) -> Tensor:
    """The GeneEffect loss of a block of genes by fit lines (it has a label); with
    ``Data.alignment``, plus the alignment loss of the block's lines with the two
    inputs (the module docstring)."""
    cells = config["cells"]
    tokens = line_tokens(
        model, data, lines, int(cells["per_step"]), generator, float(cells["dropout"])
    )
    u = model.gene_vectors()[genes]
    gene, v = model.read(u, tokens, tokens.of(genes))
    loss = masked_mse(v.sum(-1), data.targets[lines][:, genes])
    if not data.alignment:
        return loss
    both = torch.isin(lines, data.paired)
    if both.sum() < 2:
        return loss
    bulk = line_tokens(model, data, lines[both], None, None, bulk_read=True)
    gene_bulk, v_bulk = model.read(u, bulk, bulk.of(genes), fixed=True)
    target = (v - gene)[both].detach()
    target = target - target.mean(dim=0, keepdim=True)
    read = v_bulk - gene_bulk
    read = read - read.mean(dim=0, keepdim=True)
    size = target.square().sum() + read.detach().square().sum()
    gap = (read - target).square().sum() / size.clamp_min(1e-12)
    return loss + data.alignment * gap


#: Of the fit lines with the two inputs, every one in this many stays out of the
#: alignment loss (``Data.paired_held``).
HELD_PAIRED = 5
#: The genes ``alignment_telemetry`` reads: a fixed draw of at most this many.
TELEMETRY_GENES = 2048


@scoring
def alignment_telemetry(
    model: GeneLineModel, data: Data, lines: Tensor
) -> dict[str, Any] | None:
    """How near the bulk read of each of ``lines`` (they have cells and bulk RNA) is
    to the read of its cells, on a fixed draw of genes; None with fewer than two
    lines. ``D`` is the part of ``V`` that the line gives, as one vector for a line
    (genes x width). ``cosine``: of the two ``D`` of a line. With the mean over the
    lines removed from each read: ``own``, the cosine of the two ``D`` of a line;
    ``other``, of the ``D`` of two different lines; ``nearest``, the share of lines
    whose own bulk read has the highest cosine. ``z``: the Pearson correlation,
    over the genes, of the two reads' ``z`` of a line, each less its mean over the
    lines. Each is the mean over the lines. ``cells_constant`` and
    ``bulk_constant``: the share of lines whose ``D`` in that read is the median
    ``D`` of the lines, so the read gives the line nothing of its own (a fusion
    whose hidden units are all at zero)."""
    if len(lines) < 2:
        return None
    draw = torch.Generator().manual_seed(0)
    genes = torch.randperm(len(data.genes), generator=draw)[:TELEMETRY_GENES]
    genes = genes.to(data.device)
    u = model.gene_vectors()[genes]
    reads = []
    for bulk_read in (False, True):
        tokens = line_tokens(model, data, lines, None, None, bulk_read=bulk_read)
        gene, v = model.read(u, tokens, tokens.of(genes))
        reads.append(((v - gene).flatten(1), v.sum(-1)))
    (d_cells, z_cells), (d_bulk, z_bulk) = reads

    def centred(t: Tensor, dim: int = 0) -> Tensor:
        return t - t.mean(dim=dim, keepdim=True)

    cosine = (
        F.normalize(centred(d_cells), dim=1) @ F.normalize(centred(d_bulk), dim=1).T
    )

    def constant(d: Tensor) -> float:
        off = (d - d.median(dim=0).values).norm(dim=1)
        return float((off <= 1e-6 * d.norm(dim=1).clamp_min(1e-12)).float().mean())

    count = len(lines)
    own = cosine.diagonal()
    at = torch.arange(count, device=cosine.device)
    return {
        "lines": count,
        "cosine": float(F.cosine_similarity(d_cells, d_bulk, dim=1).mean()),
        "own": float(own.mean()),
        "other": float((cosine.sum() - own.sum()) / (count * (count - 1))),
        "nearest": float((cosine.argmax(dim=1) == at).float().mean()),
        "cells_constant": constant(d_cells),
        "bulk_constant": constant(d_bulk),
        "z": float(
            F.cosine_similarity(
                centred(centred(z_cells), 1), centred(centred(z_bulk), 1), dim=1
            ).mean()
        ),
    }


def stage_one_telemetry(
    model: GeneLineModel, data: Data, config: Mapping[str, Any]
) -> dict[str, Any]:
    """With the config's ``alignment``: ``alignment_telemetry`` on the fit lines
    with the two inputs in the loss (``fit``) and out of it (``held``) and on the SL
    training lines with both, and the GeneEffect loss of the bulk-only SL training
    lines; else nothing."""
    if data.paired is None:
        return {}
    bulk_loss = None
    if len(data.bulk_stop):
        z = predict_dependency(model, data, data.bulk_stop, config)
        bulk_loss = float(masked_mse(z, data.targets[data.bulk_stop].cpu()))
    return {
        "bulk_stop_loss": bulk_loss,
        "alignment": {
            "fit": alignment_telemetry(model, data, data.paired),
            "held": alignment_telemetry(model, data, data.paired_held),
            "sl_train": alignment_telemetry(model, data, data.paired_check),
        },
    }


@scoring
def predict_dependency(
    model: GeneLineModel,
    data: Data,
    lines: Tensor,
    config: Mapping[str, Any],
    context: bool = True,
) -> Tensor:
    """``z`` (lines x genes, on the CPU) with every cell of each line; without the
    context token of the knowledge context when ``context`` is false."""
    u = model.gene_vectors()[:-1]
    chunk = int(config["eval"]["genes_per_chunk"])
    out = torch.empty(len(lines), len(u))
    for i, line in enumerate(lines.tolist()):
        tokens = line_tokens(model, data, torch.tensor([line]), None, None)
        if not context:
            tokens = tokens._replace(context=None)
        for part in torch.arange(len(u), device=u.device).split(chunk):
            out[i, part.cpu()] = model.dependency(u[part], tokens, tokens.of(part))[
                0
            ].cpu()
    return out


def stop_loss(model: GeneLineModel, data: Data, config: Mapping[str, Any]) -> float:
    z = predict_dependency(model, data, data.stop, config)
    return float(masked_mse(z, data.targets[data.stop].cpu()))


def basal_groups(
    model: GeneLineModel,
    parameters: Sequence[torch.nn.Parameter],
    decay: float | None,
    **options: Any,
) -> list[dict[str, Any]]:
    """The optimizer's groups of ``parameters`` (each with ``options``): one group
    without ``decay``; with it, the basal read (``basal_parameters``) has that weight
    decay, but for a bias or a norm gain (one dimension), which has none, and the
    other parameters keep the optimizer's."""
    if decay is None:
        return [{"params": list(parameters), **options}]
    basal = {id(p) for p in model.basal_parameters()}
    own = [p for p in parameters if id(p) in basal]
    groups = [
        {"params": [p for p in parameters if id(p) not in basal], **options},
        {"params": [p for p in own if p.ndim > 1], "weight_decay": float(decay),
         **options},
        {"params": [p for p in own if p.ndim <= 1], "weight_decay": 0.0, **options},
    ]  # fmt: skip
    return [group for group in groups if group["params"]]


def blocks(count: int, size: int, generator: torch.Generator) -> list[Tensor]:
    return list(torch.split(torch.randperm(count, generator=generator), size))


def fit_dependency(
    model: GeneLineModel,
    data: Data,
    config: Mapping[str, Any],
    generator: torch.Generator,
    parameters: Sequence[torch.nn.Parameter] | None = None,
    weight_decay: float | None = None,
    learning_rate: float | None = None,
) -> list[dict[str, Any]]:
    """Stage one. Leaves ``model`` at the epoch with the lowest loss on the SL
    training lines (epoch 0, the model as it comes in, is a candidate).
    ``parameters``: what trains (default: the backbone), with ``weight_decay`` and
    ``learning_rate`` (default: the stage's); every other parameter is frozen. The
    basal read has ``stage_one.basal_weight_decay`` when it is set (``basal_groups``),
    and the learning rate rises in a line over ``stage_one.warmup_steps`` steps."""
    train = config["stage_one"]
    parameters = model.backbone() if parameters is None else list(parameters)
    trained = {id(p) for p in parameters}
    for parameter in model.parameters():
        parameter.requires_grad_(id(parameter) in trained)
    rate = train["learning_rate"] if learning_rate is None else learning_rate
    optimizer = torch.optim.AdamW(
        basal_groups(model, parameters, train["basal_weight_decay"]), lr=rate,
        weight_decay=train["weight_decay"] if weight_decay is None else weight_decay,
    )  # fmt: skip
    warm, done = int(train["warmup_steps"]), 0
    best = stop_loss(model, data, config)
    state, bad = copy.deepcopy(model.state_dict()), 0
    history = [{"epoch": 0, "train_loss": None, "stop_loss": best}
               | stage_one_telemetry(model, data, config)]  # fmt: skip
    for epoch in range(1, int(train["max_epochs"]) + 1):
        losses = []
        lines = [data.fit[b] for b in blocks(len(data.fit), train["lines_per_step"],
                                            generator)]  # fmt: skip
        genes = blocks(len(data.genes), train["genes_per_step"], generator)
        steps = [(g, c) for g in genes for c in lines]
        for index in torch.randperm(len(steps), generator=generator).tolist():
            block, fit_lines = steps[index]
            block = block.to(data.device)
            if not torch.isfinite(data.targets[fit_lines][:, block]).any():
                continue
            loss = dependency_loss(model, data, block, fit_lines, config, generator)
            finite_loss(loss, f"stage one, epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip(parameters, train["clip_norm"])
            if done < warm:
                for group in optimizer.param_groups:
                    group["lr"] = rate * (done + 1) / warm
            done += 1
            optimizer.step()
            losses.append(loss.detach())
        held = stop_loss(model, data, config)
        history.append(
            {"epoch": epoch, "train_loss": float(torch.stack(losses).mean()),
             "stop_loss": held} | stage_one_telemetry(model, data, config)
        )  # fmt: skip
        log.info(
            "stage one, epoch %d: training loss %.4f, loss on the SL training lines "
            "%.4f (epoch 0: %.4f)",
            epoch, history[-1]["train_loss"], held, history[0]["stop_loss"],
        )  # fmt: skip
        if held < best:
            best, state, bad = held, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= int(train["patience"]):
                break
    model.load_state_dict(state)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return history


def cross_line_examples(rows: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """The cross-line examples of the training rows (``training_rows``): a row with
    the SL call and a row without it, of one study, design and pair (``gene_a``,
    ``gene_b``) in two different lines. One entry for each study with an example,
    studies in sorted order: the row positions (with the call, without it)."""
    keep = np.flatnonzero(training_rows(rows))
    keys = ["study_id", "design", "gene_a", "gene_b"]
    frame = rows.iloc[keep][[*keys, "model_id", "label"]].assign(position=keep)
    both = frame[frame["label"] == 1].merge(
        frame[frame["label"] == 0], on=keys, suffixes=("_pos", "_neg")
    )
    both = both[both["model_id_pos"] != both["model_id_neg"]]
    return [
        (study["position_pos"].to_numpy(), study["position_neg"].to_numpy())
        for _, study in both.groupby("study_id", sort=True)
    ]


@dataclass
class PairRows:
    """Row-level tensors on the device, each training line's rows with the
    benchmark's weights as draw rates, and each study's cross-line examples
    (``cross_line_examples``; empty without a cross-line loss)."""

    line: Tensor
    a: Tensor
    b: Tensor
    combinatorial: Tensor
    label: Tensor
    draws: dict[int, tuple[Tensor, Tensor]]  # line -> (row positions, rates), CPU
    cross: list[tuple[Tensor, Tensor]]  # study -> (positions with the call, without)


def pair_rows(data: Data, config: Mapping[str, Any]) -> PairRows:
    rows, device = data.rows, data.device
    term = config["line_term"]
    cross = []
    if config["stage_two"]["cross_line"] is not None or (
        term is not None and term["cross_line"] is not None
    ):
        cross = [
            (torch.from_numpy(p), torch.from_numpy(n))
            for p, n in cross_line_examples(rows)
        ]
        if not cross:
            raise ValueError(
                "a cross_line loss is set, but no study has two training lines "
                "that differ on a pair: no cross-line example"
            )
    keep = training_rows(rows)
    chosen = rows[keep]
    positive, negative = soft_weights(chosen, chosen["label"].to_numpy(float))
    weight = pd.Series(positive + negative, index=np.flatnonzero(keep))
    draws = {
        int(line): (torch.tensor(at.index.to_numpy()), torch.tensor(at.to_numpy()))
        for line, at in weight.groupby(chosen["line"].to_numpy())
    }
    return PairRows(
        line=torch.tensor(rows["line"].to_numpy(), device=device),
        a=torch.tensor(rows["a"].to_numpy(), device=device),
        b=torch.tensor(rows["b"].to_numpy(), device=device),
        combinatorial=torch.tensor(
            (rows["design"] != "anchor").to_numpy(), device=device
        ),
        label=torch.tensor(rows["label"].to_numpy(np.float32), device=device),
        draws=draws,
        cross=cross,
    )


def step_rows(
    data: Data, pairs: PairRows, config: Mapping[str, Any], generator: torch.Generator
) -> Iterator[tuple[int, Tensor]]:
    """The lines and row positions of one step: ``lines_per_step`` training lines
    drawn evenly, ``rows_per_line`` rows of each drawn at the benchmark's weights."""
    train = config["stage_two"]
    lines = sorted(pairs.draws)
    for pick in torch.randint(
        len(lines), (int(train["lines_per_step"]),), generator=generator
    ).tolist():
        positions, rates = pairs.draws[lines[pick]]
        yield lines[pick], positions[
            torch.multinomial(
                rates, int(train["rows_per_line"]), replacement=True,
                generator=generator,
            )
        ].to(data.device)  # fmt: skip


def pair_loss(
    model: GeneLineModel,
    data: Data,
    pairs: PairRows,
    config: Mapping[str, Any],
    generator: torch.Generator,
) -> Tensor:
    """Binary cross-entropy of one step (``step_rows``), each line equal. With
    ``stage_two.cross_line``, plus its ``weight`` times ``cross_line_loss`` of the
    model's score."""
    cells = config["cells"]
    u = model.gene_vectors()

    def score(at: Tensor, tokens: Line) -> Tensor:
        features = line_features(model, data, u, tokens, config)
        return row_scores(model, pairs, u, at, tokens, features)

    losses = []
    for line, at in step_rows(data, pairs, config, generator):
        tokens = one_line(
            model, data, line, int(cells["per_step"]), generator,
            float(cells["dropout"]),
        )  # fmt: skip
        losses.append(
            F.binary_cross_entropy_with_logits(score(at, tokens), pairs.label[at])
        )
    loss = torch.stack(losses).mean()
    cross = config["stage_two"]["cross_line"]
    if cross is None:
        return loss
    return loss + float(cross["weight"]) * cross_line_loss(
        model, data, pairs, config, generator, int(cross["examples_per_step"]),
        lambda at, line, tokens: score(at, tokens),
    )  # fmt: skip


@scoring
def pair_scores(
    model: GeneLineModel,
    data: Data,
    pairs: PairRows,
    rows: np.ndarray,
    config: Mapping[str, Any],
    tokens_of: Callable[[int], Line] | None = None,
) -> np.ndarray:
    """The SL logit of each row position in ``rows``, with every cell of its line;
    ``tokens_of`` gives a line other tokens than its own (``basal_input_controls``)."""
    u = model.gene_vectors()
    chunk = int(config["eval"]["rows_per_chunk"])
    at = torch.tensor(rows, device=data.device)
    out = torch.empty(len(at))
    line_of = pairs.line[at]

    def own(line: int) -> Line:
        return one_line(model, data, line, None, None)

    for line in line_of.unique().tolist():
        tokens = (tokens_of or own)(line)
        features = line_features(model, data, u, tokens, config)
        mine = torch.nonzero(line_of == line).squeeze(1)
        for start in range(0, len(mine), chunk):
            part = at[mine[start : start + chunk]]
            out[mine[start : start + chunk].cpu()] = row_scores(
                model, pairs, u, part, tokens, features
            ).cpu()
    lines = np.asarray(data.lines)[line_of.cpu().numpy()]
    return finite_scores(out.numpy().astype(np.float64), lines, "the SL score")
    return out.numpy().astype(np.float64)


def other_lines(data: Data, config: Mapping[str, Any]) -> list[dict[int, int]]:
    """``eval.other_lines`` maps of each benchmark line to another line: map ``k``
    gives the line ``k + 1`` places before it in a seeded order, so no map gives the
    line itself and no two maps give the same line."""
    order = np.random.default_rng(int(config["seed"])).permutation(
        np.unique(data.rows["line"])
    )
    count = int(config["eval"]["other_lines"])
    if count >= len(order):
        raise ValueError(
            f"eval.other_lines: {count}, but the benchmark has {len(order)} lines"
        )
    return [
        dict(zip(order.tolist(), np.roll(order, k + 1).tolist())) for k in range(count)
    ]


def other_line_name(k: int) -> str:
    """The name of the control on map ``k`` of ``other_lines``: ``other_line``, then
    ``other_line_2``, ``other_line_3``, ..."""
    return "other_line" if k == 0 else f"other_line_{k + 1}"


@scoring
def basal_input_controls(
    model: GeneLineModel, data: Data, pairs: PairRows, config: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    """The SL logit of every row with the line's input replaced (no refit):
    ``mean_input``, the fit lines' mean expression, no cells and no line or gene
    input (``reference_line``), so the score reads the genes alone (with the head in
    two parts: its first part; with a centred head: ``s_pair``, the mean over the SL
    training lines); ``other_line``, ``other_line_2``, ...:
    everything the model reads of another benchmark line, one for each map of
    ``other_lines``; ``no_cells``, the line's own input without its cells (a line that
    reads its cells alone keeps a zero basal mean token), so the difference from the
    score is what the cells add; with soft subgroups,
    ``pooled_cells``, the subgroups of each line pooled to their weighted mean
    before the cell token map, so the difference from the score is what the model
    reads beyond the pooled input (the spread terms, and the change of the mapped
    mean when the map is not linear); with a knowledge
    context, ``no_context``, the line's own input without its context token, so the
    difference from the score is what the knowledge context adds."""
    every = np.arange(len(data.rows))
    mean = reference_line(model, data)
    out = {
        "mean_input": pair_scores(model, data, pairs, every, config, lambda line: mean)
    }
    for k, other in enumerate(other_lines(data, config)):
        out[other_line_name(k)] = pair_scores(
            model, data, pairs, every, config,
            lambda line: one_line(model, data, other[line], None, None),
        )  # fmt: skip
    out["no_cells"] = pair_scores(
        model, data, pairs, every, config,
        lambda line: one_line(model, data, line, None, None, with_cells=False),
    )  # fmt: skip
    if data.prior is not None:
        out["pooled_cells"] = pair_scores(
            model, data, pairs, every, config,
            lambda line: one_line(model, data, line, None, None, pooled=True),
        )  # fmt: skip
    if model.knowledge_form is not None:
        out["no_context"] = pair_scores(
            model, data, pairs, every, config,
            lambda line: one_line(model, data, line, None, None)._replace(context=None),
        )  # fmt: skip
    return out


def fit_epochs(
    model: GeneLineModel,
    data: Data,
    config: Mapping[str, Any],
    optimizer: torch.optim.Optimizer,
    step: Callable[[], Tensor],
    scores: Callable[[np.ndarray], np.ndarray],
    epochs: int,
    patience: int,
    name: str,
) -> tuple[dict[str, Tensor], float, list[dict[str, Any]]]:
    """The epoch loop of stage two and of the line term: ``step`` gives the loss of
    one step (its gradient norm limited to ``stage_two.clip_norm``); the validation
    ``SELECT`` metric of ``scores`` (of the validation row positions) selects the
    epoch, and the history holds every validation metric of each epoch. Returns the
    weights, that validation metric and history of the best epoch; the model is left
    at its last epoch, with every parameter trainable again (also on an error).
    With ``stage_two.ema_decay``, the weights scored and returned are the exponential
    moving average, over the steps, of the trained weights; the rate of a step is
    ``min(decay, (1 + t) / (10 + t))``, so the first steps do not hold the average
    at the start weights. The training itself goes on from the weights of the last
    step."""
    val = np.flatnonzero((data.rows["split"] == "val").to_numpy())
    val_rows = data.rows.iloc[val]
    trained = [p for group in optimizer.param_groups for p in group["params"]]
    decay = config["stage_two"]["ema_decay"]
    average = None if decay is None else [p.detach().clone() for p in trained]
    steps = 0
    best, state, bad, history = -np.inf, None, 0, []
    try:
        for epoch in range(1, epochs + 1):
            losses = []
            for _ in range(int(config["stage_two"]["steps_per_epoch"])):
                loss = finite_loss(step(), f"{name}, epoch {epoch}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                clip(trained, config["stage_two"]["clip_norm"])
                optimizer.step()
                losses.append(loss.detach())
                if average is not None:
                    steps += 1
                    rate = min(float(decay), (1 + steps) / (10 + steps))
                    for mean, parameter in zip(average, trained):
                        mean.lerp_(parameter.detach(), 1 - rate)
            if average is not None:  # score and keep the averaged weights
                last = [p.detach().clone() for p in trained]
                with torch.no_grad():
                    for parameter, mean in zip(trained, average):
                        parameter.copy_(mean)
            held = sl_metrics(val_rows, scores(val), int(config["top_k"]))["val"]
            history.append(
                {"epoch": epoch, "train_loss": float(torch.stack(losses).mean()),
                 **{f"val_{m}": held[m] for m in METRICS}}
            )  # fmt: skip
            log.info(
                "%s, epoch %d: training loss %.4f, validation normalized AUPRC %.4f, "
                "recall in the top 10%% %.4f", name, epoch, history[-1]["train_loss"],
                held[SELECT], held["recall_top10"],
            )  # fmt: skip
            stop = False
            if held[SELECT] > best:
                best, state, bad = held[SELECT], copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                stop = bad >= patience
            if average is not None:
                with torch.no_grad():
                    for parameter, weights in zip(trained, last):
                        parameter.copy_(weights)
            if stop:
                break
    finally:
        for parameter in model.parameters():
            parameter.requires_grad_(True)
    if state is None:
        raise RuntimeError("no epoch had a validation normalized AUPRC")
    return state, float(best), history


def pair_groups(
    model: GeneLineModel, config: Mapping[str, Any], joint: bool, with_line_term: bool
) -> list[dict[str, Any]]:
    """The optimizer's parameter groups of stage two: the pair head (and the line
    term) at the stage's learning rate; with ``joint``, the backbone at
    ``backbone_learning_rate``. A knowledge context with its own ``weight_decay``
    keeps it: its parameters are a group of their own. The basal read keeps
    ``stage_one.basal_weight_decay`` (``basal_groups``)."""
    train, knowledge = config["stage_two"], config["model"]["knowledge_context"]
    heads = model.head_parameters()
    groups = [{"params": heads + (model.line_parameters() if with_line_term else [])}]
    if not joint:
        return groups
    backbone = model.backbone()
    if knowledge is not None and knowledge["weight_decay"] is not None:
        own = model.knowledge_parameters()
        ids = {id(p) for p in own}
        backbone = [p for p in backbone if id(p) not in ids]
        groups.append({"params": own, "lr": train["backbone_learning_rate"],
                       "weight_decay": float(knowledge["weight_decay"])})  # fmt: skip
    groups += basal_groups(
        model, backbone, config["stage_one"]["basal_weight_decay"],
        lr=train["backbone_learning_rate"],
    )  # fmt: skip
    return groups


def fit_pairs(
    model: GeneLineModel,
    data: Data,
    pairs: PairRows,
    config: Mapping[str, Any],
    generator: torch.Generator,
    geneeffect_weight: float | None,
    with_line_term: bool = False,
) -> tuple[dict[str, Tensor], float, list[dict[str, Any]]]:
    """Stage two from the model's present weights. ``geneeffect_weight`` None: the
    stage-one model is frozen and the head alone trains (for a centred head, ``r``
    does not train in the frozen phase); a number: the whole model
    trains, with the GeneEffect loss at that weight. With ``with_line_term``, the
    line term trains with the pair head: the loss is ``line_term_loss`` with the
    gradient into ``f``, and validation reads ``line_term_scores``. Returns the
    weights, validation ``SELECT`` metric and history of the best epoch; the
    model is left at its last epoch."""
    train, one = config["stage_two"], config["stage_one"]
    joint = geneeffect_weight is not None
    for parameter in model.backbone():
        parameter.requires_grad_(joint)
    if model.head_form in CENTERED:
        model.head[1].weight.requires_grad_(joint)
    optimizer = torch.optim.AdamW(
        pair_groups(model, config, joint, with_line_term),
        lr=train["learning_rate"], weight_decay=train["weight_decay"],
    )  # fmt: skip

    def step() -> Tensor:
        if with_line_term:
            loss = line_term_loss(model, data, pairs, config, generator, train_f=True)
        else:
            loss = pair_loss(model, data, pairs, config, generator)
        if joint:
            genes = torch.randperm(len(data.genes), generator=generator)
            lines = torch.randperm(len(data.fit), generator=generator)
            loss = loss + geneeffect_weight * dependency_loss(
                model, data, genes[: one["genes_per_step"]].to(data.device),
                data.fit[lines[: one["lines_per_step"]].to(data.device)], config,
                generator,
            )  # fmt: skip
        return loss

    scores = line_term_scores if with_line_term else pair_scores
    return fit_epochs(
        model, data, config, optimizer, step,
        lambda val: scores(model, data, pairs, val, config),
        int(train["max_epochs"]), int(train["patience"]),
        f"stage two, {'whole model' if joint else 'frozen stage one'}"
        + (" with the line term" if with_line_term else ""),
    )  # fmt: skip


def line_term_of(
    model: GeneLineModel,
    data: Data,
    u: Tensor,
    line_u: Tensor,
    a: Tensor,
    b: Tensor,
    combinatorial: Tensor,
    line: int,
    tokens: Line,
) -> Tensor:
    """``D`` (rows,) of the pairs (``a``, ``b``: gene positions, -1 reads the zero
    row) read in ``line``: the line's ``tokens`` and its gene-in-line features of
    the two genes. ``line_u`` holds the rows of ``model.line_vectors()``. With
    ``data.pair_index``, also the pair-in-line features, from the line's wide
    expression and the model's predicted dependency of every gene in the line (on
    the rows ``u`` of ``gene_vectors`` and the same ``tokens``; no gradient)."""
    feature = int(data.in_line_at[line])
    if feature < 0:
        raise ValueError(f"line {data.lines[line]} has no gene-in-line features")

    def of(genes: Tensor) -> dict[str, Tensor]:
        return {n: t[feature, genes].float() for n, t in data.in_line.items()}

    pair = line_u.new_zeros(len(a), 0)
    if data.pair_index is not None:
        # value, silenced flag, presence; scaled columns (``read_in_line``)
        wide = data.in_line["wide_expression"][feature].float()
        block = tokens.block()
        with torch.no_grad():
            every = torch.arange(len(u), device=u.device)
            z = model.dependency(u, block, block.of(every))[0]
        pair = pair_in_line(
            # the scaled flag is above 0 only where the flag is 1
            a, b, combinatorial, wide[:, 0], (wide[:, 1] > 0).float(),
            wide[:, -1].bool(), z, **data.pair_index,
        )  # fmt: skip
    return model.line_term(
        line_u[a], line_u[b], combinatorial, of(a), of(b), pair, tokens,
        tokens.of(a), tokens.of(b),
    )  # fmt: skip


def line_score(
    model: GeneLineModel,
    data: Data,
    u: Tensor,
    line_u: Tensor,
    a: Tensor,
    b: Tensor,
    combinatorial: Tensor,
    line: int,
    tokens: Line,
    train_f: bool = False,
) -> Tensor:
    """``f + D`` (rows,) of the pairs read in ``line``: the model's own score (the
    pair head, on the rows ``u`` of ``gene_vectors``; no gradient unless
    ``train_f``) and the line term (on the rows ``line_u`` of ``line_vectors``), on
    the same ``tokens``."""
    with torch.set_grad_enabled(train_f and torch.is_grad_enabled()):
        f = model.pair(u[a], u[b], combinatorial, tokens, tokens.of(a), tokens.of(b))
    return f + line_term_of(model, data, u, line_u, a, b, combinatorial, line, tokens)


@scoring
def line_term_scores(
    model: GeneLineModel,
    data: Data,
    pairs: PairRows,
    rows: np.ndarray,
    config: Mapping[str, Any],
    read: Callable[[int], int] | None = None,
) -> np.ndarray:
    """The score ``s = f(c) + D(c) - mean over R of D(r)`` of each row position in
    ``rows``, with every cell of each line: ``f(c)``, the model's own score (the
    pair head) in the row's line ``c``; ``D(c)``, the line term in ``c``; ``R``, the
    SL training lines with training rows. ``read(line)`` names the line whose tokens
    and gene-in-line features stand in for ``line`` in ``f`` and ``D``; ``R`` does
    not change with it. The mean over ``R`` depends on the pair alone, so each
    distinct pair gets it once."""
    u, line_u = model.gene_vectors(), model.line_vectors()
    chunk = int(config["eval"]["rows_per_chunk"])
    at = torch.tensor(rows, device=data.device)
    unique, inverse = torch.unique(
        torch.stack([pairs.a[at], pairs.b[at], pairs.combinatorial[at].long()], 1),
        dim=0,
        return_inverse=True,
    )
    reference = [(r, one_line(model, data, r, None, None)) for r in sorted(pairs.draws)]
    shared = torch.empty(len(unique), device=data.device)
    for start in range(0, len(unique), chunk):
        a, b, combinatorial = unique[start : start + chunk].T
        combinatorial = combinatorial.bool()
        deviations = [
            line_term_of(model, data, u, line_u, a, b, combinatorial, r, tokens)
            for r, tokens in reference
        ]
        shared[start : start + chunk] = torch.stack(deviations).mean(0)
    out = -shared[inverse]
    line_of = pairs.line[at]
    for line in line_of.unique().tolist():
        source = line if read is None else read(line)
        tokens = one_line(model, data, source, None, None)
        mine = torch.nonzero(line_of == line).squeeze(1)
        for start in range(0, len(mine), chunk):
            part = mine[start : start + chunk]
            row = at[part]
            out[part] += line_score(
                model, data, u, line_u, pairs.a[row], pairs.b[row],
                pairs.combinatorial[row], source, tokens,
            )  # fmt: skip
    lines = np.asarray(data.lines)[line_of.cpu().numpy()]
    return finite_scores(
        out.cpu().numpy().astype(np.float64), lines, "the score with the line term"
    )


def line_term_loss(
    model: GeneLineModel,
    data: Data,
    pairs: PairRows,
    config: Mapping[str, Any],
    generator: torch.Generator,
    train_f: bool = False,
) -> Tensor:
    """Binary cross-entropy of ``s`` at one step: the rows of ``step_rows``, with
    ``f`` and ``D`` of a row's line on the same drawn tokens; ``R``,
    ``line_term.reference_lines`` SL training lines drawn with replacement, one
    draw for the step. With ``line_term.cross_line``, plus its ``weight`` times
    ``cross_line_loss``. ``f`` gets the gradient only with ``train_f``."""
    cells = config["cells"]
    per_line, dropout = int(cells["per_step"]), float(cells["dropout"])
    u, line_u = model.gene_vectors(), model.line_vectors()
    lines = sorted(pairs.draws)
    drawn = torch.randint(
        len(lines), (int(config["line_term"]["reference_lines"]),), generator=generator
    ).tolist()
    reference = [
        (lines[i], one_line(model, data, lines[i], per_line, generator, dropout))
        for i in drawn
    ]
    steps = [
        (line, at, one_line(model, data, line, per_line, generator, dropout))
        for line, at in step_rows(data, pairs, config, generator)
    ]
    at = torch.cat([part for _, part, _ in steps])
    a, b, combinatorial = pairs.a[at], pairs.b[at], pairs.combinatorial[at]
    own = torch.cat([
        line_score(model, data, u, line_u, pairs.a[part], pairs.b[part],
                   pairs.combinatorial[part], line, tokens, train_f)
        for line, part, tokens in steps
    ])  # fmt: skip
    deviations = [
        line_term_of(model, data, u, line_u, a, b, combinatorial, r, tokens)
        for r, tokens in reference
    ]
    # every line has rows_per_line rows: the mean over rows weighs each line equally
    loss = F.binary_cross_entropy_with_logits(
        own - torch.stack(deviations).mean(0), pairs.label[at]
    )
    cross = config["line_term"]["cross_line"]
    if cross is None:
        return loss
    return loss + float(cross["weight"]) * cross_line_loss(
        model, data, pairs, config, generator, int(cross["examples_per_step"]),
        lambda rows, line, tokens: line_score(
            model, data, u, line_u, pairs.a[rows], pairs.b[rows],
            pairs.combinatorial[rows], line, tokens, train_f,
        ),
    )  # fmt: skip


def cross_line_loss(
    model: GeneLineModel,
    data: Data,
    pairs: PairRows,
    config: Mapping[str, Any],
    generator: torch.Generator,
    count: int,
    score: Callable[[Tensor, int, Line], Tensor],
) -> Tensor:
    """The cross-line loss of one step: ``count`` examples, each from a study drawn
    evenly and then one of its examples drawn evenly; the mean of
    ``softplus(-(g+ - g-))``, with ``g = score(rows, line, tokens)`` of the row
    positions ``rows`` of ``line`` on its ``tokens``: the model's score
    (``pair_loss``), or ``f + D`` with the line term (the mean of ``D`` over ``R``
    is the same in the two lines, so it is left out). The rows of one line read one
    draw of its tokens."""
    cells = config["cells"]
    per_line, dropout = int(cells["per_step"]), float(cells["dropout"])
    picked = []
    for study in torch.randint(len(pairs.cross), (count,), generator=generator):
        positive, negative = pairs.cross[int(study)]
        k = int(torch.randint(len(positive), (), generator=generator))
        picked.append((int(positive[k]), int(negative[k])))
    at = torch.tensor(picked).T.reshape(-1).to(data.device)  # with the call first
    line_of = pairs.line[at]
    g = torch.zeros(len(at), device=data.device)
    for line in line_of.unique().tolist():
        mine = torch.nonzero(line_of == line).squeeze(1)
        tokens = one_line(model, data, line, per_line, generator, dropout)
        g = g.index_put((mine,), score(at[mine], line, tokens))
    return F.softplus(-(g[:count] - g[count:])).mean()


def fit_line_term(
    model: GeneLineModel,
    data: Data,
    pairs: PairRows,
    config: Mapping[str, Any],
    generator: torch.Generator,
) -> tuple[dict[str, Tensor], float, list[dict[str, Any]]]:
    """The line term from the model's present weights. Only the line head and the
    gene-in-line maps train, so ``f`` does not change. Returns the weights,
    validation ``SELECT`` metric of ``line_term_scores`` and history of the best
    epoch; the model is left at its last epoch."""
    term, train = config["line_term"], config["stage_two"]
    trained = model.line_parameters()
    ids = {id(p) for p in trained}
    for parameter in model.parameters():
        parameter.requires_grad_(id(parameter) in ids)
    optimizer = torch.optim.AdamW(
        trained, lr=term["learning_rate"], weight_decay=train["weight_decay"]
    )
    return fit_epochs(
        model, data, config, optimizer,
        lambda: line_term_loss(model, data, pairs, config, generator),
        lambda val: line_term_scores(model, data, pairs, val, config),
        int(term["max_epochs"]), int(term["patience"]), "line term",
    )  # fmt: skip


def choose_phase(phases: Sequence[Mapping[str, Any]]) -> int:
    """The phase with the highest validation ``SELECT`` metric (the normalized
    AUPRC); the earlier phase wins a tie."""
    return max(range(len(phases)), key=lambda i: phases[i][f"val_{SELECT}"])


def train(
    model: GeneLineModel, data: Data, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Stage one (in two parts with a knowledge context that trains after the
    backbone: the model without the form, then the context token map and the form
    alone; with ``stage_one.basal_part``, the basal read alone between the two), then
    stage two's phases; picks the phase by ``choose_phase``. With
    a ``line_term`` config, the line term then trains on that phase, and ``model`` is
    left at its best epoch. With ``line_term.joint``, the line term trains in each
    whole-model phase instead (the frozen phase is as without it: the untrained line
    term is 0), and no line-term phase follows."""
    seed = int(config["seed"])

    def generator(part: int) -> torch.Generator:
        # a generator of its own for each part: the draws of a part do not change
        # with the number of epochs of the parts before it
        return torch.Generator().manual_seed(seed + 1_000_003 * part)

    term = config["line_term"]
    joint = term is not None and term["joint"]
    pairs = pair_rows(data, config)
    knowledge = config["model"]["knowledge_context"]
    # the second part of stage one: a per-gene form that does not train jointly
    second = [] if knowledge is None or knowledge["joint"] else [
        p for p in model.knowledge_parameters()
        if id(p) not in {id(q) for q in model.head_parameters()}
    ]  # fmt: skip
    later = {id(p) for p in second}
    stage_one = fit_dependency(
        model, data, config, generator(0),
        [p for p in model.backbone() if id(p) not in later],
    )  # fmt: skip
    # the basal read alone, on the gene vectors that the backbone's part left
    basal_history, part = None, config["stage_one"]["basal_part"]
    if part is not None:
        basal_history = fit_dependency(
            model, data, config, generator(7),
            [p for p in model.basal_parameters() if id(p) not in later],
            learning_rate=float(part["learning_rate"]),
        )  # fmt: skip
    knowledge_history = None
    if second:
        knowledge_history = fit_dependency(
            model, data, config, generator(1), second,
            float(knowledge["weight_decay"]),
        )  # fmt: skip
    phases = []
    frozen, score, history = fit_pairs(model, data, pairs, config, generator(2), None)
    model.load_state_dict(frozen)
    phases.append({"phase": "frozen", "geneeffect_weight": None,
                   f"val_{SELECT}": score, "history": history})  # fmt: skip
    states = [frozen]
    weights = config["stage_two"]["geneeffect_weights"]
    for phase, weight in enumerate(weights):
        model.load_state_dict(frozen)
        state, score, history = fit_pairs(
            model, data, pairs, config, generator(3 + phase), float(weight), joint
        )
        phases.append({"phase": "trained further", "geneeffect_weight": float(weight),
                       f"val_{SELECT}": score, "history": history})  # fmt: skip
        states.append(state)
    chosen = choose_phase(phases)
    model.load_state_dict(states[chosen])
    every = np.arange(len(data.rows))
    result = {
        "stage_one": stage_one,
        "knowledge_history": knowledge_history,
        "basal_history": basal_history,
        "phases": phases,
        "chosen": chosen,
        "scores": pair_scores(model, data, pairs, every, config),
        "controls": basal_input_controls(model, data, pairs, config),
        "line_term": None,
    }
    if term is None:
        return result
    if joint:
        score, history = phases[chosen][f"val_{SELECT}"], phases[chosen]["history"]
    else:
        state, score, history = fit_line_term(
            model, data, pairs, config, generator(3 + len(weights))
        )
        model.load_state_dict(state)
    result["line_term"] = {
        f"val_{SELECT}": score,
        "history": history,
        "scores": line_term_scores(model, data, pairs, every, config),
    }
    for k, other in enumerate(other_lines(data, config)):
        result["line_term"][other_line_name(k)] = line_term_scores(
            model, data, pairs, every, config, other.__getitem__
        )
    return result


def geneeffect_table(
    model: GeneLineModel,
    data: Data,
    lines: Sequence[str],
    config: Mapping[str, Any],
    context: bool = True,
) -> pd.DataFrame:
    """The model's GeneEffect of ``lines`` (lines x genes): ``centre + z scale``;
    ``context``: as ``predict_dependency``."""
    position = {m: i for i, m in enumerate(data.lines)}
    z = predict_dependency(
        model, data, torch.tensor([position[m] for m in lines]), config, context
    ).numpy()
    return pd.DataFrame(
        data.centre + z * data.scale, index=list(lines), columns=data.genes
    )


def stage_one_metrics(
    predicted: pd.DataFrame,
    gene_effect: pd.DataFrame,
    definitions: Definitions,
    sides: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """The accepted stage-one metrics of the model's GeneEffect on each side's lines
    with GeneEffect."""
    scale, out = definitions.residual_scale, {}
    for name, lines in sides.items():
        lines = [m for m in lines if m in gene_effect.index]
        if not lines:
            out[name] = {"lines": 0}
            continue
        guess = residual_frame(predicted, lines, definitions).div(scale, axis=1)
        truth = residual_frame(gene_effect, lines, definitions).div(scale, axis=1)
        out[name] = {"lines": len(lines)} | wide_accuracy(guess, truth, definitions)
    return out


def read_sources(
    paths: Mapping[str, str], genes: Sequence[str]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each gene source (an npz of ``axis``, ``vectors``, ``present``) on ``genes``,
    centred on its mean over the genes it covers; an absent gene is zero."""
    from src.experiments.stage_one.resident import centred

    out = {}
    for name, path in paths.items():
        with np.load(path) as payload:
            at = {str(g): i for i, g in enumerate(payload["axis"])}
            vectors = np.asarray(payload["vectors"], dtype=np.float32)
            listed = np.asarray(payload["present"], dtype=bool)
        index = np.array([at.get(g, -1) for g in genes])
        present = (index >= 0) & listed[index]
        aligned = np.where(present[:, None], vectors[index], 0.0)
        if not present.any():
            raise ValueError(f"{path} covers no gene of the model")
        out[name] = (centred(aligned, present, aligned[present].mean(axis=0)), present)
    return out


def read_cells(
    cache: Path | None,
    lines: Sequence[str],
    fit: set[str],
    centre: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The cell embeddings of ``lines`` (``<cache>/<ModelID>/embeddings.npy``) stacked
    (float16) and each line's count, centred on the mean over the fit lines of each
    line's mean cell, or on ``centre`` when it is given. Without a ``cache`` (the
    basal-mean-token variant), no line has a cell."""
    if cache is None:
        return np.zeros((0, 1), np.float16), np.zeros(len(lines), dtype=np.int64)
    missing = [m for m in lines if not (Path(cache) / m / "embeddings.npy").is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} lines with cells have no embeddings in {cache}: "
            f"{missing[:10]}"
        )
    parts = [np.load(Path(cache) / m / "embeddings.npy", mmap_mode="r") for m in lines]
    if centre is None:
        centre = np.mean(
            [np.asarray(part, dtype=np.float32).mean(axis=0)
             for m, part in zip(lines, parts) if m in fit],
            axis=0,
        )  # fmt: skip
    cells = np.concatenate(
        [(np.asarray(part, dtype=np.float32) - centre).astype(np.float16)
         for part in parts]
    )  # fmt: skip
    return cells, np.array([len(part) for part in parts])


def without_covariates(values: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    """``values`` (cells, width) with the centred ``covariates`` (cells, n) regressed
    out: only the directions the covariates span (their numerical rank), so a
    constant or a repeated covariate removes nothing more."""
    centred = covariates - covariates.mean(axis=0)
    u, size, _ = np.linalg.svd(centred, full_matrices=False)
    floor = (
        max(centred.shape)
        * np.finfo(size.dtype).eps
        * max(float(np.abs(covariates).max(initial=0.0)), 1.0)
    )
    q = u[:, size > floor]
    return values - q @ (q.T @ values)


def soft_subgroups(cells: np.ndarray, covariates: np.ndarray, count: int) -> np.ndarray:
    """The responsibilities (cells, ``count``) of a line's cells in ``count`` soft
    subgroups, by the rule of the stage-one probe (SL protocol §8): each cell
    embedding at unit RMS, the line mean and the ``covariates`` (cells, n; depth)
    removed, the line's first 32 principal components, a diagonal Gaussian mixture.
    The mixture's seed is 0 in every run: the subgroups are an input and do not change
    with the training seed."""
    e = cells / np.sqrt((cells**2).mean(axis=1, keepdims=True))
    e = without_covariates(e - e.mean(axis=0), covariates)
    p = PCA(min(32, len(e) - 1, e.shape[1]), random_state=0).fit_transform(e)
    mixture = GaussianMixture(
        count, covariance_type="diag", reg_covar=1e-3, random_state=0
    )
    return mixture.fit(p).predict_proba(p)


def subgroup_tokens(
    cache: Path,
    lines: Sequence[str],
    cells: np.ndarray,
    counts: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Each line's cells (``read_cells``) replaced by its soft subgroups: the
    centroids stacked (float16; the responsibility-weighted means of the cell
    embeddings), their weights (the mean responsibilities; they sum to 1 in a line),
    each line's number of subgroups, and each line's mean largest responsibility of a
    cell (1: every cell is in one subgroup). A line has ``min(count, cells //
    SUBGROUP_CELLS)`` subgroups and one at the least: its mean cell embedding. The
    depth covariates are the log total count and the number of detected genes on the
    cache's HVG counts (``<cache>/<ModelID>/hvg.npy``). A subgroup with less than one
    cell of weight is dropped: the readout's largest-subgroup terms do not weight a
    subgroup, so they must not read an empty one."""
    centroids, weights, sizes, sharp = [], [], [], []
    start = 0
    for line, n in zip(lines, counts.tolist()):
        x = cells[start : start + n].astype(np.float32)
        start += n
        k = min(count, n // SUBGROUP_CELLS)
        resp = np.ones((n, 1), np.float32)
        if k > 1:
            hvg = np.load(Path(cache) / line / "hvg.npy", mmap_mode="r")
            if len(hvg) != n:
                raise ValueError(f"{line}: {len(hvg)} rows of HVG counts, {n} cells")
            depth = np.stack(
                [np.log1p(hvg.sum(axis=1)), (np.asarray(hvg) > 0).sum(axis=1)], axis=1
            )
            resp = soft_subgroups(x, depth.astype(np.float64), k)
            resp = resp[:, resp.sum(axis=0) >= 1.0]
            resp = (resp / resp.sum(axis=1, keepdims=True)).astype(np.float32)
        mass = resp.sum(axis=0)
        centroids.append(((resp.T @ x) / mass[:, None]).astype(np.float16))
        weights.append(mass / n)
        sizes.append(len(mass))
        sharp.append(float(resp.max(axis=1).mean()))
    return (
        np.concatenate(centroids),
        np.concatenate(weights).astype(np.float32),
        np.array(sizes),
        np.array(sharp),
    )


def principal_components(
    expression: pd.DataFrame, lines: Sequence[str], count: int
) -> pd.DataFrame:
    """A table of the lines (lines x values: the scaled expression, or the mean cell
    embedding) as its first ``count`` principal components, fitted on ``lines`` and
    scaled to an SD of 1 on them (``ddof=0``)."""
    if count > min(len(lines), expression.shape[1]):
        raise ValueError(
            f"components: {count}, but the components are fitted on "
            f"{len(lines)} lines of {expression.shape[1]} values"
        )
    pca = PCA(n_components=count, random_state=0).fit(expression.loc[list(lines)])
    scores = pd.DataFrame(
        pca.transform(expression), index=expression.index,
        columns=[f"component_{i + 1}" for i in range(count)],
    )  # fmt: skip
    return scores / scores.loc[list(lines)].std(axis=0, ddof=0)


def bulk_cell_centre(
    bulk_cache: Path,
    cell_lines: Sequence[str],
    cells: np.ndarray,
    counts: np.ndarray,
    fit: set[str],
) -> tuple[np.ndarray, int]:
    """The centre that puts the pseudo-cells of a bulk-only line (``bulk_cache``) in
    the space of the centred real ``cells`` (``read_cells`` of ``cell_lines``), and
    the number of lines it is fitted on: the fit lines with both inputs. It is their
    mean pseudo-cell minus their mean centred real cell (each line equal), so a
    pseudo-cell minus this centre is ``e_bulk - mean(e_bulk) + mean(e_cell)`` in the
    centred space: the constant offset between the two inputs is removed (SL protocol
    §9)."""
    starts = np.concatenate([[0], np.cumsum(counts)])
    pseudo, real = [], []
    for i, m in enumerate(cell_lines):
        path = Path(bulk_cache) / m / "embeddings.npy"
        if m in fit and path.is_file():
            pseudo.append(np.load(path, mmap_mode="r").mean(axis=0))
            real.append(
                cells[starts[i] : starts[i + 1]].astype(np.float32).mean(axis=0)
            )
    if not pseudo:
        raise FileNotFoundError(
            f"no fit line with cells has pseudo-cells in {bulk_cache}: the offset "
            "between the two inputs cannot be fitted"
        )
    return (np.mean(pseudo, axis=0) - np.mean(real, axis=0)).astype(np.float32), len(
        pseudo
    )


def read_in_line(
    cache: Path, lines: Sequence[str], genes: Sequence[str], fit: Sequence[str]
) -> np.ndarray:
    """The gene-in-line features of ``lines`` (``<cache>/<ModelID>.npy``, genes x
    width on the axis of ``<cache>/genes.json``) on ``genes``: (lines, genes + 1,
    width + 1), float16. An entry is present when all its values are finite. Each
    column is centred and scaled (SD, ``ddof=0``) on the present entries of the
    ``fit`` lines; an absent entry is zero. The last column is the presence flag; the
    last gene row is zero. A scaled value outside the float16 range raises."""
    cache = Path(cache)
    missing = [m for m in lines if not (cache / f"{m}.npy").is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} lines have no gene-in-line features in {cache}: "
            f"{missing[:10]}"
        )
    at = {g: i for i, g in enumerate(json.loads((cache / "genes.json").read_text()))}
    index = np.array([at.get(g, -1) for g in genes])
    on_axis = np.flatnonzero(index >= 0)

    def one(model_id: str) -> tuple[np.ndarray, np.ndarray]:
        values = np.load(cache / f"{model_id}.npy", mmap_mode="r")[index[on_axis]]
        values = values.astype(np.float64)
        return values, np.isfinite(values).all(axis=1)

    width = np.load(cache / f"{lines[0]}.npy", mmap_mode="r").shape[1]
    total, squares, count = np.zeros(width), np.zeros(width), 0
    for model_id in fit:
        values, present = one(model_id)
        total += values[present].sum(axis=0)
        squares += np.square(values[present]).sum(axis=0)
        count += int(present.sum())
    mean = total / count
    sd = np.sqrt(np.maximum(squares / count - mean**2, 0.0))
    sd = np.where(sd > 0, sd, 1.0)
    # filled line by line: the whole array exists only in float16
    out = np.zeros((len(lines), len(genes) + 1, width + 1), np.float16)
    for i, model_id in enumerate(lines):
        values, present = one(model_id)
        with np.errstate(over="ignore"):
            out[i, on_axis, :width] = np.where(
                present[:, None], (values - mean) / sd, 0.0
            )
        if not np.isfinite(out[i]).all():
            raise ValueError(
                f"{cache}: a scaled value of {model_id} is outside float16"
            )
        out[i, on_axis, width] = present
    return out


def read_context_input(
    table: Path, lines: Sequence[str], fit: Sequence[str], components: int | None
) -> np.ndarray:
    """A context input (a parquet, ModelID x values) of ``lines``: (lines, width + 1),
    float32. A column that is constant over the ``fit`` lines in the table is dropped;
    every other column is centred and scaled (SD, ``ddof=0``) on them, but a column of
    zeros and ones is read as it is; a missing value is the fit mean. With
    ``components``, the scaled columns are read as that number of principal components
    of the fit lines, each with SD 1 there. A line outside the table is zero; the last
    column is the presence flag."""
    frame = pd.read_parquet(table)
    frame.index = frame.index.astype(str)
    if not frame.index.is_unique:
        raise ValueError(f"{table}: a line has two rows")
    inside = [m for m in fit if m in frame.index]
    if len(inside) < 2:
        raise ValueError(f"{table}: {len(inside)} fit lines have the input")
    fitted = frame.loc[inside].to_numpy(np.float64)
    count = np.isfinite(fitted).sum(axis=0)
    total = np.nansum(fitted, axis=0)
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    sd = np.sqrt(np.nansum(np.square(fitted - mean), axis=0) / np.maximum(count, 1))
    keep = sd > 0
    flags = np.isin(fitted, (0.0, 1.0)).all(axis=0)
    centre, scale = np.where(flags, 0.0, mean)[keep], np.where(flags, 1.0, sd)[keep]

    def scaled(values: np.ndarray) -> np.ndarray:
        return np.nan_to_num((values[:, keep] - centre) / scale)

    project = np.eye(int(keep.sum()))
    if components is not None:
        if components > min(len(inside), project.shape[0]):
            raise ValueError(
                f"{table}: {components} components from {len(inside)} fit lines and "
                f"{project.shape[0]} columns"
            )
        _, _, directions = np.linalg.svd(scaled(fitted), full_matrices=False)
        project = directions[:components].T
        spread = (scaled(fitted) @ project).std(axis=0)
        if not (spread > 1e-8 * spread.max()).all():
            raise ValueError(
                f"{table}: only {int((spread > 1e-8 * spread.max()).sum())} of "
                f"{components} components have a variance on the fit lines"
            )
        project = project / spread
    present = np.array([m in frame.index for m in lines])
    out = np.zeros((len(lines), project.shape[1] + 1), np.float32)
    held = frame.loc[[m for m in lines if m in frame.index]].to_numpy(np.float64)
    out[present, :-1] = scaled(held) @ project
    out[:, -1] = present
    return out


def own_expression(
    expression: pd.DataFrame, lines: Sequence[str], genes: Sequence[str]
) -> np.ndarray:
    """The line's own value of each gene in the scaled expression frame and the
    presence flag: (lines, genes + 1, 2), float16. A gene that is not an expression
    column is absent (zero); the last gene row is zero. A value outside the float16
    range raises."""
    frame = expression.loc[list(lines)].reindex(columns=list(genes))
    out = np.zeros((len(lines), len(genes) + 1, 2), np.float16)
    with np.errstate(over="ignore"):
        out[:, :-1, 0] = frame.fillna(0.0).to_numpy()
    if not np.isfinite(out).all():
        raise ValueError("the expression: a scaled value is outside float16")
    out[:, :-1, 1] = frame.notna().to_numpy()
    return out


def pair_index(genes: Sequence[str], reference: Any) -> dict[str, np.ndarray]:
    """The tables of ``pair_in_line`` on ``genes`` (and one last row for "no gene"),
    from the linear model's reference: ``paralogs`` (genes + 1, k; each gene's
    paralogs, closest first) and ``partners`` (its paralogs and complex co-members),
    padded with the last row's position, and ``member`` (genes + 1, genes + 1, bool),
    the partner relation in both directions."""
    from src.linear_model.gene_features import partner_index

    index = partner_index(genes, genes, reference)
    count = len(genes)
    member = np.zeros((count + 1, count + 1), bool)
    for gene, partners in enumerate(index.partners):
        member[gene, partners] = True
    member |= member.T
    np.fill_diagonal(member, False)

    def padded(lists: Sequence[np.ndarray]) -> np.ndarray:
        out = np.full((count + 1, max(1, *map(len, lists))), count)
        for gene, listed in enumerate(lists):
            out[gene, : len(listed)] = listed
        return out

    return {
        "paralogs": padded(index.paralogs),
        "partners": padded([np.flatnonzero(row) for row in member[:-1]]),
        "member": member,
    }


def seen_only_in(rows: pd.DataFrame, lines: Sequence[str]) -> dict[str, int]:
    """Per held-out side, the rows whose pair (study, ``gene_a``, ``gene_b``) has a
    training row in ``lines`` and in no other training line: pairs that the model saw
    in training and that the benchmark harness, which reads the split's training
    lines alone, counts as new."""
    keys = ["study_id", "gene_a", "gene_b"]
    train = rows[rows["split"] == "train"]
    inside = train["model_id"].isin(set(lines))
    only = (
        train.loc[inside, keys]
        .drop_duplicates()
        .merge(train.loc[~inside, keys].drop_duplicates(), how="left", indicator=True)
    )
    only = pd.MultiIndex.from_frame(only.loc[only["_merge"] == "left_only", keys])
    return {
        side: int(
            pd.MultiIndex.from_frame(rows.loc[rows["split"] == side, keys])
            .isin(only)
            .sum()
        )
        for side in ("val", "test")
    }


def stage_one_lines(
    split: Any,
    bulk_labelled: Sequence[str],
    patient: pd.Series,
    sl_lines: set[str],
    sl_train: set[str],
    with_geneeffect: set[str],
) -> tuple[list[str], list[str], dict[str, int]]:
    """Stage one's fit lines and early-stop lines. Fit: the split's labelled
    single-cell training lines (every lineage, as the stage-one frame) and the
    labelled bulk-only lines (``bulk_labelled``, the linear model's, without its
    dropped lineages), less every line with an SL label (``sl_lines``) and every
    line of such a line's patient. Early stop: the SL training lines (``sl_train``)
    with GeneEffect. Also the counts of lines left out."""
    from src.data.splits import assert_fit_eligible

    sl_patients = set(patient.reindex(sorted(sl_lines)).dropna())
    candidates = [
        m for m in (*split.supervised_train, *bulk_labelled) if m in with_geneeffect
    ]
    mates = [m for m in candidates if m not in sl_lines and patient[m] in sl_patients]
    fit = [m for m in candidates if m not in sl_lines and m not in set(mates)]
    for model_id in fit:
        if model_id in split.all_model_ids:
            assert_fit_eligible(model_id, split)
    leaked = {*split.val, *split.test} & set(fit)
    if leaked:
        raise ValueError(f"SL held-out lines among the fit lines: {sorted(leaked)}")
    stop = [m for m in split.supervised_train if m in sl_train and m in with_geneeffect]
    if not stop:
        raise ValueError("no SL training line has GeneEffect: nothing to stop on")
    return (
        fit,
        stop,
        {
            "sl_lines_left_out": len(set(candidates) & sl_lines),
            "patient_mates_left_out": len(mates),
        },
    )


def target_scale(labelled: pd.DataFrame) -> tuple[float, float]:
    """The mean and the SD (``ddof=0``) of every finite GeneEffect value of
    ``labelled`` (lines x genes): one centre and one scale for every gene."""
    values = labelled.to_numpy(np.float64)
    values = values[np.isfinite(values)]
    return float(values.mean()), float(values.std())


def load_data(
    config: Mapping[str, Any], device: torch.device
) -> tuple[Data, Any, dict[str, Any]]:
    """The model's inputs on the SL split, the linear-model base they come from (for
    the definitions and GeneEffect) and the counts."""
    from src.data.depmap import read_depmap_matrix
    from src.data.extra_lines import load_bulk_lines
    from src.data.splits import load_geneeffect_split
    from src.experiments.linear_model.base import base_on
    from src.experiments.linear_model.config import load_linear_model_config
    from src.experiments.sl.benchmark_baselines import benchmark_rows
    from src.experiments.sl.conditional import bridged_rows
    from src.experiments.sl.gene_in_line import bulk_only_lines
    from src.linear_model.space import quantile_normalize

    split_path = Path(config["split"])
    split = load_geneeffect_split(split_path)
    share = config["space_measured_share"]
    base = base_on(
        load_linear_model_config(Path(config["linear_model"])),
        split,
        load_bulk_lines(split_path, split),
        [*split.val, *split.test] if share is None else list(split.supervised_train),
        other_split=True,
        space_share=1.0 if share is None else float(share),
    )
    genes = list(base.definitions.genes)
    labels = pd.read_parquet(config["labels"])
    bulk_sl = []
    if config["bulk_training_lines"]:
        bulk_sl = bulk_only_lines(
            split_path, split, set(labels.loc[labels["label"].notna(), "model_id"])
        )
    rows, dropped = benchmark_rows(labels, split, set(genes), bulk_sl)
    bulk_sl = [m for m in bulk_sl if m in set(rows["model_id"])]
    _, bridged, _ = bridged_rows(base)
    with_cells = set(bridged.index)
    aligned = config["alignment"] is not None
    # the lines with bulk RNA in the linear model's space
    native = set(base.bridge.bulk.index) if aligned else set()
    fit, stop, left_out = stage_one_lines(
        split,
        [m for m in base.labelled if m not in with_cells],
        base.models["patient_id"],
        set(labels["model_id"]),
        set(rows.loc[rows["split"] == "train", "model_id"]),
        set(base.gene_effect.index),
    )
    cell_lines = [m for m in bridged.index
                  if m in set(fit) | set(rows["model_id"])]  # fmt: skip
    bulk_lines = [m for m in fit if m not in with_cells]
    lines = [*cell_lines, *bulk_lines, *bulk_sl]
    position = {m: i for i, m in enumerate(lines)}
    parts = [bridged.loc[cell_lines].copy(), base.bridge.bulk.loc[bulk_lines]]
    sl_train = set(rows.loc[rows["split"] == "train", "model_id"])
    paired = [m for m in fit if m in with_cells and m in native]
    paired_held = paired[HELD_PAIRED - 1 :: HELD_PAIRED]
    paired = [m for m in paired if m not in set(paired_held)]
    paired_check = [m for m in cell_lines if m in sl_train and m in native]
    bulk_stop = [
        m for m in bulk_sl
        if aligned and m in sl_train and m in base.gene_effect.index
    ]  # fmt: skip
    if aligned:
        if not paired:
            raise ValueError("alignment: no fit line has cells and bulk RNA")
        # a line with cells does not read this row (the routing): the row of one
        # with bulk RNA is that RNA, its bulk read
        both = [m for m in cell_lines if m in native]
        parts[0].loc[both] = base.bridge.bulk.loc[both, list(parts[0].columns)]
    if bulk_sl:
        # the linear model's training side leaves some lineages out, so these lines'
        # bulk RNA is read here and normalised as the training side's
        bulk = read_depmap_matrix(Path(base.config["paths"]["bulk_expression"]))
        parts.append(
            quantile_normalize(bulk.loc[bulk_sl, list(bridged.columns)], base.profile)
        )
    expression = pd.concat(parts)
    # with the alignment, the rows a line reads are bulk RNA: scaled on the fit
    # lines that have it
    scaled_on = [m for m in fit if m in native] if aligned else fit
    centre = expression.loc[scaled_on].mean(axis=0)
    scale = expression.loc[scaled_on].std(axis=0)
    expression = (expression - centre) / scale.where(scale > 0, 1.0)
    expression_genes = expression.shape[1]
    if aligned and config["alignment"]["components"] is not None:
        expression = principal_components(
            expression, scaled_on, int(config["alignment"]["components"])
        )
    labelled = base.gene_effect.reindex(index=[*fit, *stop, *bulk_stop], columns=genes)
    m_g = labelled.loc[fit].mean(axis=0)
    target_centre, target_sd = target_scale(labelled.loc[fit])
    targets = torch.full((len(lines), len(genes)), torch.nan)
    targets[[position[m] for m in labelled.index]] = torch.tensor(
        ((labelled - target_centre) / target_sd).to_numpy(np.float32)
    )
    cache = config["cell_embeddings"]
    cells, counts = read_cells(
        None if cache is None else Path(cache), cell_lines, set(fit)
    )
    bulk_cache = config["bulk_cell_embeddings"]
    token_lines, both_inputs = cell_lines, 0
    if bulk_cache is not None:
        # the bulk-only lines' pseudo-cells, moved by the offset between the two
        # inputs on the fit lines that have both
        token_lines = [*cell_lines, *bulk_lines, *bulk_sl]
        centre, both_inputs = bulk_cell_centre(
            Path(bulk_cache), cell_lines, cells, counts, set(fit)
        )
        more, more_counts = read_cells(
            Path(bulk_cache), token_lines[len(cell_lines) :], set(fit), centre
        )
        cells, counts = (
            np.concatenate([cells, more]),
            np.concatenate([counts, more_counts]),
        )
    total = int(counts.sum())
    subgroups, prior, tokens = config["cells"]["subgroups"], None, counts
    if subgroups is not None:
        cells, prior, tokens, sharp = subgroup_tokens(
            Path(cache), token_lines, cells, counts, int(subgroups["count"])
        )
    if config["cells"]["components"] is not None:
        # one subgroup: one row, the mean cell embedding, for each line with cells
        cells = principal_components(
            pd.DataFrame(cells.astype(np.float32), index=token_lines),
            [m for m in token_lines if m in set(fit)],
            int(config["cells"]["components"]),
        ).to_numpy(np.float32)
    # a line after the lines with cells has none
    offsets = np.concatenate(
        [[0], np.cumsum(tokens),
         [int(tokens.sum())] * (len(lines) - len(token_lines))]
    )  # fmt: skip
    with_rows = set(rows["model_id"])
    feature_lines = [m for m in lines if m in with_rows]
    in_line = {}
    if config["line_term"] is not None:
        train = [m for m in feature_lines if m in sl_train]
        if config["line_term"]["own_expression"]:
            in_line["expression"] = own_expression(expression, feature_lines, genes)
        for name, path in config["line_term"]["gene_in_line"].items():
            in_line[name] = read_in_line(Path(path), feature_lines, genes, train)
    in_line_at = torch.full((len(lines),), -1)
    in_line_at[[position[m] for m in feature_lines]] = torch.arange(len(feature_lines))
    gene_context_inputs = {
        name: own_expression(expression, lines, genes) if spec["cache"] is None
        else read_in_line(Path(spec["cache"]), lines, genes, fit)
        for name, spec in config["model"]["gene_context_inputs"].items()
    }  # fmt: skip
    context_inputs = {
        name: read_context_input(Path(spec["table"]), lines, fit, spec["components"])
        for name, spec in config["model"]["context_inputs"].items()
    }
    spec, knowledge = config["model"]["knowledge_context"], None
    if spec is not None and spec["table"] is not None:
        knowledge = read_context_input(
            Path(spec["table"]), lines, fit, spec["components"]
        )
    pairs = wide = None
    if config["model"]["pair_features"] is not None:
        wide = read_in_line(
            Path(config["model"]["pair_features"][WIDE]), feature_lines, genes,
            [m for m in feature_lines if m in sl_train],
        )  # fmt: skip
    if wide is not None or (
        config["line_term"] is not None and config["line_term"]["pair_in_line"]
    ):
        pairs = {
            name: torch.from_numpy(table).to(device)
            for name, table in pair_index(genes, base.reference).items()
        }
    gene_at = {g: i for i, g in enumerate(genes)}
    rows = rows.assign(
        line=rows["model_id"].map(position),
        a=[gene_at.get(g, -1) for g in rows["gene_a"]],
        b=rows["gene_b"].map(gene_at),
    )
    data = Data(
        genes=genes,
        lines=lines,
        expression=torch.tensor(expression.to_numpy(np.float32), device=device),
        cells=torch.from_numpy(cells).to(device),
        offsets=torch.tensor(offsets),
        targets=targets.to(device),
        fit=torch.tensor([position[m] for m in fit], device=device),
        stop=torch.tensor([position[m] for m in stop], device=device),
        rows=rows,
        sources={
            name: (torch.from_numpy(v).to(device), torch.from_numpy(p).to(device))
            for name, (v, p) in read_sources(config["gene_sources"], genes).items()
        },
        m_g=m_g.to_numpy(np.float64),
        centre=target_centre,
        scale=target_sd,
        mean_token_dropout=float(config["cells"]["mean_token_dropout"]),
        prior=None if prior is None else torch.from_numpy(prior).to(device),
        in_line={n: torch.from_numpy(a).to(device) for n, a in in_line.items()},
        in_line_at=in_line_at.to(device),
        pair_index=pairs,
        pair_wide=None if wide is None else torch.from_numpy(wide).to(device),
        gene_context_inputs={
            n: torch.from_numpy(a).to(device) for n, a in gene_context_inputs.items()
        },
        context_inputs={
            n: torch.from_numpy(a).to(device) for n, a in context_inputs.items()
        },
        knowledge=None if knowledge is None else torch.from_numpy(knowledge).to(device),
        **(
            {
                "alignment": float(config["alignment"]["weight"]),
                "paired": torch.tensor([position[m] for m in paired], device=device),
                "paired_held": torch.tensor(
                    [position[m] for m in paired_held], device=device
                ),
                "paired_check": torch.tensor(
                    [position[m] for m in paired_check], device=device
                ),
                "bulk_stop": torch.tensor(
                    [position[m] for m in bulk_stop], device=device
                ),
            }
            if aligned
            else {}
        ),
    )
    sides = {"fit": fit} | {
        s: sorted(set(rows.loc[rows["split"] == s, "model_id"]))
        for s in ("train", "val", "test")
    }

    def with_input(present: np.ndarray) -> dict[str, int]:
        return {s: int(present[[position[m] for m in members]].sum())
                for s, members in sides.items()}  # fmt: skip

    counts_record = {
        "fit_lines": len(fit),
        "fit_lines_with_cells": sum(m in with_cells for m in fit),
        "stop_lines": len(stop),
        **left_out,
        "cells": total,
        "cell_width": int(cells.shape[1]),
        "lines_with_bulk_cells": len(token_lines) - len(cell_lines),
        "fit_lines_with_both_cell_inputs": both_inputs,
        # with the alignment: the fit lines and the SL training lines with cells
        # and bulk RNA, and the bulk-only SL training lines with GeneEffect
        "alignment_lines": {
            "fit": len(paired),
            "held": len(paired_held),
            "sl_train": len(paired_check),
            "bulk_stop": len(bulk_stop),
        }
        if aligned
        else None,
        # telemetry of the soft subgroups: the lines of each side at each number of
        # subgroups, and the mean over lines of a cell's largest responsibility
        "subgroups": None
        if prior is None
        else {
            s: {
                "lines_at_each_count": {
                    int(k): int(n)
                    for k, n in zip(
                        *np.unique(
                            [tokens[position[m]] for m in members if m in with_cells],
                            return_counts=True,
                        )
                    )
                },
                "largest_responsibility": float(
                    np.mean([sharp[position[m]] for m in members if m in with_cells])
                ),
            }
            for s, members in sides.items()
        },
        "genes": len(genes),
        "expression_genes": expression_genes,
        "expression_width": expression.shape[1],
        "gene_source_coverage": {n: int(p.sum()) for n, (_, p) in data.sources.items()},
        "rows": {s: int((rows["split"] == s).sum()) for s in ("train", "val", "test")}
        | dropped,
        "training_rows": int(training_rows(rows).sum()),
        "bulk_training_lines": len(bulk_sl),
        "held_rows_seen_only_in_bulk_training_lines": seen_only_in(rows, bulk_sl),
        "in_line_coverage": {
            n: int(np.count_nonzero(a[:, :, -1])) for n, a in in_line.items()
        },
        # the lines of each side with the input (a gene-level context input: with one
        # gene or more)
        "lines_with_gene_context_input": {
            n: with_input(a[:, :, -1].any(axis=1))
            for n, a in gene_context_inputs.items()
        },
        "lines_with_context_input": {
            n: with_input(a[:, -1] > 0) for n, a in context_inputs.items()
        },
        "context_input_width": {n: a.shape[1] - 1 for n, a in context_inputs.items()},
        "lines_with_knowledge_context": None
        if knowledge is None
        else with_input(knowledge[:, -1] > 0),
        "knowledge_context_width": None
        if knowledge is None
        else knowledge.shape[1] - 1,
    }
    return data, base, counts_record


def line_dependence(
    rows: pd.DataFrame, scores: np.ndarray, other: np.ndarray
) -> dict[str, dict[str, Any]]:
    """Does the score change with the line? For each side of ``rows``: the number of
    ``lines``; ``spearman``, the mean over the lines of the Spearman correlation of
    a line's ``scores`` with its scores on another line's input (``other``, the
    ``other_line`` control; 1 for a line whose two scores are equal); and
    ``equal_lines``, the lines whose two scores are equal: the model reads nothing
    of such a line."""
    out = {}
    for side, part in rows.assign(own=scores, other=other).groupby("split"):
        rho, equal = [], 0
        for _, line in part.groupby("model_id"):
            same = bool(np.allclose(line["own"], line["other"], rtol=0, atol=1e-5))
            equal += same
            rho.append(1.0 if same else line["own"].corr(line["other"], "spearman"))
        out[side] = {"lines": len(rho), "spearman": float(np.nanmean(rho)),
                     "equal_lines": equal}  # fmt: skip
    return out


def head_parts(model: GeneLineModel) -> dict[str, float] | None:
    """The two weight vectors of the head in two parts or of a centred head (None
    for another head): for ``decoupled``, ``w_p`` (on the sum and the product of
    the reference input) and ``w_d`` (on the line part); for a centred head, ``w``
    (the first ``2 * WIDTH`` weights of ``head[0]``) and ``w + r`` (with ``r``,
    ``head[1].weight``, on the centred deviation). ``line_part_ratio``: the norm of
    the line-part weight over the norm of the pair weight (near 0: the score does
    not read the line part). ``cosine``: of the two (1 with a ratio of 1: one
    weight vector, the linear head). A centred head also gives ``residual_ratio``
    (``|r| / |w|``). With pair features, ``pair_features``: their weights."""
    if model.head_form not in ("decoupled", *CENTERED):
        return None
    second = model.head[1].weight.detach()[0]
    first = model.head[0].weight.detach()[0, : len(second)]
    if model.head_form in CENTERED:
        line = first + second
        return {
            "line_part_ratio": float(line.norm() / first.norm()),
            "cosine": float(F.cosine_similarity(line, first, dim=0)),
            "residual_ratio": float(second.norm() / first.norm()),
        }
    out = {
        "line_part_ratio": float(second.norm() / first.norm()),
        "cosine": float(F.cosine_similarity(second, first, dim=0)),
    }
    if model.pair_term is not None:
        out["pair_features"] = model.pair_term.weight.detach()[0].tolist()
    return out


def controls_named(controls: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {f"{SCORER}_{name}": score for name, score in controls.items()}


def run(config: Mapping[str, Any], run_id: str, device: str) -> Path:
    run_dir = Path(config["output_root"]) / config["task"] / run_id
    if (run_dir / "metrics.json").exists():
        raise FileExistsError(f"{run_dir} is finished; use a new --run-id")
    run_dir.mkdir(parents=True, exist_ok=True)
    bind(run_dir, config)
    torch.manual_seed(int(config["seed"]))
    data, base, counts = load_data(config, torch.device(device))
    log.info("inputs: %s", counts)
    model = build_model(config, data)
    result = train(model, data, config)
    torch.save({"weights": model.state_dict(), "config": jsonable(config)},
               run_dir / "best.pt")  # fmt: skip
    rows, top_k, line_term = data.rows, int(config["top_k"]), result["line_term"]
    measured = list(base.gene_effect.index)
    write_scores(run_dir, rows[KEYS], {SCORER: result["scores"]})
    write_scores(run_dir, rows[KEYS], controls_named(result["controls"]))
    sl_line_term = line_record = None
    if line_term is not None:
        line_scores = {"line_term": line_term["scores"]} | {
            f"line_term_{k}": v for k, v in line_term.items()
            if k.startswith("other_line")
        }  # fmt: skip
        write_scores(run_dir, rows[KEYS], controls_named(line_scores))
        # the model on the mean input, with the line term, and the line term on
        # the first other line's input
        with_mean = {"mean_input": result["controls"]["mean_input"]} | {
            k: line_scores[k] for k in ("line_term", "line_term_other_line")
        }
        sl_line_term = {
            k: sl_metrics(rows, v, top_k, measured) for k, v in with_mean.items()
        }
        line_record = {k: line_term[k] for k in (f"val_{SELECT}", "history")}
    sides = {s: sorted(set(rows.loc[rows["split"] == s, "model_id"]))
             for s in ("train", "val", "test")}  # fmt: skip
    labelled = [m for group in sides.values() for m in group
                if m in base.gene_effect.index]  # fmt: skip
    predicted = geneeffect_table(model, data, labelled, config)
    predicted.astype("float32").to_parquet(run_dir / "predictions.parquet")
    # a per-gene form of the knowledge context: the same reading without the token
    no_context = None
    if model.knowledge_form not in (None, "pair_attention"):
        no_context = stage_one_metrics(
            geneeffect_table(model, data, labelled, config, context=False),
            base.gene_effect, base.definitions, sides,
        )  # fmt: skip
    # with the alignment: the two reads at the chosen model, and the stage-one numbers
    # of the SL training lines by the basal input they read
    telemetry, by_input = stage_one_telemetry(model, data, config), None
    if telemetry:
        some = (data.offsets[1:] > data.offsets[:-1]).tolist()
        cells = {m for m, has in zip(data.lines, some) if has}
        by_input = stage_one_metrics(
            predicted, base.gene_effect, base.definitions,
            {"cells": [m for m in sides["train"] if m in cells],
             "bulk_only": [m for m in sides["train"] if m not in cells]},
        )  # fmt: skip
    metrics = {
        "run_id": run_id,
        "counts": counts,
        "sl": sl_metrics(rows, result["scores"], top_k, measured),
        "sl_line_term": sl_line_term,
        "line_term": line_record,
        "stage_one": stage_one_metrics(
            predicted, base.gene_effect, base.definitions, sides
        ),
        # the gene mean of the fit lines alone: the reference row of the report
        "stage_one_base": stage_one_metrics(
            predicted * 0 + data.m_g, base.gene_effect, base.definitions, sides
        ),
        "stage_one_no_context": no_context,
        "line_dependence": line_dependence(
            rows, result["scores"], result["controls"]["other_line"]
        ),
        "stage_one_by_input": by_input,
        "alignment": telemetry["alignment"] if telemetry else None,
        "stage_one_history": result["stage_one"],
        "knowledge_history": result["knowledge_history"],
        "basal_history": result["basal_history"],
        # the score with the line's input replaced: the fit lines' mean input, and
        # another line's input
        "sl_controls": {
            name: sl_metrics(rows, result["controls"][name], top_k, measured)
            for name in ("mean_input", "other_line")
        },
        "phases": result["phases"],
        "chosen_phase": result["chosen"],
        "head_parts": head_parts(model),
    }
    write_json(run_dir / "metrics.json", jsonable(metrics))
    write_text(run_dir / "results.md", results_markdown(metrics))
    return run_dir


def results_markdown(metrics: Mapping[str, Any]) -> str:
    """Table 1, SL on the benchmark; Table 2, the line term; Table 3, the stage-one
    numbers; Table 4, the phases of stage two and the line term; Table 5, the epochs
    of stage one; Table 6, with a knowledge context that trains after the backbone,
    the epochs of the second part of stage one; Tables 7 and 8, with the config's
    ``alignment``, the two reads of a line with cells and bulk RNA."""
    sl, one, counts = metrics["sl"], metrics["stage_one"], metrics["counts"]
    base = metrics["stage_one_base"]
    line_sl, line_term = metrics["sl_line_term"], metrics["line_term"]
    names = {"auprc_corrected": "Normalized AUPRC", "auroc": "AUROC",
             "recall_top10": "Recall @ top 10%",
             "ndcg_top10": "NDCG @ top 10%"}  # fmt: skip
    keys = [("line_spearman", "per-line residual Spearman"),
            ("selective_spearman", "per-gene residual Spearman"),
            ("within_gene_r2", "residual skill score"),
            ("absolute_pearson", "whole-line Pearson")]  # fmt: skip

    second = "test_without_geneeffect"
    sides = ("train", "val", "test", second)

    def cell(value: Any) -> str:
        return "—" if value is None else f"{value:.4f}"

    def epochs(history: Sequence[Mapping[str, Any]], key: str, best) -> str:
        chosen = best(history, key=lambda r: r[key])
        return f"{chosen['epoch']} / {history[-1]['epoch']}"

    def bold(value: float, best: float) -> str:
        return f"**{value:.4f}**" if value == best else f"{value:.4f}"

    side_names = {"val": "validation", "test": "test",
                  second: "test without GeneEffect"}  # fmt: skip
    line_table = ["**Table 2.** No line term in this config.", ""]
    if line_sl is not None:
        models = (("Gene-knowledge, cell-set model", sl),
                  ("The model on the mean input", line_sl["mean_input"]),
                  ("The model with the line term", line_sl["line_term"]),
                  ("The model and the line term on another line's input",
                   line_sl["line_term_other_line"]))  # fmt: skip
        columns = [(m, s) for m in names for s in ("val", "test", second)]
        best = {c: max(table[c[1]][c[0]] for _, table in models) for c in columns}
        line_table = [
            "**Table 2.** The line term on the multi-study SL benchmark, mean over "
            "lines. The score with the line term is the model's score in the line "
            "plus the line term's deviation from its mean over the SL training lines "
            "with training rows. The last row reads the model and the line term with "
            "another line's tokens and gene-in-line features (no refit). The model on "
            "the mean input is the context-ablated reference. Higher is better; the "
            "best of each "
            "column is in bold. Validation selected the epoch; test was scored once.",
            "",
            "| Model |" + "".join(
                f" {names[m]}, {side_names[s]} |" for m, s in columns
            ),
            "| --- |" + " ---: |" * len(columns),
            *(f"| {name} | " + " | ".join(bold(table[s][m], best[(m, s)])
                                          for m, s in columns) + " |"
              for name, table in models),
            "",
        ]  # fmt: skip
    chosen = metrics["phases"][metrics["chosen_phase"]]
    lines = [
        f"# Gene-knowledge, cell-set model: {metrics['run_id']}",
        "",
        "**Table 1.** The model on the multi-study SL benchmark, mean over lines "
        f"({sl['val']['lines']} validation, {sl['test']['lines']} test, "
        f"{sl[second]['lines']} of them without measured GeneEffect; training lines "
        "in sample). Higher is better. Validation selected the epoch and the phase; "
        "test was scored once.",
        "",
        "| Metric | Training | Validation | Test | Test, lines without GeneEffect |",
        "| --- | ---: | ---: | ---: | ---: |",
        *(f"| {name} | " + " | ".join(cell(sl[s].get(m)) for s in sides) + " |"
          for m, name in names.items()),
        "",
        *line_table,
        "**Table 3.** Stage-one numbers on the SL lines with GeneEffect ("
        + " / ".join(str(one[s]["lines"]) for s in ("val", "test"))
        + " lines, validation / test; out of sample for stage one), as every "
        "stage-one reader is scored: the predicted GeneEffect as a residual over the "
        "training gene mean. The second row is the fit lines' gene mean alone. Higher "
        "is better. They decide nothing.",
        "",
        "| Model |" + "".join(f" {name}, {s} |" for _, name in keys
                              for s in ("validation", "test")),
        "| --- |" + " ---: |" * (2 * len(keys)),
        *(f"| {name} | " + " | ".join(cell(table[s].get(k)) for k, _ in keys
                                      for s in ("val", "test")) + " |"
          for name, table in (
              ("Gene-knowledge, cell-set model", one),
              *([] if metrics["stage_one_no_context"] is None else
                [("The model without its context token",
                  metrics["stage_one_no_context"])]),
              ("Gene mean of the fit lines", base))),
        "",
        "**Table 4.** Stage two: validation normalized AUPRC of each phase at its "
        "best epoch. The chosen phase (bold) has the highest. The line term, when the "
        "config has one, trains last on the chosen phase.",
        "",
        "| Phase | GeneEffect loss weight | Best epoch / epochs run | Validation |",
        "| --- | ---: | ---: | ---: |",
        *(f"| {phase['phase']} | "
          + ("—" if phase["geneeffect_weight"] is None
             else f"{phase['geneeffect_weight']:g}")
          + f" | {epochs(phase['history'], f'val_{SELECT}', max)} | "
          + (f"**{phase[f'val_{SELECT}']:.4f}**" if phase is chosen
             else f"{phase[f'val_{SELECT}']:.4f}") + " |"
          for phase in metrics["phases"]),
        *([] if line_term is None else
          [f"| line term | — | {epochs(line_term['history'], f'val_{SELECT}', max)}"
           f" | {line_term[f'val_{SELECT}']:.4f} |"]),
        "",
        "**Table 5.** Stage one: the GeneEffect loss on the SL training lines (out of "
        "sample; lower is better). Epoch 0 is the untrained model, which predicts one "
        "value for every gene.",
        "",
        "| Epoch | Training loss | Loss on the SL training lines |",
        "| ---: | ---: | ---: |",
        *(f"| {r['epoch']} | {cell(r['train_loss'])} | {r['stop_loss']:.4f} |"
          for r in metrics["stage_one_history"]),
        "",
        *([] if metrics["basal_history"] is None else [
            "**Stage one, the basal read alone:** every other weight is frozen; the "
            "same loss (lower is better). Epoch 0 is the model of Table 5's best "
            "epoch.",
            "",
            "| Epoch | Training loss | Loss on the SL training lines |",
            "| ---: | ---: | ---: |",
            *(f"| {r['epoch']} | {cell(r['train_loss'])} | {r['stop_loss']:.4f} |"
              for r in metrics["basal_history"]),
            "",
        ]),
        *([] if metrics["knowledge_history"] is None else [
            "**Table 6.** Stage one, second part: the context token map and the "
            "knowledge form train alone on the frozen backbone; the same loss "
            "(lower is better). Epoch 0 is the model of Table 5's best epoch.",
            "",
            "| Epoch | Training loss | Loss on the SL training lines |",
            "| ---: | ---: | ---: |",
            *(f"| {r['epoch']} | {cell(r['train_loss'])} | {r['stop_loss']:.4f} |"
              for r in metrics["knowledge_history"]),
            "",
        ]),
        *alignment_tables(metrics),
        "Does the score change with the line? The Spearman correlation of a line's "
        "score with its score on another line's input, mean over lines (1: the "
        "score does not read the line), and the lines whose two scores are equal: "
        + "; ".join(
            f"{side_names[s]} {metrics['line_dependence'][s]['spearman']:.4f}, "
            f"{metrics['line_dependence'][s]['equal_lines']} of "
            f"{metrics['line_dependence'][s]['lines']} lines"
            for s in ("val", "test")
        )
        + ".",
        "",
        f"Stage-one fit lines: {counts['fit_lines']:,} "
        f"({counts['fit_lines_with_cells']:,} with cells); left out: "
        f"{counts['sl_lines_left_out']} lines with an SL label and "
        f"{counts['patient_mates_left_out']} lines of their patients. Early-stop "
        f"lines: {counts['stop_lines']}. Cells: {counts['cells']:,}. Genes: "
        f"{counts['genes']:,}; with each source: "
        + ", ".join(f"{n} {c:,}" for n, c in counts["gene_source_coverage"].items())
        + f". Stage-two training rows: {counts['training_rows']:,}; bulk-RNA "
        f"training lines: {counts['bulk_training_lines']}; held-out rows (validation "
        "/ test) of a pair with a training row in those lines only: "
        + " / ".join(
            f"{counts['held_rows_seen_only_in_bulk_training_lines'][s]:,}"
            for s in ("val", "test")
        )
        + ".",
        "",
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


def alignment_tables(metrics: Mapping[str, Any]) -> list[str]:
    """Tables 7 and 8 of ``results_markdown``; nothing without the alignment."""
    if metrics["alignment"] is None:
        return []
    keys = ("own", "other", "nearest", "z", "cosine", "cells_constant",
            "bulk_constant")  # fmt: skip
    sets = (("fit", "Fit lines in the loss"),
            ("held", "Fit lines held out of the loss"),
            ("sl_train", "SL training lines (never in the loss)"))  # fmt: skip

    def cell(value: Any) -> str:
        return "—" if value is None else f"{value:.4f}"

    def read(record: Mapping[str, Any] | None, key: str) -> str:
        return cell(None if record is None else record[key])

    by_input = metrics["stage_one_by_input"]
    return [
        "**Table 7.** The two reads of a line with cells and bulk RNA at the chosen "
        "model. `D` is the part of `V` that the line gives. With the mean over the "
        "lines removed: the cosine of the two `D` of one line, of two different "
        "lines, and the share of lines whose own bulk read is the nearest; the "
        "correlation of the two reads' `z`. Then the cosine of the two `D` as they "
        "are, and the share of lines whose `D` is the same as the median line's in "
        "the read of the cells and in the bulk read (0 is right: above it, the "
        "fusion gives those lines nothing of their own). Higher is better for the "
        "first, third and fourth columns. They decide nothing.",
        "",
        "| Lines | Count | Cosine, own line | Cosine, another line | Own line is "
        "nearest | Correlation of `z` | Cosine, mean kept | Lines without a line "
        "part, cells | Lines without a line part, bulk |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(f"| {name} | "
          + ("—" if metrics["alignment"][k] is None
             else str(metrics["alignment"][k]["lines"]))
          + " | " + " | ".join(read(metrics["alignment"][k], key) for key in keys)
          + " |" for k, name in sets),
        "",
        "Per-line residual Spearman of stage one on the SL training lines with "
        f"GeneEffect: {cell(by_input['cells'].get('line_spearman'))} on the "
        f"{by_input['cells']['lines']} with cells, "
        f"{cell(by_input['bulk_only'].get('line_spearman'))} on the "
        f"{by_input['bulk_only']['lines']} bulk-only.",
        "",
        "**Table 8.** Stage one by epoch: the GeneEffect loss on the bulk-only SL "
        "training lines (lower is better; the early stop does not read it) and the "
        "cosines of Table 7, own line / another line.",
        "",
        "| Epoch | Loss, bulk-only SL training lines | Fit lines in the loss | Fit "
        "lines held out | SL training lines |",
        "| ---: | ---: | ---: | ---: | ---: |",
        *(f"| {r['epoch']} | {cell(r['bulk_stop_loss'])} | "
          + " | ".join(f"{read(r['alignment'][k], 'own')} / "
                       f"{read(r['alignment'][k], 'other')}" for k, _ in sets)
          + " |" for r in metrics["stage_one_history"]),
        "",
    ]  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="replace the config's seed: a training is the same again under one seed, "
        "so the spread between trainings needs a second seed",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    out = run(config, args.run_id, args.device)
    print(f"gene-knowledge, cell-set model: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
