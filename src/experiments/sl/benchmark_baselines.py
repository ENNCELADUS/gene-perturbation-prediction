"""Baselines on the multi-study SL benchmark (docs/specs/2026-10-29-multi-study-sl-
benchmark-design.md). A list's negatives are tested and not called, not true negatives,
so the metrics are positive-unlabelled ones. Headline: recall in the top 10% of each
genetic screen with both classes, over min(positives, top 10% of the list), so a
perfect ranking gives 1 (a random ranking gives 0.10, or the positive rate where it
is above 0.10), then the mean over a
study's screens, over a line's studies and over a split's lines, and the per-line
difference from pair identity. Three more metrics are averaged the same way: NDCG in
the top 10% (as the recall, with each top place weighted by 1 / log2(place + 1), so
the order inside the top 10% counts; a perfect ranking gives 1), AUROC (the mean
percentile of the known positives) and the normalized AUPRC, (AUPRC − positive
rate) / (1 − positive rate) (a random ranking gives 0, a perfect one 1). Screens
under a treatment, an activating anchor or a group-level call are scored but kept out
of the headline.
Scorers: the pair's hit rate in the same study's training lines (pair identity), each
gene's mean GeneEffect over the training lines (pan-essentiality), stage one's
prediction of GeneEffect in the line (the SL backbone's reader, fitted without the
SL held-out lines, ``hpc/run.sh sl-conditional``), and the measured GeneEffect as a
reference, never a bar (only lines with GeneEffect have it). Two checks of the
benchmark code: the labels as the score (the ceiling, 1 per screen) and a seeded
random score (about 0.10). Every split is reported for all
lines, the lines with and without GeneEffect, and the cancer and non-cancer lines,
and for each stratum and subset of held-out pairs (STRATA, SUBSETS), ranked inside
it in each screen. Each (scorer, control) pair of the config's ``paired_differences``
gets its per-line difference with the same line bootstrap. The training lines are
scored too, all pairs only and in sample, by every scorer whose table covers them.
Each derived scorer of ``scorer_means`` is a line's mean over its scorers (e.g. one
model on the input of several other lines). Each scorer of ``cross_line_ordering``
gets the share of (SL line, not-SL line) examples of one study and gene pair that it
orders correctly, on each side (``cross_line_ordering``). With
``bulk_training_lines``, the split file's bulk-only lines with a labelled row are
training lines here too, as in the SL model (SL protocol §5): a held-out pair is seen
when one of them holds it."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.depmap import depmap_symbol, read_line_identities
from src.data.io import write_json, write_parquet, write_text
from src.data.splits import FixedSplit, assert_fit_eligible, load_geneeffect_split
from src.experiments.config import read_yaml, require_keys
from src.eval.metrics import line_mean_interval
from src.experiments.run_dir import bind

SIDES = ("train", "val", "test")
LIST_KEYS = ["split", "design", "condition", "study_id", "list_id", "model_id"]
#: The only condition the headline reads (the rules' ``condition`` column).
HEADLINE = "genetic"
#: In the order of the reports' columns.
METRICS = ["auprc_corrected", "auroc", "recall_top10", "ndcg_top10"]
#: A line's plain mean of METRICS: on validation it compares arms (SL protocol §3).
MEAN_OF_FOUR = "four_metric_mean"
#: The metrics with a paired difference, with their column titles in Table 5.
PAIRED = {
    MEAN_OF_FOUR: "Mean of the four metrics",
    "auprc_corrected": "Normalized AUPRC",
    "recall_top10": "Recall @ top 10%",
}
NAMES = {
    "stage_one": "Stage one's predicted GeneEffect (linear expression model)",
    "buffer_head": "Backbone head on the buffer-aware reader's terms",
    "pair_identity": "Pair identity (hit rate in the study's training lines)",
    "pan_essentiality": "Pan-essentiality (gene mean GeneEffect)",
    "measured_geneeffect": "Measured GeneEffect (reference, lines with GeneEffect)",
    "labels": "Labels as the score (check: the ceiling)",
    "random": "Random score (check: about 0.10)",
    "kg4sl": "KG4SL (knowledge graph, official code, trained on the fit lines)",
    "cilantro_sl": "Cilantro-SL (Geneformer deletions, official code, refitted)",
    "paris": "PARIS (random-forest dependency pairs, Python port of the R code)",
    "slidr": "SLIdR (mutation-dependency test, Python port of the R code)",
    "slidr_own_line": "SLIdR with the line in its lineage's test (predicted GeneEffect "
    "and silenced genes where DepMap has none)",
    "dekegel_paralog": "De Kegel 2021 paralog classifier (released scores)",
    "kebabci_paralog": "Kebabci 2026 paralog classifier (reads measured GeneEffect, "
    "reference, official code, refitted)",
    "kebabci_paralog_predicted": "Kebabci 2026 paralog classifier (stage one's "
    "predicted GeneEffect in the held-out lines, official code, refitted)",
    "mit4sl": "MiT4SL (cell-line-specific graph model, official code, refitted)",
    # the published baselines of 2026-11-26 (hpc/<model>/,
    # docs/specs/2026-11-26-published-baselines-plan.md): each fits on the training
    # lines and the labelled bulk-only lines
    "slmgae": "SLMGAE (multi-view graph autoencoder, official code, trained on the fit "
    "lines)",
    "esm4sl": "ESM4SL (ESM-2 protein language model, official code, trained on the fit "
    "lines)",
    "mvgcn_isl": "MVGCN-iSL (multi-view graph network on line omics, stage one's "
    "predicted GeneEffect in the held-out lines, official code, one model over the fit "
    "lines)",
    "musl": "MuSL (pair expression histograms from the line's single cells, official "
    "code, one model over the training lines)",
    "promptcasl": "PromptCASL (BiomedBERT prompt of the line's omics and pathway "
    "evidence, official code, one model over the fit lines)",
    # the gene-knowledge, cell-set model (SL protocol §5, hpc/run.sh sl-embedding)
    "embedding": "Gene-knowledge, cell-set model, residual GeneEffect target (pair "
    "head on gene-in-line embeddings)",
    "embedding_cellnet": "Gene-knowledge, cell-set model, residual GeneEffect target, "
    "CellNet's cell embeddings in place of Tx1's",
    "embedding_mean_token": "Gene-knowledge, cell-set model, residual GeneEffect "
    "target, without basal cell tokens (each line reads its basal mean token alone)",
    "embedding_mean_token_slow_stage_one": "Gene-knowledge, cell-set model, without "
    "basal cell tokens, stage one at a tenth of the learning rate",
    # the direct GeneEffect target and the line term (SL protocol §5): each run's
    # model and the model with the line term
    **{
        f"{run}{suffix}": "Gene-knowledge, cell-set model, direct GeneEffect target"
        f"{model}{control}"
        for run, model in (
            ("direct", ""),
            ("direct_mean_token", ", without basal cell tokens"),
            ("direct_pie_change", ", PIE change in the line term"),
            ("direct_tx1_gene", ", Tx1-3B gene embeddings in the line term"),
        )
        for suffix, control in (("", ""), ("_line_term", " with the line term"))
    },
    # the cross-line loss and local gene-in-line data (SL protocol §5), each run
    # without basal cell tokens: the score with the line term and the pair head alone
    **{
        f"{run}{suffix}": f"Gene-knowledge model with the cross-line loss, {model}"
        f"{control}"
        for run, model in (
            ("cross_frozen", "line term trained last"),
            ("cross_joint", "line term trained with the model"),
            ("cross_genes_input", "line head on the frozen-source gene vectors"),
            ("cross_wide", "wide expression and buffers of the two genes"),
            ("cross_depmap_dna", "with DepMap mutations and copy number"),
            # SL protocol §5: the wide row on the v2 caches (the silenced flag on
            # every measured gene), then that row with one change each
            ("cross_wide_v2", "wide row on the v2 caches"),
            ("cross_80_lines", "v2 wide row with the bulk-RNA training lines"),
            ("cross_wide_token", "v2 wide row with the wide basal mean token"),
            ("cross_pair_in_line", "v2 wide row with the pair-in-line features"),
        )
        for suffix, control in (("", ""), ("_model", ", the pair head alone"))
    },
    # the head study and the context input study (SL protocol §5-§6): each scorer
    # is one sl-embedding config, by its file name
    **{
        run: f"Gene-knowledge model, {model}"
        for run, model in (
            (
                "embedding_direct_bulk_lines",
                "pair head and line term (default of 2026-12-01)",
            ),
            *(
                (f"head_{form}{suffix}", f"{name} head{own}")
                for form, name in (
                    ("full", "pair head of four transforms, no line term,"),
                    ("linear", "linear"),
                    ("factorization", "factorization"),
                    ("mlp", "small MLP"),
                    ("set", "set"),
                )
                for suffix, own in (
                    ("", ""),
                    ("_own_expression", ", own expression of each gene"),
                )
            ),
            *(
                (f"{table}_{merge}", f"with the {name} as {layer}")
                for table, name in (
                    ("context_text", "Cellosaurus text"),
                    ("lineage", "lineage"),
                )
                for merge, layer in (
                    ("token", "an added token"),
                    ("film", "FiLM on the basal state"),
                    ("attention", "a token in the cell attention"),
                    ("gate", "a gated sum"),
                    ("head_film", "FiLM on the pair head"),
                )
            ),
            # the text-encoder arm (SL protocol §6)
            (
                "text_qwen3",
                "with the Cellosaurus text as an added token, gene text from "
                "Qwen3-Embedding-8B",
            ),
            *(
                (f"{table}_gate", f"with the {name} as a gated sum")
                for table, name in (
                    ("dna_signatures", "global DNA signatures"),
                    ("rppa", "protein array (RPPA)"),
                    ("metabolites", "metabolite levels"),
                    ("mirna", "miRNA levels"),
                    ("histone", "histone marks"),
                )
            ),
            *(
                (f"{cache}_{merge}", f"with {name}, {layer}")
                for cache, name in (
                    ("depmap_mutation", "mutations of each gene"),
                    ("depmap_copy_number", "copy number of each gene"),
                )
                for merge, layer in (
                    ("add", "added to the basal state"),
                    ("scale", "as a scale of the basal state"),
                )
            ),
            (
                "protein_abundance_add",
                "with the protein level of each gene, added to the basal state",
            ),
            (
                "promoter_methylation_add",
                "with the promoter methylation of each gene, added to the basal state",
            ),
            # the basal input gate (SL protocol §7): each scorer is one sl-embedding
            # config, by its file name; *_no_cells is that run's score with the cells
            # of each line removed (a control, no refit)
            ("head_linear_no_cells", "linear head, scored without the cells (control)"),
            *(
                (f"basal_{run}{suffix}", f"linear head, {model}{control}")
                for run, model, suffixes in (
                    (
                        "mean_token_dropout",
                        "basal mean token dropped at a rate of 0.5 in training",
                        ("", "_no_cells"),
                    ),
                    (
                        "sc_lines_mean_token",
                        "44 single-cell training lines, basal mean token alone",
                        ("",),
                    ),
                    (
                        "sc_lines_both",
                        "44 single-cell training lines, basal mean token and cells",
                        ("", "_no_cells"),
                    ),
                    (
                        "sc_lines_cells",
                        "44 single-cell training lines, basal cells alone",
                        ("",),
                    ),
                )
                for suffix in suffixes
                for control in (
                    ", scored without the cells (control)" if suffix else "",
                )
            ),
        )
    },  # fmt: skip
}
# the cell-embedding representation comparison (SL protocol §8), on the 44
# single-cell training lines: *_pooled_cells is that run's score with the soft
# subgroups of each line pooled to their weighted mean (a control, no refit)
NAMES |= {
    "cell_embedding_mean": "linear head, 44 single-cell training lines, mean cell "
    "embedding alone (subgroup readout, one subgroup)",
    "cell_embedding_subgroups": "linear head, 44 single-cell training lines, soft "
    "subgroups of the cell embeddings alone (subgroup readout)",
    "cell_embedding_subgroups_pooled_cells": "linear head, 44 single-cell training "
    "lines, soft subgroups of the cell embeddings alone, scored with the subgroups "
    "pooled (control)",
}
# the fusion study (SL protocol §9), on the 80 training lines: one fusion of a gene
# vector with the basal state, on one of two backbones
NAMES |= {
    f"fusion_{backbone}_{fusion}": f"linear head, {reads}, {layer}"
    for backbone, reads in (
        ("token", "basal mean token alone"),
        ("cell_mean", "mean cell embedding alone"),
    )
    for fusion, layer in (
        ("hadamard", "Hadamard fusion"),
        ("concat_mlp", "concat and MLP fusion"),
        ("film", "FiLM fusion"),
        ("adaln_zero", "AdaLN-Zero fusion"),
        ("bilinear", "low-rank bilinear fusion"),
        ("adapter", "conditional adapter fusion"),
    )
}
# the knowledge stream (SL protocol §11): the Cellosaurus text of the line changes the
# gene vector by one form; *_no_context is that run's score with the context token
# removed (a control, no refit)
NAMES |= {
    f"knowledge_{arm}{suffix}": f"linear head, Cellosaurus text, {form}{control}"
    for arm, form in (
        ("adapter", "conditional adapter on the gene vector, after the backbone"),
        ("bilinear", "low-rank bilinear change of the gene vector, after the backbone"),
        ("attention", "attention over the gene's knowledge tokens, after the backbone"),
        ("attention_joint", "attention over the gene's knowledge tokens, joint"),
        ("attention_full_text",
         "attention over the gene's knowledge tokens, full text, after the backbone"),
        ("pair_attention", "attention over the knowledge tokens of the pair"),
        ("pair_attention_no_text",
         "attention over the knowledge tokens of the pair, a constant token in place "
         "of the text (trained control)"),
    )
    for suffix, control in (
        ("", ""), ("_no_context", ", scored without the context token (control)"),
    )
}  # fmt: skip
# the pair head in two parts (SL protocol §16): *_mean_input is that run's score on the
# reference input (with the head in two parts: its first part, the same in every
# line), *_other_line and on its score on another line's input (controls, no refit),
# *_other_lines their mean over the four lines
NAMES |= {
    f"{run}{suffix}": f"Gene-knowledge model, {model}{control}"
    for run, model in (
        ("head_linear", "linear head"),
        ("head_linear_state_norm", "linear head, norm on the basal state"),
        ("head_decoupled", "pair head in two parts"),
        ("head_decoupled_cross_line", "pair head in two parts, cross-line loss"),
        ("head_decoupled_pair_features",
         "pair head in two parts, pair features of the line"),
        ("fusion_cell_mean_adapter",
         "linear head, mean cell embedding alone, conditional adapter"),
        ("head_decoupled_tx1",
         "pair head in two parts, mean cell embedding alone, conditional adapter"),
        ("head_decoupled_tx1_cross_line",
         "pair head in two parts, cross-line loss, mean cell embedding alone, "
         "conditional adapter"),
        ("head_decoupled_tx1_pair_features",
         "pair head in two parts, pair features of the line, mean cell embedding "
         "alone, conditional adapter"),
        ("head_linear_tx1_text",
         "linear head, mean cell embedding alone, conditional adapter, Cellosaurus "
         "text (conditional adapter)"),
        ("head_decoupled_tx1_text",
         "pair head in two parts, mean cell embedding alone, conditional adapter, "
         "Cellosaurus text (conditional adapter)"),
        ("head_decoupled_tx1_text_cross_line",
         "pair head in two parts, cross-line loss, mean cell embedding alone, "
         "conditional adapter, Cellosaurus text (conditional adapter)"),
        ("head_decoupled_tx1_text_pair_features",
         "pair head in two parts, pair features of the line, mean cell embedding "
         "alone, conditional adapter, Cellosaurus text (conditional adapter)"),
        ("head_decoupled_state_norm",
         "pair head in two parts, norm on the basal state"),
    )
    for suffix, control in (
        ("", ""),
        ("_mean_input", ", scored on the reference input (control)"),
        *((f"_other_line{k}", ", scored on another line's input (control)")
          for k in ("", "_2", "_3", "_4")),
        ("_other_lines", ", scored on another line's input, mean of four (control)"),
        ("_no_cells", ", scored without basal cells (control)"),
        ("_no_context", ", scored without the context token (control)"),
    )
    if f"{run}{suffix}" not in NAMES
}  # fmt: skip
# the stored runs of the baselines that the fidelity fixes changed (SL protocol §6)
NAMES |= {
    f"{name}_before_fixes": f"{NAMES[name]}, before the fidelity fixes"
    for name in (
        "promptcasl", "kebabci_paralog_predicted", "kebabci_paralog", "kg4sl",
        "mvgcn_isl", "mit4sl", "slidr", "slidr_own_line", "paris",
    )
}  # fmt: skip
#: Scorers that check the code or give a reference; never the best row.
NOT_MODELS = {
    "measured_geneeffect", "kebabci_paralog", "labels", "random",
    *(name for name in NAMES
      if name.endswith(("_no_cells", "_before_fixes", "_pooled_cells",
                        "_no_context", "_mean_input", "_other_lines"))
      or "_other_line" in name),
}  # fmt: skip
#: Scorers ranked beside each partial scorer on the rows it covers (Table 4).
COVERED_WITH = ("pair_identity", "labels", "random")
#: Strata of held-out pairs. A pair is seen when the same study labelled it in a
#: training line; it agrees when its label equals the majority of those labels. A new
#: pair with a gene that no training row has is not reported (too few rows).
STRATA = {
    "all": "All pairs",
    "seen_agree": "Seen pair, label agrees with the training lines",
    "seen_flip": "Seen pair, label differs from the training lines",
    "new_pair": "New pair, both genes seen",
}
#: Subsets of held-out rows, reported as the strata are. The seen pairs by what the
#: same study's training lines called them (``training_calls``): no label of the
#: held-out line is read, so inside "never" and "always" the training SL fraction is
#: constant and a ranking can come only from the line or the genes. A partner pair: A
#: is a paralog or complex co-member of B (or, for a pair, B of A), from the ``partner``
#: column of a score table. No dependency alone: the measured GeneEffect of gene B
#: (and of gene A for a pair) is at or above ``DEPENDENCY`` (lines with GeneEffect).
SUBSETS = {
    "seen": "Seen pair",
    "seen_never": "Seen pair, no training line called it SL",
    "seen_mixed": "Seen pair, the training lines differ",
    "seen_always": "Seen pair, every training line called it SL",
    "partner": "Partner pairs",
    "no_dependency_alone": "No gene a dependency alone",
}
DEPENDENCY = -0.5
#: The headline's top fraction of each list.
TOP = 0.10


def load_config(path: Path) -> dict[str, Any]:
    config = read_yaml(path)
    require_keys(
        config,
        {"kind", "seed", "output_root", "task", "labels", "split", "gene_effect",
         "model", "stage_one", "extra_scores", "top_k", "bootstrap",
         "paired_differences", "scorer_means", "cross_line_ordering",
         "bulk_training_lines"},
        "config",
    )  # fmt: skip
    if config["kind"] != "sl_benchmark_baselines":
        raise ValueError(f"{path} is a {config['kind']} config")
    unknown = {n for pair in config["paired_differences"] for n in pair} - set(NAMES)
    if unknown:
        raise ValueError(f"paired_differences names unknown scorers: {sorted(unknown)}")
    means = config["scorer_means"]
    unknown = set(means) - set(NAMES)
    unknown |= {n for members in means.values() for n in members} - set(
        config["extra_scores"]
    )
    if unknown:
        raise ValueError(f"scorer_means names unknown scorers: {sorted(unknown)}")
    # a scorer mean has no row scores to order
    unknown = set(config["cross_line_ordering"]) - (set(NAMES) - set(means))
    if unknown:
        raise ValueError(
            f"cross_line_ordering names unknown scorers: {sorted(unknown)}"
        )
    return config


def read_gene_effect(path: Path) -> pd.DataFrame:
    """DepMap GeneEffect, lines x symbols."""
    wide = pd.read_csv(path, index_col=0)
    wide.index = wide.index.astype(str)
    wide.columns = [depmap_symbol(column) for column in wide.columns]
    return wide


def non_cancer_lines(model: Path) -> set[str]:
    """Lines outside the cancer lines that train stage one."""
    frame = pd.read_csv(model, usecols=["ModelID", "OncotreePrimaryDisease"], dtype=str)
    depmap = frame.loc[frame["OncotreePrimaryDisease"] == "Non-Cancerous", "ModelID"]
    identities = read_line_identities()
    return set(depmap) | set(identities.index[identities["non_cancer"] == "true"])


def benchmark_rows(
    labels: pd.DataFrame,
    split: FixedSplit,
    genes: set[str],
    extra_train: Sequence[str] = (),
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Labelled rows of split lines whose genes every scorer can read: both genes of a
    pair, gene B of an anchor list (its anchor may be a drug). ``extra_train``: lines
    outside the split's three sides whose rows are training rows (the bulk-RNA
    training lines of SL protocol §5)."""
    side = {m: "train" for m in extra_train}
    side |= {m: s for s in SIDES for m in getattr(split, s)}
    labelled = labels[labels["label"].notna()]
    in_split = labelled["model_id"].isin(side)
    known = labelled["gene_b"].isin(genes) & (
        (labelled["design"] == "anchor") | labelled["gene_a"].isin(genes)
    )
    rows = labelled[in_split & known].assign(
        split=lambda r: r["model_id"].map(side), label=lambda r: r["label"].astype(int)
    )
    dropped = {
        "rows_line_not_in_split": int((~in_split).sum()),
        "rows_gene_without_score": int((in_split & ~known).sum()),
    }
    return rows.reset_index(drop=True), dropped


def training_rate(training: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """The pair's hit rate over the same study's training lines; NaN for a pair never
    labelled there."""
    keys = ["study_id", "gene_a", "gene_b"]
    rate = training.groupby(keys)["label"].mean()
    return rate.reindex(pd.MultiIndex.from_frame(rows[keys])).to_numpy()


def pair_identity(training: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """The pair's hit rate over the same study's training lines; a pair never
    labelled there scores the study's training hit rate, so it ties."""
    fill = training.groupby("study_id")["label"].mean()
    scored = training_rate(training, rows)
    return np.where(np.isnan(scored), rows["study_id"].map(fill).to_numpy(), scored)


def training_calls(training: pd.DataFrame, rows: pd.DataFrame) -> dict[str, np.ndarray]:
    """The seen pairs of ``rows`` (SUBSETS keys) by the calls of the same study's
    training lines: any, never SL, both ways, always SL."""
    rate = training_rate(training, rows)
    return {
        "seen": ~np.isnan(rate),
        "seen_never": rate == 0,
        "seen_mixed": (rate > 0) & (rate < 1),
        "seen_always": rate == 1,
    }


def strata(training: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """The stratum of each row (STRATA keys; ``unseen_gene`` is not reported). Gene A
    of an anchor list is one gene or drug for the whole list, so only gene B counts."""
    rate = training_rate(training, rows)
    genes = set(training["gene_a"]) | set(training["gene_b"])
    seen_genes = rows["gene_b"].isin(genes) & (
        (rows["design"] == "anchor") | rows["gene_a"].isin(genes)
    )
    agree = (rate >= 0.5) == rows["label"].to_numpy().astype(bool)
    return np.select(
        [~np.isnan(rate) & agree, ~np.isnan(rate), seen_genes.to_numpy()],
        ["seen_agree", "seen_flip", "new_pair"],
        "unseen_gene",
    )


def label_agreement(rows: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """The stage-two ceiling, from the benchmark's own rows (every side): how often
    two labels of one pair agree, within a line across lists (``same_line``: another
    study or screen of the line) and within a study across lines (``same_study``).
    ``agreement`` is over all label pairs, ``positive_agreement`` the chance that a
    second label is SL when the first is."""

    def pairs(frame: pd.DataFrame, key: str) -> dict[str, float | int | None]:
        counts = frame.groupby([key, "gene_a", "gene_b"])["label"].agg(["size", "sum"])
        counts = counts[counts["size"] >= 2]
        n, k = counts["size"].to_numpy(float), counts["sum"].to_numpy(float)
        both, total = k * (k - 1) + (n - k) * (n - k - 1), n * (n - 1)
        return {
            "pairs": len(counts),
            "agreement": float(both.sum() / total.sum()) if len(counts) else None,
            "positive_agreement": (
                float((k * (k - 1)).sum() / (k * (n - 1)).sum()) if k.sum() else None
            ),
        }

    # one label per line and study, so ``same_study`` compares lines only
    per_line = rows.drop_duplicates(["study_id", "model_id", "gene_a", "gene_b"])
    return {
        "same_line": pairs(rows, "model_id"),
        "same_study": pairs(per_line, "study_id"),
    }


def pair_sum(rows: pd.DataFrame, value: Callable[[str], np.ndarray]) -> np.ndarray:
    """value("gene_a") + value("gene_b"). An anchor list's gene A is one gene or drug
    for the whole list, so its term is 0: the list's ranking is unchanged."""
    # a copy: pandas may return a read-only array
    a = np.array(value("gene_a"), dtype=np.float64)
    a[(rows["design"] == "anchor").to_numpy()] = 0.0
    return a + value("gene_b")


def line_value(effects: pd.DataFrame, rows: pd.DataFrame, gene: str) -> np.ndarray:
    """effects[row's line, row's ``gene``]; NaN where either is missing."""
    lines = effects.index.get_indexer(rows["model_id"])
    column = effects.columns.get_indexer(rows[gene])
    ok = (lines >= 0) & (column >= 0)
    out = np.full(len(rows), np.nan)
    out[ok] = effects.to_numpy(dtype=np.float64)[lines[ok], column[ok]]
    return out


def line_values(effects: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """effects[line, gene_a] + effects[line, gene_b] (pair_sum); NaN where a needed
    value is missing."""
    return pair_sum(rows, lambda gene: line_value(effects, rows, gene))


def no_dependency_alone(effects: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Per row: the measured GeneEffect of gene B, and of gene A for a pair, is at or
    above ``DEPENDENCY``; False where a needed value is missing."""
    with np.errstate(invalid="ignore"):
        b = line_value(effects, rows, "gene_b") >= DEPENDENCY
        a = line_value(effects, rows, "gene_a") >= DEPENDENCY
    return b & (a | (rows["design"] == "anchor").to_numpy())


def positive_ranks(label: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, ...]:
    """Per known positive of one list (finite scores only): its top-10% credit, the
    expected share of its tie block that falls in the top ``TOP`` of the list (a
    random ranking gives ``TOP``); its share of the list's NDCG in those top places,
    the mean of 1 / log2(place + 1) over the places of its tie block (the last top
    place counts in part, as in the credit) over the sum that a perfect ranking gives
    the list's positives, so the shares of a perfect ranking sum to 1; and its
    percentile among the list's negatives (ties count half), NaN when the list has no
    negative."""
    keep = np.isfinite(score)
    label, score = label[keep].astype(bool), score[keep]
    ranked = np.sort(score)
    positive = score[label]
    above = len(score) - np.searchsorted(ranked, positive, side="right")
    ties = np.searchsorted(ranked, positive, side="right") - np.searchsorted(
        ranked, positive, side="left"
    )
    credit = np.clip(TOP * len(score) - above, 0, ties) / ties
    places = np.arange(len(score))
    discount = np.clip(TOP * len(score) - places, 0, 1) / np.log2(places + 2)
    total = np.concatenate([[0.0], np.cumsum(discount)])
    gain = (total[above + ties] - total[above]) / ties / total[len(positive)]
    negative = np.sort(score[~label])
    if not len(negative):
        return credit, gain, np.full(len(positive), np.nan)
    below = np.searchsorted(negative, positive, side="left")
    tied = np.searchsorted(negative, positive, side="right") - below
    return credit, gain, (below + 0.5 * tied) / len(negative)


def ranking_metrics(label: np.ndarray, score: np.ndarray, k: int) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    from src.eval.metrics import average_precision

    keep = np.isfinite(score)
    label, score = label[keep].astype(int), score[keep]
    positives = int(label.sum())
    out: dict[str, Any] = {"pairs": int(len(label)), "positives": positives}
    if not 0 < positives < len(label):
        return out
    rate = positives / len(label)
    auprc = average_precision(label, score)
    top = label[np.argsort(-score, kind="stable")[:k]]
    return out | {
        "positive_rate": rate,
        "auprc": auprc,
        "auprc_lift": auprc / rate,
        "auroc": float(roc_auc_score(label, score)),
        "precision_at_k": float(top.mean()),
        "recall_at_k": float(top.sum() / positives),
    }


def list_records(scores: pd.DataFrame, k: int) -> pd.DataFrame:
    """Per held-out list and scorer: the known positives' summed top-10% credit and
    percentile, the list's NDCG in the top 10%, and the ranking metrics (AUPRC and
    the positive rate)."""
    records = []
    for keys, group in scores.groupby([*LIST_KEYS, "scorer"], sort=True):
        label, score = group["label"].to_numpy(), group["score"].to_numpy()
        credit, gain, percentile = positive_ranks(label, score)
        defined = percentile[np.isfinite(percentile)]
        records.append(
            dict(zip([*LIST_KEYS, "scorer"], keys))
            | ranking_metrics(label, score, k)
            | {"top_credit": float(credit.sum()), "ranked_positives": len(credit),
               "top_places": TOP * int(np.isfinite(score).sum()),
               "ndcg": float(gain.sum()),
               "percentile_sum": float(defined.sum()), "percentiles": len(defined)}
        )  # fmt: skip
    return pd.DataFrame(records)


def line_records(lists: pd.DataFrame) -> pd.DataFrame:
    """Per split, scorer and line: each headline screen's (genetic, both classes
    ranked) recall and NDCG in the top 10%, AUROC (mean percentile of its
    positives) and normalized AUPRC, averaged over a study's
    screens, then over the line's studies, so neither a large screen nor a study with
    many screens dominates."""
    keys = ["split", "scorer", "model_id"]
    columns = [*keys, "positives", "studies", "screens", *METRICS, MEAN_OF_FOUR]
    two_class = (lists["ranked_positives"] > 0) & (lists["percentiles"] > 0)
    if not (two_class & (lists["condition"] == HEADLINE)).any():
        return pd.DataFrame(columns=columns)  # e.g. a stratum with one class per screen
    screens = lists[two_class & (lists["condition"] == HEADLINE)].assign(
        # a screen with more positives than top places is scored on its top places,
        # so a perfect ranking gives 1 in every screen
        recall_top10=lambda x: (
            x["top_credit"] / np.minimum(x["ranked_positives"], x["top_places"])
        ),
        ndcg_top10=lambda x: x["ndcg"],
        auroc=lambda x: x["percentile_sum"] / x["percentiles"],
        auprc_corrected=lambda x: (
            (x["auprc"] - x["positive_rate"]) / (1 - x["positive_rate"])
        ),
    )
    studies = screens.groupby([*keys, "study_id"]).agg(
        **{m: (m, "mean") for m in METRICS},
        positives=("ranked_positives", "sum"),
        screens=("list_id", "size"),
    )
    lines = studies.groupby(keys).agg(
        **{m: (m, "mean") for m in METRICS},
        positives=("positives", "sum"),
        screens=("screens", "sum"),
        studies=("screens", "size"),
    )
    # skipna=False: a line without one of the four has no mean of the other three
    lines[MEAN_OF_FOUR] = lines[METRICS].mean(axis=1, skipna=False)
    return lines.reset_index()[columns]


def with_scorer_means(
    lines: pd.DataFrame, means: Mapping[str, Sequence[str]]
) -> pd.DataFrame:
    """``lines`` (line_records) and, for each derived scorer of ``means``, each line's
    mean of its scorers' METRICS and of their mean; positives, studies and screens of
    the first listed scorer. A line that one of the scorers lacks has no derived
    row."""
    keys = ["split", "model_id"]
    derived = []
    for name, members in means.items():
        chosen = lines[lines["scorer"].isin(members)]
        values = chosen.groupby(keys).agg(
            **{m: (m, "mean") for m in (*METRICS, MEAN_OF_FOUR)},
            scorers=("scorer", "nunique"),
        )
        values = values[values["scorers"] == len(set(members))].drop(columns="scorers")
        first = lines[lines["scorer"] == members[0]].set_index(keys)
        counts = first[["positives", "studies", "screens"]]
        derived.append(
            counts.join(values, how="inner").reset_index().assign(scorer=name)
        )
    return pd.concat([lines, *derived], ignore_index=True)[list(lines.columns)]


def cross_line_ordering(
    frame: pd.DataFrame, score: np.ndarray, reps: int, seed: int
) -> dict[str, dict[str, Any]]:
    """Per split: the share of (line that called the pair SL, line that did not)
    examples of one study, design and gene pair in which ``score`` is higher in the
    first line (a tie counts one half), mean over studies, with a 95% interval from
    resampling each study's gene pairs. Rows: the headline screens with a finite
    score; a line's value for a pair is its mean score over the study's screens, and
    a line with both calls for the pair in the study is dropped. A score that is the
    same in every line gives 0.5. A split without an example has no key."""
    pair_keys = ["split", "study_id", "design", "gene_a", "gene_b"]
    keep = (frame["condition"] == HEADLINE).to_numpy() & np.isfinite(score)
    rows = frame.loc[keep, [*pair_keys, "model_id", "label"]].assign(score=score[keep])

    def both_calls(table: pd.DataFrame) -> pd.DataFrame:
        calls = table.groupby(pair_keys, sort=False)["label"]
        return table[(calls.transform("min") == 0) & (calls.transform("max") == 1)]

    cells = (
        both_calls(rows)
        .groupby([*pair_keys, "model_id"], sort=False)
        .agg(low=("label", "min"), high=("label", "max"), least=("score", "min"),
             most=("score", "max"), score=("score", "mean"))
    )  # fmt: skip
    cells = cells[cells["low"] == cells["high"]].reset_index()
    # equal scores keep their value: their mean can move in the last bit and break a tie
    cells["score"] = cells["least"].where(
        cells["least"] == cells["most"], cells["score"]
    )
    cells = both_calls(cells.rename(columns={"low": "label"}))
    # Mann-Whitney: the positives' rank sum (ties at their mean rank) minus its least
    # value counts the (positive, negative) examples ordered right, ties as one half
    positive = cells["label"].to_numpy(dtype=np.float64)
    rank = cells.groupby(pair_keys, sort=False)["score"].rank().to_numpy()
    groups = (
        cells[pair_keys]
        .assign(positives=positive, lines=1, rank_sum=rank * positive)
        .groupby(pair_keys)
        .sum()
    )
    n = groups["positives"]
    groups["wins"] = groups["rank_sum"] - n * (n + 1) / 2
    groups["examples"] = n * (groups["lines"] - n)
    rng = np.random.default_rng(seed)
    out = {}
    for split, side in groups.groupby(level="split"):
        by_study, draws = {}, []
        for study, pairs in side.groupby(level="study_id"):
            wins, examples = pairs["wins"].to_numpy(), pairs["examples"].to_numpy()
            by_study[study] = {
                "value": float(wins.sum() / examples.sum()),
                "examples": int(examples.sum()),
                "pairs": len(pairs),
            }
            picks = (rng.integers(len(wins), size=len(wins)) for _ in range(reps))
            draws.append([wins[i].sum() / examples[i].sum() for i in picks])
        low, high = np.quantile(np.mean(draws, axis=0), [0.025, 0.975])
        out[split] = {
            "value": float(np.mean([s["value"] for s in by_study.values()])),
            "interval": [float(low), float(high)],
            "examples": sum(s["examples"] for s in by_study.values()),
            "pairs": len(side),
            "studies": len(by_study),
            "by_study": by_study,
        }
    return out


def screen_counts(lists: pd.DataFrame) -> list[dict[str, Any]]:
    """Per split and condition: screens, those with both classes, and positives."""
    one = lists[lists["scorer"] == "pair_identity"]
    one = one.assign(two_class=(one["ranked_positives"] > 0) & (one["percentiles"] > 0))
    counts = one.groupby(["split", "condition"]).agg(
        screens=("list_id", "size"),
        two_class=("two_class", "sum"),
        positives=("ranked_positives", "sum"),
    )
    return [
        {k: (v if isinstance(v, str) else int(v)) for k, v in row.items()}
        for row in counts.reset_index().to_dict("records")
    ]


def summary(
    lines: pd.DataFrame, groups: Mapping[str, set[str]], reps: int, seed: int
) -> list[dict[str, Any]]:
    """Per split, group of lines and scorer: the mean over lines of recall in the
    top 10%, the mean per-line difference from pair identity with a 95% interval
    from resampling lines, and the mean of each other metric of METRICS and of the
    lines' mean of the four; each with its line count and positive count."""
    out = []
    for split in ("val", "test", "train"):
        side = lines[lines["split"] == split]
        control = side[side["scorer"] == "pair_identity"].set_index("model_id")
        for name, members in groups.items():
            chosen = side[side["model_id"].isin(members)]
            for scorer, rows in chosen.groupby("scorer"):
                rows = rows.set_index("model_id")
                gap = (rows["recall_top10"] - control["recall_top10"]).dropna()
                values = gap.to_numpy()
                low, high = line_mean_interval(values, repeats=reps, seed=seed)
                out.append(
                    {"split": split, "group": name, "scorer": scorer,
                     "lines": len(rows), "positives": int(rows["positives"].sum()),
                     **{m: float(rows[m].mean()) for m in (*METRICS, MEAN_OF_FOUR)},
                     "minus_pair_identity": (
                         float(values.mean()) if len(values) else None),
                     "interval": [float(low), float(high)]}
                )  # fmt: skip
    return out


def paired_differences(
    lines: pd.DataFrame,
    pairs: Sequence[Sequence[str]],
    groups: Mapping[str, set[str]],
    reps: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Per split, metric of PAIRED, group of lines and (scorer, control) pair: the
    mean per-line difference with a 95% interval from resampling lines."""
    out = []
    for split, metric in ((s, m) for s in ("val", "test") for m in PAIRED):
        wide = lines[lines["split"] == split].pivot(
            index="model_id", columns="scorer", values=metric
        )
        for name, members in groups.items():
            chosen = wide[wide.index.isin(members)]
            for scorer, control in pairs:
                if scorer not in chosen or control not in chosen:
                    continue
                values = (chosen[scorer] - chosen[control]).dropna().to_numpy()
                low, high = line_mean_interval(values, repeats=reps, seed=seed)
                out.append(
                    {"split": split, "metric": metric, "group": name,
                     "scorer": scorer, "control": control, "lines": len(values),
                     "difference": float(values.mean()) if len(values) else None,
                     "interval": [float(low), float(high)]}
                )  # fmt: skip
    return out


def sl_metrics(
    rows: pd.DataFrame,
    score: np.ndarray,
    top_k: int,
    with_geneeffect: Sequence[str] | None = None,
) -> dict[str, Any]:
    """The benchmark's metrics of ``score``: per split, the mean over lines of each
    line's normalized AUPRC, AUROC, and recall and NDCG in the top 10%. With
    ``with_geneeffect`` (the lines with measured GeneEffect), also the second test
    set, ``test_without_geneeffect``: the test lines outside it."""
    frame = rows[[*LIST_KEYS, "label"]].assign(scorer="model", score=score)
    lines = line_records(list_records(frame, top_k))

    def mean(group: pd.DataFrame) -> dict[str, Any]:
        return {"lines": len(group)} | {m: float(group[m].mean()) for m in METRICS}

    out = {split: mean(group) for split, group in lines.groupby("split")}
    if with_geneeffect is not None:
        second = (lines["split"] == "test") & ~lines["model_id"].isin(with_geneeffect)
        out["test_without_geneeffect"] = mean(lines[second])
    return out


def line_groups(split_table: pd.DataFrame, non_cancer: set[str]) -> dict[str, set[str]]:
    """The report's groups of lines: all, each GeneEffect group, cancer and
    non-cancer."""
    lines = set(split_table["model_id"])
    by = split_table.groupby("group")["model_id"].agg(set)
    return {
        "all": lines,
        "with_geneeffect": by.get("with_geneeffect", set()),
        "without_geneeffect": by.get("without_geneeffect", set()),
        "cancer": lines - non_cancer,
        "non_cancer": lines & non_cancer,
    }


def run(config: Mapping[str, Any], run_id: str) -> Path:
    run_dir = Path(config["output_root"]) / config["task"] / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    bind(run_dir, config)
    split = load_geneeffect_split(Path(config["split"]))
    effects = read_gene_effect(Path(config["gene_effect"]))
    training_lines = [m for m in split.supervised_train if m in effects.index]
    for model_id in training_lines:
        assert_fit_eligible(model_id, split)
    mean = effects.loc[training_lines].mean()
    stage_one = config["stage_one"]
    predicted = None if stage_one is None else pd.read_parquet(stage_one)
    genes = set(effects.columns)
    if predicted is not None:
        genes &= set(predicted.columns)
    labels = pd.read_parquet(config["labels"])
    bulk = []
    if config["bulk_training_lines"]:
        from src.experiments.sl.gene_in_line import bulk_only_lines

        labelled = set(labels.loc[labels["label"].notna(), "model_id"])
        bulk = bulk_only_lines(Path(config["split"]), split, labelled)
    rows, dropped = benchmark_rows(labels, split, genes, bulk)
    training = rows[rows["split"] == "train"].reset_index(drop=True)
    held = rows[rows["split"].isin(["val", "test"])].reset_index(drop=True)
    tables = {n: pd.read_parquet(p) for n, p in config["extra_scores"].items()}

    def scorers_for(frame: pd.DataFrame, strict: bool) -> tuple[dict, dict, Any]:
        """Each scorer's score of each row of ``frame``. Scores made outside this
        module (hpc/kg4sl, hpc/cilantro, sl-conditional, ...): one per (gene_a,
        gene_b), with model_id and design when the table has them; a NaN score leaves
        the row unranked by that scorer; an optional ``covered`` column marks the rows
        the model really scores. A held row a table lacks raises (``strict``); a
        training row it lacks leaves that scorer out of the training lines."""
        scorers = {
            "pair_identity": pair_identity(training, frame),
            "pan_essentiality": -pair_sum(
                frame,
                lambda gene: mean.reindex(frame[gene]).to_numpy(dtype=np.float64),
            ),
            "measured_geneeffect": -line_values(effects, frame),
            "labels": frame["label"].to_numpy(dtype=np.float64),
            "random": np.random.default_rng(int(config["seed"])).random(len(frame)),
        }
        if predicted is not None:
            scorers["stage_one"] = -line_values(predicted, frame)
        covered, partner = {}, None
        for name, table in tables.items():
            keys = [k for k in ("model_id", "design", "gene_a", "gene_b") if k in table]
            index = pd.MultiIndex.from_frame(frame[keys])
            missing = int((~index.isin(pd.MultiIndex.from_frame(table[keys]))).sum())
            if missing and strict:
                path = config["extra_scores"][name]
                raise ValueError(f"{path} has no row for {missing} held rows")
            if missing:
                continue
            values = table.set_index(keys).reindex(index)
            scorers[name] = values["score"].to_numpy(dtype=np.float64)
            if "covered" in values and not values["covered"].all():
                covered[name] = values["covered"].to_numpy(dtype=bool)
            if "partner" in values:
                flag = values["partner"].to_numpy(dtype=bool)
                if partner is not None and not np.array_equal(partner, flag):
                    raise ValueError(f"{name} disagrees on the partner pairs")
                partner = flag
        return scorers, covered, partner

    def long(
        frame: pd.DataFrame, scorers: Mapping[str, np.ndarray]
    ) -> tuple[pd.DataFrame, int]:
        """One row per (row, scorer); the measured control only on lines with
        GeneEffect."""
        scores = pd.concat(
            [
                frame.assign(scorer=name, score=values)
                for name, values in scorers.items()
            ],
            ignore_index=True,
        )
        without = (scores["scorer"] == "measured_geneeffect") & ~scores[
            "model_id"
        ].isin(effects.index)
        return scores[~without].reset_index(drop=True), int(without.sum())

    scorers, covered, partner = scorers_for(held, strict=True)
    held["stratum"] = strata(training, held)
    # every row set reported: all rows, each stratum, each subset
    masks = {"all": np.ones(len(held), dtype=bool)}
    masks |= {k: (held["stratum"] == k).to_numpy() for k in STRATA if k != "all"}
    masks |= training_calls(training, held)
    if partner is not None:
        masks["partner"] = partner
    masks["no_dependency_alone"] = no_dependency_alone(effects, held)
    base = held[[*LIST_KEYS, "gene_a", "gene_b", "label", "stratum"]].assign(
        row=np.arange(len(held))
    )
    scores, without = long(base, scorers)
    split_table = pd.read_csv(Path(config["split"]).with_suffix(".csv"), dtype=str)
    groups = line_groups(split_table, non_cancer_lines(Path(config["model"])))
    by_stratum, results, differences = [], [], []
    reps, seed = int(config["bootstrap"]), int(config["seed"])
    means = config["scorer_means"]
    train_scorers = scorers_for(training, strict=False)[0]
    # held-out lines on each side, and the training lines in sample
    ordering = {
        name: cross_line_ordering(held, scorers[name], reps, seed)
        | (
            cross_line_ordering(training, train_scorers[name], reps, seed)
            if name in train_scorers
            else {}
        )
        for name in config["cross_line_ordering"]
    }
    for stratum, mask in masks.items():
        chosen = scores[mask[scores["row"].to_numpy()]]
        if chosen.empty:
            continue
        stratum_lists = list_records(chosen, int(config["top_k"]))
        stratum_lines = with_scorer_means(line_records(stratum_lists), means).assign(
            stratum=stratum
        )
        results += [
            row | {"stratum": stratum}
            for row in summary(stratum_lines, groups, reps, seed)
        ]
        differences += [
            row | {"stratum": stratum}
            for row in paired_differences(
                stratum_lines, config["paired_differences"], groups, reps, seed
            )
        ]
        if not stratum_lines.empty:
            by_stratum.append(stratum_lines)
        if stratum == "all":
            lists = stratum_lists
    # the training lines, in sample for every fitted scorer: all pairs only
    train_scores, _ = long(
        training[[*LIST_KEYS, "gene_a", "gene_b", "label"]], train_scorers
    )
    train_lists = list_records(train_scores, int(config["top_k"]))
    train_lines = with_scorer_means(line_records(train_lists), means).assign(
        stratum="all"
    )
    results += [
        row | {"stratum": "all"} for row in summary(train_lines, groups, reps, seed)
    ]
    lists = pd.concat([lists, train_lists], ignore_index=True)
    lines = pd.concat([*by_stratum, train_lines], ignore_index=True)
    # each partial scorer beside the training SL fraction on the rows it covers
    on_covered = {}
    for name, mask in covered.items():
        chosen = scores[
            scores["row"].isin(np.flatnonzero(mask))
            & scores["scorer"].isin([name, *COVERED_WITH])
        ]
        covered_lines = line_records(list_records(chosen, int(config["top_k"])))
        on_covered[name] = {
            "rows": int(mask.sum()),
            "share": float(mask.mean()),
            "summary": summary(
                covered_lines,
                {"all": groups["all"]},
                int(config["bootstrap"]),
                int(config["seed"]),
            ),
        }
    lines["group"] = lines["model_id"].map(split_table.set_index("model_id")["group"])
    metrics = {
        "run_id": run_id,
        "rows": {"training": len(training), "held": len(held), **dropped,
                 "measured_rows_without_geneeffect": without},
        "screens": screen_counts(lists),
        "strata": {k: int(v) for k, v in held["stratum"].value_counts().items()},
        "subsets": {k: {"rows": int(masks[k].sum()), "share": float(masks[k].mean())}
                    for k in SUBSETS if k in masks},
        "summary": results,
        "paired_differences": differences,
        "covered": on_covered,
        "label_agreement": label_agreement(rows),
        "cross_line_ordering": ordering,
    }  # fmt: skip
    write_parquet(run_dir / "scores.parquet", scores.drop(columns="row"))
    lists.to_csv(run_dir / "lists.csv", index=False)
    lines.to_csv(run_dir / "lines.csv", index=False)
    pd.DataFrame(results).drop(columns=["interval", "minus_pair_identity"]).to_csv(
        run_dir / "summary.csv", index=False
    )
    write_json(run_dir / "metrics.json", metrics)
    write_text(run_dir / "results.md", results_markdown(metrics))
    return run_dir


def results_markdown(metrics: Mapping[str, Any]) -> str:
    """Table 1, recall in the top 10% per scorer on training (in sample), validation
    and test (all lines);
    Table 2, the difference from pair identity; Table 3, each stratum and subset;
    Table 4, each partial scorer on the rows it covers; Table 5, the paired
    differences named in the config; Table 6, the cross-line ordering of the scorers
    named in the config; Table 7, the ranking metrics on the two test sets (every
    test line; the test lines without measured GeneEffect); Table 8, the ranking
    metrics on the validation lines and their mean. The other line
    groups and each screen are in metrics.json, lines.csv and lists.csv."""
    rows = {
        (r["split"], r["scorer"]): r
        for r in metrics["summary"]
        if r["group"] == "all" and r["stratum"] == "all"
    }
    strata = {
        (r["stratum"], r["split"], r["scorer"]): r["recall_top10"]
        for r in metrics["summary"]
        if r["group"] == "all"
    }
    scorers = [s for s in NAMES if (("test", s) in rows)]
    sets = {k: v for k, v in (STRATA | SUBSETS).items()
            if k != "all" and any(key[0] == k for key in strata)}  # fmt: skip
    best = {
        split: max(
            rows[(split, s)]["recall_top10"]
            for s in scorers
            if (split, s) in rows and s not in NOT_MODELS
        )
        for split in ("val", "test")
    }

    def cell(split: str, scorer: str) -> str:
        row = rows.get((split, scorer))
        if row is None:
            return "—"
        text = f"{row['recall_top10']:.3f}"
        return f"**{text}**" if row["recall_top10"] == best.get(split) else text

    def gap(split: str, scorer: str) -> str:
        row = rows.get((split, scorer))
        if row is None or row["minus_pair_identity"] is None:
            return "—"
        low, high = row["interval"]
        return f"{row['minus_pair_identity']:+.3f} [{low:+.3f}, {high:+.3f}]"

    n = {split: rows[(split, "random")]["lines"] for split in SIDES}
    lines = [
        f"# SL benchmark baselines: {metrics['run_id']}",
        "",
        "**Table 1.** Recall in the top 10% on the multi-study SL benchmark, mean over "
        "lines (each line: the mean over its studies of the mean over their genetic "
        "screens with both classes). Higher is better; a random ranking gives 0.10. "
        "Best in bold on validation and test. The training lines are in sample: the "
        "training SL fraction reads their own labels and every fitted model was "
        "fitted on them; — : the model has no score for every training row.",
        "",
        f"| Model | Training ({n['train']} lines) | Validation ({n['val']} lines) "
        f"| Test ({n['test']} lines) |",
        "| --- | ---: | ---: | ---: |",
        *(f"| {NAMES[s]} | {cell('train', s)} | {cell('val', s)} | {cell('test', s)} |"
          for s in scorers),
        "",
        "**Table 2.** Difference from pair identity in recall in the top 10%, mean "
        "over lines, with a 95% bootstrap interval over lines. Higher is better.",
        "",
        "| Model − pair identity | Validation | Test |",
        "| --- | ---: | ---: |",
        *(f"| {NAMES[s]} | {gap('val', s)} | {gap('test', s)} |"
          for s in scorers if s not in {"pair_identity", "labels", "random"}),
        "",
        "**Table 3.** Recall in the top 10% for each stratum and subset of held-out "
        "pairs, ranked inside it in each screen, mean over lines (validation / "
        "test). Higher is better. Held-out rows per subset: "
        + "; ".join(f"{SUBSETS[k].lower()} {v['rows']:,} ({v['share']:.1%})"
                    for k, v in metrics["subsets"].items()) + ".",
        "",
        "| Model | " + " | ".join(sets[k] for k in sets) + " |",
        "| --- |" + " ---: |" * len(sets),
        *("| " + NAMES[s] + " | " + " | ".join(
            " / ".join(
                f"{strata[(k, split, s)]:.3f}" if (k, split, s) in strata else "—"
                for split in ("val", "test"))
            for k in sets) + " |"
          for s in scorers),
        "",
        *covered_table(metrics["covered"]),
        *paired_table(metrics["paired_differences"]),
        *ordering_table(metrics["cross_line_ordering"]),
        *metrics_table(metrics["summary"], scorers),
        *validation_table(metrics["summary"], scorers),
        *agreement_lines(metrics["label_agreement"]),
        "Every metric of each row set and line group is in `summary.csv`; each "
        "line in `lines.csv`; each screen, the non-genetic ones included, in "
        "`lists.csv`.",
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


def agreement_lines(agreement: Mapping[str, Any]) -> list[str]:
    """The stage-two ceiling (``label_agreement``) as one sentence."""

    def text(entry: Mapping[str, Any]) -> str:
        if not entry["pairs"]:
            return "no pair labelled twice"
        positive = entry["positive_agreement"]
        return (
            f"{entry['pairs']:,} pairs, agreement {entry['agreement']:.3f}, SL given "
            "SL " + ("—" if positive is None else f"{positive:.3f}")
        )

    return [
        "Label agreement (the stage-two ceiling), within a line across lists: "
        f"{text(agreement['same_line'])}; within a study across lines: "
        f"{text(agreement['same_study'])}.",
        "",
    ]


def paired_table(differences: Sequence[Mapping[str, Any]]) -> list[str]:
    """Table 5: each named (scorer, control) pair's per-line difference in each
    metric of PAIRED, on all rows and on each stratum and subset (all lines)."""
    rows = {
        (r["scorer"], r["control"], r["stratum"], r["metric"], r["split"]): r
        for r in differences
        if r["group"] == "all"
    }
    if not rows:
        return []
    names = {"all": "All pairs"} | STRATA | SUBSETS

    def cell(key: tuple[str, ...]) -> str:
        row = rows.get(key)
        if row is None or row["difference"] is None:
            return "—"
        low, high = row["interval"]
        return f"{row['difference']:+.3f} [{low:+.3f}, {high:+.3f}] ({row['lines']})"

    keys = list(dict.fromkeys(k[:3] for k in rows))
    return [
        "**Table 5.** Paired difference (model minus control) in the mean of the four "
        "ranking metrics of Table 7 (each line's plain mean of them), in the "
        "normalized AUPRC and in recall in the top 10%; mean over lines, with a 95% "
        "bootstrap interval over lines and the line count. Higher is better. The "
        "validation mean of the four metrics compares arms (SL protocol §3).",
        "",
        "| Model − control | Pairs | "
        + " | ".join(f"{title}, {side}" for title in PAIRED.values()
                     for side in ("validation", "test")) + " |",
        "| --- | --- |" + " ---: |" * (2 * len(PAIRED)),
        *(f"| {NAMES[a]} − {NAMES[b]} | {names[k]} | "
          + " | ".join(cell((a, b, k, m, s)) for m in PAIRED for s in ("val", "test"))
          + " |" for a, b, k in keys),
        "",
    ]  # fmt: skip


def ordering_table(ordering: Mapping[str, Any]) -> list[str]:
    """Table 6: each named scorer's cross-line ordering on each side."""
    if not ordering:
        return []

    def cell(entry: Mapping[str, Any] | None) -> str:
        if entry is None:
            return "—"
        low, high = entry["interval"]
        return (
            f"{entry['value']:.3f} [{low:.3f}, {high:.3f}] "
            f"({entry['examples']:,}, {entry['studies']})"
        )

    return [
        "**Table 6.** Cross-line ordering. Share of (line that called the pair SL, "
        "line that did not) pairs of one study and gene pair that the score orders "
        "correctly, mean over studies; 0.5 for a score that is the same in every "
        "line; training lines are in sample. A 95% bootstrap interval over gene "
        "pairs, then (examples, studies).",
        "",
        "| Model | Training | Validation | Test |",
        "| --- | ---: | ---: | ---: |",
        *(f"| {NAMES[name]} | "
          + " | ".join(cell(sides.get(s)) for s in ("train", "val", "test")) + " |"
          for name, sides in ordering.items()),
        "",
    ]  # fmt: skip


def metrics_table(
    summary: Sequence[Mapping[str, Any]], scorers: Sequence[str]
) -> list[str]:
    """Table 7: the ranking metrics of each scorer on the two test sets, every test
    line and the test lines without measured GeneEffect."""
    rows = {
        (r["group"], r["scorer"]): r
        for r in summary
        if r["split"] == "test" and r["stratum"] == "all"
    }
    sets = ("all", "without_geneeffect")
    count = {g: rows[(g, "random")]["lines"] if (g, "random") in rows else 0
             for g in sets}  # fmt: skip

    def cells(group: str, scorer: str) -> str:
        row = rows.get((group, scorer))
        return " | ".join("—" if row is None else f"{row[m]:.3f}" for m in METRICS)

    return [
        "**Table 7.** The two test sets, all pairs: every test line "
        f"({count['all']} lines), then the test lines without measured GeneEffect "
        f"({count['without_geneeffect']} lines, a part of the first set). In each set, "
        "in this order: the normalized AUPRC, (AUPRC − positive rate) / (1 − positive "
        "rate) (a random ranking gives 0, a perfect one 1), AUROC, recall in the top "
        "10% and NDCG in the top 10% (the recall with each top place weighted by "
        "1 / log2(place + 1), so the order inside the top 10% counts; a perfect "
        "ranking gives 1); mean over lines. Higher is better. — : no score in that "
        "set.",
        "",
        "| Model | Normalized AUPRC | AUROC | Recall @ top 10% | NDCG @ top 10% | "
        "Normalized AUPRC, no GeneEffect | AUROC, no GeneEffect | Recall @ top 10%, "
        "no GeneEffect | NDCG @ top 10%, no GeneEffect |",
        "| --- |" + " ---: |" * (2 * len(METRICS)),
        *(f"| {NAMES[s]} | " + " | ".join(cells(g, s) for g in sets) + " |"
          for s in scorers),
        "",
    ]  # fmt: skip


def validation_table(
    summary: Sequence[Mapping[str, Any]], scorers: Sequence[str]
) -> list[str]:
    """Table 8: the ranking metrics of each scorer on the validation lines and their
    mean, which compares arms."""
    rows = {
        r["scorer"]: r
        for r in summary
        if (r["split"], r["group"], r["stratum"]) == ("val", "all", "all")
    }
    if not rows:
        return []
    lines = max(r["lines"] for r in rows.values())
    return [
        f"**Table 8.** The validation lines ({lines} lines), all pairs: the four "
        "ranking metrics of Table 7 and their plain mean, mean over lines. Higher is "
        "better. The mean compares arms (SL protocol §3); the normalized AUPRC chooses "
        "the epoch and the phase inside a run.",
        "",
        "| Model | Normalized AUPRC | AUROC | Recall @ top 10% | NDCG @ top 10% | "
        "Mean of the four |",
        "| --- |" + " ---: |" * (len(METRICS) + 1),
        *(f"| {NAMES[s]} | "
          + " | ".join(f"{rows[s][m]:.3f}" for m in (*METRICS, MEAN_OF_FOUR)) + " |"
          for s in scorers if s in rows),
        "",
    ]  # fmt: skip


def covered_table(covered: Mapping[str, Any]) -> list[str]:
    """Table 4: each scorer that scores only part of the rows, beside the training SL
    fraction and the labels on those rows (recall in the top 10%, AUROC)."""
    if not covered:
        return []

    def cell(summary: list[dict[str, Any]], split: str, scorer: str) -> str:
        row = next(
            (r for r in summary if (r["split"], r["scorer"]) == (split, scorer)), None
        )
        return "—" if row is None else f"{row['recall_top10']:.3f} ({row['auroc']:.2f})"

    columns = [(s, c) for s in ("val", "test") for c in ("model", *COVERED_WITH[:2])]
    head = {"model": "model", "pair_identity": "training SL fraction",
            "labels": "labels"}  # fmt: skip
    split_name = {"val": "Validation", "test": "Test"}
    return [
        "**Table 4.** Recall in the top 10% (AUROC) of each model that scores only "
        "part of the held-out rows, on those rows only, beside the training SL "
        "fraction and the labels (the ceiling) on the same rows; mean over lines. "
        "Higher is better.",
        "",
        "| Model | Rows covered | "
        + " | ".join(f"{split_name[s]}, {head[c]}" for s, c in columns) + " |",
        "| --- | ---: |" + " ---: |" * len(columns),
        *(f"| {NAMES.get(name, name)} | {entry['rows']:,} ({entry['share']:.1%}) | "
          + " | ".join(cell(entry["summary"], s, name if c == "model" else c)
                       for s, c in columns) + " |"
          for name, entry in covered.items()),
        "",
    ]  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    run(load_config(args.config), args.run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
