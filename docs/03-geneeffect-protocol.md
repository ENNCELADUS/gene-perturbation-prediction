# Experiment Protocol: Held-Out-Cell-Line GeneEffect Prediction

Updated 2026-12-03. The protocol of the **active** stage-one GeneEffect track under
[the research blueprint](01-blueprint.md): objective (§1), split (§2), inputs and expression space (§3), evaluation
metrics (§4), rules (§5), the default linear expression model (§6), stage-one inputs (§7), and the stage-one model
(§8). Commands live in the [runbook](../hpc/README.md). The [SL ranking protocol](04-sl-ranking-protocol.md) is the
primary task; stage one is a means, and nothing here is SL evidence.

Retired tracks (the joint STATE backbone, `all`/`revision`/`test` runs, single-cell correction, single-cell statistics
stack, noise diagnosis, and cell-state telemetry) were removed from the codebase at `c15f2c9`; read their historical
protocol text with `git show a2bdeca:docs/03-geneeffect-protocol.md`.

## 1. Objective and prediction unit

For a held-out cell line $c$ and gene $g$, predict the DepMap GeneEffect $y_{g,c}$ from the basal single-cell
transcriptome of $c$ and gene features of $g$. The model predicts the residual over a fixed training gene mean,

$$
\hat y_{g,c}=\mu_{\text{train}}(g)+\hat\delta(g,c),\qquad
\mu_{\text{train}}(g)=\operatorname{mean}_{c\in\mathcal C_{\text{train}}}y_{g,c},
$$

so that the context-blind term is fixed preprocessing and the residual is the quantity under test. The generalization
axis is the cell line, not the gene. No GeneEffect measurement of $c$ enters the deployable feature path. GeneEffect is
a single-gene dependency: it is not an SL label and estimates no genetic interaction.

This is stage one of the blueprint's task
([§3.3](01-blueprint.md#33-task-a--cross-line-geneeffect-prediction-stage-one)); scored on its own benchmark, it does
not substitute for the SL protocol's pair evaluation.

## 2. Benchmark

The [final split](../configs/benchmarks/cell_line_geneeffect_split.json) is the sole membership authority
([data card](data/cell-line-geneeffect-split.md)). It is built from the [226 split](data/cell-line-geneeffect-226.md)
(which fixes the held-out lines) plus the built single-cell and bulk extras.

| Cohort | Members | Labeled | Role |
| --- | ---: | ---: | --- |
| train | 400 | 384 | supervised fitting: single-cell training lines; 16 lines (PC9, HeLa and SL lines) have no 26Q1 GeneEffect row |
| validation | 27 | 27 | once-per-epoch evaluation, checkpoint selection, early stopping |
| test | 28 | 28 | one-shot final evaluation |

The bulk-only lines (708 labelled, 570 unlabelled) join the training side of the linear model through bulk RNA (§6); 7
lines sharing a patient with a held-out line are never read (none has GeneEffect or bulk RNA). No patient's lines are
split across cohorts, and GeneEffect values did not determine membership.

## 3. Inputs and expression space

### 3.1 Basal cells

Use each line's basal cells as raw UMI counts, never CPM: Tx1-3B does not read CPM the way it reads raw counts, and the
shift survives pooling ([measured](../results/exp13_stage0/README.md)). Frozen Tx1-3B encodes each line's basal cells
once and caches them; the same cells in the expression space of §3.3 supply the log-space HVG views.

### 3.2 Dependency labels

Use the pinned DepMap 26Q1 GeneEffect release, joined by ModelID. Fit the gene mean $\mu_{\text{train}}(g)$,
variable-gene set $\mathcal G_{\mathrm{var}}$, selective-gene set $\mathcal G_{\mathrm{sel}}$, and per-gene residual
SD $\sigma_g$ (§4) on the labelled single-cell training lines only, and reuse them unchanged in every later evaluation.
Test values never enter preparation or fitting. Missing labels stay missing.

### 3.3 Expression space

Every expression quantity except Tx1-3B's input uses one log space (following the
[expression-space design](specs/2026-10-02-expression-space-and-all-pipeline-design.md)): normalise each cell's library
to a recorded target total $T$, take $\log(1+\cdot)$, then slice STATE's 2,000 highly variable genes (HVGs):

$$
x^{\text{log}}_{ig}=\log\!\Big(1+\frac{T\,x_{ig}}{L_i}\Big),\qquad L_i=\sum_{g'}x_{ig'}\ \text{over all genes of the cell's source matrix.}
$$

- $T$ is the median library size of the non-targeting cells in the Nadig 2025 Jurkat and HepG2 response sources,
  computed once at preparation, recorded in the prepared manifest as `expression_space`, and never configured.
- Library size is taken over **all** genes of each source matrix, not over the HVG panel.
- Preparation (`src/experiments/prepare.py`) is the only place raw data is read. Each line's raw-UMI cells live at
  `<paths.basal_raw_umi>/<ModelID>.h5ad`; an existing prepared root (`data/geneeffect_joint/v2`) grows by the lines it
  lacks in the recorded space.
- Preparation refuses a source matrix that is already normalised, and loading refuses a prepared root without
  `expression_space`.

## 4. Evaluation

Evaluate every checkpoint with the training-side gene mean $\mu_g$, gene sets, residual scale $\sigma_g$, and
normalisation restored. Let $y_{cg}$ be the observed GeneEffect, $r_{cg}=y_{cg}-\mu_g$ the target residual, and
$\hat r_{cg}$ the predicted residual.

$\sigma_g$ is the population SD of $r_{cg}$ over the labelled training lines, floored at its 10th percentile over genes
(`features.residual_sd_floor_percentile`; a gene with fewer than two labelled training lines takes the floor).

### Per-line residual Spearman ↑ (stage-one selector)

For each evaluated line, the Spearman correlation across the selective genes between the predicted and measured
residuals (in scoring units, centred on $\mu_g$ and divided by $\sigma_g$), averaged over lines with a defined value:

$$
\rho^{\mathrm{L}}_c=\operatorname{Spearman}_{g\in\mathcal G_{\mathrm{sel}}}(r_{cg},\hat r_{cg}),\qquad
\rho^{\mathrm{L}}=\frac{1}{|C_{\mathrm L}|}\sum_{c\in C_{\mathrm L}}\rho^{\mathrm L}_c .
$$

This is `val_line_spearman`, the stage-one checkpoint selector (`src/eval/accuracy.py` `line_spearmans`,
`line_spearman_gain`). Contrasts resample lines in a paired bootstrap over lines defined on both sides.

### Selective-gene Spearman ↑

A gene is **selective** when it has a dependent tail ($y_{cg}<-0.5$) among labelled training lines without being
commonly essential:

$$
\mathcal G_{\mathrm{sel}}=\{\,g:\ n_g\ge5\ \text{and}\ n_g/m_g<0.9\,\},\qquad
\rho^{\mathrm{S}}_g=\operatorname{Spearman}_c(r_{cg},\hat r_{cg}),\qquad
\rho^{\mathrm{S}}_{\mathrm{macro}}=\frac{1}{|G_{\mathrm{S}}|}\sum_{g\in G_{\mathrm{S}}}\rho^{\mathrm{S}}_g,
$$

where $n_g$ is the count of dependent labelled training lines and $m_g$ the count of labelled training lines (4,323
genes on the final split). Undefined correlations are excluded and counted.

### Further metrics and centering rules

| Metric | Definition | Scope |
| --- | --- | --- |
| Selective AUPR lift ↑ | Macro mean over $\mathcal G_{\mathrm{sel}}$ of $\mathrm{AP}_g(\mathbf 1[y_{cg}<-0.5], -\hat y_{cg}) - \pi_g$ (0 for constant predictions) | $\mathcal G_{\mathrm{sel}}$ |
| Within-gene $R^2$ ↑ | $1 - \mathrm{SSE}/\sum r_{cg}^2$ pooled over $\mathcal G_{\mathrm{sel}}$ (0 for the training gene mean) | $\mathcal G_{\mathrm{sel}}$ |
| Residual Pearson / Spearman ↑ | Macro mean across cell lines per variable gene $\mathcal G_{\mathrm{var}}$ | $\mathcal G_{\mathrm{var}}$ |
| SD ratio | Macro mean of $\operatorname{SD}_c(\hat r_{cg}) / \operatorname{SD}_c(r_{cg})$ over $\mathcal G_{\mathrm{var}}$ | $\mathcal G_{\mathrm{var}}$ |
| Absolute Pearson / Spearman, RMSE, MAE | Cross-gene correlation per line and whole-matrix error | All labelled pairs |

**Centering pitfall.** Targets are centred on the fold-fit training mean $\mu_g^{(-c)}$ and predictions on the
fold-independent $\bar\mu_g$; centring a prediction on the fold-fit mean scores Spearman $+1$ by construction. Constant
predictions have undefined residual correlation (reported as missing, never zero-filled).

## 5. Rules

- **Fit on training lines.** Gene means, variable and selective gene sets, residual SD, normalisation, bridge, encoders
  and every fitted preprocessing use the labelled training lines only (`src/data/splits.py:assert_fit_eligible`).
- **Tune on validation.** Hyperparameters, penalties, checkpoints and the choice among settings use validation. Report
  validation and test for every row; one config is one run at seed 0, and `best.pt` is scored on test once.
- **Experiment code reports; people decide.** Code computes and tabulates; it holds no pass, fail, keep or drop rule
  beyond hyperparameter tuning on validation.
- **Query lines supply basal single cells only.** No GeneEffect, perturbation-response or SL measurement of a query line
  is an input. Validation lines' bulk RNA is read only in a labelled oracle row; test lines' bulk RNA is never read.
- **Line authority.** The [final split](../configs/benchmarks/cell_line_geneeffect_split.json)
  ([card](data/cell-line-geneeffect-split.md)) gives every line one role: single-cell training, validation, test,
  bulk-only training side, or excluded. Lines join by DepMap ModelID, never by name at run time, and every line sharing
  a patient with a validation or test line is excluded from every fit.
- **Context claims need context-blind controls.** Residual evaluation against the gene mean, copy baseline, nearest
  line and context ridges decides whether a model learned context; high absolute correlation does not.
- **The stage-one bar is the default linear model.** A stage-one model adds context information when it exceeds the
  default linear model (§6) on validation by a paired line-bootstrap interval above zero; test is reported beside it.
- **Interpretation is checked against known explanations.** Any feature, pathway or cell state offered to explain
  context-specific dependency is reported beside what lineage, own expression, copy number and paralogs explain.
- **Pretraining exposure.** Note Tx1-3B's Tahoe-100M pretraining exposure of held-out lines wherever results are
  compared.
- **Scope.** A GeneEffect result is single-gene dependency evidence; it estimates no genetic interaction and is not an
  SL result.

## 6. Linear model

`hpc/run.sh linear-model CONFIG [--run-id ID]` (`src/experiments/linear_model/linear_model.py`,
`configs/linear_model/default_linear_model.yaml`) runs the closed-form, CPU-only **default linear expression model**.
It is the stage-one bar (§5) and supplies the bridged pseudo-bulk expression space used as the basal mean token $t_0$
by the SL model.

- **Pseudo-bulk and affine bridge** (`src/linear_model/bridge.py`). Preparation sums each line's raw UMI over all basal
  cells, then CPM and `log1p`. The shared space is the bulk genes every validation and test line's source measures. Bulk
  and pseudo-bulk profiles are quantile-normalised to the mean sorted bulk profile of the training side, and one per-gene
  affine map (`affine`, the sole bridge kind; earlier remedies were removed at `a313239`) maps normalised pseudo-bulk
  to normalised bulk, fitted on paired training lines (out-of-fold across five patient-grouped folds for training lines).
  Bulk-only training lines outside the config's dropped haematopoietic lineages join training through bulk RNA
  ([card](data/extra-bulk-lines-26q1.md)).
- **Default linear model.** Ridge regression on expression components (penalty 1) plus data-selected genes (penalty 10)
  in residual-SD units. On the final split (4,323 selective genes) it scores **0.2045 validation / 0.2025 test**
  selective-gene Spearman ([record](../results/final_split_seed0/README.md)); refitted on the 981-line stage-one frame
  (§7–§8) it scores **0.226 validation / 0.227 test** per-line residual Spearman.

## 7. Stage-one inputs

`hpc/run.sh ladder-inputs CONFIG --steps lines,cells,mean,programs,summaries` and `--steps tx1 --shard I/N`
(`src/experiments/stage_one/ladder_inputs.py`, `configs/stage_one/ladder_inputs.yaml`), `hpc/run.sh pie-precompute`,
and `hpc/run.sh gene-sources` write the fixed caches under `data/geneeffect_joint/v2/ladder/`
([card](data/ladder-inputs.md)). Every step skips existing outputs and records settings in `manifest.json` (fail-closed
on mismatch).

- **Frame** (`lines.parquet`, `genes.parquet`): 981 labelled training lines (377 labelled single-cell training lines +
  604 labelled bulk-only lines outside dropped lineages), five patient-grouped folds (seed 0), plus validation and test.
- **Cells** (`cells/<ModelID>.npz`, `src/data/ladder_cells.py`): per-cell `log1p(CP10K)` mean (PIE input), pseudo-bulk
  `log1p(mean CP10K)`, detected fraction, expression SD and depth-expected controls, QC metrics, and S/G2M program
  scores (prepared under `noise/programs/`).
- **Mean channel** (`mean/`): the §6 bridged pseudo-bulk for single-cell lines and bulk RNA for bulk-only lines (never
  reading held-out bulk RNA).
- **Tx1-3B cell embeddings** (`data/tx1_basal_embeddings/v2_all/{real,shuffled}/`): frozen Tx1-3B embeddings of every
  cell of the labelled single-cell lines (and gene-permuted controls), consumed directly by the active SL model.
- **Gene sources** (`gene_sources/`, `src/data/gene_sources.py`): PIE's `gene_text` and `string_space`, ESM C 600M and
  ESM3-open (`src/data/builders/embed_protein_sources.py`), and Gene2vec, aligned case-insensitively to the gene axis.
  (Cellosaurus text is now encoded with `Qwen/Qwen3-Embedding-8B`; see [SL protocol §6](04-sl-ranking-protocol.md#6-normalized-auprc-benchmark-and-text-encoder).)
- **Frozen PIE** (`pie/`, `src/experiments/stage_one/pie_precompute.py`): `PIE_replogle_xdataset` (`best_auprc.ckpt`,
  strict load, `depmap_gene_effect` masked) precomputed deltas (`dH`, `dE` on 512 PCs + full selective panel, `dL`).

## 8. Stage-one model

`hpc/run.sh stage-one CONFIG [--fold K]` (`src/experiments/stage_one/run.py`, `src/model/stage_one.py`,
`src/training/stage_one_trainer.py`) and `hpc/run.sh stage-one-report CONFIG` train and evaluate stage-one readers on
the §7 inputs.

- **Target and loss.** $z = (\text{GeneEffect} - m_g)/\sigma_g$ on the 981 frame lines (`src/data/ladder_reader.py`
  `training_targets`), trained with MSE plus binary cross-entropy on the measured dependency call
  ($\mathbf 1[y_{cg}<-0.5]$, logit $(-0.5 - m_g - \hat\delta_{cg})/\sigma_g$) over selective genes. Validation per-line
  residual Spearman (§4) selects `best.pt`.
- **Arms.** Virtual cell + FiLM (on `dH`, `dL`, `dE`, or `dE_full`), Multi-encoder FiLM, Direct readout (cold/warm PIE
  trunk), Hybrid (`hybrid_dE`), linear-model-input FiLM, and the per-gene residual reader (`GeneReader`:
  $z(g, c) = z_{\text{lin}}(g, c) + u_g \cdot h(c)$ on the 4,344 selective genes,
  [record](../results/stage_one_gene_reader/README.md)). Every arm except `GeneReader` has no per-gene parameters and
  ends in a zero-initialised leaky-ReLU tail (`TAIL_SLOPE = 0.01`).
- **Reference and status.** `hpc/run.sh stage-one-linear-model` (`src/experiments/stage_one/linear_model_reference.py`)
  refits the §6 default linear model on the frame (and writes out-of-fold `predictions_fold<k>.parquet` and 128
  expression components). **No stage-one reader beats this frame-refitted linear model** (per-line residual Spearman
  **0.226 validation / 0.227 test**). Stage-one standalone development is paused in favour of direct SL experiments
  ([SL protocol](04-sl-ranking-protocol.md)).
