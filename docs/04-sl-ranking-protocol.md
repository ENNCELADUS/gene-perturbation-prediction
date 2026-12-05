# Experiment Protocol: Held-Out-Cell-Line SL Ranking

Updated 2026-12-03. The executable protocol for **stage two (context-specific SL ranking in held-out cell lines)** under
[the research blueprint](01-blueprint.md): objective (§1), active metrics and test sets (§2), rules (§3), label
ceilings (§4), the active contextual gene-embedding model (§5), the normalized-AUPRC benchmark and text encoder (§6),
the basal input gate (§7), and the cell-embedding representation comparison (§8). Data card:
[SL benchmark card](data/sl-benchmark.html). Commands: [runbook](../hpc/README.md).

Retired tracks (the unbuilt nine-context split, the first three-screen stage-two run, the modular conditional/buffer
backbone, co-detection inputs, the PIE editor, the ramp-target logistic head, and historical recall-selected run logs
prior to 2026-12-02) were archived; read their code at `git show c15f2c9:<path>` and their full historical protocol
text with `git show a2bdeca:docs/04-sl-ranking-protocol.md`.

## 1. Objective and prediction unit

For each held-out cell line $c$, rank canonical unordered gene pairs $(a, b)$ using its basal single-cell transcriptome
and gene features. Output a positive-is-SL score $s(a, b \mid c) = s(b, a \mid c)$ (for an anchor screen, gene $a$ is
the anchor and $b$ is the candidate partner). No measured GeneEffect or SL label from $c$ may enter the deployable
feature path.

The primary question is whether a model reading a cell line's basal profile produces a context-specific SL ranking that
generalises to **unseen cell lines** beyond pair identity, pan-essentiality, and context-ablated baselines.

## 2. Metrics and test sets

Benchmark: `data/sl_studies/benchmark_v2` ([card](data/sl-benchmark.html)), 77 single-cell lines (44 train / 17
validation / 16 test) plus 36 bulk-RNA training lines (80 training lines with a two-class genetic screen).

- **Four ranking metrics** (computed per screen, averaged over screens, studies, then lines; `src/experiments/sl/benchmark_baselines.py`):
  1. **Normalized AUPRC** (chance-corrected AUPRC): $(\mathrm{AUPRC} - \pi) / (1 - \pi)$, where $\pi$ is the screen's
     positive rate (0 for random, 1 for perfect).
  2. **AUROC**.
  3. **Recall @ top 10%**: share of SL pairs in the top 10% of the screen, divided by $\min(\text{SL pairs}, \text{top 10\%})$
     so a perfect ranking always scores 1.
  4. **NDCG @ top 10%**: top-10% recall with each place weighted by $1/\log_2(\text{place}+1)$, divided by the ideal
     ranking (replaced recall at 10% FPR on 2026-12-02).
- **Arm-comparison score:** `four_metric_mean`, the plain mean of the four metrics per line, compared between arms via
  a 95% paired line bootstrap (`paired_differences`, harness Tables 5 and 8).
- **Two test sets** (reported in `model-status.html` Table 1 and harness Table 7):
  1. **All test lines** (16 lines).
  2. **Test lines without measured GeneEffect** (5 lines: SK-MEL-5, MeWo, HEK-293, MP41, 293T — a subset of the 16).
     Reported, and it decides nothing (§3).
- **Row sets (`training_calls`):** pairs seen in the same study in training lines split by whether no training line
  called the pair SL, training lines differ, or every training line called it SL; plus unseen (new) pairs.
- **Line-specificity diagnostics** (harness tables, not selection metrics):
  - *Basal-input controls* (no refit): `mean_input` (fit lines' mean expression, no cells — one score per pair across
    all lines), `other_line` (mean over `eval.other_lines: 4` seeded other lines' inputs), `no_cells` (own line without
    basal cell tokens; a line that reads its cells alone keeps a zero basal mean token, §12), and `pooled_cells` (soft
    subgroups collapsed to their weighted mean before the cell token map: a control of the pooled input).
  - *Cross-line ordering* (`cross_line_ordering`): over pairs $(c^+, c^-)$ of held-out lines in the same study where one
    called the pair SL and the other did not, the share with $s(c^+) > s(c^-)$ (0.5 for any line-invariant score).

## 3. Rules

Follows the [GeneEffect protocol rules](03-geneeffect-protocol.md#5-rules) plus these SL-specific rules:

- **Strict held-out isolation.** Test lines are absent from stage-one GeneEffect training, $\mu_{\text{train}}$,
  stage-two SL training, hyperparameter/checkpoint selection, scaling, calibration, and thresholding. Validation lines
  select only and are never promoted into training.
- **Epoch and phase selection (2026-12-02).** Inside a run, **validation normalized AUPRC** selects the epoch and the
  stage-two phase (`src.experiments.sl.embedding`: `SELECT`, `choose_phase`; ties go to the earlier phase). Published
  baselines keep the selection rule of their own papers.
- **Arm comparison (2026-12-02, for studies from §7 onward).** Arms are compared by the validation `four_metric_mean`
  with a paired line bootstrap: every arm runs at seed 0 first; an arm above the base then runs at seeds 1 and 2 with
  the base and replaces the base only if its three-seed mean exceeds the base's. (Studies up to §6 chose arms by
  validation normalized AUPRC.) Test metrics on the two test sets are logged for each arm and never used to choose.
- **Reporting (2026-12-04).** A reported result is the mean of three seeds (seeds 0, 1, 2; each line's metrics, the
  mean over the runs; `src.experiments.sl.late_fusion`, the rows without `+`). Two tables: the `four_metric_mean`
  on validation, the 16 test lines and the 5 test lines without measured GeneEffect; then every metric on the 16
  test lines and on the 5 test lines. A table of seed 0 alone is for arms in development only (the seed-0 screen of
  a study, named so in its caption). The two-seed ensemble of §10 is an analysis, not a part of the default report.
  The studies up to §12 gave their seed-0 screens and three-seed contrasts before this rule.
- **The 5 test lines decide nothing (the user's rule of 2026-12-04).** The 5 test lines without measured GeneEffect
  keep their columns in every report. No choice reads them: not the final model, not the default, not an arm, and
  not a statement that one model is above or below another. Five lines are too few for a stable difference. A
  choice reads validation (the rules above); the 16 test lines are the result.
- **Identity and split authority.** Join lines by DepMap ModelID or the reviewed ID in
  `configs/benchmarks/sl_line_identities.csv` (Cellosaurus accession or `SL-<study>-<line>`), never by informal name
  (`K-562` ≠ `K562`). A line needs basal scRNA and study labels to enter the single-cell SL split; measured GeneEffect
  supervises stage one only.
- **No per-context z-scoring.** Fit scalers, calibrators, and thresholds on training only. **Per-line z-scoring of
  predictions is forbidden** (consumes the test line's distribution).
- **Common universe and reporting.** Score all arms on one label-independent pair universe. For baseline adapters
  sharing `hpc/common/sl_common.py`, uncovered rows receive the median of covered held-out rows; models reading gene
  order preserve the stored order (23% of rows have `gene_a > gene_b`). Report every test line; never drop a line after
  inspecting its result.
- **Pretraining exposure and scope.** Qualify results with Tx1-3B's Tahoe-100M pretraining exposure of held-out lines.
  A sigmoid output is a ranking score, not a calibrated probability; a single-gene GeneEffect result is not SL evidence.

## 4. Label ceilings

Measured with `hpc/run.sh sl-line-specificity` (`src/experiments/sl/line_specificity.py`, `configs/sl/line_specificity.yaml`)
and `hpc/run.sh sl-target-options` (`src/experiments/sl/target_options.py`, `configs/sl/target_options.yaml`) on the 77
SL split lines (47 studies, 1.74M values):

| Setting | Rank | Top 10% ramp | SL call |
| --- | --- | --- | --- |
| Between two studies (12 study pairs) | 0.039 [−0.017, +0.093] | 0.116 [+0.049, +0.167] | 0.060 [+0.006, +0.119] |
| Inside Harle 2025, two replicates | 0.178 [0.162, 0.196] | **0.392** [0.353, 0.427] | 0.348 [0.313, 0.381] |
| Inside Harle 2025, mean of 2 replicates vs 3rd | 0.225 [0.195, 0.255] | **0.498** [0.439, 0.549] | 0.435 [0.376, 0.490] |

Between studies, the line-specific signal repeats weakly (implying a ceiling near 0.20–0.25 across studies, stronger
between paralog libraries such as Ito/Klingbeil/Ebright). Inside Harle 2025, cross-line ordering reaches a replicate
ceiling of 0.695 across all lines (0.602 validation, 0.709 test; 0.724 for 2-replicate mean vs 3rd).

## 5. Contextual gene-embedding model

`src/model/sl_embedding.py`, `src/experiments/sl/embedding.py`, `hpc/run.sh sl-embedding` (queue:
`hpc/run.sh sl-embedding-queue`). In code and earlier records this is named the *gene-knowledge, cell-set model*. Stage
one is pretraining on GeneEffect; stage two reads the model's gene-in-line embeddings $V(g, c)$.

- **Architecture (width 32).**
  - *Gene vector:* $u_g = \sum_s P_s(k_{gs}) + r_g$, where $k_{gs}$ are frozen, mean-centred gene sources (`gene_text`,
    `esmc_600m`, `string_space`), $P_s$ are linear projections, and $r_g$ is a zero-initialised free per-gene deviation
    regularised by weight decay.
  - *Basal state:* a basal mean token $t_0$ (MLP over bridged pseudo-bulk from [GeneEffect protocol §6](03-geneeffect-protocol.md#6-linear-model),
    or DepMap bulk RNA for bulk-only lines) plus basal cell tokens $t_i$ (linear map of frozen Tx1-3B cell embeddings,
    centred on fit lines' mean cell). Up to `cells.per_step` cells are sampled per training step (dropped at rate
    `cells.dropout`); with `cells.mean_token_dropout`, a line with cells drops $t_0$ at that rate. Bulk-only lines read
    $t_0$ alone. All cells are used at scoring.
  - *Reading and fusion:* $\alpha_g = \operatorname{softmax}_i(q(u_g)\cdot t_i / \sqrt{32})$,
    $h_g(c) = t_0 + \sum_i \alpha_{gi} t_i$, $V(g, c) = u_g \odot h_g(c)$, $z(g, c) = \sum_k V_k(g, c)$. Token maps end
    in zero layers so the untrained model predicts the mean.
  - *Default pair head (`configs/sl/head_linear.yaml`):* symmetric linear head
    $w \cdot [V_A + V_B \,;\, V_A \odot V_B \,;\, \text{combinatorial}]$, with no line term and no own-expression
    shortcut. Other supported options: `model.head` (factorization, small MLP, set, full four-transform),
    `model.context_inputs` (five merge layers: added token, FiLM on basal state, attention token, gated sum, FiLM on
    pair head), `model.gene_context_inputs` (`add`, `scale`), `model.knowledge_context` (a context input that
    changes the gene vector, §11), and optional `line_term` (with `cross_line` pairwise loss
    $\operatorname{softplus}(-[s(c^+) - s(c^-)])$ across same-study lines for Gate 5).
- **Stage one (pretraining).** Direct GeneEffect target $(\text{GeneEffect} - c)/s$ with one global centre $c$ and
  scale $s$ across all fit-line values, MSE loss. Fit lines: labelled single-cell and bulk-only training lines excluding
  every line with an SL label and every patient sibling of one (928 lines). Early stopping uses lowest loss on the SL
  training lines with GeneEffect (out of sample for stage one, one shared coordinate system for all SL lines).
- **Stage two (SL training).** Trains on the **80 training lines** (`bulk_training_lines: true`: 44 single-cell + 36
  bulk-RNA lines with a two-class genetic screen; `data/sl_gene_in_line/v2` for gene-in-line caches). Weighted binary
  cross-entropy (equal weight per line, then study, screen, and class). Phase 1 trains the pair head on the frozen
  stage-one backbone; Phase 2 fine-tunes the whole model with the GeneEffect loss kept at `stage_two.geneeffect_weights`.
  Validation normalized AUPRC selects epoch and phase (§3).
- **Outputs.** `scores/embedding.parquet`, basal-input controls (`embedding_mean_input.parquet`,
  `embedding_other_line.parquet`, `embedding_no_cells.parquet`, and `embedding_pooled_cells.parquet` when using
  subgroups), `predictions.parquet`, `best.pt`, `metrics.json`, and `results.md`.
- **Context-input finding (2026-12-01, [record](../results/sl_line_context_seed0/)).** Across 21 context-input arms
  (Cellosaurus text and lineage with five merge layers, mutations, copy number, DNA signatures, RPPA, metabolites,
  miRNA, histone marks, protein abundance, promoter methylation), no context input beats the linear-head default on
  test, even though context inputs raise stage-one per-line residual Spearman from 0.049 to 0.182–0.207. (Legacy
  conditional-backbone reference: `hpc/run.sh sl-conditional`, `configs/sl/conditional_buffer.yaml`.)

## 6. Normalized AUPRC benchmark and text encoder

All 49 `sl-embedding` configs were re-trained at seed 0 under the 2026-12-02 selection rule (§3: validation normalized
AUPRC; run ids `<config>_seed0_auprc`), scored beside the 14 published baselines in `configs/sl/benchmark_auprc_selection.yaml`
([record](../results/sl_auprc_selection_seed0/), post-cleanup rerun `results/sl_auprc_selection_seed0_cleanup/`).

- **Default model (`configs/sl/head_linear.yaml`).** Normalized AUPRC **0.298** validation / **0.335** on the 16 test
  lines / **0.324** on the 5 test lines without GeneEffect; AUROC **0.797** / **0.786**; recall @ top 10% **0.538** /
  **0.538** / **0.492**; NDCG @ top 10% **0.500** / **0.465**. Above every published baseline: minus PromptCASL on the
  16 test lines +0.097 [+0.044, +0.149] normalized AUPRC and +0.091 [+0.035, +0.146] recall; minus Kebabci on predicted
  GeneEffect +0.095 [+0.056, +0.132] normalized AUPRC.
- **Head study.** Validation normalized AUPRC spans 0.289–0.311. Linear head + own expression is highest on validation
  (0.311; +0.013 [+0.002, +0.025] vs default) but not on test (−0.009 [−0.025, +0.002]). Default stays the plain linear
  head.
- **Context inputs.** The 21 arms give −0.049 to +0.013 validation and −0.066 to −0.003 test normalized AUPRC vs the
  default; none beats the default on test.
- **One text encoder.** Cellosaurus text uses the open `Qwen/Qwen3-Embedding-8B` (`1d8ad4ca`, 4,096-D last-token state,
  64 PCs; `BAAI/bge-m3` removed). Replacing PIE's `gene_text` with Qwen3 (`configs/sl/text_qwen3.yaml`) is neutral
  (−0.009 [−0.030, +0.014] val, −0.014 [−0.050, +0.015] test), so the default keeps PIE's gene text.
- **Training noise.** Two trainings of `text_qwen3.yaml` at seed 0 diverged after stage-one epoch 11 (test normalized
  AUPRC 0.270 vs 0.257; recall 0.522 vs 0.500), so a ~0.02 single-seed test difference is within training noise.
- **Naming convention (2026-12-02).** scRNA-seq input is **basal** (basal cells, basal cell tokens, basal mean token,
  basal state); non-scRNA-seq data are **context inputs** (`model.context_inputs`, `model.gene_context_inputs`).

*(Baseline fidelity fixes of 2026-12-02 for SLIdR, Kebabci, MiT4SL, KG4SL, PARIS, MVGCN-iSL and PromptCASL are tracked
in `docs/specs/2026-12-02-baseline-fidelity-fixes-plan.md` and `configs/sl/benchmark_baseline_fidelity.yaml`.)*

## 7. Basal input gate (Gate 1)

Architecture review Gate 1 ([spec](specs/2026-12-02-sl-architecture-review-design.md)): does the trained default use
its basal cell tokens, and does dropping $t_0$ during training (`cells.mean_token_dropout`) force it to?

- **Arms** (`<config>_seed0_basal`, harness `configs/sl/benchmark_basal_input.yaml`, [record](../results/sl_basal_input_seed0/summary.html)):
  - 80 training lines: `head_linear` (default), `basal_mean_token_dropout` (`mean_token_dropout: 0.5`).
  - 44 single-cell training lines (diagnostic): `basal_sc_lines_mean_token` ($t_0$ alone), `basal_sc_lines_both` ($t_0$ +
    cells), `basal_sc_lines_cells` (cells alone, `mean_token_dropout: 1.0`, no cell dropout).
- **Result** (validation 17 lines: four metrics + mean; test 16 lines: normalized AUPRC + mean of the four):

  | Run | Norm. AUPRC | AUROC | Recall @ 10% | NDCG @ 10% | Val mean | Test norm. AUPRC | Test mean |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `head_linear` | 0.298 | 0.808 | 0.538 | 0.486 | 0.533 | 0.335 | 0.543 |
  | `head_linear`, scored without cells | 0.300 | 0.809 | 0.535 | 0.486 | 0.532 | 0.340 | 0.543 |
  | `basal_mean_token_dropout` | 0.289 | 0.811 | 0.544 | 0.482 | 0.532 | 0.306 | 0.524 |
  | `basal_mean_token_dropout`, scored without cells | 0.290 | 0.814 | 0.553 | 0.485 | 0.535 | 0.312 | 0.528 |
  | `basal_sc_lines_mean_token` | 0.288 | 0.801 | 0.516 | 0.473 | 0.519 | 0.305 | 0.512 |
  | `basal_sc_lines_both` | 0.288 | 0.800 | 0.535 | 0.485 | 0.527 | 0.313 | 0.520 |
  | `basal_sc_lines_both`, scored without cells | 0.288 | 0.803 | 0.530 | 0.479 | 0.525 | 0.311 | 0.522 |
  | `basal_sc_lines_cells` | 0.266 | 0.797 | 0.508 | 0.460 | 0.508 | 0.293 | 0.514 |

- **Paired differences in `four_metric_mean` (val / test):** `head_linear` minus `no_cells` +0.000 [−0.007, +0.007] /
  −0.000 [−0.009, +0.010]; `basal_mean_token_dropout` minus `head_linear` −0.001 [−0.019, +0.016] / −0.019 [−0.044, +0.007];
  on 44 lines, cells alone minus $t_0$ alone −0.012 [−0.035, +0.014] / +0.001 [−0.016, +0.018].
- **Reading.** The trained default does not use its basal cells for SL ranking; `mean_token_dropout` does not unlock a
  gain; through the narrow cell readout (`RMSNorm → Linear(2560, 32)`, one head), cells do not beat $t_0$. Default stays
  the base.

## 8. Cell-embedding representation comparison (Gate 2, Track A1)

Architecture review Gate 2, Track A1 ([spec](specs/2026-12-02-sl-architecture-review-design.md)): on SL in held-out
lines, is a first-order read of Tx1-3B cell embeddings (mean cell embedding through a wider map) above $t_0$, and is a
second-order read (soft subgroups keeping their spread) above the first-order read?

- **Soft subgroups** (`cells.subgroups`; `subgroup_tokens` in `src.experiments.sl.embedding`, at load): unit-RMS cell
  embeddings, line mean removed, log total HVG count and detected HVG count regressed out, top 32 PCs, diagonal GMM
  (`reg_covar=1e-3`, seed 0) with $K = \min(\text{count}, \lfloor \text{cells}/25 \rfloor)$ (at least 1; subgroups under
  1 cell of weight dropped). `count: 1` is the mean cell embedding.
- **Subgroup readout** (`src/model/sl_embedding.py`, `cell_readout`; linear head, no line term):

  ```text
  t_k      = T(c_k)             T: RMSNorm → Linear(2560, 256) → GELU → Linear(256, 32), zero last layer
  a_g      = 4-head attention of q(u_g) over {t_k}, logits + log π_k
  μ        = Σ_k π_k t_k        v = Σ_k π_k (t_k − μ)²        x = max_k t_k − μ
  h_g(c)   = t_0 + a_g + S([v ; x])        S: linear, no bias
  s(c,A,B) = w · [V_A + V_B ; V_A ⊙ V_B ; u_A ⊙ u_B ⊙ v ; max_k (u_A ⊙ t_k)(u_B ⊙ t_k) − (u_A ⊙ μ)(u_B ⊙ μ) ; flag]
  ```

- **Arms** (44 single-cell training lines, seed 0, run ids `<config>_seed0_cellemb`, code `90bb034`, H20 port 30757;
  harness `configs/sl/benchmark_cell_embedding.yaml` not run by user decision of 2026-12-03):

  | Arm (config) | Val norm. AUPRC | Val AUROC | Val recall @ 10% | Val NDCG @ 10% | Val mean | Test norm. AUPRC | Test mean | Stage-one val / test |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Basal mean token alone (`basal_sc_lines_mean_token`) | **0.288** | 0.801 | 0.516 | **0.473** | **0.519** | **0.305** | 0.512 | 0.069 / 0.088 |
  | Mean cell embedding alone, wider map (`cell_embedding_mean`) | 0.282 | **0.802** | 0.515 | 0.472 | 0.518 | 0.277 | 0.494 | 0.068 / 0.087 |
  | Soft subgroups of cell embeddings (`cell_embedding_subgroups`) | 0.260 | 0.797 | **0.516** | 0.465 | 0.510 | 0.278 | 0.500 | 0.035 / 0.081 |
  | Reference: raw cells, narrow readout (`basal_sc_lines_cells`) | 0.266 | 0.797 | 0.508 | 0.460 | 0.508 | 0.294 | **0.514** | 0.018 / 0.055 |

- **Reading.** (1) The mean cell embedding through the wider map ties $t_0$ on validation (0.518 vs 0.519) and trails on
  test (0.494 vs 0.512). (2) Soft subgroups do not beat the mean cell embedding (0.510 vs 0.518 val; 0.500 vs 0.494
  test). (3) The wider map on the mean beats the narrow raw-cell readout on validation (0.518 vs 0.508) and stage one
  (0.068 vs 0.018), not on test. No arm beats $t_0$, so no seeds 1–2 run; next is Gate 2 Track B (Tx1-3B embeddings for
  bulk-only lines and fusion layers on two 80-line backbones).

## 9. Fusion of a gene vector with the basal state (Gate 2, Track B)

Architecture review Gate 2, Track B ([spec](specs/2026-12-02-sl-architecture-review-design.md)): does a fusion layer
other than $V(g, c) = u_g \odot h_g(c)$ make the Tx1 read useful, when the bulk-like read and the Tx1 read both train on
all 80 SL training lines?

- **Tx1-3B for the bulk-only lines** (`bulk_cell_embeddings`; cache `data/tx1_basal_embeddings/v2_bulk/real`, step
  `bulk_tx1` of `hpc/run.sh sl-gene-in-line`, [card](data/gene-in-line-features.md)): a bulk-only line reads the mean
  Tx1-3B embedding of 32 pseudo-cells, each a multinomial draw of 12,500 counts from the line's DepMap TPM. TPM, not
  raw read counts (user decision of 2026-12-03: the raw-count draw has the larger offset from the single-cell
  embeddings). The loader moves the pseudo-cells by the offset between the two inputs, fitted on stage one's fit lines
  that have both (`bulk_cell_centre`). Check on 110 lines with both inputs (`report.json`, telemetry): the correlation
  of a line's pseudo-cell mean with its own single-cell mean is 0.54, with another line −0.00; the own line is the
  nearest for 77%.
- **Backbones** (each is `head_linear` with the stated change; 80 training lines; linear pair head):
  - Basal mean token alone (`fusion_token_*`): `cell_embeddings: null`, $h_g(c) = t_0$.
  - Mean cell embedding alone (`fusion_cell_mean_*`): one subgroup through the wider map
    (`RMSNorm → 2560 → 256 → GELU → 32`), `mean_token_dropout: 1.0`, `bulk_cell_embeddings`; no $t_0$ on any line.
- **Fusions** (`model.fusion`, `fuse` in `src/model/sl_embedding.py`; hidden width and rank 64, adapter bottleneck 16;
  $z = \sum_k V_k$ in every form; a gene without a vector keeps $V = 0$):

  ```text
  hadamard     u ⊙ h                                             (the base)
  concat_mlp   MLP([u ; h]), one hidden layer, zero last layer
  film         (1 + γ(h)) ⊙ u + β(h)
  adaln_zero   u + α(h) ⊙ FFN((1 + γ(h)) ⊙ LN(u) + β(h))
  bilinear     W_o((P_u u) ⊙ (P_h h))
  adapter      u + W_up(GELU(W_down([u ; h]))), zero W_up
  ```

- **Runs** (run ids `<config>_seed<N>_fusion`, code `b110bff`, H20; harness `configs/sl/benchmark_fusion.yaml`, run
  `benchmark_fusion_seed0`, [record](../results/sl_fusion_seed0/summary.html)): 13 runs at seed 0; seeds 1 and 2 for the default, the Hadamard arm of each backbone,
  `fusion_token_film` and `fusion_cell_mean_adapter`.
- **Result at seed 0** (validation 17 lines: four metrics + mean; test 16 lines: normalized AUPRC + mean of the four;
  the 5 test lines without measured GeneEffect: mean of the four):

  | Run | Norm. AUPRC | AUROC | Recall @ 10% | NDCG @ 10% | Val mean | Test norm. AUPRC | Test mean | Test-5 mean |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `head_linear` ($t_0$ and raw Tx1 cells, narrow map, Hadamard) | 0.298 | 0.808 | 0.538 | 0.486 | 0.533 | **0.335** | **0.543** | **0.517** |
  | `fusion_token_hadamard` | **0.312** | 0.813 | 0.536 | **0.494** | **0.539** | 0.323 | 0.533 | 0.499 |
  | `fusion_token_concat_mlp` | 0.239 | 0.810 | 0.527 | 0.451 | 0.507 | 0.242 | 0.487 | 0.499 |
  | `fusion_token_film` | 0.300 | 0.811 | 0.540 | 0.491 | 0.536 | 0.307 | 0.521 | 0.491 |
  | `fusion_token_adaln_zero` | 0.295 | 0.799 | 0.517 | 0.468 | 0.520 | 0.329 | 0.533 | 0.500 |
  | `fusion_token_bilinear` | 0.270 | **0.816** | 0.542 | 0.462 | 0.523 | 0.289 | 0.513 | 0.477 |
  | `fusion_token_adapter` | 0.301 | 0.804 | 0.528 | 0.488 | 0.530 | 0.316 | 0.519 | 0.492 |
  | `fusion_cell_mean_hadamard` | 0.266 | 0.809 | 0.515 | 0.460 | 0.513 | 0.290 | 0.513 | 0.487 |
  | `fusion_cell_mean_concat_mlp` | 0.277 | 0.812 | 0.533 | 0.475 | 0.524 | 0.278 | 0.515 | 0.485 |
  | `fusion_cell_mean_film` | 0.290 | 0.802 | 0.528 | 0.477 | 0.524 | 0.315 | 0.522 | 0.488 |
  | `fusion_cell_mean_adaln_zero` | 0.284 | 0.791 | 0.499 | 0.459 | 0.508 | 0.302 | 0.513 | 0.502 |
  | `fusion_cell_mean_bilinear` | 0.277 | 0.811 | 0.536 | 0.470 | 0.524 | 0.285 | 0.521 | 0.485 |
  | `fusion_cell_mean_adapter` | 0.299 | 0.815 | **0.545** | 0.490 | 0.537 | 0.318 | 0.524 | 0.480 |

- **Paired differences in `four_metric_mean` at seed 0 (val / test):**
  - Token backbone, each fusion minus Hadamard: concat and MLP −0.032 [−0.063, −0.003] / −0.046 [−0.084, −0.005]; FiLM
    −0.003 [−0.020, +0.015] / −0.012 [−0.023, +0.000]; AdaLN-Zero −0.019 [−0.041, −0.000] / +0.000 [−0.016, +0.018];
    bilinear −0.016 [−0.034, +0.002] / −0.020 [−0.037, −0.004]; adapter −0.009 [−0.025, +0.005] / −0.013 [−0.029, +0.002].
  - Cell-mean backbone, each fusion minus Hadamard: concat and MLP +0.011 [−0.014, +0.042] / +0.002 [−0.022, +0.030];
    FiLM +0.012 [−0.019, +0.047] / +0.010 [−0.014, +0.034]; AdaLN-Zero −0.004 [−0.035, +0.030] / +0.000 [−0.025, +0.025];
    bilinear +0.011 [−0.010, +0.037] / +0.008 [−0.012, +0.038]; adapter +0.025 [+0.001, +0.053] / +0.012 [−0.010, +0.035].
  - Backbones: cell-mean Hadamard minus token Hadamard −0.026 [−0.052, −0.003] / −0.020 [−0.042, −0.001]; cell-mean
    adapter minus token adapter +0.007 [−0.003, +0.019] / +0.005 [−0.011, +0.022]; token Hadamard minus `head_linear`
    +0.006 [−0.008, +0.018] / −0.010 [−0.024, +0.003]; cell-mean Hadamard minus `head_linear` −0.020 [−0.042, +0.001] /
    −0.030 [−0.053, −0.008].
- **Three seeds** (mean of seeds 0 to 2, from each run's `metrics.json`; the range is over the seeds):

  | Run | Val mean | Test norm. AUPRC | Test mean (range) | Test-5 mean |
  | --- | ---: | ---: | ---: | ---: |
  | `head_linear` | 0.533 | 0.317 | **0.532** (0.525–0.543) | **0.511** |
  | `fusion_token_hadamard` | 0.537 | 0.306 | 0.519 (0.507–0.533) | 0.487 |
  | `fusion_token_film` | **0.540** | 0.310 | 0.525 (0.521–0.531) | 0.492 |
  | `fusion_cell_mean_hadamard` | 0.527 | 0.306 | 0.521 (0.513–0.526) | 0.489 |
  | `fusion_cell_mean_adapter` | 0.532 | **0.321** | 0.531 (0.524–0.538) | 0.491 |

- **Reading.** (1) No arm with one basal input beats the default over three seeds. (2) On $t_0$ alone no fusion beats
  the Hadamard product at seed 0; on the mean cell embedding alone the conditional adapter does on validation. (3) With
  the wider map, the pseudo-cells of the bulk-only lines and the adapter, Tx1 alone ties the default on the 16 test
  lines (0.531 vs 0.532; test normalized AUPRC 0.321 vs 0.317, seeds 0.318–0.323 vs 0.297–0.335). Thus Tx1 is not
  without use: in the default the narrow map and $t_0$ hid it (§7). (4) The default stays the base.

## 10. The two basal inputs together: late fusion without training (Gate 2)

Architecture review Gate 2 ([spec](specs/2026-12-02-sl-architecture-review-design.md)): before any model that reads
$t_0$ and the wider Tx1 read together, what can the two inputs add to each other? The two are two encoders of the same
counts (pseudo-bulk and Tx1 of the same cells; on a bulk-only line, pseudo-cells drawn from the TPM that $t_0$ reads).

- **Method** (`src/experiments/sl/late_fusion.py`, `configs/sl/late_fusion.yaml`; no training): each run's score is
  scaled to zero mean and unit SD in a line; a fused score is the mean of two scaled scores. Rows: one run; two seeds
  of one arm (3 pairs); one run of each of two arms (9 pairs). A row is the mean over its members of each line's
  metrics. Agreement is the Spearman correlation of two runs' scores in a line. Runs: §9's `fusion_token_film`,
  `fusion_cell_mean_adapter` and `head_linear` at seeds 0 to 2.
- **Result** (run `late_fusion_seeds012`, code `53aab9c`, H20 `outputs/sl/late_fusion/`,
  [record](../results/sl_fusion_seed0/summary.html); mean of the four metrics):

  | Score | Val (17) | Test (16) | Test-5 | Agreement, val / test |
  | --- | ---: | ---: | ---: | ---: |
  | $t_0$ alone, FiLM: one run | 0.540 | 0.525 | 0.492 | |
  | Tx1 alone, adapter: one run | 0.532 | 0.531 | 0.491 | |
  | Default: one run | 0.533 | 0.532 | 0.511 | |
  | $t_0$ alone, two seeds | **0.555** | 0.535 | 0.501 | 0.673 / 0.713 |
  | Tx1 alone, two seeds | 0.543 | 0.542 | 0.501 | 0.670 / 0.739 |
  | Default, two seeds | 0.547 | **0.546** | **0.520** | 0.693 / 0.722 |
  | $t_0$ alone + Tx1 alone | 0.552 | 0.539 | 0.498 | 0.656 / 0.704 |
  | $t_0$ alone + default | 0.552 | 0.541 | 0.510 | 0.659 / 0.689 |
  | Tx1 alone + default | 0.549 | 0.545 | 0.508 | 0.657 / 0.697 |

- **Paired differences in `four_metric_mean` (val / test / test-5; line bootstrap, the three seeds held fixed):**
  - ($t_0$ + Tx1) minus the mean of the two two-seed rows: +0.003 [+0.001, +0.005] / +0.000 [−0.002, +0.002] /
    −0.003 [−0.005, −0.001].
  - ($t_0$ + Tx1) minus the mean of the two single runs: +0.016 [+0.012, +0.020] / +0.011 [+0.006, +0.015] /
    +0.006 [−0.001, +0.013].
  - ($t_0$ + Tx1) minus the default, two seeds: +0.005 [−0.006, +0.017] / −0.007 [−0.017, +0.006] /
    −0.022 [−0.036, −0.009].
  - Two seeds minus one run: $t_0$ alone +0.015 [+0.011, +0.019] / +0.010 [+0.006, +0.014]; Tx1 alone
    +0.011 [+0.006, +0.015] / +0.011 [+0.005, +0.016]; default +0.014 [+0.010, +0.018] / +0.013 [+0.010, +0.017].
- **Reading.** (1) The mean of the two inputs equals a two-seed mean of one input: the two inputs make the same errors,
  and a second input adds what a second seed adds. (2) Two runs with different inputs agree almost as much as two seeds
  of one run. (3) Two seeds of one run agree at only 0.67 to 0.74, and a two-seed mean is above one run by +0.010 to
  +0.015 for every arm: the seed is the largest source of error this study measured. (4) The two-seed mean of the
  default is the best row on both test sets.
- **Decision** (user, 2026-12-04): the eight runs of a joint model of the two inputs (spec, "Gate 2, the two basal
  inputs together") are not run. *Limit:* a mean of scores cannot show an interaction of the two inputs that only a
  joint model learns. The default stays the base; Gate 2 is closed.

## 11. The knowledge stream: the Cellosaurus text on the gene vector (Gate 3)

Architecture review Gate 3 ([spec](specs/2026-12-02-sl-architecture-review-design.md)): does the Cellosaurus text of a
line make the SL ranking better in held-out lines when it changes the gene vector $u_g$ as a function of that gene's
own knowledge, with the basal state $h_g(c)$ unchanged? And why does the stage-one gain of the text (§5) not reach SL?

- **Why each form reads the gene.** With the Hadamard fusion, a change of $u_g$ that is the same for every gene repeats
  a finished run: $((1 + \gamma(e)) \odot u_g + \beta(e)) \odot h = u_g \odot ((1 + \gamma(e)) \odot h) + \beta(e) \odot h$,
  the FiLM merge on the basal state plus a shift that the linear head reads as the FiLM merge on the pair head (§5–§6:
  no gain on test). Thus FiLM and an added token on $u_g$ are not arms.
- **Model** (`model.knowledge_context`: `table`, `components`, `form`, `joint`, `weight_decay`;
  `src/model/sl_embedding.py`, `KNOWLEDGE_FORMS`). $e(c) = T(x(c))$ is the context token ($x$: the text as 64 principal
  components and a presence flag; $T$: an MLP, hidden 256). $p_{gs} = P_s(k_{gs})$ are the gene's three knowledge
  tokens, the terms of $u_g$. $u_g(c) = u_g + \Delta_g(c)$ and $V(g, c) = u_g(c) \odot h_g(c)$; the cells' weights
  keep the query on $u_g$. Each form ends in a zero layer, so the untrained model is the default. A line without text
  and a gene without a vector have $\Delta = 0$.

  | `form` | $\Delta_g(c)$, or the score term | Trains on |
  | --- | --- | --- |
  | `adapter` | $A([u_g ; e]) - A([u_g ; 0])$, $A$ the conditional adapter of §9 (bottleneck 16) | 928 lines, then 80 |
  | `bilinear` | $W_o((P_u u_g) \odot (P_e e))$, rank 64 | 928 lines, then 80 |
  | `attention` | $O(\cdot)$ of the change of the context token that the gene's tokens cause (its change minus its change when it reads itself alone) in one pre-norm block (4 heads, PIE's block form) in which it reads $[e ; p_{g,\text{text}} ; p_{g,\text{protein}} ; p_{g,\text{network}}]$, a type embedding for each | 928 lines, then 80 |
  | `pair_attention` | $s = w \cdot [V_A + V_B ; V_A \odot V_B ; \text{flag}] + w_k \cdot{}$ (the change of the context token that the tokens of A and of B cause in the same block; no role embedding, so (A, B) equals (B, A)); $T$ is linear | 80 lines (a part of the pair head) |

- **Schedule.** *After the backbone* (`joint: false`, every per-gene form): stage one has two parts. Part one is the
  default's stage one (the form is frozen at zero). In part two the backbone is frozen and $T$ and the form train on
  the same GeneEffect loss with the same early stop and the weight decay `weight_decay`; its epoch 0 is the best epoch
  of part one. Stage two is the default's, but the knowledge context keeps its `weight_decay` when the whole model
  trains. Thus the text cannot take the place of the basal read in stage one, and the
  fall of the loss in part two is the part of the text that the basal read does not hold. *Joint* (`joint: true`): the
  form trains from the first step of stage one, as every context-input run of §5 did.
- **Controls** (each run, no refit): `scores/embedding_no_context.parquet`, the score with the context token removed
  ($\Delta = 0$, no pair term); the stage-one table with and without the token (`stage_one_no_context`); the loss of
  part two by epoch (`knowledge_history`, Table 6 of `results.md`). One trained control: the pair-level form with a
  constant token in place of the text (`table: null`).
- **Runs** (seed 0; harness `configs/sl/benchmark_knowledge.yaml`, reference `head_linear_seed0_fusion`):
  `knowledge_adapter` and `knowledge_bilinear` (run ids `<config>_seed0_knowledge`, code `961e48f`); the five arms that
  read the block, `knowledge_attention`, `knowledge_attention_joint` (the contrast for the schedule),
  `knowledge_attention_full_text` (the 4,096 scaled values, weight decay 0.1), `knowledge_pair_attention` and
  `knowledge_pair_attention_no_text` (run ids `<config>_seed0_review`, code `e52450e` and `f0f684f`, the block and the
  weight decay of §12). Then seeds 1 and 2 of `knowledge_attention` and `knowledge_adapter`, and the three seeds
  against the default's (`configs/sl/late_fusion_knowledge.yaml`, run `late_fusion_knowledge_seeds012_review`). H20
  ports 30757 and 30838, 2026-12-04.
- **How the result is read.** No arm above the default and each score equal to its control without the token: the
  text holds no SL information that the basal expression lacks. After the backbone above joint: the text displaced
  the basal read in the earlier runs. The pair-level form above its trained control and no per-gene form above the
  default: the text acts on the pair. An arm above the default on validation runs at seeds 1 and 2, and with the
  lineage one-hot in place of the text, before the base changes (§3).
- **Result, seed 0** (harness run `benchmark_knowledge_seed0_review`, [record](../results/sl_knowledge_seed0/summary.html);
  mean of the four metrics; differences with a 95% line bootstrap interval; "no token" is the score of the same
  weights with the context token removed, no training):

  | Model | Val (17) | Test (16) | Test-5 | Arm − default, val | Arm − default, test | Arm − no token, test |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | Default | 0.533 | **0.543** | **0.517** | | | |
  | Text, conditional adapter | 0.538 | 0.538 | 0.504 | +0.006 [−0.006, +0.017] | −0.004 [−0.019, +0.011] | +0.014 [+0.001, +0.026] |
  | Text, low-rank bilinear | 0.535 | 0.529 | 0.494 | +0.003 [−0.006, +0.013] | −0.014 [−0.030, +0.004] | +0.014 [+0.003, +0.026] |
  | Text, attention over the gene's knowledge tokens | 0.524 | 0.529 | 0.489 | −0.009 [−0.023, +0.007] | −0.013 [−0.027, −0.002] | +0.044 [+0.024, +0.064] |
  | The same, trained jointly | 0.527 | 0.539 | 0.503 | −0.006 [−0.025, +0.013] | −0.004 [−0.021, +0.015] | +0.173 [+0.113, +0.231] |
  | The same, text as 4,096 values | **0.539** | 0.540 | 0.502 | +0.006 [−0.005, +0.019] | −0.002 [−0.016, +0.015] | +0.036 [+0.019, +0.054] |
  | Text, attention over the tokens of the pair | 0.494 | 0.465 | 0.470 | −0.039 [−0.064, −0.015] | −0.078 [−0.124, −0.033] | +0.172 [+0.080, +0.262] |
  | Constant token, attention over the tokens of the pair | 0.519 | 0.524 | 0.492 | −0.014 [−0.036, +0.007] | −0.019 [−0.036, −0.002] | +0.133 [+0.054, +0.212] |

  Between arms (val / test): attention after the backbone minus joint −0.003 [−0.020, +0.014] / −0.010 [−0.024, +0.006];
  4,096 values minus 64 components +0.015 [+0.002, +0.027] / +0.011 [−0.006, +0.030]; pair-level attention with the
  text minus its control with a constant token −0.025 [−0.048, −0.003] / −0.059 [−0.110, −0.012]. The same weights
  without the token minus the default, test: −0.019 (adapter) to −0.177 (joint attention).
- **Result, three seeds** (arm minus the default, paired by line; val / test / test-5): conditional adapter
  +0.004 [−0.002, +0.012] / +0.001 [−0.005, +0.007] / −0.007 [−0.019, +0.002]; attention −0.003 [−0.011, +0.005] /
  −0.001 [−0.005, +0.004] / −0.004 [−0.013, +0.004]. With the mean of two seeds' scores on each side: adapter
  +0.009 [+0.003, +0.016] / +0.002 [−0.005, +0.009] / −0.001 [−0.013, +0.012]; attention +0.002 [−0.005, +0.008] /
  −0.002 [−0.008, +0.003] / −0.003 [−0.008, +0.004]. One-run means of the four: default 0.533 / 0.532 / 0.511,
  adapter 0.537 / 0.533 / 0.503, attention 0.530 / 0.531 / 0.507.
- **Stage one behind the SL models** (GeneEffect loss on the SL training lines, lower is better): part one ends at
  0.2073 for every arm trained after the backbone (the default's stage one); in part two the text lowers it to 0.1967
  (4,096 values) to 0.1994 (adapter); the joint arm reaches 0.1874.
- **Reading.** (1) No text arm is above the default: on the 16 test lines every difference is zero or below at seed
  0, and over three seeds the adapter and the attention arm are equal to the default. The adapter's validation gain
  at the mean of two seeds does not reach test. (2) The trained model uses the text: each arm is above its own
  weights without the token, and those weights are below the default. In stage two the model moves a part of its
  ranking to the text and the sum is the default's score. (3) The text holds GeneEffect information that the trained
  backbone lacks (part two), and it does not reach SL. (4) The schedule is not the cause: training after the backbone
  is equal to joint training. (5) The text in the pair head lowers the held-out ranking: the term is below the
  default and below its trained control with a constant token on validation and on the 16 test lines; the control
  is near the default (below it on test by 0.019). The cause is not shown: the training recall with the text (0.791)
  is below the control's (0.928). (6) The 4,096 values are above the 64 components on validation (+0.015) and not
  on test (one seed, inside the seed effect), and no form is above the conditional adapter.
- **Not run:** the lineage one-hot in place of the text (it has a use only for an arm with a gain). **Open:** the
  base of the next gate is the user's decision; by these results it is the default.

## 12. Training and evaluation review (2026-12-04)

A code review of the model and the trainer (`src/model/sl_embedding.py`, `src/experiments/sl/embedding.py`, the code
of §9 to §11) gave five findings. Each was checked against the code and against the histories of the finished runs
(H20 `outputs/sl/embedding/<run>/metrics.json`). The review found the preparation, the split, the handoff between the
two stages, the (A, B) symmetry, the anchor rows and the `no_cells` and `no_context` controls correct.

| Finding | Verdict | What the runs show | Change |
| --- | --- | --- | --- |
| 1. The pair-level text term (§11) falls because its parameters train on the 80 lines alone and its block passes the text through the feed-forward | True in part | The schedule is §11's design. The block's change did hold a function of the text alone, but one constant in a line cannot change a ranking in the line. The trained control has the same block, schedule and learning rate, and its pair head depends on the term as much (validation mean of the four without the term: 0.403; with the text: 0.361), and it is equal to the default. The training recall with the text (0.862) is not above the control's (0.921). Thus the schedule is not the cause; the runs below test the function of the text alone and the number of components | `ContextRead` gives only what the tokens cause (it raises the term, below); one arm with 8 components of the text |
| 2. Four fusions of §9 start wrong | The facts are true; it is the design of §9 | `film`, `adaln_zero` and `adapter` start at $V = u$: the stage-one loss at epoch 0 is 3.85 to 4.05 against 1.02, and the frozen phase has a validation normalized AUPRC of 0.108 to 0.131 against 0.147 (basal mean token alone). After stage two: 0.295 to 0.301 against 0.312; on Tx1 alone the adapter (0.299) is above the product (0.266). `concat_mlp` and `adapter` give the basal map no gradient at the first step (the adapter's gene path has one); each learns from the second step | The model's docstring said $z = 0$ for every fusion: corrected. No code change |
| 3. Stage one has loss spikes and stops at epoch 1, for the lack of an RMSNorm on the basal mean token's input and of a gradient limit | The spikes are true; the cause is not shown | Default, seeds 0, 1, 2: training loss in epoch 2 of 2.01, 1.97, 1.43; best epoch 1, 1, 5. A run that reads no basal mean token has a spike also (Tx1 alone, seed 1: 0.58 in epoch 4, best epoch 1). The seed with the longest stage one has the lowest validation normalized AUPRC (0.278; 0.298 and 0.305), so a longer stage one is not shown to raise SL | `stage_one.clip_norm`, `stage_two.clip_norm`, `model.input_norm`; off in every finished config; two arms |
| 4a. Stage two drops the weight decay of the knowledge context | True; §11 gave it to part two of stage one only | It changes one arm (the 4,096 values: 0.1 against the stage's 0.01) | The knowledge context keeps its weight decay when the whole model trains |
| 4b. One subgroup gives the linear head 64 columns that are always 0 | True; no effect on an output at fixed weights | A weight on a zero input changes no output. The fan-in of the head is 129 in place of 65, so the active weights start smaller; the two arms of §8 share it, a comparison with the default's head holds it | None: a narrower head would refuse the finished checkpoints |
| 5a. The `mean_input` control keeps the constant token of the control without a text | Not a defect | The token is the same in every line: it is not an input of the line, and the control replaces the inputs of the line | None |
| 5b. The scoring functions do not set the evaluation mode | True, without effect today (the model has no dropout layer) | | `scoring`: no gradient and evaluation mode in each scoring function |

- **Options** (`configs/sl/head_linear.yaml` has each off; the default model and its checkpoints do not change):
  `stage_one.clip_norm` and `stage_two.clip_norm`, the largest gradient norm of a step (the line term reads stage
  two's); `model.input_norm`, an RMSNorm before the basal mean token map and before the context token map (on the
  values, not the presence flag).
- **Runs** (`--tag review`, code `e52450e`, H20 ports 30757 and 30838, 2026-12-04; nine runs, none failed): `review_clip`
  (limit 1 in the two stages) and `review_clip_input_norm` (the limit and the input norm) at seeds 0 to 2, against the
  default's three seeds (`configs/sl/late_fusion_review.yaml`, run `late_fusion_review_seeds012`, H20
  `outputs/sl/late_fusion/`); `knowledge_pair_attention`, `knowledge_attention` and `review_pair_attention_8pc` at
  seed 0 with the changed block.
- **Result, the two training options** (three seeds; mean of the four metrics, val / test / test-5; arm minus the
  default paired by line, 95% line bootstrap interval):

  | Model | Val (17) | Test (16) | Test-5 | Stage one: best epoch, by seed | Stage-one loss | Largest training loss of an epoch |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | Default | **0.533** | **0.532** | **0.511** | 1, 1, 5 | 0.200 to 0.207 | 1.43 to 2.01 |
  | Gradient norm limit | 0.531 | 0.519 | 0.490 | 15, 8, 10 | 0.179 to 0.183 | 0.30 |
  | Gradient norm limit and input norm | 0.529 | 0.521 | 0.504 | 13, 10, 9 | 0.175 to 0.177 | 0.30 |

  Limit minus the default: −0.002 [−0.013, +0.009] / −0.014 [−0.028, −0.001] / −0.020 [−0.035, −0.008]. Limit and input
  norm minus the default: −0.004 [−0.015, +0.005] / −0.011 [−0.020, −0.003] / −0.007 [−0.021, +0.007]. With the mean
  of two seeds' scores on each side: −0.006 [−0.018, +0.006] / −0.018 [−0.033, −0.004] / −0.025 [−0.036, −0.013] and
  −0.008 [−0.019, +0.004] / −0.016 [−0.025, −0.007] / −0.017 [−0.035, −0.002].
- **Result, the pair-level term with the changed block** (seed 0; mean of the four metrics; the rows of §11 and one
  more arm):

  | Model | Val (17) | Test (16) | Test-5 |
  | --- | ---: | ---: | ---: |
  | Default | 0.533 | 0.543 | 0.517 |
  | Constant token, pair-level term (the trained control) | 0.519 | 0.524 | 0.492 |
  | Text, pair-level term | 0.494 | 0.465 | 0.470 |
  | Text as 8 components, pair-level term | 0.493 | 0.458 | 0.438 |

  With the block before this review (code `961e48f`, runs `knowledge_pair_attention*_seed0_knowledge`) the text arm
  had 0.447 / 0.399 / 0.367 and its control 0.527 / 0.527 / 0.477.
- **Reading.** (1) The gradient norm limit removes the spikes: stage one trains 11 to 18 epochs and its loss is lower.
  The SL score is not higher on validation and is lower on the 16 test lines, for the two arms. The two arms limit
  the two stages together; the arm with the limit in stage one alone (below) has the same stage one and a lower
  score too. A longer stage one with a lower loss does not give a better SL model. The options stay off and the
  default does not change. (2) The changed block raises the
  pair-level text term by 0.05 on validation and 0.07 on test, and it does not raise its control. A constant of each
  line cannot change a ranking when the model scores, but it changes the gradients of the training: the review was
  right on this point. The change of the block also changes the trained function, so the gain is evidence for the
  block, not for one cause. (3) The pair-level text term stays below its matched control (§11: −0.025 [−0.048,
  −0.003] validation, −0.059 [−0.110, −0.012] test). 8 components give the same score as 64, but 8 continuous
  values can still name 80 lines, so this does not reject the text as a name of each training line. (4) The new
  code leaves the default as it was: the stage one of the runs with the default's training is equal to the
  default's, epoch for epoch. *Limit:* the pair-level rows are one seed.
- **Not done:** a fusion of the form $u \odot h$ plus a residual that starts at zero (finding 2). It is a new arm of
  §9, whose gate is closed by the user's decision; the final scores of the three fusions that start at $V = u$ are
  not below the product's by more than the seed noise.

### Second review (2026-12-04)

A second review of the same code and of the verdicts above. Each finding was checked against the code; the first was
also checked on the H20 (175 finished runs of the SL model: no score table and no training history holds a value
that is not finite, so no finished result changes).

| Finding | Verdict | Change |
| --- | --- | --- |
| A score that is not finite is left out by the metrics (their rule for a baseline that does not cover a row), so a NaN in one validation line selects the epoch on the other lines | True | The model's scoring refuses such a score and names the line (`finite_scores`); a training loss that is not finite stops before the optimizer step (`finite_loss`). The harness keeps its rule for the baselines |
| `clip_norm` accepts `true`, a string and infinity; a clipped gradient with an infinite entry, or with a norm that overflows, is 0 or NaN | True | A finite number above 0 only; a gradient norm that is not finite is an error |
| The `no_cells` control gives a line that reads its cells alone (`mean_token_dropout: 1`) its basal mean token | True; the default is not such a line, so `head_linear` minus `no_cells` (§7) holds | The control keeps the line's mean-token decision and draws no random number. `pooled_cells` pools before the cell token map: named a control of the pooled input |
| One generator feeds every part of the training, so the draws of stage two change with the number of epochs of stage one | True; it is a part of the seed effect of §10 in every comparison of arms with a different stage one | One generator for each part (stage one keeps the seed's own generator). The reference of a study is the default trained again at the code of the study |
| The covariates of the soft subgroups are regressed out with a QR that removes two directions also when they have no rank; the context components are scaled to an SD of 1 also when a direction has no variance | True in the code; the effect on the lines of §8 was not measured | `without_covariates` uses the numerical rank; components without variance are refused |
| The default's expression genes are those that every held-out line measures, and late fusion scales the scores in each held-out line | True, and declared in the config: the panel reads which genes a held-out line measures, no value and no label; `space_measured_share` gives a panel from the training lines. The scaling of §10 uses a held-out line's own scores without a label: an analysis of finished runs, an exception to the scaling rule of §3 | A line with one score for every row scales to 0, not NaN. No change of the panel |
| The configs of earlier commits lack the three new keys; the weights of an attention arm from before this review load into the changed block and score in another way | True | Recorded here: use an earlier attention run by its stored scores or at its commit (`961e48f`); §11 holds only runs with the changed block |
| `scoring` sets the mode of the whole model again, not of each module | True, without effect today | The mode of each module is set again |

- **Runs after the second review** (`--tag review2`, code `4193a30`, one generator for each part of the training; six
  runs, none failed): `head_linear` and `review_clip_stage_one` (the limit of 1 in stage one alone) at seeds 0 to 2;
  `configs/sl/late_fusion_review_stage_one.yaml`, run `late_fusion_review_stage_one_seeds012`.

  | Model (three seeds, mean of the four metrics) | Val (17) | Test (16) | Test-5 | Stage one: best epoch, by seed | Agreement of two seeds, val / test |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Default, trained again at this code | **0.536** | **0.533** | **0.512** | 1, 1, 5 | 0.704 / 0.742 |
  | Gradient norm limit in stage one alone | 0.530 | 0.522 | 0.494 | 15, 8, 10 | 0.798 / 0.809 |

  Limit in stage one minus the default: −0.006 [−0.017, +0.004] / −0.011 [−0.030, +0.005] / −0.018 [−0.021, −0.016];
  with the mean of two seeds' scores on each side: −0.009 [−0.021, +0.002] / −0.015 [−0.036, +0.002] / −0.017
  [−0.021, −0.012].
- **Reading.** (1) The default at the new code is equal to the default of §9 to §11 (0.533 / 0.532 / 0.511): the
  generator of each part does not move the reference. (2) The limit in stage one alone gives the stage one of the
  two-stage arm (the same epochs and losses) and a score that is not above the default: lower by 0.011 on the 16
  test lines with an interval that holds zero, and lower on the 5 test lines without measured GeneEffect. Thus the
  lower SL of the arms above is not an effect of the limit in stage two alone. (3) Two seeds of the arm with the
  limit agree more (0.80 against 0.70) and score lower: the spikes are not the cause of the seed effect on the score.

## 13. Native basal routing with a paired alignment (2026-12-04)

Design: [spec](specs/2026-12-02-sl-architecture-review-design.md), section "Native basal routing with a paired
alignment" (the user's approval of 2026-12-04). Each line reads its measured basal input and no made input: a line
with cells reads the mean Tx1-3B cell embedding (no bridged pseudo-bulk $t_0$), a bulk-only line reads its bulk RNA
$t_0$ (no pseudo-cells). Does this model rank SL in held-out lines (all with cells) better than the default and than
Tx1 alone with pseudo-cells (§9)? Does a loss that aligns the two reads move what the bulk-only lines teach to the
lines with cells?

- **Lines** (run records of §9): stage one has 928 fit lines, 366 with cells and 562 bulk-only; stage two has 44
  training lines with cells and 37 bulk-only. 341 fit lines have cells and bulk RNA (`counts.alignment_lines` of a
  run; the 87 of §9's records are those of a check sample in the pseudo-cell cache); 39 SL training lines have
  both; 27 bulk-only SL training lines have GeneEffect.
- **Model** (`cells.mean_token_dropout: 1.0`, one subgroup, no `bulk_cell_embeddings`; `model.mean_token_fusion`;
  `model.input_norm: true`). $D = V - u$ is the part of $V$ that the line gives; $u_g$, $z$ and $w$ are shared.

  ```text
  line with cells   h_sc = T_cell(mean Tx1 embedding)     D_sc(g,c) = A([u_g ; h_sc])          conditional adapter (§9)
  bulk-only line    h_b  = T_mean(RMSNorm(bulk RNA))      D_b(g,c)  = γ(h_b) ⊙ u_g + β(h_b)    FiLM (§9)
  each line         V = u_g + D     z = Σ_k V_k     s = w · [V_A + V_B ; V_A ⊙ V_B ; flag]
  ```

  The two fusions start at $V = u$. Trained parameters of a read: cells 667,984 ($T_\text{cell}$ 666,400, adapter
  1,584); bulk RNA 1,686,939 (RMSNorm 6,523, $T_\text{mean}$ 1,678,368, FiLM 2,048).
- **Alignment loss** (`alignment: {weight}`; `dependency_loss` in `src.experiments.sl.embedding`). With `alignment`
  the expression row of a line with cells and bulk RNA is that bulk RNA (the line never reads the row as its own
  input), scaled as every row on the fit lines with bulk RNA. In a step with the gene block $G$ and the fit lines $P$
  of the line block that have the two inputs:

  ```text
  L = L_GeneEffect (each line by its own read) + λ · mean over g in G, c in P of ‖ D_b(sg(u_g), bulk RNA of c) − sg(D_sc(g, c)) ‖²
  ```

  `sg` stops the gradient: the read that scores the held-out lines sets the coordinates and the loss trains the bulk
  read alone, so it cannot lower itself by $D \to 0$ on the two reads. $V_{sc} - V_b = D_{sc} - D_b$, so this is the
  squared error of $V$. The bulk read of such a line has no GeneEffect term: the control differs by $\lambda$ alone.
  $\lambda = 1$, one value, no sweep. The term stays when the whole model trains in stage two; in the second part of
  stage one of the text arm it has no gradient (the bulk read is frozen there). No gradient norm limit (§12).
- **Arms** (each is the arm before with one change; 80 training lines, linear head):

  | Config | Change |
  | --- | --- |
  | `native_routing_shared_adapter` | `fusion_cell_mean_adapter` without the pseudo-cells, with the input norm: one adapter for the two reads, no loss |
  | `native_routing_no_alignment` | FiLM for the bulk read |
  | `native_routing` | the alignment loss, $\lambda = 1$ |
  | `native_routing_text` | the knowledge context of `knowledge_adapter` (§11); its 64 text components pass the input norm, which §11's arm did not have |

- **Telemetry** (`alignment_telemetry`, on 2,048 genes; `metrics.json` keys `alignment`, `stage_one_by_input` and the
  rows of `stage_one_history`; Tables 7 and 8 of `results.md`; no selection reads it). On the fit lines with the two
  inputs and on the SL training lines with both (never in the loss), with the mean over the lines removed from each
  read: the cosine of the two $D$ of one line and of two different lines, the share of lines whose own bulk read is
  the nearest, the correlation of the two reads' $z$. The stage-one table for the SL training lines with cells and
  for the bulk-only ones; the GeneEffect loss of the bulk-only SL training lines by epoch.
- **Runs** (run ids `<config>_seed<N>_routing`, seeds 0 to 2): the four arms, and at the same code `head_linear` and
  `fusion_cell_mean_adapter`; 18 runs. Report: `configs/sl/late_fusion_native_routing.yaml` (three-seed means, each arm
  minus the default by line). The text reference is §11's stored mean (0.537 / 0.533 / 0.503, code `961e48f`).
- **Result, first run** (no `model.state_norm`; code `45f3d03`, H20 ports 30757 and 30838, 18 runs, none failed;
  report run `late_fusion_native_routing_seeds012`; [record](../results/sl_native_routing_seed0/summary.html)). Mean
  of three seeds; mean of the four metrics, then each arm minus the default by line (95% line bootstrap interval):

  | Model | Val (17) | Test (16) | Test-5 | Arm − default, test | Arm − default, test-5 |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Default, trained again at this code | **0.536** | **0.533** | **0.512** | | |
  | Tx1 alone, pseudo-cells for the bulk-only lines (§9) | 0.532 | 0.529 | 0.489 | −0.004 [−0.019, +0.010] | −0.023 [−0.041, −0.004] |
  | Native routing, one adapter for the two reads | 0.534 | **0.533** | 0.482 | −0.000 [−0.015, +0.014] | −0.030 [−0.055, −0.002] |
  | Native routing, a fusion for each read | 0.529 | 0.528 | 0.483 | −0.005 [−0.018, +0.007] | −0.029 [−0.044, −0.012] |
  | Native routing with the alignment loss | 0.533 | 0.527 | 0.488 | −0.006 [−0.017, +0.004] | −0.024 [−0.036, −0.013] |
  | Native routing with the alignment loss and the text | 0.531 | 0.526 | 0.484 | −0.007 [−0.020, +0.004] | −0.029 [−0.042, −0.016] |

  Every metric on the 16 test lines, then on the 5 (normalized AUPRC / AUROC / recall @ 10% / NDCG @ 10%): default
  0.314 / 0.804 / 0.531 / 0.484 and 0.302 / 0.808 / 0.481 / 0.458; Tx1 alone 0.318 / 0.795 / 0.522 / 0.480 and 0.287 /
  0.787 / 0.457 / 0.427; one adapter 0.321 / 0.794 / 0.532 / 0.485 and 0.282 / 0.779 / 0.451 / 0.417; a fusion for
  each read 0.323 / 0.795 / 0.516 / 0.478 and 0.290 / 0.785 / 0.440 / 0.418; alignment 0.324 / 0.790 / 0.515 / 0.479
  and 0.296 / 0.783 / 0.448 / 0.427; alignment and text 0.318 / 0.789 / 0.520 / 0.478 and 0.286 / 0.778 / 0.447 /
  0.423.
- **The defect the first run showed: a fusion that gives a line nothing.** In 6 of the 9 routing runs without the
  text, the conditional adapter gives most lines one constant in the read of the cells (a fusion for each read:
  seeds 1 and 2; alignment: seeds 0 and 2) or in the bulk read (one adapter: seeds 0 and 2): 200 to 336 of the 341
  fit lines with the two inputs have no part of the line in $V$ (`host/checks_first_run.jsonl`). Cause, measured on
  the checkpoints: the basal state has a norm of 110 to 280 (4 in a run without the defect); its term in each of the
  16 hidden units is far below zero (median −16 to −47; the gene's term is within ±3), GELU gives exactly 0, and the
  adapter's output is its bias. A unit at zero has no gradient, so the state does not come back. At the score level,
  5 to 14 of the 16 test lines have the same score on another line's input in the four runs whose read of the
  cells has the defect. The gradient norm limit in stage one
  does not prevent it (10 runs of the four arms with `stage_one.clip_norm: 1.0`, stopped by the user's decision: 284
  and 177 of 341 lines in two of them). The alignment loss was thus not tested by the first run: in two of three
  seeds its target was a constant. No selection saw the defect: the mean of the four metrics of the alignment arm
  at its seed with 14 equal test lines is 0.527.
- **Fix** (the user's decision of 2026-12-04): `model.state_norm`, an RMSNorm on the basal state before the fusion,
  with `eps = 1`: $N(h) = g \odot h / \sqrt{\text{mean}(h^2) + 1}$. It is $h$ near zero, so the zero start of the
  token maps holds (an RMSNorm with a small `eps` has a slope near 2,900 at $h = 0$), and its RMS is at most the gain.
  On in the four routing arms; off in every other config. A run now records if its score reads the line
  (`metrics.json` key `line_dependence`: the Spearman correlation of a line's score with its score on another line's
  input, and the lines whose two scores are equal) and the share of lines without a line part in each read
  (`cells_constant`, `bulk_constant` of `alignment`).
- **Result with the fix, seed 0, development** (run ids `<config>_seed0_norm`, code `75dbf4e`; mean of the four
  metrics; the default is `head_linear_seed0_routing`):

  | Model (seed 0) | Val (17) | Test (16) | Test-5 | Lines without a line part | Largest training loss of a stage-one epoch | Score against the score on another line's input, test | Cosine of the two reads, own line / another line: fit lines | The same, SL training lines |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Default | **0.531** | 0.531 | **0.509** | | 2.01 | 0.921 | | |
  | Tx1 alone, pseudo-cells, with the norm | 0.533 | **0.533** | 0.499 | | 0.27 | 0.998 | | |
  | Native routing, one adapter, with the norm | 0.528 | 0.522 | 0.488 | 0 | 0.27 | 0.997 | 0.136 / 0.003 | −0.227 / −0.001 |
  | Native routing, a fusion for each read, with the norm | 0.525 | 0.523 | 0.465 | 0 | 0.28 | 0.971 | −0.013 / 0.000 | 0.006 / 0.000 |
  | Native routing with the alignment loss, with the norm | 0.528 | 0.526 | 0.478 | 0 | 0.28 | 0.991 | 0.764 / 0.000 | 0.074 / −0.000 |
  | The same with the text | 0.529 | 0.529 | 0.479 | 0 | 0.28 | 0.958 | 0.768 / 0.000 | 0.072 / −0.003 |

- **Reading.** (1) Over three seeds no routing arm is above the default on validation or on the 16 test lines. The 5
  test lines without measured GeneEffect are in the tables and decide nothing (§3). (2) The
  first run is not a test of the alignment: the adapter gave most lines a constant (above). (3) With the norm no
  line loses its part, stage one has no loss spike (0.27 to 0.28 against 1.9 to 5.1 in the arms with FiLM) and
  trains 8 to 14 epochs. (4) With the norm the alignment loss does its work on the lines in the loss (cosine 0.764
  for the own line against 0.000 for another line) and not on the SL training lines, which are never in it (0.074):
  the bulk read learned the 341 lines, not the map (the declared limit). (5) At seed 0 no arm with the norm is
  above the default (one seed: development, inside the seed effect). (6) A model that reads Tx1 through the adapter
  gives nearly one ranking for every line: its score in a test line has a rank correlation of 0.97 to 1.00 with its
  score on another line's input, with or without the norm (0.96 with the text); the default has 0.67 to 0.92. The four metrics do not
  show this.
- **Health of the models with the norm** (seed 0, `host/health.jsonl` of the record; probe code not in the repo). No
  GELU unit gives 0 for every input, in any layer of any of the five runs; the adapter has no output at 0 (in the
  first run's alignment arm at seed 0: 33% of its outputs). Every trained module has a gradient, and stage one has no
  loss spike. *Not healthy:* the token maps still give a state with a norm of 70 to 310 before the norm (the default:
  6), so the norm reads its direction alone and the gradient into the two token maps is 15 to 60 times smaller than
  in the default (cell token map 0.004 to 0.014 against 0.22). No further norm layer is indicated; the arm
  `head_linear_state_norm` tests the norm on the default.
- **Can the alignment hold outside the loss? Yes** (the same record): a ridge map from the bulk RNA to the mean Tx1
  cell embedding, fitted on four fifths of the 341 lines, gives on the fifth left out a cosine of 0.51 for the own
  line and 0.00 for another line, and the own line is the nearest of its fold (about 68 lines) for 62% (all genes,
  ridge strength 7,265) to 67% (128 components); 64 components give 0.49 and 65%. The model's bulk read had 0.07.
- **Second fix: the alignment** (code after `75dbf4e`; `alignment: {weight, components}`). (1) *A loss without a
  unit.* The first loss was a squared error of $D$, whose mean square is $10^{-5}$ to $10^{-3}$: against a GeneEffect
  loss of 0.18 it had almost no weight in stage one (cosine 0.02 to 0.06 on its own lines at the end of stage one).
  Now, on the lines of a block in the loss (two or more), with $T = \text{sg}(D_{sc})$ and $B = D_b$, each less its
  mean over those lines: $\lambda \sum \lVert B - T \rVert^2 / (\sum \lVert T \rVert^2 + \sum \lVert \text{sg}(B) \rVert^2)$,
  0 for equal parts and 1 when one read gives the lines nothing. (2) *Bulk RNA as 64 principal components*
  (`bulk_components`, fitted on the fit lines with bulk RNA): the basal mean token map has 25,120 parameters in
  place of 1,678,368. (3) *Lines held out of the loss:* every fifth fit line with the two inputs (68 of 341) is never
  in the loss, and the telemetry reads it (`held`). (4) One more arm, `native_routing_shared_adapter_alignment`: one
  adapter for the two reads with the loss; FiLM cannot give the part of the line that the adapter gives (it is linear
  in the gene vector), one fusion can.
- **Result of the second fix, seed 0, development** (run ids `<config>_seed0_align`, code `8b207cd`; mean of the four
  metrics; cosine of the two reads of one line, with that of two different lines in brackets; 273 fit lines in the
  loss, 68 held out of it, 39 SL training lines never in it; the default row is `head_linear_seed0_routing`):

  | Model (seed 0) | Val (17) | Test (16) | Test-5 | Cosine, lines in the loss | Cosine, fit lines held out | Cosine, SL training lines | Score against the score on another line's input, test |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Default | 0.531 | 0.531 | 0.509 | | | | 0.921 |
  | Default with the state norm | 0.519 | 0.513 | 0.474 | | | | 0.912 |
  | Native routing, one adapter | **0.536** | **0.537** | 0.503 | 0.144 (0.000) | 0.110 (0.007) | 0.137 (−0.004) | 0.999 |
  | Native routing, one adapter, alignment loss | 0.517 | 0.525 | 0.490 | 0.701 (0.023) | **0.332** (0.015) | **0.346** (−0.006) | 0.999 |
  | Native routing, a fusion for each read | 0.520 | 0.524 | 0.479 | 0.033 (0.000) | 0.052 (−0.001) | −0.025 (0.003) | 0.990 |
  | Native routing, a fusion for each read, alignment loss | 0.534 | 0.528 | 0.472 | 0.924 (0.001) | 0.248 (−0.004) | 0.190 (−0.002) | 0.978 |
  | The same with the text | 0.533 | 0.522 | 0.472 | 0.823 (−0.002) | 0.308 (−0.005) | 0.306 (−0.004) | 0.975 |

- **Reading of the second fix.** (1) The alignment now holds on lines outside the loss: a cosine of 0.25 to 0.33 on
  the held-out fit lines and 0.19 to 0.35 on the SL training lines, against 0.07 before (the ridge ceiling at the
  level of the embedding is 0.5); the lines in the loss are still learned more (0.70 to 0.92). (2) SL is not higher
  with it: no arm with the loss is above the default or above its arm without the loss on validation and on the 16
  test lines (one seed, inside the seed effect). One adapter without the loss is equal to the default (0.536 / 0.537
  against 0.531 / 0.531). Thus the alignment is not what limits native routing. (3) The state norm on the default
  raises stage one (per-line residual Spearman 0.210 / 0.169 on validation / test, loss 0.175 against 0.207) and
  lowers SL (0.519 / 0.513 against 0.531 / 0.531): the default stays without it.
- **Inspection of the training** (the user's request of 2026-12-04; scripts and records on the H20,
  `outputs/inspect/`, not in the repo: `code/inspect_train.py` trains a config again with step telemetry to Weights &
  Biases in offline mode and to `steps.parquet`; `code/inspect_nnsight.py` patches activations of a finished model with
  nnsight 0.8.4, installed beside the environment in `/2023533015/.inspect-pkgs`; copies of the summaries in the
  record's `host/inspect/`). The five routing arms at seed 0; each instrumented training gives the scores of its queue
  run to four decimals.
  - *The first step is the largest of stage one.* The untrained model has a loss of 5.6 to 6.8 (the fusions start at
    $V = u$, §9) and its first gradients are 28 to 169 times the median of the stage. There is no warm-up and no
    gradient limit.
  - *The alignment loss gives heavy gradients and does not fall in stage one with FiLM.* 9% to 10% of the steps of
    stage one have a gradient norm over 10 times the median (99th percentile 60 against a median of 0.7 to 1.4);
    without the loss 0.4%. The loss stays at 0.76 to 0.78 through stage one (learning rate $10^{-3}$) and falls to
    0.06 to 0.07 when the whole model trains in stage two (learning rate $10^{-4}$). With one adapter it falls in
    stage one (0.66 to 0.08).
  - *No dead unit, one sparse layer.* The adapter and the basal mean token map have no output at zero. In the hidden
    layer of the cell token map the share of outputs at zero rises from 0.01 to 0.25–0.65 in stage one (above one
    half with one adapter), and this map has the smallest gradient of the model (median 0.001 to 0.009; the gene
    encoder 0.3 to 0.7).
  - *Stage two is steady:* the largest gradient is 4 to 10 times the median and no step has a loss over 3 times its
    running median.
  - *Where the score reads the line* (nnsight; a held-out line's activation at one site replaced by another held-out
    line's; the wrapper gives the model's scores to $6 \times 10^{-6}$). The two lines differ at every site of the Tx1
    path (by 0.5 to 0.9 of the norm at the adapter's output, but 0.08 to 0.18 with one adapter and the loss). The
    patch changes the score by 0.02 to 0.31 of its SD and leaves the ranking (Spearman 0.993 to 1.000): the adapter's
    output has a norm of 0.10 to 0.30 for a gene and the gene vector 2 to 3, so the line is 5% to 10% of $V$. In the
    arm with the text, the text token moves the score more than the Tx1 path (0.45 to 0.60 SD against 0.11 to 0.17;
    Spearman 0.970 to 0.987) and has 6 to 14 times its gradient: that model reads the line through the text.
  - *One adapter with the loss makes the read of the cells less specific.* The loss stops the gradient at the read of
    the cells but trains the adapter that the two reads share (its gradient is 6 times that of the arm without the
    loss), and the lines then differ least at its output. A loss for one adapter must train the basal mean token map
    alone.
- **Decision (the user, 2026-12-04): the route is closed.** No routing arm is above the default over three seeds;
  with the two fixes no arm is above it at seed 0; the alignment is not the limit. A bulk-only line reads Tx1 on
  pseudo-cells again (§9). Not done by the closing: seeds 1 and 2 of the fixed arms, a loss on the state the fusion
  reads, a lower learning rate for the bulk read. Kept: `model.state_norm`, the `line_dependence` record, the
  inspection scripts. The comparison is now of three arms: the default, Tx1 alone, Tx1 alone with the text (§15).
- **Limits, declared.** One seed with the norm. The line enters $D$ through 32 values, so the loss fits 341 points
  from a 6,523-value input. §10: $t_0$ alone and Tx1 alone make the same errors, and each line reads one of them.
- **Open.** The alignment needs a form that holds on lines outside the loss (a smaller bulk map, a part of the paired
  lines held out to stop on, or the loss on $h$ with one fusion). Seeds 1 and 2 of the arms with the norm are not run
  (the user's decision: one seed first).

## 14. Weight averaging in stage two (2026-12-04)

The user's question of 2026-12-04: the seed is the largest source of error that §10 measured (two seeds of one run
agree at 0.67 to 0.74 in a line; a two-seed mean of scores is +0.010 to +0.015 above one run). Can one run come
nearer to that mean when it keeps an average of its weights and not the weights of one epoch?

- **Option** (`stage_two.ema_decay`, `null` in every other config; `fit_epochs` in `src.experiments.sl.embedding`):
  each phase of stage two keeps an exponential moving average of the weights it trains, over its steps, at the rate
  `min(decay, (1 + t) / (10 + t))`. The validation normalized AUPRC of an epoch is that of the averaged weights, the
  epoch kept holds them, and the training goes on from the weights of the last step. Stage one does not change.
- **What it can change.** The noise of the steps of stage two and the choice of one epoch on 17 validation lines.
  Not the sampling of the 16 test lines, and not the part of the seed effect that comes from stage one or from the
  start weights.
- **Runs** (run ids `<config>_seed<N>_ema`, seeds 0 to 2): `ema_stage_two` (decay 0.999, about 5 epochs of 200 steps)
  and `head_linear` at the same code; report `configs/sl/late_fusion_ema.yaml` (the three-seed means, the arm minus
  the default by line, the agreement of two seeds).
- **Result** (code `c4ccaf1`; the runs of seeds 0 and 1 finished, seed 2 was stopped by the user's decision of
  2026-12-04, so this is two seeds and development only; mean of the four metrics, val / test / test-5):

  | Model | Seed 0 | Seed 1 | Mean of the two seeds | Agreement of the two seeds, val / test |
  | --- | ---: | ---: | ---: | ---: |
  | Default | 0.531 / 0.531 / 0.509 | 0.547 / 0.540 / 0.515 | 0.539 / 0.536 / 0.512 | 0.723 / 0.751 |
  | Default with averaged stage-two weights | 0.536 / 0.533 / 0.518 | 0.549 / 0.537 / 0.510 | 0.542 / 0.535 / 0.514 | 0.705 / 0.743 |

- **Reading.** The average of the stage-two weights does not move the score (+0.003 / −0.001 / +0.002) and does not
  raise the agreement of two seeds (0.705 / 0.743 against 0.723 / 0.751). Stage one of the two arms is the same run
  for a seed, so the seed effect is not the noise of the steps of stage two or the choice of its epoch: it comes
  from stage one and the start weights. The option stays off. *Limit:* two seeds, one decay.

## 15. Tx1 alone: what the training logs show (2026-12-04)

Three arms are compared from here: the default, Tx1 alone (`fusion_cell_mean_adapter`, §9: no bulk RNA expression as
an input; a bulk-only line reads Tx1 on pseudo-cells) and Tx1 alone with the Cellosaurus text (the knowledge context
of §11 on it; no run yet). The fixing design is in the [spec](specs/2026-12-02-sl-architecture-review-design.md),
section "Tx1 alone — diagnosis and fixing design" (proposed, not approved). The measures behind it (H20
`outputs/inspect/`, record `results/sl_native_routing_seed0/host/inspect/`; the instrumented trainings give the scores
of the queue runs):

| Measure | Default | Tx1 alone |
| --- | ---: | ---: |
| Mean of the four metrics, three seeds, val / 16 test lines | 0.536 / 0.533 | 0.532 / 0.529 |
| The same on the fit lines' mean input | 0.445 / 0.436 | 0.531 / 0.528 |
| The same on another line's input | 0.520 / 0.503 | 0.530 / 0.526 |
| Another line's input minus the own input | −0.015 [−0.025, −0.005] / −0.031 [−0.052, −0.013] | −0.002 / −0.003 |
| Stage one, per-line residual Spearman, val / test (seed 0) | −0.023 / 0.010 | −0.025 / 0.052 |

- **Tx1 alone does not read the line for SL:** its score on the mean input and on another line's input is its own
  score. The default reads the line (−0.031 on the 16 test lines with another line's input).
- **The input holds more than the model learns.** A ridge from the mean Tx1 cell embedding to the line part of
  GeneEffect has a per-line residual Spearman of 0.146 (5 folds of the 928 fit lines; 0.136 on the 47 SL training
  lines); from the expression row 0.158 (0.165). The model's Tx1 path has 0.02 to 0.07. The embedding as 32 to 128
  principal components, read by least squares: 0.122 to 0.128 (0.119 on the SL training lines at 64 components).
- **The cell token map trains badly, without a dead unit.** 666,400 weights for 928 lines at a weight decay of 0.01;
  a median gradient of 0.017 to 0.023 against 0.47 to 0.50 for the gene encoder; the training loss falls for 7 epochs
  (0.268 to 0.167) and the stop loss is lowest at epoch 3 to 4.
- **The state norm is not needed in this arm:** without it the state has a norm of 2 to 4 and 7% of the cell map's
  hidden outputs are at zero; with it 9 to 17 and 45%; SL is equal (0.533 / 0.533 against 0.534 / 0.531, seed 0).
- **nnsight** (16 test lines): another line's activation on the Tx1 path moves the score by 0.17 to 0.26 of its SD and
  leaves the ranking (Spearman 0.996 to 0.999); the adapter's output has a norm of 0.15 to 0.19 for a gene, the gene
  vector 2 to 3.
- **Which fusion reads the line on the Tx1-alone backbone** (the six finished runs of §9 at seed 0, no new training;
  record `host/inspect/cell_mean_fusions_seed0_line_use.json`; mean of the four metrics, val / 16 test lines):

  | Fusion | Own input | Another line's input minus own | Score against the score on another line's input | Stage one, per-line residual Spearman |
  | --- | ---: | ---: | ---: | ---: |
  | Conditional adapter, `u + A([u ; h])` | **0.537** / **0.524** | +0.000 / −0.002 | 0.998 / 0.998 | −0.029 / 0.058 |
  | AdaLN-Zero, `u + α(h) ⊙ FFN(...)` | 0.508 / 0.513 | +0.000 / +0.002 | 0.994 / 0.995 | −0.028 / 0.002 |
  | FiLM, `(1 + γ(h)) ⊙ u + β(h)` | 0.524 / 0.522 | −0.007 / −0.006 | 0.860 / 0.830 | −0.020 / 0.015 |
  | Low-rank bilinear, `W_o((P_u u) ⊙ (P_h h))` | 0.524 / 0.521 | −0.010 / −0.010 | 0.964 / 0.954 | 0.104 / 0.114 |
  | Hadamard, `u ⊙ h` | 0.513 / 0.513 | −0.013 / −0.013 | 0.866 / 0.823 | 0.098 / 0.071 |
  | Concat and MLP | 0.524 / 0.515 | −0.050 / −0.024 | 0.818 / 0.841 | 0.003 / 0.074 |

  The two fusions that add a term to `u` with a zero start give a score that does not read the line. The four without
  that shortcut read the line, and the line helps their SL (their score on another line's input is lower); the two
  products also learn more of the line part in stage one. No fusion that reads the line is above the adapter (one
  seed; over three seeds the Hadamard product has 0.527 / 0.521 against 0.532 / 0.531).
- **Fix study of Tx1 alone** (the user's decision of 2026-12-04: "apply all fixes you recommend and launch"; seed 0,
  development; run ids `<config>_seed0_tx1`, each trained with the step telemetry of the H20 script
  `outputs/inspect/code/inspect_train.py`). Every arm is `fusion_cell_mean_adapter` with five changes of the basal
  read: the mean cell embedding as 64 principal components scaled on the fit lines (`cells.components`; the cell
  token map is then `RMSNorm → 64 → 256 → GELU → 32`, 24,928 weights in place of 666,400); a cell token map that
  does not end in a zero layer (`model.cell_token_zero_start: false`); the norm on the basal state
  (`model.state_norm`); a weight decay of 0.1 on the basal read, none on a bias or a norm gain
  (`stage_one.basal_weight_decay`; it stays when the whole model trains in stage two); a linear warm-up of 500 steps
  in stage one (`stage_one.warmup_steps`).

  | Config | Fusion of the gene vector with the basal state | Stage one |
  | --- | --- | --- |
  | `tx1_adapter` | conditional adapter, `u + A([u ; h])` (the base form) | joint |
  | `tx1_film` | FiLM, `(1 + γ(h)) ⊙ u + β(h)` | joint |
  | `tx1_bilinear` | low-rank bilinear, `W_o((P_u u) ⊙ (P_h h))` | joint |
  | `tx1_gated` | gated (new), `u + W_up(GELU(W_u u) ⊙ W_h h)`, a zero `W_up`: it keeps `u`, and its term is 0 for a zero state at every state of its weights | joint |
  | `tx1_gated_basal_part` | gated | joint, then the basal read alone on the frozen gene vectors (`stage_one.basal_part`, learning rate $3 \times 10^{-4}$, the same early stop) |
  | `tx1_gated_basal_part_fast` | gated | the same with a learning rate of $10^{-3}$ in that part |
  | `tx1_loading` (added after the six) | loading (new), `u + l_g ⊙ h`: a free weight vector of each gene on the state, zero at the start, as a ridge has a coefficient vector for each gene | joint |

  The gated form needs a state at the start: a zero state and a zero `W_up` give no gradient to either (the config
  refuses it with a zero start). Each run records the mean of the four metrics on the fit lines' mean input and on
  another line's input (`metrics.json` key `sl_controls`). *Checks, on validation:* the per-line residual Spearman of
  stage one on the SL training lines (0.10 or more; now 0.02 to 0.05; the ridge 0.136); the score on another line's
  input below the own score; the mean of the four metrics not below Tx1 alone as it is. The 5 test lines decide
  nothing.
- **Result of the fix study** (seed 0, development; code `fa0bc1b`, the loading arm `16f0686`; H20 port 30757; record
  `results/sl_tx1_fix_seed0/`). Mean of the four metrics. *Line part:* the Spearman correlation, over the genes in a
  line, of the chosen model's GeneEffect with the truth, each less its mean over the lines of the side for each gene
  (an error of the model's gene mean does not count), on the 47 SL training lines with cells / validation / test.

  | Model (seed 0) | Val (17) | Test (16) | Another line's input minus own, val / test | Score against the score on another line's input, test | Line part of GeneEffect |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Default | 0.531 | 0.531 | −0.015 / −0.031 (three seeds) | 0.921 | 0.003 / 0.019 / 0.019 |
  | Tx1 alone as it is (`fusion_cell_mean_adapter`) | 0.534 | 0.531 | −0.002 / −0.003 (three seeds) | 0.997 | 0.013 / 0.018 / 0.034 |
  | Conditional adapter with the five changes | 0.521 | **0.539** | −0.000 / −0.001 | 0.995 | 0.028 / 0.018 / −0.026 |
  | FiLM with the five changes | 0.528 | 0.526 | −0.011 / +0.000 | 0.940 | 0.027 / 0.022 / −0.004 |
  | Low-rank bilinear with the five changes | 0.521 | 0.513 | −0.008 / −0.009 | 0.975 | 0.022 / 0.036 / 0.028 |
  | Gated with the five changes | **0.536** | 0.527 | −0.002 / +0.001 | 0.999 | 0.039 / 0.016 / 0.028 |
  | Gated, then the basal read alone ($3 \times 10^{-4}$ and $10^{-3}$) | 0.536 | 0.527 | −0.002 / +0.001 | 0.999 | 0.039 / 0.016 / 0.028 |
  | Loading with the five changes | 0.531 | 0.533 | −0.001 / +0.002 | 0.999 | 0.038 / 0.041 / 0.060 |
  | *Reference: ridge from the mean Tx1 cell embedding* | | | | | 0.126 / 0.118 / 0.167 |
  | *Reference: ridge from the expression row* | | | | | 0.153 / 0.172 / 0.160 |
  | *Reference: the default with the state norm (§13)* | 0.519 | 0.513 | | 0.912 | 0.116 / 0.184 / 0.128 |

- **Reading of the fix study.** (1) *The changes made the pathway healthy and did not make it learn the line.* The
  cell token map has no hidden output at zero (7% to 65% before), the state the fusion reads stays bounded, no step
  of stage two is over 10 times the median gradient, and the cell map's step is the largest of the backbone
  against its weights ($2 \times 10^{-3}$ of their norm in stage one, the gene encoder $4 \times 10^{-4}$): the
  small gradient norm was not a slow map. The line part of GeneEffect stays at 0.02 to 0.06 in every arm, a quarter
  of the ridge on the same embedding. (2) *The part of stage one for the basal read alone does nothing:* on the
  frozen gene vectors the loss on the SL training lines does not fall (0.1839, then 0.1842 to 0.1848), so the epoch
  kept is the model as it came in and the run is the gated arm again. (3) *A free weight vector of each gene
  overfits at once:* the stop loss of the loading arm is lowest at epoch 1 (0.1897, then 0.193 to 0.202) while the
  training loss falls. The ridge reaches its line part with a strong shrinkage; the model's per-gene weights have a
  weight decay of 0.01. (4) *The three fusions that keep `u` (adapter, gated, loading) stay blind to the line* with
  every change (0.995 to 0.999, no loss on another line's input). FiLM and the bilinear form read the line (−0.008
  to −0.011 on validation) and are not above the others. (5) *SL does not move:* the seven arms have 0.521 to 0.536
  on validation and 0.513 to 0.539 on the 16 test lines, against 0.531 / 0.531 and 0.534 / 0.531 for the default
  and Tx1 alone as it is; the differences are inside the seed effect. (6) The one model of this section that holds
  the line part at the level of the ridge is the default with the state norm, and its SL is lower.
- **Not shown.** Why the default with the state norm learns the line part and no Tx1 arm does (it differs in the
  input, the fusion and the length of stage one); which of the five changes lowered the bilinear form's line part
  (0.082 on validation in §9's run without them, 0.036 with them). One seed.

## 16. Pair head in two parts and the cross-line loss on its line part (Gate 4, 2026-12-04)

The question: does a head that holds the part of the score that is the same in every line apart from the part that
the line gives make the score more specific to the line, and higher, in held-out lines? The design is in the
[spec](specs/2026-12-02-sl-architecture-review-design.md), Gate 4 (approved 2026-12-04). The earlier form of these
three parts (`line_term`: an MLP on a vector of the line, the pair-in-line features in it, a cross-line loss at
weight 0.5; `git show a2bdeca:docs/04-sl-ranking-protocol.md` §19–§21) added +0.001 to +0.013.

- **Head in two parts** (`model.head: decoupled`). With $\phi(x, y) = [x + y ; x \odot y]$ and $\bar V_g$ the
  embedding of gene $g$ on the reference input (the fit lines' mean expression, no cells, no context input: the
  `mean_input` control, the same in every line):

  $$s(A, B, c) = \underbrace{w_p \cdot [\phi(\bar V_A, \bar V_B) ; \text{flag}] + b}_{s_\text{prior}(A, B)}
  + \underbrace{w_d \cdot \big(\phi(V_A(c), V_B(c)) - \phi(\bar V_A, \bar V_B)\big)}_{\Delta s(A, B, c)}$$

  130 weights (the linear head has 66; $w_d$ adds 64). $w_d$ starts as a copy of $w_p$, so the untrained head is the
  linear head and stage one is the default's. $\Delta s$ is zero on the reference input at every state of the
  weights, so the `mean_input` control of a run is $s_\text{prior}$. The difference of the scores of one pair in two
  lines is the difference of $\Delta s$. No MLP and no vector of the line outside $V$. In a model in which no line
  reads the basal mean token (`cells.mean_token_dropout: 1` and cells for every line: Tx1 alone), the reference
  input has no token either (code `b6e449f`, 2026-12-05): it is the `no_cells` control of every line. The
  `_pairhead` runs were trained before this change (Results).
- **Cross-line loss on the model's score** (`stage_two.cross_line: {weight: 0.1, examples_per_step: 256}`): for a
  pair that one study calls SL in training line $c^+$ and not SL in training line $c^-$,
  $L = \text{BCE}(s) + 0.1 \cdot \text{mean softplus}\big(-[s(c^+) - s(c^-)]\big)$. $s_\text{prior}$ cancels, so the
  loss reaches $w_d$ and $V$ and not $w_p$.
- **Pair features of the line** (`model.pair_features: {wide_expression: data/sl_gene_in_line/v2/wide_expression}`):
  $+\, w_x \cdot (x(A, B, c) - x(A, B, \text{reference}))$, $x$ the 12 `pair_in_line` values (the line's expression
  of the paralogs and complex partners of the two genes, the silenced flags, the predicted dependency of the
  partners); $w_x$ has 12 weights from zero, and the term is zero on the reference input.
- **Runs** (seed 0, `--tag pairhead`, run ids `<config>_seed0_pairhead`):
  - *Default backbone and diagnostics (six runs):* `head_linear` (the default at this code), `head_decoupled`,
    `head_decoupled_cross_line`, `head_decoupled_pair_features`, and the head in two parts on two other backbones,
    each beside the finished run of that backbone with the linear head: `head_decoupled_tx1` (Tx1 alone,
    `fusion_cell_mean_adapter`, blind to the line with the linear head, §15) and `head_decoupled_state_norm` (the
    default with the norm on the basal state, §13, which holds the line part of GeneEffect). Harness:
    `configs/sl/benchmark_pair_head.yaml`.
  - *Tx1 alone and Tx1 with the Cellosaurus text mirror (seven new runs, added 2026-12-04):* mirrors the four head
    designs (linear, decoupled, decoupled with the cross-line loss, decoupled with the pair features of the line;
    note that `pair_features` reads `wide_expression` alongside the backbone's `V` and predicted dependency `z`) on
    Tx1 alone (`fusion_cell_mean_adapter` trained at this code, `head_decoupled_tx1` already finished,
    `head_decoupled_tx1_cross_line`, `head_decoupled_tx1_pair_features`) and on Tx1 alone with the Cellosaurus text
    (`knowledge_context` conditional adapter of §11 and §15: `head_linear_tx1_text`, `head_decoupled_tx1_text`,
    `head_decoupled_tx1_text_cross_line`, `head_decoupled_tx1_text_pair_features`). Unified 3×4 harness with
    `no_cells` and `no_context` modality controls: `configs/sl/benchmark_pair_head_tx1.yaml`.
- **Checks, in this order** (harness `configs/sl/benchmark_pair_head.yaml`, Tables 5 and 8; §3):
  1. *Does the score read the line?* The score on another line's input minus the own score (mean of four maps) is
     below zero on validation, and `line_dependence` in `metrics.json` is below 0.99.
  2. *Does the line part help in held-out lines?* The score minus the `mean_input` control ($s$ minus
     $s_\text{prior}$) is above zero on validation. A gain on the training lines alone is a memory of the lines.
  3. *Is the model above the default?* Arm minus `head_linear_seed0_pairhead` in the validation mean of the four
     metrics, paired line bootstrap. Seeds 1 and 2 only for an arm that passes 1 to 3.
  The 5 test lines without measured GeneEffect are reported and decide nothing.
- **Record of the head** (`metrics.json` `head_parts`): the norm of $w_d$ over the norm of $w_p$ and their cosine
  (1 and 1: one weight vector, the linear head; a ratio near 0: the line part of $V$ is not used for SL); with the
  pair features, $w_x$.
- **Inspection** (H20 `outputs/inspect/code/`, not in the repo; no change of the training): each run trains under
  `inspect_train_head.py` (the step telemetry of §15, and at each epoch of stage two on the validation lines: the
  two weight vectors, the share of the score's spread inside a line that $\Delta s$ gives, the rank correlation of
  $s$ with $s_\text{prior}$, the four metrics of $s_\text{prior}$ alone). `inspect_nnsight_head.py` then reads the
  finished model with nnsight: the score with the cell token, the state the fusion reads, the fused term or
  $\Delta s$ replaced by the same site of another line, and the gradient of the line's SL loss at these sites.
- **Results** (2026-12-05). Three backbones, four heads, three seeds: 36 runs `<config>_seed{0,1,2}_pairhead`
  (seeds 1 and 2 were run for every arm, not only for an arm that passed the checks). Record on the H20:
  `outputs/sl/late_fusion/late_fusion_pair_head_3x4_seeds012/results.md`; the cross-line ordering at seed 0 in
  `outputs/sl/benchmark_baselines/benchmark_pair_head_tx1_seed0/results.md` (its Table 6). No arm is different from
  the default: Gate 4 is closed with the default as the base.

  Mean of the four metrics, mean of three seeds, mean over lines (higher is better; best in bold):

  | Backbone | Head | Validation (17) | Test (16) | Test without measured GeneEffect (5) |
  | --- | --- | ---: | ---: | ---: |
  | Default | linear (`head_linear`) | 0.536 | 0.533 | **0.512** |
  | Default | two parts | 0.535 | 0.533 | 0.502 |
  | Default | two parts, cross-line loss | 0.529 | 0.526 | 0.511 |
  | Default | two parts, pair features | 0.532 | **0.536** | 0.509 |
  | Tx1 alone | linear (`fusion_cell_mean_adapter`) | 0.532 | 0.529 | 0.489 |
  | Tx1 alone | two parts | **0.540** | 0.534 | 0.497 |
  | Tx1 alone | two parts, cross-line loss | 0.539 | 0.533 | 0.496 |
  | Tx1 alone | two parts, pair features | **0.540** | **0.536** | 0.500 |
  | Tx1 alone, Cellosaurus text | linear | 0.533 | 0.528 | 0.483 |
  | Tx1 alone, Cellosaurus text | two parts | 0.533 | 0.526 | 0.484 |
  | Tx1 alone, Cellosaurus text | two parts, cross-line loss | 0.533 | 0.530 | 0.497 |
  | Tx1 alone, Cellosaurus text | two parts, pair features | 0.533 | 0.524 | 0.480 |

  The four metrics on the 16 test lines, then on the 5 test lines without measured GeneEffect (normalized AUPRC,
  AUROC, recall and NDCG in the top 10%), mean of three seeds:

  | Backbone | Head | nAUPRC | AUROC | Recall | NDCG | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
  | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Default | linear | 0.314 | **0.804** | 0.531 | 0.484 | 0.302 | **0.808** | 0.481 | **0.458** |
  | Default | two parts | 0.317 | 0.801 | 0.529 | 0.484 | 0.297 | 0.804 | 0.464 | 0.444 |
  | Default | two parts, cross-line loss | 0.308 | 0.799 | 0.523 | 0.474 | 0.298 | 0.802 | **0.491** | 0.455 |
  | Default | two parts, pair features | 0.319 | 0.802 | **0.536** | 0.487 | **0.306** | 0.805 | 0.475 | 0.451 |
  | Tx1 alone | linear | 0.318 | 0.795 | 0.522 | 0.480 | 0.287 | 0.787 | 0.457 | 0.427 |
  | Tx1 alone | two parts | 0.325 | 0.797 | 0.527 | 0.487 | 0.297 | 0.789 | 0.466 | 0.437 |
  | Tx1 alone | two parts, cross-line loss | 0.321 | 0.798 | 0.530 | 0.484 | 0.294 | 0.790 | 0.464 | 0.438 |
  | Tx1 alone | two parts, pair features | **0.326** | 0.798 | 0.530 | **0.489** | 0.299 | 0.790 | 0.469 | 0.441 |
  | Tx1 alone, Cellosaurus text | linear | 0.319 | 0.795 | 0.519 | 0.479 | 0.281 | 0.784 | 0.451 | 0.418 |
  | Tx1 alone, Cellosaurus text | two parts | 0.318 | 0.794 | 0.516 | 0.476 | 0.293 | 0.780 | 0.438 | 0.423 |
  | Tx1 alone, Cellosaurus text | two parts, cross-line loss | 0.317 | 0.795 | 0.528 | 0.480 | 0.296 | 0.791 | 0.465 | 0.438 |
  | Tx1 alone, Cellosaurus text | two parts, pair features | 0.318 | 0.794 | 0.510 | 0.474 | 0.291 | 0.778 | 0.433 | 0.416 |

  Differences in the mean of the four metrics, paired line bootstrap, validation / 16 test lines:
  - *Arm minus the default:* every interval holds zero, but for the cross-line loss on the default on test (−0.007
    [−0.013, −0.001]). The largest: the head in two parts on Tx1 alone, +0.005 [−0.013, +0.018] / +0.001 [−0.015,
    +0.014]; with pair features +0.004 [−0.015, +0.017] / +0.003 [−0.012, +0.016].
  - *Head in two parts minus the linear head of its backbone:* −0.001 [−0.006, +0.004] / −0.000 [−0.007, +0.005] on
    the default; +0.008 [+0.003, +0.013] / +0.005 [−0.001, +0.010] on Tx1 alone, and with pair features +0.008
    [+0.001, +0.014] / +0.007 [+0.001, +0.012].
  - *Cellosaurus text on Tx1 alone, with the head in two parts:* −0.008 [−0.014, −0.002] / −0.008 [−0.015, −0.002];
    with pair features −0.007 [−0.014, −0.001] / −0.012 [−0.019, −0.006]. The route is closed.
  - *Cross-line loss:* the ordering of two lines for one pair (seed 0) is 0.83 to 0.84 on the training lines with
    the loss (0.63 to 0.73 without it) and 0.55 on validation and 0.50 to 0.51 on test (0.53 to 0.58 and 0.43 to
    0.52 without it): it fits the training lines. Closed.
  - *Head in two parts on the default with the state norm* (`head_decoupled_state_norm`, seed 0 only): 0.529 /
    0.516, against 0.531 / 0.531 for the default at seed 0. Not continued.
- **What the record shows about the head in two parts** (2026-12-05; weights, step telemetry and the saved control
  scores of the 36 runs; the numbers and the design that follows are in the spec, Gate 5).
  1. *The reference input of Tx1 alone was not an input without the line.* No line reads the basal mean token
     there, and the reference kept the token map's output on a zero input. The map trained through the reference
     alone (norm of that output 0.32 to 1.14 in the nine runs with the head in two parts, 0 with the linear head),
     so `mean_input` was not `no_cells` (largest difference 0.76 to 0.98 logits) and $\Delta s$ held a second pair
     term. (With pair features the two controls differ by design: the features read the line's expression table,
     and `no_cells` keeps it.) Fixed in the code (above); with the seed-0 weights of `head_decoupled_tx1`
     the largest difference is now 0.0 on 109,045 rows. The test gain of that arm over the linear head is in its
     score without cells (0.533 against 0.528), not in a use of Tx1.
  2. *$\Delta s$ holds a pair term.* Inside a line, over the own input and four other lines' inputs, 0.33 of the
     variance of $s - s_\text{prior}$ is the same on the five inputs on Tx1 alone and 0.76 on the default (where
     $s_\text{prior}$ holds 4% of the score's SD inside a line). Check 2 above ($s$ minus $s_\text{prior}$) does not
     measure the gain of the line: it grows with the epochs while the score does not (Tx1 alone, seed 0, epoch 3
     to 12: +0.005 to +0.011, validation score 0.541 to 0.535).
  3. *The own line is worth +0.002 to +0.006.* Own score minus the mean score on four other lines' inputs: +0.004
     [−0.004, +0.013] / +0.004 [−0.002, +0.008] for the default, +0.004 [−0.003, +0.012] / +0.006 [+0.001, +0.011]
     with the head in two parts, +0.002 [−0.003, +0.007] / +0.004 [−0.002, +0.010] on Tx1 alone with the head in two
     parts, +0.007 [−0.001, +0.016] / +0.005 [−0.001, +0.011] with pair features. The score on one other line's
     input (check 1) overstates it (+0.009 to +0.029): one wrong line adds its own noise.
  4. *The weight of the line part is not the limit.* A weight of 0.5 on the line-specific part of the finished
     scores gives at most +0.005 [+0.000, +0.010] / +0.003 [+0.000, +0.005]; a weight of 1.5 lowers every arm that
     reads the line.
  5. *The GeneEffect loss in stage two does not interfere* (0.166 to 0.169 in the whole-model phase, 0.166 at the
     end of stage one).
- **Runs at the fixed reference** (2026-12-05): `head_decoupled_tx1` and `head_decoupled_tx1_pair_features`, three
  seeds, `--tag reference` (seed 0 under the inspection scripts); report `configs/sl/late_fusion_reference.yaml`,
  H20 `outputs/sl/late_fusion/late_fusion_reference_seeds012/results.md`. Tx1 alone, mean of three seeds, mean over
  lines (higher is better; best in bold):

  | Head | Validation (17) | Test (16) | Test without measured GeneEffect (5) |
  | --- | ---: | ---: | ---: |
  | linear (`fusion_cell_mean_adapter`) | 0.532 | 0.529 | 0.489 |
  | two parts, before the fix | **0.540** | 0.534 | 0.497 |
  | two parts, fixed reference | 0.539 | 0.533 | 0.497 |
  | two parts, pair features, before the fix | **0.540** | **0.536** | **0.500** |
  | two parts, pair features, fixed reference | 0.539 | 0.534 | 0.498 |

  | Head | nAUPRC | AUROC | Recall | NDCG | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | linear | 0.318 | 0.795 | 0.522 | 0.480 | 0.287 | 0.787 | 0.457 | 0.427 |
  | two parts, before the fix | 0.325 | 0.797 | 0.527 | 0.487 | 0.297 | 0.789 | 0.466 | 0.437 |
  | two parts, fixed reference | 0.325 | 0.797 | 0.525 | 0.487 | 0.297 | 0.788 | 0.465 | 0.437 |
  | two parts, pair features, before the fix | **0.326** | **0.798** | **0.530** | **0.489** | 0.299 | **0.790** | **0.469** | **0.441** |
  | two parts, pair features, fixed reference | 0.325 | **0.798** | 0.525 | 0.487 | **0.300** | **0.790** | 0.464 | 0.439 |

  Differences in the mean of the four metrics, paired line bootstrap, validation / 16 test lines:
  - *Fixed minus before the fix:* −0.001 [−0.002, −0.000] / −0.001 [−0.002, +0.000]; with pair features −0.000
    [−0.003, +0.003] / −0.002 [−0.005, −0.000]. The reference input equals `no_cells` at the three seeds and the
    token map has no gradient. The bug was worth about 0.001, and the results above stand.
  - *Fixed minus the linear head:* +0.007 [+0.002, +0.012] / +0.004 [−0.002, +0.009]; with pair features +0.007
    [+0.002, +0.012] / +0.005 [−0.003, +0.010]. Minus the default: +0.004 [−0.015, +0.017] / −0.000 [−0.016,
    +0.014]. The pair features add nothing to the head in two parts (+0.000 [−0.004, +0.004] / +0.000 [−0.003,
    +0.003]).
  - *The record of the head holds at the fixed reference.* The score without cells minus that of the linear head
    is +0.002 [−0.003, +0.006] / +0.004 [−0.003, +0.010]: the test gain over the linear head is the pair part. The
    own score minus the mean score on four other lines' inputs is +0.002 [−0.002, +0.006] / +0.004 [−0.003,
    +0.010]. 0.24 of the variance of $\Delta s$ inside a line is the same on five inputs (0.33 before), and on
    validation the mean score on four other lines is above $s_\text{prior}$ (+0.004 [+0.001, +0.008]): the
    reference, a line without cells, is still an input that no line has.
- **Next.** The line part centred on the training lines: §17.

## 17. Pair head centred on the training lines (Gate 5, 2026-12-05)

The question: when the line part of the score has a mean of zero over the training lines for every pair, does the
score read the line, and is it higher in held-out lines? The design is in the
[spec](specs/2026-12-02-sl-architecture-review-design.md), Gate 5 (approved by the user on 2026-12-05). It answers
two findings of §16: the line part of the head in two parts holds a term that every line's input gives, and its
reference, a line without cells, is an input that no line has.

- **Centred head** (`model.head: centered`). $R$: the 80 lines that stage two draws rows from
  (`Data.training_lines`). With $\phi(x, y) = [x + y ; x \odot y]$ and
  $\bar\phi(A, B) = \frac{1}{|R|} \sum_{r \in R} \phi(V_A(r), V_B(r))$:

  $$s(A, B, c) = \underbrace{w \cdot [\phi(V_A(c), V_B(c)) ; \text{flag}] + b}_{\text{the linear head}}
  + r \cdot \big(\phi(V_A(c), V_B(c)) - \bar\phi(A, B)\big)
  = \underbrace{w \cdot [\bar\phi(A, B) ; \text{flag}] + b}_{s_\text{pair}(A, B)}
  + \underbrace{(w + r) \cdot \big(\phi(V_A(c), V_B(c)) - \bar\phi(A, B)\big)}_{\Delta s(A, B, c)}$$

  130 weights; $r$ (64) starts at zero, so the untrained head is the linear head and stage one is that of the
  linear arm. The mean of $\Delta s$ over the lines of $R$ is zero for every pair at every state of the weights:
  $\Delta s$ holds no term that the lines share, with no penalty weight. $s_\text{pair}$ is the mean of the score
  over the training lines, and the `mean_input` control of a centred run gives it: "score minus `mean_input`" reads
  no input outside the lines. A held-out line is not in $R$; no statistic of a held-out line is read (§3).
- **Training.** The frozen phase does not train $r$: it is the frozen phase of the linear head (the same loss and
  draws). The whole-model phase trains $r$ from zero with the head. The centre is exact at each step, with its
  gradient (on Tx1 alone a line is one basal vector: the adapter on 80 states for the genes of the step).
- **The line part trains its own weights alone** (`model.head: centered_detached`): the same score with the term
  $r \cdot \text{sg}\big(\phi - \bar\phi\big)$, so the term gives a gradient to $r$ and none to the basal read
  and the gene vectors, which get the gradients of the linear head and of GeneEffect.
- **Limits of the code** (the config refuses the rest): no gene-level context input, pair features, line term,
  knowledge context or FiLM input of the head, and one subgroup at most (there the pair spread term of the linear
  head is zero, so its centre is zero).
- **Runs** (Tx1 alone, `fusion_cell_mean_adapter` backbone; seeds 0 to 2, `--tag centered`, run ids
  `<config>_seed{0,1,2}_centered`): `head_centered_tx1`, `head_centered_detached_tx1`. Base: Tx1 alone with the
  linear head (`fusion_cell_mean_adapter_seed{0,1,2}_pairhead`). Report: `configs/sl/late_fusion_centered.yaml`.
- **Results** (2026-12-05; H20 `outputs/sl/late_fusion/late_fusion_centered_seeds012/results.md`). Mean of three
  seeds, the mean of the four metrics, mean over lines (higher is better; best in bold):

  | Model | Validation (17) | Test (16) | Test without measured GeneEffect (5) |
  | --- | ---: | ---: | ---: |
  | default (`head_linear`) | 0.536 | **0.533** | **0.512** |
  | Tx1 alone, linear head | 0.532 | 0.529 | 0.489 |
  | Tx1 alone, head in two parts, fixed reference (§16) | **0.539** | **0.533** | 0.497 |
  | Tx1 alone, centred head | 0.536 | 0.528 | 0.491 |
  | Tx1 alone, centred head, the line part trains its own weights alone | 0.534 | 0.527 | 0.488 |

  | Model | nAUPRC | AUROC | Recall | NDCG | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | default | 0.314 | **0.804** | **0.531** | 0.484 | **0.302** | **0.808** | **0.481** | **0.458** |
  | Tx1 alone, linear head | 0.318 | 0.795 | 0.522 | 0.480 | 0.287 | 0.787 | 0.457 | 0.427 |
  | Tx1 alone, two parts, fixed reference | **0.325** | 0.797 | 0.525 | **0.487** | 0.297 | 0.788 | 0.465 | 0.437 |
  | Tx1 alone, centred | 0.317 | 0.796 | 0.520 | 0.479 | 0.289 | 0.788 | 0.457 | 0.430 |
  | Tx1 alone, centred, own weights alone | 0.317 | 0.794 | 0.519 | 0.478 | 0.290 | 0.785 | 0.450 | 0.425 |

  Differences in the mean of the four metrics, paired line bootstrap, validation / 16 test lines:
  - *Centred minus the linear head of Tx1 alone:* +0.004 [+0.001, +0.007] / −0.001 [−0.005, +0.003]; with the line
    part on its own weights alone +0.002 [−0.001, +0.005] / −0.002 [−0.005, +0.001]. Minus the default: +0.001
    [−0.020, +0.016] / −0.005 [−0.020, +0.008]. Minus the head in two parts: −0.003 [−0.007, +0.001] / −0.005 [−0.009,
    −0.001]. No gain on the 16 test lines.
- **What the record shows.**
  1. *The own line is worth nothing in held-out lines, and the line part is a memory of the training lines.* Score
     minus $s_\text{pair}$: +0.001 [−0.001, +0.004] / −0.002 [−0.005, +0.002]; on the 80 training lines +0.016 (seeds
     0.019, 0.017, 0.012; from the runs' metrics, no interval). With the line part on its own weights alone: +0.000
     [−0.002, +0.003] / −0.001 [−0.002, +0.001], and +0.009 on the training lines (the linear head: +0.008 for the
     score minus the score without cells). Own score minus the mean score on four other lines' inputs: +0.002
     [−0.001, +0.006] / +0.001 [−0.003, +0.005].
  2. *The centre removes the term that the lines share.* The share of the variance of $\Delta s$ inside a line that
     is the same on five inputs is 0.13 on validation and 0.07 on test (0.24 with the head in two parts), and the mean
     score on four other lines is not above $s_\text{pair}$ (−0.001 [−0.004, +0.002] / −0.003 [−0.005, −0.001];
     +0.004 [+0.001, +0.008] on validation with the head in two parts).
  3. *The head keeps its start.* The cosine of $w + r$ with $w$ is 0.85 to 0.96 (the two vectors of the head in two
     parts: −0.03 to 0.23); $\lVert w + r \rVert / \lVert w \rVert$ is 1.32 to 1.47 and
     $\lVert r \rVert / \lVert w \rVert$ 0.45 to 0.80. Stage one and the frozen phase of the two arms are equal
     at seed 0.
  4. *The line part grows with training and does not transfer* (seed 0, whole-model phase, epoch 2 to 14): its share
     of the spread of the score in a line goes 0.03 to 0.21; the score on another line's input falls from 0.002 to
     0.017 below the own score; the validation score minus $s_\text{pair}$ goes +0.000 to −0.006, and
     $s_\text{pair}$ stays at 0.531 to 0.536. The training pair loss goes 0.463 to 0.196.
- **Reading.** The expectation of the design held: a null. A line part with no shared term, an exact centre and a
  kept start gives the same SL as the linear head, and what it learns of a line is true of the training lines
  only. The pair head and the stage-two objective are not the limit of the line-specific part: $V$ of Tx1 alone
  does not hold a part of the line that transfers for SL. The base stays the default (the user's decision), and
  "score minus $s_\text{pair}$" is the reading of a new encoder (Gate 6, §18).

## 18. Replacement transcriptome encoders (Gate 6, 2026-12-05)

The question: is the frozen encoder of the basal cells the limit? §13 to §17 give the same record for Tx1-3B: a ridge
reads 0.12 to 0.17 of the line part of GeneEffect from its mean cell embedding, the trained model holds 0.01 to 0.03,
and no reader, head or objective moves a line-specific part of the SL score into held-out lines. Three other frozen
encoders take the place of Tx1-3B on the layout of Tx1 alone (`configs/sl/fusion_cell_mean_adapter.yaml`: the mean
cell embedding through the wider cell map, the conditional adapter, pseudo-cells for the bulk-only lines, the linear
head, the 80 training lines). The plan and the facts of the four papers are in the
[spec](specs/2026-12-02-sl-architecture-review-design.md), Gate 6 (approved by the user on 2026-12-05; RegFormer is
not run).

- **Encoders.**

  | Encoder | Reads | Output used here | Pretraining |
  | --- | --- | --- | --- |
  | Tx1-3B (the base) | one cell: a random 2,047 of its expressed genes, raw UMI | cell embedding, 2,560 | (the base of §15) |
  | STATE SE-600M | one cell: its 2,047 highest genes, each an ESM-2 protein embedding; `log1p` of raw counts | `[CLS]`, 2,048 (unit norm) | 167M cells (scBaseCount, CELLxGENE, Tahoe-100M) |
  | Stack-Large | a set of 256 cells on a 15,012-gene panel; `log1p` of raw counts | 100 tokens of each cell, 1,600 | 149M scBaseCount cells |
  | EMBER (base) | one cell: 1,024 random non-zero genes and 256 zero genes; CP10K and `log1p` | a 128-wide vector of each gene token | 250,283 CELLxGENE cells and 8,000 control cells of K562, Jurkat, HepG2, RPE1; a contrastive loss on STRING edges |

  EMBER has no cell embedding, so it runs in two forms: the mean of a cell's gene vectors as a cell embedding
  ("EMBER alone"), and its vector of each gene in the line as a gene-level context input of Tx1 alone
  (`model.gene_context_inputs`, merge `add`: the encoded vector is added to the basal state the gene reads). EMBER's
  pretraining read control cells of three training lines here (K562, HepG2, RPE1) and of one test line (Jurkat,
  ACH-000995); it read no DepMap value and no SL label.
- **Caches** (`hpc/{state_se,stack,ember}/embed_lines.py`, one script for each encoder; written by Opus subagents from
  fixed briefs, tested by them on the H20 with the real weights and read here). Each writes the cells of the 455
  lines of the Tx1 cache in the same order (658,475 cells) and the 32 pseudo-cells of the 818 bulk-only and check
  lines (`gene_in_line.bulk_pseudo_lines`: the same draws for every encoder), from raw counts. Choices that change
  the embedding:
  - *SE-600M.* The package (`arc-state` 0.10.5) takes `log1p` of a cell only when it guesses that the cell holds raw
    counts (largest value above 35); it misreads shallow cells (27 of 14,651 in one line; cosine 0.81 to 0.84
    between the two readings), so every cell takes the raw-count path. Weights: `model.safetensors`, the last epoch
    (16). A cell with fewer than 2,047 expressed genes gets random padding genes (12,882 of 14,651 cells in one line), so two
    seeds of one cell agree at a cosine of 0.96 only; the generator is seeded for each line, and the line mean is
    stable. The 10-wide dataset part is stored beside the cache (`dataset_part.npy`) and the model does not read it.
  - *Stack-Large.* A set holds cells of one line: consecutive chunks of 256 in the stored order. The rest of a line
    is read in the line's last 256 cells, so each set of a line of 256 cells or more holds 256 different cells
    (Stack's own loader fills the rest with copies; its paper shows a gain of the set only above 32 different
    cells). 216 of the 455 lines have fewer than 256 cells (124 have 128 or fewer, 9 have 32 or fewer): their one
    set is filled with copies, and the 32 pseudo-cells of a line are one filled set. Copies of a cell get the same
    row (no position between cells). Another chunking of a line changes a cell's embedding (cosine 0.91 to 0.99) and
    not the line mean (0.9966 to 0.9999).
  - *EMBER.* Each cell is read `max(2, ceil(512 / cells))` times with a seed of the line, so a line has at least
    512 cell reads (0.74 to 0.91 of a line's expressed genes get 10 reads or more). The cell vector is the mean
    output of its non-zero gene tokens over its passes. The gene vector is the mean output over the reads of the
    line in which the gene has a non-zero count, with the share of the line's cells that hold the gene, in the
    layout of the `tx1_gene` cache (a gene without a read is a NaN row: absent for the model). A bulk-only line gets
    its gene vectors from its pseudo-cells.
- **Two facts of the raw files** (found in the review; they hold for every encoder, Tx1-3B included). Five of the
  455 files have no `gene_symbol` column (`src.data.basal.symbol_column` gives the column that a file has). The gene
  tables differ: 8,248 to 60,623 genes, 19,181 in 152 lines, 36,401 in 229. Of each encoder's genes a line holds
  (minimum / median / maximum): SE-600M 7,849 / 17,755 / 19,648 of 19,790; Stack-Large 5,760 / 12,998 / 15,009 of
  15,012; EMBER 7,890 / 17,770 / 22,123 of 22,172. A missing gene is a zero count for Stack and is not a token for
  the two others, so a part of the difference between two lines' embeddings is the source of the data.
- **Pseudo-cells against real cells** (`<out>/bulk/report.json`, `gene_in_line.bulk_tx1_check`; the 110 check
  lines have the two inputs): the mean Pearson correlation of a line's mean pseudo-cell embedding with its mean
  real-cell embedding, each centred on its mean over the check lines, and the share of lines whose own line is the
  nearest. Tx1-3B 0.54 and 77%; SE-600M 0.50 and 84%; Stack-Large 0.42 and 36%; EMBER 0.15 and 6%. The 36 bulk-only training lines and the 708 bulk-only lines of
  stage one give EMBER alone a weak input, and Stack a weaker one than Tx1's.
- **Ridge reading of the input** (H20 `outputs/inspect/code/encoder_line_part.py`, record
  `outputs/inspect/encoders/line_part.json`; the measure of §15). A kernel ridge from the mean cell embedding of
  each line, as the model loads it, to GeneEffect, fitted on the 928 fit lines and read on the SL lines with
  GeneEffect (12 validation, 11 test): the Spearman correlation over the genes in a line, the gene means of the side
  removed, mean over lines. The ridge weight is chosen on validation. `Tx1-3B + X`: the sum of the two kernels.

  | Input of the ridge | Validation | Test | Fit on the 366 fit lines with real cells: validation | Test |
  | --- | ---: | ---: | ---: | ---: |
  | Expression row of the line (reference) | **0.178** | **0.161** | **0.146** | 0.139 |
  | Tx1-3B | 0.126 | 0.157 | 0.110 | 0.130 |
  | SE-600M, `[CLS]` | 0.163 | 0.158 | 0.141 | 0.132 |
  | SE-600M, the 10-wide dataset part | 0.108 | 0.096 | 0.101 | 0.090 |
  | Stack-Large | 0.139 | 0.125 | 0.127 | 0.103 |
  | EMBER, the mean of a cell's gene vectors | 0.122 | 0.092 | 0.102 | 0.091 |
  | Tx1-3B + SE-600M | 0.151 | 0.158 | 0.128 | **0.140** |
  | Tx1-3B + Stack-Large | 0.149 | 0.156 | 0.132 | 0.138 |
  | Tx1-3B + EMBER | 0.145 | 0.158 | 0.126 | **0.140** |

  No encoder holds more of the line part of GeneEffect than the expression row, and none adds to Tx1-3B on test.
- **Ridge reading of EMBER's gene vectors** (H20 `outputs/inspect/code/ember_gene_line_part.py`): each gene's vector
  less its mean over the fit lines, read to the same gene's GeneEffect, 17,782 genes (64% of the entries have a
  vector). One weight vector for each gene, on the vector with the share of cells (what the model reads): 0.069
  validation / 0.077 test (the vector alone 0.067 / 0.075; the share of cells alone 0.008 / 0.019). One weight
  vector for every gene: 0.001 to 0.004 / 0.006 to 0.008. A gene's own vector holds less of the line part than a
  line-level reader of the mean embedding.
- **Runs.** `configs/sl/encoder_{se600m,stack,ember_cells,ember_gene}.yaml` at seeds 0 to 2
  (`<config>_seed{0,1,2}_encoders`, 12 runs, no failure), against Tx1 alone with the linear head
  (`fusion_cell_mean_adapter_seed{0,1,2}_pairhead`). Report: `configs/sl/late_fusion_encoders.yaml` (H20
  `outputs/sl/late_fusion/late_fusion_encoders_seeds012/results.md`); the own-line readings: H20
  `outputs/inspect/code/encoder_parts.py`.
- **Results.** Mean of three seeds, the mean of the four metrics, mean over lines (higher is better; best in bold):

  | Model | Validation (17) | Test (16) | Test without measured GeneEffect (5) |
  | --- | ---: | ---: | ---: |
  | default (`head_linear`) | **0.536** | **0.533** | **0.512** |
  | Tx1-3B alone (the base of this study) | 0.532 | 0.529 | 0.489 |
  | SE-600M alone | 0.526 | 0.525 | 0.484 |
  | Stack-Large alone | 0.532 | 0.531 | 0.487 |
  | EMBER alone | 0.531 | 0.529 | 0.486 |
  | Tx1-3B alone with EMBER's gene vectors | 0.533 | 0.527 | 0.487 |

  | Model | nAUPRC | AUROC | Recall | NDCG | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | default | 0.314 | **0.804** | **0.531** | **0.484** | **0.302** | **0.808** | **0.481** | **0.458** |
  | Tx1-3B alone | 0.318 | 0.795 | 0.522 | 0.480 | 0.287 | 0.787 | 0.457 | 0.427 |
  | SE-600M alone | 0.314 | 0.791 | 0.520 | 0.475 | 0.285 | 0.773 | 0.455 | 0.423 |
  | Stack-Large alone | 0.318 | 0.793 | 0.530 | 0.482 | 0.285 | 0.774 | 0.460 | 0.431 |
  | EMBER alone | **0.323** | 0.793 | 0.520 | 0.481 | 0.297 | 0.779 | 0.444 | 0.423 |
  | Tx1-3B alone with EMBER's gene vectors | 0.321 | 0.794 | 0.515 | 0.480 | 0.289 | 0.781 | 0.453 | 0.427 |

  Differences in the mean of the four metrics, paired line bootstrap, validation / 16 test lines:

  | Arm | Minus Tx1-3B alone | Late fusion with Tx1-3B alone, minus the two-seed means of the two arms | Own score minus the mean score on four other lines' inputs |
  | --- | ---: | ---: | ---: |
  | Tx1-3B alone | | | +0.001 [−0.001, +0.003] / −0.001 [−0.003, +0.002] |
  | SE-600M alone | −0.006 [−0.012, −0.001] / −0.004 [−0.010, +0.003] | −0.000 [−0.002, +0.001] / −0.000 [−0.001, +0.002] | −0.002 [−0.003, −0.000] / −0.002 [−0.003, +0.001] |
  | Stack-Large alone | +0.000 [−0.006, +0.005] / +0.002 [−0.005, +0.010] | +0.000 [−0.001, +0.001] / −0.002 [−0.003, −0.001] | −0.001 [−0.004, +0.002] / −0.002 [−0.004, +0.000] |
  | EMBER alone | −0.001 [−0.006, +0.004] / +0.000 [−0.006, +0.006] | −0.001 [−0.003, +0.000] / −0.002 [−0.004, −0.001] | −0.000 [−0.001, +0.001] / −0.002 [−0.003, −0.001] |
  | Tx1-3B alone with EMBER's gene vectors | +0.001 [−0.005, +0.007] / −0.002 [−0.006, +0.002] | +0.000 [−0.001, +0.002] / −0.001 [−0.003, +0.001] | +0.002 [−0.001, +0.005] / −0.001 [−0.004, +0.003] |

- **What the record shows.**
  1. *No encoder is above Tx1-3B alone on SL.* Every arm is within 0.006 of it on validation and on the 16 test
     lines; SE-600M alone is below it on validation. The default stays the highest row.
  2. *Another encoder changes the ranking as much as another seed.* The rank correlation of the scores of a
     Tx1-3B run and an SE-600M run in a line is 0.69 on validation and 0.75 on test; of two seeds of Tx1-3B alone,
     0.67 and 0.74 (Stack-Large 0.69 and 0.76, EMBER alone 0.71 and 0.76). So the late fusion of two encoders
     equals the mean of two seeds of one arm: the encoders make the same errors, as the two basal inputs of §10.
  3. *No trained arm uses the line.* The own score is not above the mean score on four other lines' inputs in any
     arm. The rank correlation of an arm's score with its score on another line's input (`line_dependence`) is
     0.97 to 1.00 (EMBER alone: 0.997 to 0.999, its cells change nothing; its gain on the 80 training lines against
     no line input is +0.001, against +0.008 to +0.009 for Tx1-3B alone, SE-600M and Stack-Large).
  4. *The trained model holds none of the line part of GeneEffect, with every encoder.* Per-line Spearman with the
     gene means removed, validation / test, range of three seeds: Tx1-3B alone 0.018 to 0.050 / 0.001 to 0.034;
     SE-600M −0.004 to 0.010 / −0.012 to −0.001; Stack-Large 0.000 to 0.015 / −0.033 to 0.008; EMBER alone −0.009
     to 0.003 / 0.039 to 0.054; with EMBER's gene vectors −0.005 to 0.019 / −0.015 to 0.034. The ridge on the same
     input reads 0.09 to 0.16.
  5. *EMBER's gene vectors act as gene knowledge.* The arm's score minus its score with no line input is +0.0065
     [+0.0023, +0.0113] on validation and +0.0025 [−0.0025, +0.0067] on test; another line's vectors give the same
     (item 3), and about 93% of the variance of a gene's vector is the gene (smoke test, four lines).
- **Reading.** The expectation of the plan held for SL (within 0.006 of Tx1-3B alone; the plan said 0.005). For
  the ridge the plan said within 0.03 of Tx1-3B's: SE-600M is +0.037 on validation and +0.001 on test, Stack-Large
  +0.013 and −0.032, EMBER −0.004 and −0.065, and none is above the expression row. The frozen encoder of the
  basal cells is not the limit. Tx1-3B and the three encoders give one result on this layout: the mean cell
  embedding of a line holds a part of the line that a ridge reads (not more than the expression row holds), the
  trained model does not keep it, and the SL score does not use it. The open lever is the reader and its training, and what the labels of
  80 training lines can teach about a line. The base stays the default (the user's decision).
- **Limits.** One layout (the mean cell embedding, the conditional adapter, the linear head); the encoders are
  frozen; the lines differ in their gene tables, and 216 lines are smaller than a Stack set; EMBER alone reads
  pseudo-cells that are far from its real cells on the bulk-only lines; the 5 test lines without measured
  GeneEffect decide nothing (§3).
