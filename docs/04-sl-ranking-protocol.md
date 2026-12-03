# Experiment Protocol: Held-Out-Cell-Line SL Ranking

Updated 2026-10-23. This is the **separate SL-pair protocol** under
[the research blueprint](01-blueprint.md); its rules are in §8. It builds on the backbone defined by the
[GeneEffect protocol](03-geneeffect-protocol.md) (§4). The first stage-two run, on the screen benchmark with the
stage-one backbone, is §10; §2–§6 and §9 keep only a short note on the earlier, unbuilt design. The harness configs
of the sections before §24 are removed; read one with `git show c15f2c9:configs/sl/<name>.yaml`.

**Superseded in part (2026-10-09, benchmark 2026-10-11).** The [research blueprint](01-blueprint.md#3-task-formulation) now fixes
the SL task differently, and this protocol is rewritten to match before stage two is implemented:

- Definition 1 (B's dependency selectively stronger where A is lost) is the logic the method reasons with;
  the SL query is a cell line, a gene A lost in it, and candidate partners B.
- SL labels are experimental SL-database entries only; a DepMap-derived dependency pattern is never an SL
  label.
- Stage two uses one fixed SL split nested in the GeneEffect split: SL training, validation and test lines are
  GeneEffect training, validation and test lines respectively.
- **Benchmark (2026-10-11):** the screen set of Kebabci et al. 2026 (bioRxiv 10.64898/2026.01.19.700065; code
  github.com/cancergenetics/context_specific_paralog_SL, MIT): Ito 2021 (11 lines × 4,859 pairs), Klingbeil 2024
  (22 × about 2,700) and Harle 2025 (27 × 472, CC BY 4.0). Of the published benchmarks with a cross-cell-line
  setting it overlaps the 226 most (literature review §1); Feng's, SLWise's and MiT4SL's lines are all GeneEffect
  training lines. Labels compare within one screen. Ito and Klingbeil take Kebabci's rule
  (`notebooks/03_feature_annotation/05_annotate_gemini.ipynb`): GEMINI at or above the screen's 90th percentile and
  LFC below −0.51 (Ito) or −1.03 (Klingbeil). Harle takes the authors' Table S5 call, reproduced exactly; Kebabci's
  Harle labels come from a GEMINI file they did not release. A Harle pair with a gene flagged single-depleted in a
  line is unlabelled there, not a negative, since the authors' call cannot make it a hit. Every row keeps its
  continuous score.
- **Split:** the 226 split was rebuilt in place on 2026-10-11, moving A549 (ACH-000681; all three screens) from
  training to test.
  Validation PA-TU-8988S (ACH-000022; Ito) and NCI-H1299 (ACH-000510; Klingbeil, Harle); test MDA-MB-231
  (ACH-000768; Klingbeil), SK-MES-1 (ACH-000665; Harle) and A549. No screened line shares a PatientID with a
  validation or test line; A549's DepMap patient siblings leave the extra lines.
- **Training side:** the three screens pooled, with the screen as an input. The headline model trains on the 29
  screened training lines with basal single cells and GeneEffect (the 226's training lines and the built single-cell
  extras GI-1, RH-30, T3M-4, COR-L23, LK-2, NCI-H1975, KP-4, BxPC-3, IPC-298, MEL-JUSO, NCI-H209, NCI-H211,
  HPAF-II, MOLM-13, THP-1 and Capan-1, `configs/benchmarks/extra_single_cell_lines_26Q1.json`); a complementary
  model adds the 13 screened lines read through bulk RNA from the labelled extras
  (`configs/benchmarks/extra_bulk_lines_26Q1.json`), reported beside it, never pooled. Flister 2025 and Fong 2024 are not adopted.
- **Built (2026-10-11):** the screen tables fetched on the H20, the line map
  `configs/benchmarks/sl_screen_lines.csv`, the builder `src/data/builders/build_sl_screen_benchmark.py` and its
  output `data/sl_screens/benchmark/` on the H20, described in the [SL benchmark card](data/sl-benchmark.html). The
  labels follow Kebabci's rule but are not Kebabci's labels: on Ito's ten lines the rule gives 1,511 SL calls in
  47,315 points against their 958 in 41,244, because their GEMINI was recomputed from counts and their pairs were
  filtered, neither released. Before a first run: the default linear model and its out-of-fold export rerun on the
  rebuilt split, then the SL head. The context screen's table below stays a built artifact: its unanimity filters drop the 8,866
  screen pairs whose evidence differs between lines, and some of its aggregated rows may not be fitness screens (the
  A549;CAPAN1;MEL202;MEWO;OMM23 group reads, from the Harle and Chan papers' text, as a Cas9-negative
  library-abundance control; unverified).
- Evaluation follows blueprint §3.7: per held-out line and screen, AUPRC against the positive rate is the headline,
  with precision and recall at top K and calibration; ranking within each query (c, A) is secondary and scored only
  for genes with at least five screened partners. Controls are pan-essentiality, A-blind, pair-identity and
  context-ablated. Within a screen every held-out pair is also measured in its training lines, so the pair-identity
  control is the pair's hit rate in the same screen's training lines, and the pairs whose call differs between the
  screen's lines are scored separately from the rest. MiT4SL's A549 labels are a secondary external test beside its
  published A549 AUROC (0.673).

The nine-context split and the separate eligibility rules of the earlier design (§2, §4, §5) predate those decisions.

## 1. Objective and prediction unit

For each held-out cell line $c$, rank canonical unordered gene pairs $(a,b)$ using
its basal single-cell transcriptome and gene features. Output a positive-is-SL
score $s(a,b\mid c)=s(b,a\mid c)$. No measured GeneEffect or SL labels from $c$
may enter the deployable feature path.

The primary question is whether context-dependent predicted single-gene profiles
add SL-ranking value beyond pair/gene identity and pan-essentiality. Pair labels
score this question; the separate GeneEffect benchmark diagnoses the dependency
predictor. Neither outcome estimates a double-knockout interaction phenotype.

## 2. Benchmark and outstanding prerequisites

This section described the earlier nine-context screen benchmark (the context-screen split and its basal registry), its class counts and the checks to do before a first run. Superseded by the 2026-10-09 [research blueprint](01-blueprint.md) and §10–§24; read the old text with `git show c15f2c9:docs/04-sl-ranking-protocol.md`.

## 3. Inputs and supervision

This section described the inputs of the earlier design. Superseded by the 2026-10-09 [research blueprint](01-blueprint.md) and §10–§24; read the old text with `git show c15f2c9:docs/04-sl-ranking-protocol.md`.

### 3.1 Basal cells

The basal cells of the exact registered model, as raw UMI counts for Tx1 and in the log expression space of the GeneEffect protocol for all else.

### 3.2 Response anchors

The four response anchors of the GeneEffect protocol (K562, HCT116, Jurkat, HepG2).

### 3.3 Dependency labels

DepMap 26Q1 GeneEffect, with gene means and normalization fit on the training lines of each fit only.

### 3.4 Pair labels

The pair labels of the context-screen table: inferred screen hits and screened non-hits in a named line.

## 4. Backbone requirements

This section described what the earlier design required of the joint GeneEffect backbone (an SL-specific training cohort and inner-fold models). Superseded by the 2026-10-09 [research blueprint](01-blueprint.md) and §10–§24; read the old text with `git show c15f2c9:docs/04-sl-ranking-protocol.md`.

## 5. Out-of-fold feature generation

This section described how the earlier design made each backbone feature of an SL training row out of fold, with one backbone for each inner group of training lines. Superseded by the 2026-10-09 [research blueprint](01-blueprint.md) and §10–§24; read the old text with `git show c15f2c9:docs/04-sl-ranking-protocol.md`.

## 6. SL head and controls

This section described the earlier SL head on 24 summary features of predicted GeneEffect profiles, its three arms and its controls. Superseded by the 2026-10-09 [research blueprint](01-blueprint.md) and §10–§24; read the old text with `git show c15f2c9:docs/04-sl-ranking-protocol.md`.

## 7. Metrics

**GeneEffect.** The [metric definitions](03-geneeffect-protocol.md#6-evaluation)
distinguish cross-gene absolute correlation from per-gene cross-context residual
correlation. The latter is scored on the separate 226-line benchmark; that score is
diagnostic, not an SL test score. Among SL test contexts only 22RV1 is GeneEffect-covered;
its per-context cross-gene Spearman is reportable and cannot support a context claim.

**SL.** Coverage and post-filter class counts precede every performance number. Report
AUPR − base rate per test context and as a macro; AUROC is secondary. Stratify each AUPR
by whether both, one or neither endpoint appeared in SL training. The de-duplicated
diagnostic macro weights observable label clusters: PC9/HeLa share one cluster but keep
separate scores. Uncertainty uses a two-way dyadic bootstrap over both endpoints, 2,000
replicates per context; a one-way anchor-gene bootstrap is invalid because pairs have
two endpoints. Report the predicted-profile arm minus the measured-profile arm both in
full and restricted to the context block; only the restricted form isolates out-of-sample GeneEffect cost, since 21 of 24
dimensions are context-invariant in both arms.

## 8. Rules

The experiments follow the usual train, validation and test practice, with the
[GeneEffect protocol rules](03-geneeffect-protocol.md#11-rules) (fit on training, tune on
validation, report both, experiment code reports and people decide). The SL-specific points:

- Test contexts are absent from response training, dependency training,
  $\mu_{\text{train}}$, SL-head training, hyperparameter and checkpoint selection,
  standardiser fitting, calibration and thresholding.
- Validation contexts select only; they are never promoted into training.
- (2026-12-02, by the user's decision; for the studies from §25 on) Arms are compared by one validation score: the
  plain mean of the four ranking metrics (normalized AUPRC, AUROC, recall in the top 10%, NDCG in the top 10%), each
  a mean over screens, studies, then lines. The harness gives the mean of the four for each line
  (`four_metric_mean`), its paired line bootstrap between two arms (`paired_differences`, Table 5 of the report) and
  the four metrics beside the mean on validation (Table 8). Procedure: every arm of a study runs at seed 0 first;
  an arm that is above the base is then trained at seeds 1 and 2 with the base, and it replaces the base only if its
  mean over the three seeds is above the base's (`scorer_means` of the harness). The test metrics on the two test
  sets are logged for each arm and choose nothing. This score does not choose the epoch or the phase inside a run:
  the rule below does. The plain mean is simple and weighs the three top-of-list metrics more than AUROC: over the
  63 arms of §24 the SD is 0.015 for the normalized AUPRC, 0.019 for the recall, 0.016 for the NDCG and 0.008 for
  AUROC.
- (2026-12-02, by the user's decision; it replaces the rule of 2026-12-01) Selection reads one validation metric:
  the normalized AUPRC, (AUPRC − positive rate) / (1 − positive rate), mean over screens, studies, then lines. It
  selects the epoch and the phase of stage two (`src.experiments.sl.embedding`: `SELECT`, `choose_phase`; a tie goes
  to the earlier phase), the penalty of the earlier logistic-regression model (`src.experiments.sl.conditional`),
  and, between the arms of the studies up to §24, the arm: the simplest arm whose difference from the best arm has
  an interval that holds zero, by the paired line bootstrap of the harness (`paired_differences`). Reason: the metric has no threshold and weighs the top of the list, and over
  the 32 arms of the head study and the line-context study it moved from validation to test better than the recall
  did (Spearman over arms, validation against test: 0.85 for the normalized AUPRC, 0.33 for the recall; the
  validation normalized AUPRC against test recall: 0.50). The epoch records of a run hold every validation metric.
  The published baselines keep the selection rule of their own papers. One seed for each config: the project is in
  development. The runs under this rule have the run id `<config>_seed0_auprc` (harness config
  `configs/sl/benchmark_auprc_selection.yaml`); the runs up to 2026-12-01 keep the rule below.
- (2026-12-01, by the user's decision; it replaces the rule of 2026-11-26) Selection read one validation metric:
  recall in the top 10%. It selects the epoch and the phase of stage two (`src.experiments.sl.embedding.choose_phase`:
  the phase with the highest validation recall; a tie goes to the earlier phase). Between the arms of a study, the
  choice reads the paired line bootstrap of that recall on the validation lines (the harness's
  `paired_differences`): the simplest arm whose difference from the best arm has an interval that holds zero. Test
  recall on the two test sets is the success measure, and the 16 test lines decide (§23). Line specificity (recall
  with the line's own input minus with another line's input) is no selection metric and no table of a new study.
  The runs up to 2026-11-26 keep the rule they ran under: of the phases within one standard error of the best
  validation recall, the most line-specific one (the `<config>_seed0_select` runs, harness run
  `benchmark_context_rows_seed0_select`; every run kept the whole model trained further; trained again, the
  cross-line ordering of one config moved by up to 0.08).
- Join contexts by DepMap ModelID through the checked-in map and fail loudly on an
  unmapped context. Never join on informal name: DepMap's `CellLineName` for K562 is `K-562`.
- (2026-11-04) A line needs basal scRNA and study labels to be in the multi-study SL benchmark; measured GeneEffect
  only supervises stage one. A line without a ModelID has the ID of its reviewed row in
  `configs/benchmarks/sl_line_identities.csv` (Cellosaurus accession, else `SL-<study>-<line>`), with its patient
  group and lineage. Such a line, and a DepMap line without GeneEffect, is an unlabelled training line of the final
  split: it gives stage one no target. Stage one and stage two are separate: the stage-one benchmark keeps the final
  split, and stage two reads stage one's production table (one fit on every labelled line; see the design spec). The
  SL split, placed by hand, holds lines with and without GeneEffect on every side. The stage-two control with measured GeneEffect is scored only on
  lines with GeneEffect. Results give all lines, each GeneEffect group and the non-cancer lines (DepMap
  "Non-Cancerous", or `non_cancer` in the identity table) separately.
- (2026-11-04) The multi-study benchmark's negatives are tested and not called, so its headline is recall in the
  top 10% of each list (positives pooled per line, mean over lines, minus pair identity per line); AUROC and AUPRC
  over the positive rate follow. (2026-11-13) A screen's recall divides by min(SL pairs, top 10% of the screen), so
  a perfect ranking gives 1 in every screen; before, a screen with more than 10% SL pairs capped it below 1.
- Fit the standardiser, any calibrator and any threshold on the training side only.
  **Per-context z-scoring of $\hat y$ is forbidden**: it consumes the test context's own
  distribution and erases the quantity under test.
- One common, label-independent pair universe across arms. Missing scores stay
  missing, never imputed to zero and never counted as negatives.
- Report every test context; none may be dropped after its result is inspected.
- Qualify every result with the Tx1 Tahoe-100M pretraining exposure of the test lines, and response
  results with STATE's pretraining exposure to K562, HepG2 and Jurkat.
- Every backbone-derived feature of an SL training row comes from a backbone that excluded that row's line from
  response supervision, dependency fitting and fitted preprocessing, with the gene mean fit again without it; the
  reference lines of a gene profile exclude all SL benchmark lines. The standalone 226-line checkpoints are not
  eligible for held-out-SL claims.
- The context-screen table's pair labels are inferred screen hits (`silver_inferred`) and screened non-hits in a
  named line, not evidence built again for each line. A screened non-hit is not a universal non-SL label, and no
  GeneEffect, co-dependency or measured genetic-interaction label is added as SL ground truth. The table's known
  limitations (incomplete filter attribution, degenerate A549 validation labels, shared PC9/HeLa aggregate labels)
  travel with every result.
- A sigmoid score is a ranking score, not a calibrated probability of synthetic lethality. A single-gene
  GeneEffect result is not an SL result, and neither estimates a double-knockout interaction.
- The seed-0 GeneEffect test split has been observed and is not an SL tuning surface.

## 9. Required outputs

This section listed the output files of a run of the earlier design. Superseded by the 2026-10-09 [research blueprint](01-blueprint.md) and §10–§24; read the old text with `git show c15f2c9:docs/04-sl-ranking-protocol.md`.

## 10. Stage two, first run (2026-10-23)

Superseded by §11: it used the three-screen split, and its heads read the sum of two single-gene
dependencies. No number from it is carried forward.

`src/experiments/sl/stage_two.py`, `configs/sl/stage_two.yaml`, `hpc/run.sh sl-stage-two`. The code is removed; read it with
`git show c15f2c9:src/experiments/sl/stage_two.py`. It follows the
2026-10-09 decisions above and blueprint §3.7 on the screen benchmark, and replaces §5–§6's backbone and features
with the stage-one backbone (GeneEffect protocol §16). Two heads, chosen 2026-10-23, share one MLP
(`[inputs] → Linear 64 → ReLU → Linear 1`, standardised on the training rows, binary cross-entropy with each
(screen, line) weighing 1 split equally between its positives and negatives; AdamW, lr 1e-3, weight decay 1e-4,
batches of 1,024, at most 50 epochs, the epoch kept with the highest mean AUPRC lift over the validation
(screen, line) contexts). No pair label is an input.

- **PARIS head.** PARIS (Benfatto et al. 2021), ported to Python from its official R code
  (`third_party/paris/`, `src/experiments/sl/paris.py`), fitted on the reference lines (the stage-one frame lines
  no screen tested): for each screened gene B, a random forest of B's measured GeneEffect on the mean-channel
  expression of every other gene, and the expression genes A it selects, with their importance and Pearson r.
  Input: the pair's PARIS evidence in both directions, order-free (larger and summed importance, summed r and its
  gap, directions selected; an unselected direction reads 0), the arm's GeneEffect of A and B in the line (sum,
  gap, minimum) and the screen. Arms, given as stage-one report rows and read as the report reads them: the
  frame-refitted default linear model, FiLM on the linear model and ΔE, FiLM on ΔE, and the measured GeneEffect as a
  reference, never a bar. A training line reads the arm out of fold (the linear model's fold export, or the stage-one
  run that left its fold out); a held-out line reads the main fit. PARIS runs in its `Ginicorrected` mode:
  a 20-gene pilot of the Boruta mode finished no gene in 32 minutes.
- **Viability-embedding head** (stage-one arms only). Input `[V_A + V_B ; |V_A − V_B| ; screen]` (67), with V from
  the run's main fit for every line. Out-of-fold V cannot be used: each fold run is another network, whose V
  correlates with the main run's at a median of 0.3 per dimension (a linear map explains about 45%), so a head
  fitted on fold V and scored on main-run V reads two coordinate systems. A training line's V is therefore in
  sample for stage one (fitted on its GeneEffect, never on SL labels).
- **Rows.** Training: the labelled rows of the single-cell stratum (the 29 screened training lines) with both
  genes in the decode panel. Held out: the validation and test rows of panel genes whose pair was labelled in a
  training line of the same screen, so every scorer ranks one universe; the rest are counted. A row whose arm
  GeneEffect is missing (measured arm only) scores missing.
- **Scored**, per split, screen, held-out line and arm: both heads; each head's context-ablated control (the
  PARIS head reading each gene's frame mean GeneEffect in every line, one fit shared by the arms; the V head
  with each gene's V averaged over the reference lines);
  PARIS alone (the larger importance, label-free and the same in every line); pan-essentiality (the two genes'
  summed frame mean GeneEffect); A-blind (their summed GeneEffect in the line); pair identity (the pair's hit
  rate in the screen's training lines). AUPRC and its ratio to the positive rate, AUROC, precision and recall at
  the top 20, on all pairs and on the pairs whose call varies between the screen's training lines. Each head's
  AUPRC differences from the controls carry a two-way dyadic bootstrap interval (§7).
- **Result** ([record](../results/sl_stage_two_seed0/README.md)): pair identity wins everywhere. No arm's PARIS
  head beats its gene-mean ablation, measured GeneEffect included. The V head falls below its own ablation.
- **Not yet:** the bulk-stratum complementary model, MiT4SL's A549 test, and per-gene shares of the positives.

## 11. The modular SL backbone, round zero (2026-11-12)

`src/experiments/sl/conditional.py`, `configs/sl/conditional.yaml`, `hpc/run.sh sl-conditional`; the benchmark
harness (`hpc/run.sh sl-baselines`) scores its tables on the latest SL split (`benchmark_v2`, 17 validation and 16
test lines). The backbone has four slots. A later round changes one slot only, so each gain has one cause.

| Slot | Round zero | Later modules |
| --- | --- | --- |
| Line encoder | bridged pseudo-bulk expression | copy number and mutation; single-cell features |
| Dependency reader | the default linear expression model | pair-aware terms; a nonlinear encoder with per-gene weights |
| Context editor | "A lost": A's expression at the training side's 10th percentile, unchanged when lower | PIE's profile after A's loss |
| Pair scorer | the conditional score, then a logistic head | the training SL fraction as an input; a continuous target |

- **Reader.** The default linear expression model, fitted on the training side of the SL split. No SL validation or
  test line's GeneEffect enters the fit, and the run stops if one does. The labelled single-cell training lines are
  read out of fold (bridge and model fitted without their fold); every other line is read by the full fit. This
  fit replaces the production fit for stage two, which read the GeneEffect of most SL held-out lines. The code of
  the production fit is removed (`git show c15f2c9:src/experiments/linear_model/production.py`).
- **Conditional score** of a pair (A, B) in line c, in residual-SD units:
  `s(c, A, B) = −[ŷ(c with A lost, B) − ŷ(c, B)] − [ŷ(c with B lost, A) − ŷ(c, A)]`. An anchor list reads the first
  term only. The round-zero reader is affine in expression, so each term is A's fall in the line times the reader's
  response of B to A. Thus in round zero the line enters only through how far A falls: the ranking of an anchor
  list changes with the line only when A is already low. Since §12 the run reads each term from the reader's
  predictions of the line's edited row, which gives the same terms for an affine reader.
  A gene outside the expression space (or a drug anchor) cannot be edited: its term is 0, a tie. Such rows are
  not covered; the harness's Table 4 ranks the covered rows alone.
- **Context-ablated score.** The same score with the training-side mean profile in place of the line's profile.
  It has one value per pair in every held-out line.
- **Head.** Logistic regression on the training lines' genetic screens with both classes. Inputs: the two terms, the
  predicted GeneEffect and the expression of A and B in the line (0 for an anchor's A), and the design. Weights
  as the headline: each line equal, then its studies, then a study's screens, then the two classes of a screen.
  The penalty is chosen on validation recall in the top 10%; test is scored once. The context-ablated head reads
  the training-side mean profile.
- **Stage-one metrics** of the reader on the SL lines with GeneEffect, beside the same prediction with its lines
  permuted: per-line residual Spearman (the selector), per-gene residual Spearman, the residual skill score
  (within-gene R²) and calibration slope, the top-20 recall of each line's strongest dependencies, the count of
  selective genes with per-gene Spearman of at least 0.3, and the whole-line Pearson as a sanity row.
- **Ceilings.** Stage two: the agreement of two labels of one pair within a line across lists, and within a study
  across lines (the harness's `label_agreement`). Stage one: the agreement of two independent DepMap screens of one
  line, from DepMap's per-screen GeneEffect (on the H20; not measured in round zero, measured since §12).
- **Reading.** If the conditional score is above its context-ablated score on new pairs or on seen pairs whose
  label differs, the SL rule works in linear form. If it is at random, the reader does not see single genes, and
  pair-aware terms come first. If stage one is near its ceiling, the next rounds change the editor and the scorer,
  not the reader.
- **Result** ([record](../results/sl_backbone_round_zero_seed0/README.md)): the conditional score equals its
  context-ablated score (0.295 / 0.288 against 0.296 / 0.295, validation / test). The head (0.374 / 0.322) is the
  best model after the training SL fraction (0.524 / 0.495), but its gain over its ablation is small and
  gene-level. No model ranks the label-differs pairs above random. The equality of the conditional score and its
  ablation is by construction for an affine reader, so it does not put the reader first. Next: the buffer-aware reader
  ([spec](specs/2026-11-12-sl-buffer-aware-reader-design.md)): the reader gets each gene's buffer in the line (its
  paralogs and complex members), so that the response of B to the loss of A differs between lines.

## 12. The buffer-aware reader (2026-11-12)

`configs/sl/conditional_buffer.yaml` (reader: `configs/linear_model/buffer_aware_reader.yaml`), `hpc/run.sh
sl-conditional`; [spec](specs/2026-11-12-sl-buffer-aware-reader-design.md). This module changes one slot of §11, the
dependency reader. The line encoder, the context editor, the pair scorer and the head's inputs do not change.

- **Reader.** The default linear expression model with the partner block between the expression components and the
  data-selected genes (block set `partners_and_selected`, the same penalties). For gene B in a line the block reads
  the lowest expression among B's paralogs, their sum, the closest paralog's expression, the mean expression of B's
  complex members, and the fraction of B's partners that are low. The weights are fitted on GeneEffect of the
  training side. No SL label is read. The reader is not affine in expression.
- **Terms.** Each term is the reader's prediction of B on the line's row with A at `min(x_A, low_A)`, minus its
  prediction on the row as it is. An edit that does not change the row gives exactly 0. Each line and each lost
  gene is queried once. For an affine reader, the terms are equal to those of §11 (a test checks this). The
  context-ablated score reads the training-side mean profile, so it has one value per pair and design.
- **Partner pairs.** A score table marks a row `partner` when A is a paralog or a complex member of B in the
  reference tables of the partner block (for a combinatorial pair, also B of A). The harness reports every row on
  this subset, and on the rows where no gene is a dependency alone (measured GeneEffect of B, and of A for a pair,
  at or above −0.5; lines with GeneEffect only).
- **Paired differences.** The harness config names (scorer, control) pairs. For each pair the harness gives the mean
  per-line difference in recall in the top 10% with the line bootstrap of the difference from the training SL
  fraction, on all rows and on each stratum and subset.
- **Stage-one ceiling.** One DepMap screen's residual as the prediction of another screen's residual of the same line
  (the first two screens in ScreenID order), on the SL lines with two or more screens, with the reader's stage-one
  metrics.
- **Decision rule** (spec §4). If the conditional score is above its context-ablated score on the partner pairs (the
  interval above zero on validation, the same sign on test), the next module is the line encoder in each line's own
  genes. If not, the next module is the context editor (PIE's profile after A's loss).
- **Result** ([record](../results/sl_buffer_aware_reader_seed0/README.md)): a null result. On the partner pairs (15% of
  the held-out rows) the conditional score minus its context-ablated score is −0.004 [−0.018, +0.009] on validation
  and −0.004 on test; on all pairs −0.006 / −0.003. The partner block changes the scores of partner pairs (Spearman
  0.59 against the default reader; 0.9995 elsewhere), but not by line. The head on the new terms is the best model
  (0.383 / 0.328) and is not above its ablation. The stage-one metrics do not change (per-line residual Spearman
  0.183 / 0.194); two DepMap screens of one line agree at
  0.265 / 0.367 (4 and 8 lines; 0.246 on 124 training lines), so a reader of the true dependency can reach about the
  square root of that, about 0.5. On the partner rows that the reader can edit (19.5%), the difference is also null. By the decision rule, the next
  module is the context editor (PIE's profile after A's loss).

## 13. Two single-cell inputs (2026-11-13)

`hpc/run.sh sl-codetection`, `hpc/run.sh sl-conditional` with `configs/sl/conditional_wide.yaml`,
`conditional_codetection.yaml` and `conditional_codetection_shuffled.yaml`, then `hpc/run.sh sl-baselines
configs/sl/benchmark_single_cell_inputs.yaml`; [plan](specs/2026-11-12-pie-and-single-cell-plan.md), round C parts 1
and 3. Each part changes one thing of the §11 backbone and is its own run. The code of both parts is removed; read it
with `git show c15f2c9:src/experiments/sl/conditional.py` and `git show c15f2c9:src/experiments/prepare.py`.

- **Each line read in the genes it measures.** The config key `space_measured_share` (null: the §11 space, the genes
  that every held-out line measures in pseudo-bulk, 6,523) sets the reader's space to the bulk genes that at least
  this share of the labelled single-cell training lines measure. `conditional_wide.yaml` uses 0.5 (18,294 genes): the
  count falls between half and three quarters of the lines (18,302 at half, 17,142 at 75%), and at half or more a
  gene's bridge slope is fitted mostly on measured values. A held-out line's unmeasured value takes the training mean,
  as a training line's does. A row is covered only when its own line measures each gene it loses (the pseudo-bulk's
  mask before the fill). Known side effects: a filled value takes a rank slot in the per-line quantile normalisation,
  a rarely measured gene's bridge slope is fitted partly on filled values, and the expression components are fitted
  on rows with filled values.
- **A and B detected in the same cells.** Preparation (`prepare.py --codetection`) writes, for each SL split line with
  labelled rows and each of its pairs, the share of the line's cells with a count above 0 for both genes, the share
  expected under independence, `mean_i (1 − exp(−r_A L_i / T)) (1 − exp(−r_B L_i / T))` with `L_i` the cell's library
  and `T` = 10^4, both genes' detection shares, and the same after `shuffle_counts` (seed 0) permuted each gene's
  counts across the cells ([card](data/sl-codetection.md)). The cache holds the rate `r` from the line's mean profile
  and the rate matched to each gene's detection share; the head reads the matched version. The config key
  `codetection` (null, `real` or `shuffled`) adds two head inputs: the share and `log((k + 0.5) / (e + 0.5))`, with `k`
  and `e` the observed and expected counts of cells. A value that the source cannot give (a drug anchor, an unlisted
  gene) reads 0. The context-ablated head reads the training rows' mean of both inputs. This part uses the narrow
  space.
- **Rows** in the harness: the backbone in the narrow space (rerun), in each line's own genes, and its head with real
  and with shuffled co-detection, each with its context-ablated version; paired differences of each against the
  narrow backbone, against its ablation, and of the real against the shuffled co-detection.
- **Result** ([record](../results/sl_single_cell_inputs_seed0/README.md)): the narrow rerun reproduces §11. Read in
  its own genes, the reader covers 79.0% of the held-out rows (43.8% before) and its stage-one per-line residual
  Spearman rises to 0.207 / 0.197 (0.183 / 0.193), but the SL ranking does not: head −0.017 on test (+0.007 on
  validation), intervals across zero. Co-detection adds nothing beyond each gene's expression: the head with it minus
  the head with shuffled cells is +0.004 / +0.001, and the real log ratio hardly agrees with the shuffled one (0.047)
  at a median of 292 cells per line. By the plan's decision table, neither part joins the backbone.

## 14. The PIE editor (2026-11-13)

`src/experiments/sl/pie_pass.py` (`hpc/run.sh sl-pie-pass`, `.venv-pie`), `src/experiments/sl/pie_editor.py`
(`hpc/run.sh sl-pie-editor`), `configs/sl/pie_editor.yaml`, `configs/sl/benchmark_pie_editor.yaml`; plan
[round A](specs/2026-11-12-pie-and-single-cell-plan.md). The editor and the steps `measured`, `rescore` and `own_task` of
the pass are removed; read them with `git show c15f2c9:src/experiments/sl/pie_editor.py` and
`git show c15f2c9:src/experiments/sl/pie_pass.py`. This module changes one slot of §11, the context editor. The
reader (the default linear expression model of the backbone run), the line encoder, the conditional score and the
head's inputs do not change.

- **PIE's input.** The 86 screened SL lines (the lines of the backbone run's rows) in a PIE root of their own
  (`data/sl_pie/v1`). PIE's input is the mean over a line's cells of log1p CP10K, from the ladder's cell files. The
  decoded genes are the reader's 6,523 expression genes. The context text of a line is PIE's released Cellosaurus
  text where PIE has one; a line without text takes PIE's no-source path.
- **PIE's change.** The frozen cross-dataset checkpoint, DepMap source masked, predicts each line's profile change
  after each lost gene (gene A of a row, gene B of a combinatorial row; 13,950 genes with a PIE key) in every
  screened line: the expectation of its delta-p bins, a change of the mean over cells of log1p CP10K.
- **Units.** The reader's raw row is log1p CPM of the summed UMI. Each gene's change is multiplied by the slope of the
  least-squares line from PIE's input to the raw pseudo-bulk over the SL training lines with cells.
- **The row after the loss.** Raw pseudo-bulk plus the scaled change, then the reader's quantile normalisation, the
  line's bridge (its fold's for a labelled single-cell training line) and the reader. A term is B's prediction after
  minus before. With a zero change the row and the terms are the line's own (a test and a check on the run).
- **Rows.** PIE's profile of the line, and PIE's profile of another line (one seeded permutation of the screened
  lines, no line keeps its own), each as the conditional score and through the logistic head (the head fitted on the
  line's own terms, applied to the other line's). Each is reported on the rows the simple edit covers (0 elsewhere,
  as the simple edit, for the paired differences with it) and on every row PIE can edit.
- **Reference rows.** On the test lines Jurkat, HCT116 and HEK293T: the editor with the line's own measured
  Perturb-seq change (PIE's `delta_p`; Replogle for Jurkat, X-Atlas/Orion for HCT116 and HEK293T) against the change
  of another line (K562 for Jurkat; HEK293T and HCT116 for each other), on the rows whose lost genes both lines
  perturbed. These rows are references, not models.
- **PIE's own task.** On PIE's four Replogle folds (one line held out each): PIE's predicted response of the held-out
  line against the mean measured response to the same perturbation in the other lines, as Pearson and Spearman over
  genes of each (line, perturbation), on the measured response and on its deviation from that mean.
- **Decision** (plan, after round A). PIE's profile above the simple edit and above its permuted version: PIE keeps
  the editor job. PIE equal to its permuted version and the measured own-line profile above another line's: a
  line-specific PIE. The measured own-line profile equal to another line's: the profile after A's loss does not
  carry the line effect through this reader; repeat with the per-gene reader.

## 15. Line-specific signal in the labels (2026-11-19)

`src/experiments/sl/line_specificity.py`, `configs/sl/line_specificity.yaml`, `hpc/run.sh sl-line-specificity`. No
model is read. The question comes before any line-specific model: does the difference between lines in a pair's
screen score repeat?

- **Rows.** The genetic screens with both classes and a score, on the 77 lines of the SL split (every side; nothing is
  fitted): 47 studies, 1,737,816 (study, line, pair) values. A score becomes a percentile rank inside its screen,
  turned so that the study's SL calls are on the high side.
- **Inside a study** (14 studies with three or more lines): the share of the variance between pairs, for the rank and
  for the SL call. The remainder is the line-specific part plus noise.
- **Between two studies that share a line** (41 study pairs): the correlation over the common pairs of a line with the
  same line and with another line of the other study; the same-line advantage, that contrast with each screen's own
  level removed; and the repeat of the line-specific part, the correlation between the two studies of a pair's
  deviation from its mean over the shared lines (two shared lines or more, 12 study pairs). Bootstrap over pairs,
  2,000 draws. Each is given for the rank and for the SL call.
- **Result** (run `line_specificity_seed0_v2`, H20 port 30838, code `901bd09`, 9 s on 224 cores; outputs in
  `outputs/sl/line_specificity/line_specificity_seed0_v2/` on the host). Mean over the study pairs:

  | Value | Same line | Another line | Same-line advantage | Repeat of the line-specific part |
  | --- | ---: | ---: | --- | --- |
  | Rank | 0.141 | 0.127 | +0.049 [+0.017, +0.081] | 0.039 [−0.017, +0.093] |
  | SL call | 0.269 | 0.226 | +0.029 [+0.002, +0.065] | 0.060 [+0.006, +0.119] |

  The share of the rank variance between pairs is 0.66 in Harle 2025, 0.48 in Ito 2021, 0.42 in Flister 2025 (hybrid),
  0.28 in Klingbeil 2024 and 0.22 in Ebright 2026.
- **Reading.** A line-specific signal is there, and it is small between studies: the square root of the repeat puts
  the top score of a perfect model near 0.20 (rank) to 0.25 (call), against 0.50 for stage one's GeneEffect. The
  agreement between two studies is low even in the same line, so noise between studies limits this estimate. The
  advantage is clear between the paralog-library studies (Ito × Klingbeil +0.157 [+0.12, +0.20], Ebright × Klingbeil
  +0.364 [+0.20, +0.54], Ebright × Ito +0.302 [+0.16, +0.45]) and absent in most other study pairs.
- **Limit.** The label table holds one score for each pair and screen (constructs are merged), so the repeat inside
  one study, which is what the benchmark's metric needs, is not measured here; it needs the raw replicate files.

## 16. Options for a less noisy training target (2026-11-19)

`src/experiments/sl/target_options.py`, `configs/sl/target_options.yaml`, `hpc/run.sh sl-target-options`. Four ways
to make the training target less noisy are compared by one quantity, §15's repeat of the line-specific part between
two independent measurements. No model is read. The benchmark's labels are not changed; an option changes only what a
model trains on.

- **The continuous score in place of the SL call.** Two forms: the rank inside the screen, and the rank's top 10% as a
  ramp from 0 to 1 (0 below it).
- **The mean of several measurements.** Inside Harle 2025: the mean of two replicates against the third. Between
  studies: the share of the training lines' (line, pair) cells that two studies screened.
- **A weight from the measurement error.** Each pair's weight is the inverse of its mean variance in Harle's Table S4.
- **One score definition.** Ito 2021 and Klingbeil 2024 publish GEMINI; their score becomes the LFC of the double loss
  minus the LFC of each single loss (the other side a cutting control), for 101,447 of their 104,403 labelled rows.
- **Inside one study.** Harle's count matrix (Table S3) gives a score for each replicate, the same difference of LFCs;
  a replicate's SL calls are as many of its lowest scores as the line has SL calls. The mean of a line's replicate
  scores agrees with Harle's published score at Spearman 0.734 (output check).
- **Result** (run `target_options_seed0_v2`, H20 port 30838, code `0667a08`, 63 s; outputs in
  `outputs/sl/target_options/target_options_seed0_v2/` on the host). Repeat of the line-specific part, 95% bootstrap
  over gene pairs:

  | Setting | Rank | Top 10% of the rank, as a ramp | SL call |
  | --- | --- | --- | --- |
  | Two studies (12 study pairs) | 0.039 [−0.017, +0.093] | 0.116 [+0.049, +0.167] | 0.060 [+0.006, +0.119] |
  | Inside Harle, two replicates | 0.178 [0.162, 0.196] | **0.392** [0.353, 0.427] | 0.348 [0.313, 0.381] |
  | Inside Harle, mean of two replicates against the third | 0.225 [0.195, 0.255] | **0.498** [0.439, 0.549] | 0.435 [0.376, 0.490] |

  The weight: 0.130 to 0.134 for Harle against another study (7 study pairs), 0.178 to 0.162 inside Harle. One score
  definition, on the 16 study pairs with Ito or Klingbeil: same-line agreement 0.188 to 0.031, same-line advantage
  +0.059 [+0.028, +0.087] to +0.017 [−0.009, +0.043]. Several studies: 8,297 of 1,258,077 training cells (0.7%).
- **Reading.** The top of the rank as a continuous target repeats best, the plain rank worst: most pairs are not SL,
  and their order is noise. The mean of two measurements repeats better than one, but two studies share too few cells
  to use it, and a published score is already the mean of its replicates. The weight gives no gain. The simple common
  definition is worse than GEMINI. Inside one study the line-specific part repeats at 0.35 to 0.39 for one replicate,
  against 0.04 to 0.12 between two studies.
- **Limits.** One study has replicate data here; its replicates share the library, the guides and the cell population,
  so the value inside the study is an upper bound for the biology. The weight is per pair, not per pair and line. The
  common definition is the simplest one; a model-based score for all studies needs the raw counts. No model was
  trained on these targets.

## 17. The head trained on the top of each screen's rank (2026-11-19)

`head_target` in the `sl_conditional` config (`src/experiments/sl/conditional.py`): `call`, the screen's SL call, or
`ramp`, §16's best target. `configs/sl/conditional_buffer_ramp.yaml` is `conditional_buffer.yaml` (§12) with
`head_target: ramp`; the harness config is `configs/sl/benchmark_ramp_head.yaml`. The option is removed; read it with
`git show c15f2c9:src/experiments/sl/conditional.py`.

- **Target.** The rank of a row's score inside its screen, turned so that the study's SL calls are high, then its top
  10% as a ramp from 0 to 1 (0 below it). A row without a score keeps its call.
- **Fit.** The same logistic head and inputs. A row counts as SL with weight `target` and as negative with weight
  `1 − target`; the benchmark's weighting stays (every line equal, then its studies, its screens and the two classes of
  a screen). The penalty is chosen on validation recall in the top 10% of the calls, as before. Only the training
  target changes: validation and test read the labels as built.
- **Runs** (H20 port 30838, code `9652bb6`, CPU, 100 threads each, 9 min): `conditional_buffer_call_seed0` and
  `conditional_buffer_ramp_seed0`, then `benchmark_ramp_head_seed0`. The rerun of the head on the calls reproduces
  §12's row (0.394 / 0.361).
- **Result.** Recall in the top 10%, AUROC and AUPRC over the positive rate, in that order, mean over lines (17
  validation, 16 test):

  | Head on the buffer-aware reader's terms | Validation | Test |
  | --- | --- | --- |
  | Trained on the SL call | **0.394**, 0.743, 5.07 | 0.361, 0.716, 4.24 |
  | Trained on the SL call, context-ablated | 0.383, 0.741, 4.80 | 0.355, 0.717, 4.52 |
  | Trained on the top 10% of each screen's rank | 0.389, 0.743, 5.06 | **0.367**, 0.716, 4.20 |
  | Trained on the top 10% of each screen's rank, context-ablated | 0.377, 0.740, 4.77 | 0.356, 0.717, 4.45 |

  Paired differences in recall, 95% line bootstrap: ramp − call −0.005 [−0.014, +0.004] validation, +0.005 [−0.004,
  +0.018] test; ramp − its context-ablated version +0.012 [−0.009, +0.030], +0.011 [−0.014, +0.038]; on seen pairs
  whose label differs from the training lines, ramp − call +0.002 [−0.011, +0.018], +0.006 [−0.005, +0.017]. The
  reader's stage-one numbers on the SL lines with GeneEffect: per-line residual Spearman 0.183 validation (12 lines),
  0.194 test (11 lines).
- **Reading.** A null result: the head trained on the better target equals the head trained on the calls, and neither
  is above its context-ablated version. The head has seven inputs with one weight each for all pairs, fitted on 1.4
  million rows, so noise in the target averages out and the target is not what limits it. The line-specific part of
  the target (§16) can be used only by a reader that has capacity for each pair or gene. Validation still selects the
  head trained on the calls.

## 18. The gene-knowledge, cell-set model (2026-11-19)

`src/model/sl_embedding.py`, `src/experiments/sl/embedding.py`, `configs/sl/embedding.yaml`,
`hpc/run.sh sl-embedding`; the [plan](specs/2026-11-19-embedding-transfer-plan.md) gives the reasons. The question:
can a deep model beat the baselines on SL in held-out lines? Stage one is pretraining. Stage two reads the model's
gene-in-line embeddings, not its predicted GeneEffect. A better GeneEffect is not an aim.

- **Model.** Width 32.
  - *Gene vector:* `u_g = Σ_s P_s(k_gs) + r_g`. `k_gs` are frozen gene sources, each centred on its mean over the
    genes it covers: function text (`gene_text`), ESM C 600M protein (`esmc_600m`) and the STRING space
    (`string_space`). `P_s` is the stage-one gene encoder's projection. `r_g` is a free deviation for each gene, zero
    at the start and pulled to zero by weight decay.
  - *Line:* a basal mean token `t_0` (an MLP over the line's bridged pseudo-bulk, the SL backbone's basal input of §11; bulk
    RNA for a bulk-only line) and one token `t_i` for each cell (a linear map of its frozen Tx1-3B embedding, centred
    on the fit lines' mean cell). Any number of cells: at most `cells.per_step` drawn at a training step, none at the
    rate `cells.dropout`, all of them at scoring. A bulk-only line has `t_0` alone. With `cells.mean_token_dropout`
    (0 in every config before §25) a line that has cells at a training step loses `t_0` at that rate.
  - *Reading:* `α_g = softmax_i(q(u_g) · t_i / √32)` over the line's cells, `h_g(c) = t_0 + Σ_i α_gi t_i`,
    `V(g, c) = u_g ⊙ h_g(c)`, `z(g, c) = Σ_k V_k(g, c)`. The weights are normalised over the cells alone, so the
    order and the number of the cells do not change the output. The token maps end in a zero layer: the untrained
    model predicts `z = 0`, the gene mean.
  - *Pair head:* an MLP on `[V_A + V_B ; |V_A − V_B| ; V_A ⊙ V_B ; u_A ⊙ u_B ⊙ Σ_i w_i t_i² ; combinatorial]`, with
    `w_i` the product `α_Ai α_Bi` normalised over the cells. The score is the same for (A, B) and (B, A). An anchor
    that is not a gene of the model has a zero vector, so the row reads gene B alone.
- **Stage one.** Target `(GeneEffect − m_g) / σ_g`, mean squared error. Fit lines: the labelled single-cell training
  lines of the SL split (every lineage, as the stage-one frame) and the labelled bulk-only lines of the linear
  model's training side (without its dropped lineages), without every line that has an SL label and every line of
  such a line's patient. `m_g`, `σ_g`, the expression scaling and the cells' centre
  are fitted on the fit lines. The epoch kept has the lowest loss on the SL training lines with GeneEffect, which are
  out of sample. Thus the model reads every SL line, training or held out, out of sample, in one coordinate system.
  This track does not use the per-line residual Spearman as its selector (GeneEffect protocol §6), by the user's
  decision of 2026-11-19.
  §19 replaces this residual target with GeneEffect itself. With the residual target the early stop of the
  2026-11-19 runs kept the untrained model, so their stage two started from untrained weights.
- **Stage two.** Rows: the SL training lines' genetic screens with both classes. A step draws lines evenly and, in
  each line, rows at the benchmark's weights (§11: each line equal, then its studies, a study's screens, a screen's
  two classes); the loss is binary cross-entropy on the SL call. First the head trains on the frozen stage-one model.
  Then, from that state, the whole model trains with the GeneEffect loss kept at each weight of
  `stage_two.geneeffect_weights`. Validation recall in the top 10% selects the epoch, the rule of §8 the phase; test is scored
  once.
- **Outputs.** `scores/embedding.parquet` (one score per line, design and ordered pair) and the two tables of the
  basal-input controls (below) for the harness (`configs/sl/benchmark_embedding.yaml`), `predictions.parquet` (the model's GeneEffect of the SL lines with
  GeneEffect), `best.pt`, `metrics.json` and `results.md`: SL on training, validation and test; the stage-one numbers
  on the SL lines, beside those of the fit lines' gene mean alone; each phase's validation recall; stage one's loss
  per epoch.
- **Variant without basal cell tokens** (`configs/sl/embedding_mean_token.yaml`, `cell_embeddings: null`): the same model and
  training, every line on its basal mean token alone. The difference from the full model is what the cells add.
- **Variant with CellNet's cell embeddings** (`configs/sl/embedding_cellnet.yaml`): the same model and training with
  another frozen cell encoder. CellNet (arXiv:2610.21943, weights of the repository's release 0.1.5, Apache-2.0 code)
  draws each cell as an image; `hpc/cellnet/embed_lines.py` writes its native 768-wide readout for the same cells as
  the Tx1 cache, from raw counts, with genes matched by Ensembl ID. Nothing is known here about cancer cell lines in
  its pretraining data.
- **Basal-input controls.** The finished weights, scored again with each line's input replaced; no model is refitted.
  `mean_input`: the fit lines' mean expression and no cells, so the score reads the two genes alone and a pair has one
  score in every line (the context-ablated row of §8). `other_line`: the expression and the cells of another
  benchmark line, the next one in a seeded order. A run writes `scores/embedding_mean_input.parquet` and
  `scores/embedding_other_line.parquet`. The `--basal-input-controls` flag that wrote them for a finished run is removed
  (`git show c15f2c9:src/experiments/sl/embedding.py`).
- **Row sets of the harness** (`training_calls` in `src/experiments/sl/benchmark_baselines.py`, 2026-11-20). A pair
  is seen when the same study labelled it in a training line. The seen pairs divide by the calls of those training
  lines: no line called the pair SL, the lines differ, every line called it SL. No label of the held-out line defines
  these sets, and in the first and the third the training SL fraction is constant, so a ranking there comes from the
  genes or from the line. The two older strata (the label agrees with, or differs from, the training lines) read the
  held-out label: a score that follows the training lines is below random in the second one by its construction.
- **Not in these runs.** A row without pretraining and any other ablation of a module; a model refitted without the
  basal input; a perturbation model or perturbation data. The full model's run stops if a line with cells has no Tx1
  cache.
- **Runs** (seed 0, one GPU each, about two minutes of training). 2026-11-19: `embedding_seed0` (H20 port 30838, code
  `232b4f0`), `embedding_mean_token_seed0` (port 30757, `ad355ee`), `embedding_cellnet_seed0` (port 30757, `64dbc5c`)
  and `embedding_mean_token_slow_stage_one_seed0` (`configs/sl/embedding_mean_token_slow_stage_one.yaml`: stage one
  at a learning rate of 1e-4; port 30757, `232b4f0`). 2026-11-20: the basal-input controls of the full model and of
  the model without basal cell tokens (port 30838, `5500c8d`), then the harness run `benchmark_embedding_seed0_v3`
  (`2d57c51`). [Record](../results/sl_embedding_seed0/summary.html).
- **Result, all pairs.** Recall in the top 10%, AUROC and AUPRC over the positive rate, in that order, mean over lines
  (17 validation, 16 test):

  | Model | Validation | Test |
  | --- | --- | --- |
  | Gene-knowledge, cell-set model (Tx1-3B basal cell tokens) | 0.500, 0.787, 20.0 | 0.485, 0.774, 7.9 |
  | The same, context-ablated (the fit lines' mean input, no cells) | 0.509, 0.800, 16.7 | 0.498, 0.781, 8.0 |
  | Gene-knowledge model without basal cell tokens | **0.508**, 0.789, 17.5 | **0.501**, 0.776, 8.5 |
  | The same, context-ablated (the fit lines' mean input) | 0.460, 0.785, 8.3 | 0.485, 0.776, 7.7 |
  | Gene-knowledge, cell-set model with CellNet's cell embeddings | 0.486, 0.783, 9.8 | 0.473, 0.766, 8.0 |
  | Backbone head on the buffer-aware reader's terms (§12) | 0.394, 0.743, 5.1 | 0.361, 0.716, 4.2 |
  | Kebabci 2026 paralog classifier on stage one's predicted GeneEffect | 0.355, 0.656, 5.7 | 0.395, 0.664, 6.4 |
  | KG4SL | 0.367, 0.689, 3.4 | 0.338, 0.653, 3.0 |
  | Pan-essentiality (gene mean GeneEffect) | 0.380, 0.728, 4.5 | 0.297, 0.679, 3.5 |

  Paired differences in recall of the full model, 95% line bootstrap, validation / test: against Kebabci
  +0.145 [+0.090, +0.205] / +0.090 [+0.038, +0.145]; against KG4SL +0.133 [+0.059, +0.214] / +0.147 [+0.063, +0.228]; against the backbone
  head +0.106 [+0.051, +0.162] / +0.124 [+0.056, +0.195]; against pan-essentiality +0.121 [+0.001, +0.240] / +0.188 [+0.044, +0.329]; against
  the model without basal cell tokens −0.008 [−0.029, +0.015] / −0.016 [−0.052, +0.018]. CellNet's variant against the model
  without basal cell tokens: −0.023 [−0.054, +0.005] / −0.028 [−0.076, +0.007].
- **Result, seen and unseen lines and pairs.** Recall in the top 10%, each row set ranked inside it in each screen
  (validation / test; the training lines are in sample):

  | Model | Seen lines (training) | Unseen lines, seen pairs | Unseen lines, new pairs | Seen pairs that no training line called SL | Seen pairs, the training lines differ |
  | --- | --- | --- | --- | --- | --- |
  | Gene-knowledge, cell-set model (Tx1-3B basal cell tokens) | 0.782 | 0.518 / 0.514 | 0.475 / 0.354 | 0.388 / 0.375 | 0.411 / 0.564 |
  | The same, context-ablated | — | 0.532 / 0.521 | 0.461 / 0.427 | 0.338 / 0.366 | 0.424 / 0.592 |
  | Gene-knowledge model without basal cell tokens | 0.898 | 0.529 / 0.525 | 0.472 / 0.403 | 0.366 / 0.347 | 0.427 / 0.552 |
  | The same, context-ablated | — | 0.477 / 0.503 | 0.296 / 0.329 | 0.371 / 0.367 | 0.374 / 0.582 |
  | Backbone head on the buffer-aware reader's terms (§12) | 0.407 | 0.364 / 0.359 | 0.419 / 0.534 | 0.216 / 0.232 | 0.329 / 0.438 |
  | Kebabci 2026 paralog classifier on predicted GeneEffect | — | 0.355 / 0.412 | 0.330 / 0.411 | 0.229 / 0.303 | 0.371 / 0.564 |
  | KG4SL | — | 0.374 / 0.368 | 0.310 / 0.323 | 0.290 / 0.226 | 0.287 / 0.461 |
  | Pan-essentiality (gene mean GeneEffect) | 0.318 | 0.353 / 0.292 | 0.329 / 0.382 | 0.409 / 0.261 | 0.263 / 0.301 |
  | Random score | 0.093 | 0.101 / 0.119 | 0.224 / 0.220 | 0.071 / 0.095 | 0.230 / 0.225 |

  Held-out rows: seen pairs 311,834 (57.3%), of which no training line called the pair SL 290,388 (53.4%), the
  training lines differ 17,584 (3.2%), every training line called it SL 3,862 (0.7%; not shown, its random level is
  high); new pairs with both genes seen 231,745. The full model against Kebabci: seen pairs
  +0.163 [+0.093, +0.233] / +0.102 [+0.037, +0.165]; new pairs +0.145 [+0.012, +0.287] / −0.057 [−0.204, +0.077];
  pairs that no training line called SL +0.159 [+0.060, +0.304] / +0.072 [−0.021, +0.163]. The full model
  against pan-essentiality on the pairs that no training line called SL: −0.021 [−0.126, +0.077] / +0.114 [−0.026, +0.269].
- **Result, the line's input.** Paired differences in recall, validation / test. The full model minus its
  context-ablated version: all pairs −0.009 [−0.034, +0.020] / −0.013 [−0.048, +0.018]; seen pairs
  −0.013 [−0.034, +0.009] / −0.007 [−0.034, +0.022]; pairs that no training line called SL
  +0.050 [−0.043, +0.157] / +0.009 [−0.073, +0.104]; pairs on which the training lines differ
  −0.012 [−0.058, +0.033] / −0.028 [−0.116, +0.050]; new pairs +0.014 [−0.063, +0.109] / −0.073 [−0.317, +0.114].
  The full model minus itself on another line's input: all pairs +0.054 [+0.005, +0.120] / −0.011 [−0.042, +0.015]; pairs
  that no training line called SL +0.075 [+0.006, +0.153] / +0.072 [+0.003, +0.154]. The model without basal cell tokens
  minus its context-ablated version: all pairs +0.049 [+0.014, +0.088] / +0.016 [−0.012, +0.045];
  new pairs +0.177 [−0.024, +0.448] / +0.075 [−0.049, +0.230]; minus itself on another line's
  input: all pairs +0.053 [+0.001, +0.131] / +0.010 [−0.010, +0.031]; new pairs
  +0.005 [−0.037, +0.053] / +0.009 [−0.066, +0.113].
- **Result, training and stage one.** In all four runs the loss on the SL training lines is lowest at epoch 0 (1.0503,
  then 1.0725 for the full model and 1.0521 at the lower learning rate), so the untrained model is kept; the head on
  that frozen model scores 0.109 on validation, and the phase that trains the whole model is chosen. The slower stage
  one thus gives the scores of the model without basal cell tokens. Stage-one numbers of the full model on the SL lines with
  GeneEffect: per-line residual Spearman 0.033 validation (12 lines), 0.035 test (11 lines); the linear expression
  model gives 0.183, 0.194.
- **Reading.** A deep model is above every published baseline on all pairs, and every interval against a baseline is
  above zero. The gain does not come from the parts that the plan set out to test. GeneEffect pretraining gives
  nothing: the untrained model is kept, its embeddings are zero, and the result comes from the training of the whole
  model on the SL labels. The cells give nothing: the model without basal cell tokens is the highest row. From the training
  lines to unseen lines the recall falls by a third, and from seen pairs to new pairs it falls again, most on test,
  where the difference from Kebabci is not above zero. On the pairs that no training line called SL the model ranks
  the held-out line's SL pairs above random and above Kebabci on validation, so it does not only copy the training
  lines' calls; but its context-ablated version and pan-essentiality, which read no line, score the same there. The
  full model does not read the line: with its basal input taken away it scores the same on all pairs and in every row
  set, also where the training lines differ. A wrong line's input lowers its score on the pairs that no training
  line called SL, so the score depends on the input, but the right line is not above no line. The model without
  basal cell tokens is above its context-ablated version on validation and not on test, and its gain over the mean input
  on new pairs is the same with another line's input. Thus no row here is context evidence (§8): the score is a
  score of the gene pair. The open parts are a stage one that learns something that transfers to the SL lines, a
  model that must use the line to fit the training lines, and new pairs.

## 19. The direct GeneEffect target and the line term (2026-11-20)

`src/model/sl_embedding.py`, `src/experiments/sl/embedding.py`, `src/experiments/sl/gene_in_line.py`, the four
configs below, `configs/sl/benchmark_line_term.yaml`, `hpc/run.sh sl-embedding`; the
[plan](specs/2026-11-20-line-term-and-direct-target-plan.md) gives the reasons. The question: do a line's single
cells make the SL score change with the line, and does that change hold in unseen lines? This section changes two
parts of §18. All other parts of §18 stay.

- **Stage one.** The target is GeneEffect itself, `(GeneEffect − c) / s`, mean squared error. `c` and `s` are one
  centre and one scale, shared by every gene: the mean and the SD of all the fit lines' values (`target_scale`). The
  model must learn how essential each gene is, and how a gene differs between lines. The bias of the basal-mean-token map
  gives a term that is the same in every line. The fit lines and the early stop do not change: the epoch kept has the
  lowest loss on the SL training lines, which stage one does not fit. The untrained model predicts one value for
  every gene. In the runs of 2026-11-20 its loss was 1.0224 and the kept epoch (1 or 2) had 0.196 to 0.207, so stage
  two started from trained weights. The code has no residual target. Its rows are the finished runs of 2026-11-19 (§18).
- **The line term.** The SL score of a row (line `c`, pair A, B) is

  ```text
  s(c, A, B) = f(c, A, B) + D(c, A, B) − mean over r in R of D(r, A, B)
  ```

  - `f(c, A, B)`: the model's own score, the pair head of the chosen phase read in line `c` (its tokens, all its cells
    at scoring). At a training step, `f` and `D` of the row's line read the same drawn tokens.
  - `D(r, A, B)`: the line head, a second MLP. It reads the pair head's input for the pair in line `r` and the
    gene-in-line features of A and B in line `r`. Its last layer starts at zero, so the untrained line term is 0.
  - `R`: the SL training lines with training rows (genetic screens with both classes). At a training step, `R` is a
    draw of `line_term.reference_lines` of them, with replacement. At scoring, `R` is all of them, with all their cells.
  - The line term trains last, on the chosen phase, with binary cross-entropy on `s` and the rows of stage two. Only
    the line head and its input projections train, so `f` does not change. Validation recall in the top 10% of `s`
    selects the epoch (`line_term.max_epochs`, `patience`, `learning_rate`).
  - The line term is a deviation from the SL training lines' mean. Thus the gene pair alone cannot fill it. The
    line's gain is `s − f`.
  - Changed on 2026-11-20 after the first runs: the base was the pair score on the mean input; that score is weak for
    a model that reads the line (recall in the top 10% of 0.466 / 0.430 against 0.553 / 0.496 for the model with
    Tx1-3B basal cell tokens), and the line term on it scored 0.288 / 0.279.
- **Gene-in-line features.** Each source gives one vector for each (line, gene). A linear projection takes it to
  width 32, the sources are summed to `e_g`, and the line head reads `[e_A + e_B ; |e_A − e_B| ; e_A ⊙ e_B]`.
  - *Own expression* (`line_term.own_expression`): the line's scaled bridged pseudo-bulk value of the gene and a
    presence flag, built at load time.
  - *Tx1-3B gene level* (`gene_in_line.tx1_gene`): the mean over the line's cells of Tx1-3B's contextual embedding of
    the gene (2,560 wide) and the share of the cells whose input sequence holds the gene.
  - *PIE change* (`gene_in_line.pie_change`): PIE's predicted change of the line's profile after the gene's loss, in
    64 components fitted on the SL training lines.
  - The caches are written by `hpc/run.sh sl-gene-in-line configs/sl/gene_in_line.yaml --steps tx1_gene --shard I/N`
    (one process for each GPU) and `hpc/run.sh sl-gene-in-line configs/sl/gene_in_line.yaml --steps pie_change` under
    `data/sl_gene_in_line/v1/` ([card](data/gene-in-line-features.md)). Each cache holds `genes.json` and one
    `<ModelID>.npy` for each line (genes × width, float16, a NaN row where the line has no value). Each column is
    centred and scaled on every SL training line with benchmark rows. A gene without a value reads zeros and a
    presence flag of 0. The run stops if a line with benchmark rows has no file in a cache, or if a scaled value is
    outside the float16 range.
- **Rows of the study.** One config each, seed 0, run id `<config name>_seed0_v2` (the `_seed0` runs of 2026-11-20
  used the old base, the pair score on the mean input). The configs are
  `configs/sl/embedding.yaml` with a `line_term` section (8 reference lines, at most 30 epochs, patience 5, learning
  rate 1e-3, own expression on):

  | Config (`configs/sl/`) | Basal cell tokens | Gene-in-line features |
  | --- | --- | --- |
  | `embedding_direct.yaml` | Tx1-3B | own expression |
  | `embedding_direct_mean_token.yaml` | none | own expression |
  | `embedding_direct_pie_change.yaml` | Tx1-3B | own expression, PIE change |
  | `embedding_direct_tx1_gene.yaml` | Tx1-3B | own expression, Tx1-3B gene level |

  The rows with the residual target are the finished runs `embedding_seed0`, `embedding_mean_token_seed0` and
  `embedding_cellnet_seed0` (§18). They are not run again; they are the rows without pretraining.
- **Outputs.** Each run writes five score tables under `outputs/sl/embedding/<run id>/scores/`:
  `embedding.parquet` (the model of the chosen phase), `embedding_mean_input.parquet` and
  `embedding_other_line.parquet` (the basal-input controls of §18), `embedding_line_term.parquet` (`s`) and
  `embedding_line_term_other_line.parquet` (`s` with `f` and `D` read in another line, the next one in a seeded order;
  `R` does not change). `metrics.json` has two keys for the line term: `sl_line_term` (SL metrics of `mean_input`,
  `line_term` and `line_term_other_line`) and `line_term` (the validation recall and the history of each epoch).
  Both are null without a line term. `results.md` reports the line term in its own SL table and after the phases of stage two. A `best.pt` written before
  this change has no line head and does not load; the finished runs keep their score tables.
- **Measures** (`configs/sl/benchmark_line_term.yaml`; scorer keys `direct`, `direct_mean_token`,
  `direct_pie_change`, `direct_tx1_gene`, each with `_mean_input`, `_other_line`, `_line_term` and
  `_line_term_other_line`). Recall in the top 10%, AUROC and AUPRC over the positive rate, on all pairs, validation
  and test. Validation selects; test is scored once.
  - *The line's gain:* in each run, the model with the line term minus the context-ablated model, minus itself on
    another line's input, and minus the model without the line term.
  - *What the cells add:* Tx1-3B basal cell tokens minus no basal cell tokens (`direct` against `direct_mean_token`, with and
    without the line term); the PIE row and the Tx1-3B gene-level row minus `embedding_direct`, with the line term.
  - *What pretraining on the direct target adds:* `direct` and `direct_mean_token` minus the finished runs of
    2026-11-19 with the same inputs (`embedding`, `embedding_mean_token`).
  - The model with the line term minus Kebabci's paralog classifier on predicted GeneEffect.
  - The same differences on the harness's row sets: pairs on which the training lines differ, pairs that no training
    line called SL, new pairs. The stage-one numbers of each model come after the SL tables.
- **Limits.** The direct target is mostly the gene mean: the line-specific part gets a smaller share of the gradient,
  and the early stop mostly follows the fit of the gene means. The row set "the training lines differ" has 13 / 10
  held-out lines, so a gain below about 0.05 will not show. The line-specific part of the labels repeats at 0.35 to
  0.39 inside Harle 2025 and at 0.04 to 0.12 between two studies (§15, §16). PIE was trained on 42 of the project's
  lines. A549 (ACH-000681) is one of them; it is a training line of the SL split. Which SL validation or test lines
  are among the 42 is not recorded. Tx1-3B's exposure to the project's lines is not recorded.
  In these runs one SL training line, ACH-000696, had no Tx1-3B gene-level value and degenerate Tx1-3B cell
  embeddings: its raw file lists Ensembl IDs with a version suffix, which Tx1-3B's vocabulary does not hold
  ([card](data/gene-in-line-features.md)). It is one of the 53 SL training lines of the feature scaling. Its
  Tx1-3B caches were encoded again on 2026-11-23 (code `63f5010`), and the three runs that read them were trained
  again (`_seed0_v3`, harness `benchmark_cache_repair_seed0`; the run without basal cell tokens, trained again, gives the
  same scores to the last digit). No conclusion changes: the model scores 0.553 / 0.499, each new − old difference is
  inside ±0.02 (intervals across zero except the mean-input control on validation, −0.009), and the model minus the same weights on the mean input is +0.100 / +0.069
  ([record](../results/sl_line_term_seed0/summary.html), Table 11).
- **Not in this study.** CellNet's gene-level outputs, in-silico deletion with Tx1-3B, adapter training of Tx1-3B,
  and any other foundation model.
- **Runs** (seed 0, 2026-11-20, [record](../results/sl_line_term_seed0/summary.html)). Caches on H20 port 30838:
  `pie_change` (code `d4d1784`; 86 lines, 64 components fitted on 200,000 vectors of the 53 SL training lines) and
  `tx1_gene` (code `f6e242f`; 86 lines, at most 256 cells each, four GPUs, about 30 s for each line). Runs on port
  30757, code `4ad7dd4`, one GPU each: `embedding_direct_seed0_v2`, `embedding_direct_mean_token_seed0_v2`,
  `embedding_direct_pie_change_seed0_v2`, `embedding_direct_tx1_gene_seed0_v2`; then the harness run
  `benchmark_line_term_seed0_v2`. The two `_seed0` runs (code `d4d1784`) used the first base of the line term.
- **Result, all pairs.** Recall in the top 10%, validation / test, mean over lines (17 / 16):

  | Model | Model | On the mean input | On another line's input | With the line term |
  | --- | --- | --- | --- | --- |
  | Direct target, Tx1-3B basal cell tokens; own expression in the line term | 0.553 / 0.496 | 0.466 / 0.430 | 0.512 / 0.490 | 0.553 / 0.497 |
  | Direct target, no basal cell tokens; own expression in the line term | 0.545 / **0.505** | 0.398 / 0.399 | 0.485 / 0.471 | 0.549 / **0.505** |
  | Direct target, Tx1-3B basal cell tokens; PIE change in the line term | 0.553 / 0.496 | 0.466 / 0.430 | 0.512 / 0.490 | **0.555** / 0.501 |
  | Direct target, Tx1-3B basal cell tokens; Tx1-3B gene embeddings in the line term | 0.553 / 0.496 | 0.466 / 0.430 | 0.512 / 0.490 | 0.507 / 0.484 |
  | Residual target, Tx1-3B basal cell tokens (§18) | 0.500 / 0.485 | 0.509 / 0.498 | 0.447 / 0.496 | — |
  | Residual target, no basal cell tokens (§18) | 0.508 / 0.501 | 0.460 / 0.485 | 0.456 / 0.491 | — |

  Paired differences, 95% line bootstrap, validation / test:
  - Direct minus residual target: +0.052 [+0.019, +0.088] / +0.011 [−0.027, +0.055] with basal cell tokens;
    +0.036 [+0.009, +0.067] / +0.004 [−0.018, +0.025] without. The gain holds on validation only.
  - The model with the line term minus its row on the mean input: +0.088 [+0.049, +0.128] / +0.067 [+0.015, +0.119]
    with basal cell tokens; +0.150 [+0.090, +0.218] / +0.107 [+0.039, +0.183] without. Minus its row on another line's
    input: +0.045 [+0.007, +0.083] / +0.012 [−0.007, +0.030] with basal cell tokens;
    +0.062 [+0.032, +0.099] / +0.032 [+0.005, +0.067] without. The score reads the line; against another line's
    input the test interval is above zero only without basal cell tokens.
  - The line term minus the model: +0.001 [−0.005, +0.006] / +0.001 [−0.004, +0.005] (own expression);
    +0.002 [−0.001, +0.005] / +0.005 [−0.000, +0.010] (PIE change);
    −0.046 [−0.073, −0.018] / −0.012 [−0.035, +0.007] (Tx1-3B gene embeddings). The line term adds nothing, and with
    the Tx1-3B gene embeddings it fits the training lines (recall 0.914) and lowers validation.
  - Basal cell tokens minus no basal cell tokens: +0.008 [−0.011, +0.027] / −0.009 [−0.039, +0.020].
  - The model with the line term minus the Kebabci classifier: +0.198 [+0.121, +0.274] / +0.102 [+0.054, +0.149].
- **Result, row sets** (the model with Tx1-3B basal cell tokens; recall in the top 10%, validation / test). Seen pairs
  0.560 / 0.520; new pairs 0.548 / 0.518 (residual target 0.475 / 0.354; the difference is
  +0.073 [−0.010, +0.159] / +0.164 [−0.048, +0.413]); pairs that no training line called SL 0.443 / 0.330; pairs on
  which the training lines differ 0.438 / 0.627. On the pairs on which the training lines differ, the model with the
  line term minus its row on the mean input is +0.142 [+0.029, +0.255] / +0.211 [+0.121, +0.288], and minus its row on
  another line's input −0.025 [−0.095, +0.036] / +0.029 [−0.002, +0.059].
- **The first base of the line term.** With `p`, the pair score on the mean input, as the base (the `_seed0` runs),
  the model with the line term scored 0.288 / 0.279 with basal cell tokens and 0.277 / 0.314 without, below `p` itself
  (0.466 / 0.430 and 0.398 / 0.399). `p` is a weak base for a model that reads the line, and a deviation with zero
  mean over the lines cannot repair it.
- **Stage one, for the record.** Per-line residual Spearman of the model's GeneEffect on the SL lines:
  0.033 / 0.033 with basal cell tokens and 0.070 / 0.070 without. It decides nothing.
- **Reading.** Stage one on GeneEffect itself gives stage two trained weights: the head on the frozen pretrained model
  scores 0.425 (0.464 without basal cell tokens) on validation, against 0.109 in §18. The score now changes with the line.
  The all-pairs gain over the residual target holds on validation and not on test. A line term on gene-in-line
  features of the cells adds nothing; basal cell tokens add nothing. One seed.

## 20. The cross-line loss and local gene-in-line data (2026-11-24)

`src/model/sl_embedding.py`, `src/experiments/sl/embedding.py`, `src/experiments/sl/gene_in_line.py`,
`src/experiments/sl/benchmark_baselines.py`, the five configs below, `configs/sl/benchmark_cross_line.yaml`;
the [design](specs/2026-11-24-context-specific-sl-architecture-design.md) (§5, §6) gives the reasons and the
[plan](specs/2026-11-24-cross-line-loss-plan.md) the code changes. The question: does a loss that the gene pair
alone cannot lower make the score follow the line, and does that hold in unseen lines? The model, stage one and the
score `s = f + D − mean over R of D` are those of §19.

- **The cross-line loss** (`line_term.cross_line: {weight, examples_per_step}`, `null` for none). An example is two
  SL training lines of one study with a training row for the same pair and design: one line called the pair SL
  (`c⁺`), the other did not (`c⁻`). The loss is `softplus(−[s(c⁺) − s(c⁻)])`; the mean over `R` is the same in the
  two lines and cancels, so it is computed on `f + D`. A score that is the same in every line gives `log 2` on every
  example. A step draws `examples_per_step` examples, each from a study drawn evenly; the loss is added to the
  binary cross-entropy on `s` at `weight`. The run stops if no study has an example.
- **Two training modes** (`line_term.joint`). `false`: the line term trains last on the frozen model, as in §19.
  `true`: in the phase that trains the whole model, the score is `s` and the model, the pair head and the line term
  train together on the binary cross-entropy, the cross-line loss and the GeneEffect loss; no separate line-term
  phase follows. Validation recall in the top 10% of `s` selects the epoch, the rule of §8 the phase.
- **What the line head reads** (`line_term.input`). `model`: the pair head's input (the line's tokens and the free
  gene deviation `r_g`) and the gene-in-line features, as in §19. `genes`: the gene vectors of the frozen sources
  alone (the gene encoder's output without `r_g`) and the gene-in-line features,
  `[u⁰_A + u⁰_B ; |u⁰_A − u⁰_B| ; u⁰_A ⊙ u⁰_B ; combinatorial ; e_A + e_B ; |e_A − e_B| ; e_A ⊙ e_B]`, so the
  deviation must go through features of the two genes in the line. The reason is §19's record: a line term with
  capacity fitted the training lines.
- **New gene-in-line caches** (`hpc/run.sh sl-gene-in-line configs/sl/gene_in_line.yaml --steps <step>`, CPU;
  [card](data/gene-in-line-features.md)). Each is read as §19's caches are: columns scaled on the SL training lines
  with benchmark rows, one presence flag for each (line, gene). `wide_expression`: `log1p(CP10K)` of the line's
  pseudo-bulk over the 19,277 source genes without the bridge, and a flag for a value at or below the gene's 10th
  percentile over the SL training lines. `cell_spread`: the share of the line's cells that detect the gene, and its
  SD minus the depth-expected SD. `paralog_buffer`, `complex_buffer`, `partner_low`: the partner columns of the
  linear model's `knowledge_features` on the wide expression. `depmap_mutation`: DepMap's damaging and hotspot
  mutation values. `depmap_copy_number`: DepMap's `log2(relative copy number + 1)` and a flag for a log2 ratio
  below −0.8. A line without the source has a file of absent rows. The basal mean token still reads the 6,523 bridged
  genes.
- **Measures added to the harness.**
  - *The other-line control over four lines* (`eval.other_lines: 4`, harness `scorer_means`): the score is read in
    the input of each of four seeded other benchmark lines, and the control's metrics are the mean over the four.
  - *Cross-line ordering* (harness `cross_line_ordering`): over the examples as above with both lines on one side
    (training, validation or test), the share with `s(c⁺) > s(c⁻)` (a tie counts one half), mean over studies, with
    an interval from resampling gene pairs inside each study. A score that is the same in every line gives exactly
    0.5. Both lines are held out because a training line's score is in sample. The table also gives the number of
    examples and studies on each side.
  - *Two metrics with the same random value in every screen* (since 2026-11-25, harness run `_v2`). *Recall at 10%
    false positives*: the share of a screen's SL pairs above the top 10% of its other pairs (a tie block counts in
    part); a random ranking gives 0.10 at every positive rate, where recall in the top 10% gives the positive rate
    when it is above 0.10. *Chance-corrected AUPRC*: (AUPRC − positive rate) / (1 − positive rate), 0 for a random
    ranking and 1 for a perfect one; it replaces AUPRC over the positive rate in the harness, whose top value was
    1 / positive rate. Both are averaged over screens, studies, then lines. The harness report gives the four ranking
    metrics on the two test sets in one table (§22); the cross-line ordering has its own table.
  - *NDCG in the top 10% replaces recall at 10% false positives* (2026-12-02, by the user's decision; code
    `positive_ranks`). The two recalls ranked the scorers almost the same (Spearman 0.94 over the 41 scorers of the
    head study and the line-context study, on test), so the second one added little. NDCG in the top 10% is the recall
    in the top 10% with each top place weighted by 1 / log2(place + 1): the order inside the top 10% counts. It is
    divided by the value of a perfect ranking (the positives in the first places), so a perfect ranking gives 1; a tie
    block shares its places, and the last top place counts in part, as in the recall. The reports name and order the
    four metrics as `model-status.html` does: normalized AUPRC (the chance-corrected AUPRC above), AUROC, recall @ top
    10%, NDCG @ top 10%. A record written before this date holds `recall_fpr10` and no `ndcg_top10`.
- **Rows of the study.** One config each, seed 0, run id `<config>_seed0`, without basal cell tokens; each row is the row
  above with one change:

  | Config (`configs/sl/`) | The change |
  | --- | --- |
  | `embedding_direct_mean_token.yaml` (finished, §19) | the reference |
  | `cross_line_frozen.yaml` | the cross-line loss (weight 0.5, 256 examples at a step); the line term trains last |
  | `cross_line_joint.yaml` | `joint: true` |
  | `cross_line_genes_input.yaml` | `input: genes` |
  | `cross_line_wide.yaml` | the wide caches in place of the bridged own expression (the scRNA-only row) |
  | `cross_line_depmap_dna.yaml` | DepMap mutations and copy number (the multi-omic row) |

- **Not in this study.** The 36 bulk-only lines with a two-class genetic screen as training lines (32 labelled, 4
  unlabelled bulk lines of the split; `benchmark_rows` drops them), Tx1-3B basal cell tokens, the ramp target, and every
  deferred part of the design (§7 there).
- **Limits.** The line-specific part of the labels repeats at 0.35 to 0.39 inside one study (§16), which bounds the
  ordering; its top value is not measured. One seed.
- **Result** (2026-11-24, [record](../results/sl_cross_line_seed0/summary.html)). Recall in the top 10% of the five
  runs is 0.525 to 0.555 validation / 0.495 to 0.524 test, equal to the reference (0.549 / 0.505; the loss with the
  line term trained last minus it +0.006 [−0.023, +0.035] / +0.008 [−0.027, +0.045]). Own input minus another line's
  input (mean over four lines) is positive in every run (+0.027 to +0.052 / +0.026 to +0.062). The cross-line
  ordering is 0.74 to 0.99 on the training lines and 0.50 to 0.55 on held-out lines; no run is above 0.5 on
  validation and on test, and the reference on another line's input reaches 0.572 on test. The loss fits (line,
  pair) on the 44 training lines and does not carry to unseen lines.
- **Runs** (seed 0, 2026-11-24, code `b2de0c9`, H20 port 30838). The seven cache steps ran on CPU (about 6 s for
  each cell-file step); their counts are in the [card](data/gene-in-line-features.md): every one of the 86 labelled
  lines has a cell file, 79 have DepMap mutation calls and 65 have DepMap copy number. The reference run's four
  other-line controls were written from its `best.pt`. The five runs were started with `--device cpu`, because
  every GPU of both containers was in use by another project; the harness run `benchmark_cross_line_seed0` starts
  when the five runs have finished. No result yet.

## 21. More training lines, a wide basal mean token and pair-in-line features (2026-11-25)

`src/experiments/sl/embedding.py`, `src/model/sl_embedding.py`, `src/experiments/sl/gene_in_line.py`,
`src/experiments/sl/target_options.py`, the three configs below, `configs/sl/benchmark_context_rows.yaml`; the
[design](specs/2026-11-24-context-specific-sl-architecture-design.md) (§5.4, §5.5, §6) gives the reasons. §20 left
one row of the study and two local changes open. Each is one config here. A defect of the wide caches was found
first, so the base of the three rows is the wide row of §20 on corrected caches (`cross_line_wide_v2.yaml`), and
each row is that base with one change. The question of each row is the question of §20: does the score order a pair
between two unseen lines?

- **The corrected silenced flag** (cache root `data/sl_gene_in_line/v2`, `cross_line_wide_v2.yaml`). The caches of
  §20 took each gene's 10th percentile over all SL training lines with a cell file, and a gene that one of those
  lines does not measure got no percentile. Its silenced flag was then 0 in every line, and it did not count as a
  low partner: 5,032 of the 18,905 genes with a value could have the flag (3.5% of the values had it; 10% is the
  definition on the training lines). Since 2026-11-25 the percentile is over the training lines that measure the
  gene (`low_threshold`). The v2 root holds the caches written with it; the v1 root keeps the caches that the runs
  of §20 read. The expression values and the paralog and complex buffers are the same in the two roots; the
  silenced flag of `wide_expression` and `partner_low` differ.

- **The bulk-RNA training lines** (`bulk_training_lines: true`, `cross_line_80_lines.yaml`). The split file's
  bulk-only lines (`bulk_labelled`, `bulk_unlabelled`) with a labelled row join stage two's training lines: 37
  lines, of which 36 have a genetic screen with both classes (32 labelled, 4 unlabelled; 80 training lines with
  such a screen in place of 44). They share studies with the single-cell training lines (Flister 2025, Klingbeil
  2024, Ito 2021, Ebright 2026, Najm 2023, Harle 2025) and add Chan 2025, so they add cross-line examples to those
  studies. Such a line has no cells.
  - *The basal mean token* reads the line's DepMap bulk RNA on the basal mean token's genes, quantile-normalised to the training
    side's profile, as stage one's bulk-only fit lines are. 5 of the 36 lines are myeloid lines, which the linear
    model's training side leaves out, so the runner reads the bulk matrix for these lines itself.
  - *The wide expression* (`wide_expression`, and the buffer caches on it) is the bulk RNA mapped onto the
    pseudo-bulk gene by gene: a least-squares line for each gene, fitted on the SL split's training lines that have
    a cell file and bulk RNA (410 lines); a mapped value below 0 is 0. `cell_spread` is absent. The 10th percentiles
    stay those of the SL training lines with a cell file, so the caches of the other lines do not change.
  - *Stage one does not change.* Its fit lines hold no line with an SL label (928 lines), and its early-stop lines
    are single-cell lines.
  - *What the row does not show.* The model can tell these lines from the single-cell lines (no spread over cells,
    another kind of expression), so the row reads as "more lines of another kind", not as a clean sample-size
    effect. The harness reads the split's 44 training lines alone: a held-out pair that only the bulk-RNA lines
    hold is a new pair in the harness, and the run's `results.md` gives the count of such rows. Another line's
    input in the other-line control can be a bulk-RNA line's.
- **The wide basal mean token** (`space_measured_share: 0.5`, `cross_line_wide_token.yaml`). The basal mean token reads the
  bulk genes that at least half of the labelled single-cell training lines measure in pseudo-bulk (about 18,300),
  not the 6,523 genes that every held-out line measures (`null`). It is the space of §13
  (`conditional_wide.yaml`): a value that a line does not measure takes the training mean, the bridge is fitted on
  the same genes, and stage one's bulk-only fit lines read the same genes of their bulk RNA. Stage one trains again
  in the run, as in every run.
- **The pair-in-line features** (`line_term.pair_in_line: true`, `cross_line_pair_in_line.yaml`;
  `src.model.sl_embedding.pair_in_line`). The gene-in-line features describe each gene alone; these 12 values
  describe the pair in the line, and the line head reads them beside its other inputs:
  - the largest and the mean wide expression of each gene's paralogs other than the pair's other gene (for a
    paralog pair, the buffer that is left when both genes are lost), as the sum and the absolute difference over
    the two genes, and the number of the two genes that have such a paralog;
  - over the partners that A and B share (paralogs and CORUM co-members of both): their mean wide expression, the
    share of them that is silenced, their mean predicted dependency, and whether there is one;
  - silenced(A) × z(B) + silenced(B) × z(A), where z is the predicted dependency;
  - for an anchor row (A is the anchor): silenced(A) × z(B) and z(B).

  The expression and the silenced flag are those of the `wide_expression` cache. The paralog and complex tables are
  the linear model's reference tables (at most 10 paralogs for each gene). The predicted dependency is the model's
  own stage-one output for the gene in the line, read without a gradient: it is out of sample for every SL line.
  A partner counts only where the line measures it. The features are the same for (A, B) and (B, A) on a
  combinatorial row. No STRING partner list is read, and no linear-model GeneEffect (that needs a wide linear model
  refitted without every SL line).
- **The top of the cross-line ordering** (`sl-target-options`, Table 2 of its report). Inside Harle 2025, the SL
  calls of one replicate are the labels and the score of another replicate is the score (the six ordered pairs of
  replicates), and the mean of replicates 1 and 2 is scored against the calls of replicate 3. The value is the
  ordering that a second measurement of the same lines reaches: a model that follows the line cannot be expected
  above it in this study. The benchmark's own calls come from the three replicates together, so their noise is
  below one replicate's, and the true top is at or above the value with the mean of two.
- **Rows.** One config each, seed 0, run id `<config>_seed0`:

  | Config (`configs/sl/`) | The one change |
  | --- | --- |
  | `cross_line_wide_v2.yaml` | against `cross_line_wide.yaml` of §20: the v2 caches (the base of the next rows) |
  | `cross_line_80_lines.yaml` | `bulk_training_lines: true` |
  | `cross_line_wide_token.yaml` | `space_measured_share: 0.5` |
  | `cross_line_pair_in_line.yaml` | `line_term.pair_in_line: true` |
- **Result** (2026-11-26, [record](../results/sl_context_rows_seed0/summary.html); runs on H20 port 30757, code
  `b54b426`, harness run `benchmark_context_rows_seed0`). Recall in the top 10%, validation / test: v2 base 0.511 /
  0.488, bulk-RNA training lines 0.525 / 0.498, wide basal mean token 0.528 / 0.497, pair-in-line features 0.504 / 0.493.
  Each change minus the v2 base is within ±0.017 and every interval includes zero; the v2 caches minus the v1 caches
  −0.014 [−0.049, +0.017] / −0.008 [−0.061, +0.061]. Every row is above the Kebabci classifier on predicted
  GeneEffect (+0.093 to +0.103 on test) and none is above the cross-line loss row of §20 (0.555 / 0.514). Own input
  minus another line's input (mean over four lines) is positive in every row (+0.026 to +0.049 / +0.015 to +0.044;
  test interval clear of zero for the wide basal mean token only). The wide basal mean token makes the score depend most on its
  input (minus the mean input +0.189 / +0.156). The line term adds at most +0.013. Cross-line ordering on held-out
  lines: v2 base 0.554 [0.521, 0.585] / 0.595 [0.551, 0.635], the first row above 0.5 on both splits beyond the
  interval over gene pairs; bulk-RNA lines 0.580 / 0.530, wide basal mean token 0.549 / 0.530, pair-in-line 0.523 / 0.616.
  The same weights on another line's input reach 0.423 to 0.615, and the change of the cache flag alone moves the
  base row by +0.03 / +0.05, so that interval does not cover the variation between lines and runs, and the ordering
  in unseen lines is not shown. The replicate ceiling inside Harle 2025 (run `target_options_seed0_v3`) is 0.695 on
  all lines, 0.602 on validation lines and 0.709 on test lines (mean of two replicates against the third 0.724);
  inside that study the four rows reach 0.37 to 0.48 / 0.47 to 0.57.

## 22. Default training lines, lines without GeneEffect and the context input study (2026-12-01)

[Design](specs/2026-12-01-line-context-inputs-design.md). The runs are in §23.

- **Default training lines.** By the user's decision of 2026-12-01, the bulk-RNA training lines of §21 are training
  lines of stage two in every new config (`bulk_training_lines: true`; 80 lines with a two-class genetic screen).
  The default model is `configs/sl/embedding_direct_bulk_lines.yaml`: the model of §19 with these lines and four
  other-line controls. The configs of the finished runs keep their value. Since §23 the harness counts a pair as
  seen from the 80 lines too (`bulk_training_lines` of a harness config), and the default model is the linear
  pair head of §23 (`configs/sl/head_linear.yaml`).
- **Two test sets** (2026-12-01, by the user's decision). The first is every test line (16). The second is the test
  lines without measured GeneEffect (5: SK-MEL-5, MeWo, HEK-293, MP41, 293T), a part of the first. The main table
  of `model-status.html` and Table 7 of the harness report give the four ranking metrics (recall in the top 10%,
  recall at 10% false positives, AUROC, chance-corrected AUPRC) on each set. The cross-line ordering and the
  own-minus-mean-input difference are not on the page; the harness still writes them to its report.
- **Lines without GeneEffect.** The SL split holds 16 single-cell lines with SL labels and no DepMap GeneEffect (6
  training, 5 validation, 5 test); every harness run scores them as the group `without_geneeffect`. The model reads
  no SL line's GeneEffect (§18), so the group is a different set of lines, not a different input. Recall in the top
  10%, validation / test, harness run `benchmark_context_rows_seed0_select`: the model with Tx1-3B basal cell tokens and
  the PIE change in the line term 0.406 / 0.445 (0.616 / 0.527 in the lines with GeneEffect); the wide row with the
  bulk-RNA training lines 0.416 / 0.496 (0.601 / 0.512); a random score 0.083 / 0.097 (0.110 / 0.136). PromptCASL,
  from the harness run of the published baselines: 0.369 / 0.406 (0.535 / 0.466). Five lines on each side; three of
  the ten are non-cancer lines and two are HeLa lines.
- **SLIdR with the line in its lineage's test** (`configs/sl/slidr_own_line.yaml`, `own_line` in
  `src/experiments/sl/slidr.py`; not in the R code). The published form reads only the lineage of a held-out line
  (`third_party/slidr/PROVENANCE.md`). In this form a held-out line joins the training-side lines of its
  lineage for its own tests: with its measured GeneEffect, else stage one's predicted GeneEffect (10 of the 33
  held-out lines), and with its DepMap mutation calls, else the silenced flag of the wide-expression cache (3
  lines: MCF 10A, HeLa S3, 293T). Run `own_line_seed0` and harness run `benchmark_slidr_own_line_seed0` (2026-12-01,
  H20 port 30757, code `4434bf1`, CPU, 5 minutes; record `results/sl_slidr_own_line_seed0/`). Recall in the top 10%,
  recall at 10% false positives, AUROC, chance-corrected AUPRC: all test lines 0.111, 0.093, 0.495, 0.000 (published
  form 0.115, 0.097, 0.498, 0.001; random 0.124, 0.105, 0.519, 0.008); test lines without measured GeneEffect 0.088,
  0.087, 0.498, 0.001 (published form 0.095, 0.094, 0.504, 0.001; random 0.097, 0.092, 0.526, 0.012). This form
  minus the published form, recall: −0.001 [−0.005, +0.001] validation, −0.004 [−0.008, −0.001] test. Both forms are
  at the random level: one line among the 16 to 116 lines of a lineage does not move the test, and the test covers
  19% of the scored rows.
- **The context input study.** The model reads no text about the line. The design compares its inputs with
  PIE's, lists the data of the line that it does not read (context text, lineage, DNA signatures, protein
  abundance, promoter methylation, RPPA, metabolites, miRNA, histone marks; mutations and copy number have one
  finished row, §20) and fixes the rows: the default model, trained two times for the noise of one training, then
  one input for each row, with two controls scored from the finished weights (the new input absent, the new input
  of another line). A row is read on the four ranking metrics of the two test sets.

## 23. A simpler pair head, and context inputs with merge layers (2026-12-01)

[Design](specs/2026-12-01-line-context-inputs-design.md) §8 to §10; data cards
[gene-in-line features](data/gene-in-line-features.md) and [context sources](data/depmap-context.md). H20 port
30757 (port 30838 refused the login key), four GPUs, code `1207643`, seed 0. Host reports:
`results/sl_line_context_seed0/host/` (harness runs `benchmark_head_study_seed0` and
`benchmark_line_context_seed0_final`). Selection and success follow §8: validation recall chooses, test recall on the
two test sets is the result, the 16 test lines decide.

- **Code.** The model has five forms of the pair head (`model.head`), context inputs with five merge layers
  (`model.context_inputs`) and gene-level context inputs at the basal state (`model.gene_context_inputs`); every new layer starts at zero.
  `hpc/run.sh sl-embedding-queue` runs one config for each listed GPU. A training under one seed gives the same
  numbers again on this host (the default of §22 trained two times: every metric equal), so the spread between
  trainings is read from seed 1 of the base.
- **The head study.** Twelve trainings on the inputs of §22 (80 training lines): the default of §22 (pair head of
  four transforms and the line term), and five single heads without a line term, each without and with the line's
  own expression of each gene at the gene-level entry.

  **Table 23.1.** Recall in the top 10% of the head study, mean over lines (17 validation lines, 16 test lines, the 5
  test lines without measured GeneEffect). Higher is better; best of a column in bold.

  | Pair head | Own expression | Validation | Test, 16 lines | Test, 5 lines without GeneEffect |
  | --- | --- | ---: | ---: | ---: |
  | Linear on the sum and the product | no | 0.545 | 0.531 | 0.478 |
  | Linear on the sum and the product | yes | 0.560 | 0.539 | 0.490 |
  | Factorization | no | 0.532 | **0.541** | **0.494** |
  | Factorization | yes | 0.543 | 0.511 | 0.468 |
  | Small MLP | no | 0.549 | 0.532 | 0.444 |
  | Small MLP | yes | 0.532 | 0.498 | 0.418 |
  | Set head | no | 0.540 | 0.518 | 0.458 |
  | Set head | yes | **0.563** | 0.530 | 0.481 |
  | Four transforms (sum, absolute difference, product, cell term) | no | 0.543 | 0.518 | 0.452 |
  | Four transforms | yes | 0.547 | 0.498 | 0.411 |
  | Four transforms and the line term (default of §22) | in the line term | 0.548 | 0.513 | 0.452 |

  The set head with own expression has the highest validation recall. Its difference from the linear head without
  own expression is +0.018 [−0.005, +0.044] on validation (paired bootstrap over the 17 lines), so the rule of §8
  takes the simplest arm: **the linear head, `w · [V_A + V_B ; V_A ⊙ V_B ; combinatorial]`, no line term, no own
  expression** (`configs/sl/head_linear.yaml`). It is the default model and the base of the input rows. On test it
  is not below the default of §22 (the default minus the linear head: −0.018 [−0.059, +0.010]). Its second
  training, seed 1: 0.560 / 0.540 / 0.482; seed 1 minus seed 0 +0.015 [−0.013, +0.045] validation and +0.009
  [−0.010, +0.028] test.
- **Against the published baselines.** The linear head minus PromptCASL: +0.059 [+0.024, +0.100] validation, +0.084
  [+0.026, +0.150] on the 16 test lines, +0.072 [+0.009, +0.154] on the 5 test lines without GeneEffect; minus MuSL
  +0.102 [+0.045, +0.159] on the 16 test lines. MuSL reads each line's single cells and cannot fit on a bulk-only
  line; the other published baselines fit on the `train` and `bulk_labelled` lines of the split file (76 of the
  model's 80 training lines with a two-class genetic screen; the four others are bulk-RNA lines without
  GeneEffect). No baseline was trained again.
- **Context inputs.** Each arm is the base with one input. The Cellosaurus text is embedded with the open
  encoder `BAAI/bge-m3` and read as 64 components: the 1,108-line source of `text-embedding-3-large` vectors is no
  longer on the H20 or the Mac, and the OpenAI account has no credits to build it again. The text and its control,
  the lineage, ran with all five merge layers. On validation the gated sum is the one layer above the added token
  with an interval clear of zero (+0.034 [+0.007, +0.061], text), so the five context tables use it; the gene
  inputs use `add` (scale minus add on validation: mutations +0.012 [−0.013, +0.036], copy number +0.007 [−0.032,
  +0.051]).

  **Table 23.2.** Recall in the top 10% of each input arm and its difference from the base on the 16 test lines
  (paired bootstrap over lines, 95% interval). Higher is better; best of a column in bold.

  | Input | Merge layer | Validation | Test, 16 lines | Test, 5 lines without GeneEffect | Test, arm − base |
  | --- | --- | ---: | ---: | ---: | ---: |
  | Base: linear head, no added input | — | 0.545 | 0.531 | 0.478 | — |
  | Cellosaurus text | added token | 0.531 | 0.499 | 0.456 | −0.033 [−0.060, −0.009] |
  | Cellosaurus text | FiLM on the basal state | 0.546 | 0.506 | 0.476 | −0.025 [−0.068, +0.006] |
  | Cellosaurus text | token in the cell attention | 0.538 | 0.533 | 0.459 | +0.002 [−0.020, +0.024] |
  | Cellosaurus text | gated sum | **0.565** | 0.517 | 0.487 | −0.015 [−0.045, +0.009] |
  | Cellosaurus text | FiLM on the pair head | 0.553 | 0.518 | 0.478 | −0.013 [−0.038, +0.011] |
  | Lineage | added token | 0.533 | 0.518 | 0.492 | −0.014 [−0.045, +0.010] |
  | Lineage | FiLM on the basal state | 0.546 | 0.494 | 0.442 | −0.037 [−0.079, +0.001] |
  | Lineage | token in the cell attention | 0.530 | 0.491 | **0.496** | −0.041 [−0.094, +0.001] |
  | Lineage | gated sum | 0.538 | 0.506 | 0.469 | −0.025 [−0.054, +0.004] |
  | Lineage | FiLM on the pair head | 0.555 | 0.533 | 0.481 | +0.002 [−0.026, +0.026] |
  | Mutations of each gene | add | 0.541 | 0.514 | 0.462 | −0.017 [−0.043, +0.006] |
  | Mutations of each gene | scale | 0.553 | 0.508 | 0.430 | −0.023 [−0.064, +0.013] |
  | Copy number of each gene | add | 0.546 | 0.522 | 0.447 | −0.009 [−0.041, +0.019] |
  | Copy number of each gene | scale | 0.553 | 0.523 | 0.467 | −0.008 [−0.036, +0.018] |
  | Global DNA signatures | gated sum | 0.539 | 0.504 | 0.469 | −0.027 [−0.056, −0.001] |
  | RPPA | gated sum | 0.544 | 0.538 | 0.482 | +0.007 [−0.013, +0.029] |
  | Metabolites | gated sum | 0.534 | 0.506 | 0.440 | −0.025 [−0.066, +0.014] |
  | miRNA | gated sum | 0.523 | 0.490 | 0.460 | −0.041 [−0.080, −0.007] |
  | Histone marks | gated sum | 0.538 | 0.533 | 0.478 | +0.002 [−0.012, +0.015] |
  | Protein abundance of each gene | add | 0.545 | **0.553** | 0.481 | +0.022 [+0.001, +0.048] |
  | Promoter methylation of each gene | add | 0.553 | 0.518 | 0.479 | −0.013 [−0.053, +0.024] |

- **Reading.** No input makes the model better than the base in unseen lines. Protein abundance is the one arm
  above the base on the 16 test lines, and the gain does not repeat: with seed 1 the arm scores 0.507 / 0.518 /
  0.442, below the seed-1 base (−0.053 [−0.084, −0.024] validation, −0.022 [−0.042, +0.000] test), and the arm's
  two seeds differ by more than its gain (−0.035 [−0.066, −0.004] on test). The text as an added token and two
  context tables (DNA signatures, miRNA) are below the base. A merge layer changes validation recall of the text by
  up to +0.034 and gives no gain on test. No combined row was trained: no two inputs are above the base.
- **Stage one behind it.** A context input does raise the GeneEffect reading and that gain does not reach SL:
  per-line residual Spearman on the SL lines with GeneEffect (12 validation / 11 test lines) is 0.049 / 0.046 for
  the base, 0.182 / 0.121 with the text as a gated sum, 0.173 / 0.090 with the lineage as an added token and
  0.207 / 0.153 with copy number as a scale. Whole-line Pearson stays at 0.89 to 0.92.
- **Coverage.** Held-out lines with the source (17 validation / 16 test): text 17 / 16, lineage 16 / 14, mutations
  and copy number as in the [card](data/gene-in-line-features.md), DNA signatures 15 / 14, RPPA 10 / 12,
  metabolites 11 / 13, miRNA 11 / 13, histone marks 9 / 13, protein abundance 11 / 12, promoter methylation 9 / 12.
  A line without a source reads zeros and a presence flag of 0.
- **Not done.** The text with PIE's own encoder (`text-embedding-3-large`; it needs OpenAI credits), the newest
  releases of two files (26Q1 global signatures, DepMap's harmonized protein table; they need a browser download),
  and the second H20 container (port 30838 refused the login key, so every run used the four GPUs of port 30757).

## 24. Every variant under the validation normalized AUPRC, and one text encoder (2026-12-02)

- **What ran.** Each of the 49 `sl_embedding` configs was trained again at seed 0 with the selection rule of
  2026-12-02 (§8: the validation normalized AUPRC chooses the epoch and the phase), run id `<config>_seed0_auprc`,
  and the earlier logistic-regression model with its penalty chosen by the same metric
  (`conditional_buffer_seed0_auprc`). One harness run scores them with the 14 published baselines, which keep their
  scores (each keeps the selection rule of its paper): `configs/sl/benchmark_auprc_selection.yaml`, run
  `benchmark_auprc_selection_seed0`, H20 ports 30757 and 30838, code `632fabd` to `5d6650d`; record
  `results/sl_auprc_selection_seed0/`. The harness gives the four metrics of §20 (NDCG in the top 10% in place of
  the recall at 10% false positives) and the paired line bootstrap for the normalized AUPRC and the recall.
  The harness was run again on 2026-12-02 after the code cleanup (run `benchmark_auprc_selection_seed0_cleanup`,
  code `b4d6ac8`, record `results/sl_auprc_selection_seed0_cleanup/`). Every mean of our models is equal. The
  bootstrap now makes its own generator for each comparison, so an interval of this section can differ in the
  third decimal (the two sentences on the default model below have the new intervals). Kebabci, De Kegel, KG4SL,
  MiT4SL and Cilantro-SL were run again with one fill rule (a row without a score gets the median of the covered
  held-out rows; KG4SL and Cilantro-SL gave it 0.5 before): a test metric moves by at most 0.011 (MiT4SL recall on
  the 5 lines, 0.150 to 0.161).
- **The default model** (linear pair head, Tx1-3B basal cell tokens, 80 training lines). Normalized AUPRC 0.298
  validation / 0.335 on the 16 test lines / 0.324 on the 5 test lines without measured GeneEffect; AUROC 0.797 and
  0.786 on the two test sets; recall in the top 10% 0.538 / 0.538 / 0.492; NDCG in the top 10% 0.500 and 0.465.
  Under the rule of 2026-12-01 the test recall was 0.531 and 0.478. Minus PromptCASL on the 16 test lines:
  normalized AUPRC +0.097 [+0.044, +0.149], recall +0.091 [+0.035, +0.146]; minus Kebabci on predicted GeneEffect
  (the published baseline with the highest normalized AUPRC, 0.240): +0.095 [+0.056, +0.132].
- **Head study.** Validation normalized AUPRC of the eleven arms: 0.289 to 0.311. The highest is the linear head
  with the own expression of each gene (0.311); minus the linear head (0.298) it is +0.013 [+0.002, +0.025] on
  validation and −0.009 [−0.025, +0.002] on test (recall +0.016 [+0.002, +0.029] and −0.004 [−0.030, +0.023]). By
  the arm rule of §8 this arm is the choice. The default was not changed on 2026-12-02: the gain is on validation
  only, and the difference between two seeds of one arm was larger than the spread of the arms in the runs of
  2026-12-01. The user decides. No other head is above the linear head on validation beyond the interval, and on
  test every other head is at or below it (−0.035 to −0.014 in normalized AUPRC).
- **Context inputs.** The 21 arms of §23, each minus the linear head: validation normalized AUPRC −0.049 to
  +0.013, test −0.066 to −0.003, test recall −0.063 to +0.000. Above the linear head on validation beyond the
  interval: the Cellosaurus text as FiLM on the basal state (+0.013 [+0.005, +0.023]; test −0.009 [−0.030,
  +0.008]) and the lineage as FiLM on the pair head (+0.012 [+0.003, +0.021]; test −0.003 [−0.022, +0.016]).
  No arm is above it on test.
- **One text encoder.** The Cellosaurus text is now embedded with the open encoder `Qwen/Qwen3-Embedding-8B` at
  `1d8ad4ca` (Apache-2.0; 4,096 values, the state of the last token, no instruction before the text; read as 64
  components) in place of `BAAI/bge-m3`, which is removed from the code. The five text arms above read it; their
  `BAAI/bge-m3` runs under this rule were removed before the harness, so the two encoders have no comparison under
  one rule. The arm
  `configs/sl/text_qwen3.yaml` is the text arm with the added token and with the gene function text from the same
  encoder (PIE's 31,684 gene texts; 17,607 of the 17,787 axis genes) in place of PIE's `text-embedding-3-large`
  vectors. Minus the same arm with PIE's gene text: normalized AUPRC −0.009 [−0.030, +0.014] on validation and
  −0.014 [−0.050, +0.015] on test. The gene text from Qwen3 gives no gain and no loss beyond the interval, so the
  default model keeps PIE's vectors. The added token is one of the two lowest merge layers under this rule
  (−0.037 [−0.076, −0.004] on validation against the linear head), so this arm is below the default (−0.046 on
  validation, −0.078 on test).
- **Training noise.** A second training of `configs/sl/text_qwen3.yaml` at seed 0 on the same host (run
  `text_qwen3_seed0_rename_check`, code `b19f9fe`, started as a check of the renamed code) gives the same losses
  to epoch 11 of stage one and then different ones. Its scores against the first training: validation normalized
  AUPRC 0.253 and 0.253, validation recall 0.526 and 0.508, test normalized AUPRC 0.270 and 0.257, test recall
  0.522 and 0.500, test NDCG 0.449 and 0.428. One seed is thus not one fixed result for every config, and a test
  difference of about 0.02 between two arms can be the noise of one training. The noise depends on the arm: the two
  configs of the earlier default (`head_full`, `embedding_direct_bulk_lines`; one model) differ by 0.001 at most
  in this run. The harness run again with the renamed code (`benchmark_auprc_selection_seed0_names`)
  gives the same `summary.csv` as the first.
- **Names.** Since 2026-12-02 the scRNA-seq input of a line is its basal single-cell profile (basal cells, basal
  cell tokens, basal mean token, basal state) and the other data of the line are context inputs (config keys
  `model.context_inputs` and `model.gene_context_inputs`; before: `line_inputs`, `gene_inputs`). Run records before
  that date hold the old keys.
- **Not done.** A second seed (the user's decision: one seed in the development stage); the Qwen3 gene text in the
  default model without the line text; Qwen3 with a task instruction before the text; Table 2 of
  `model-status.html` (seen and new pairs) keeps its source of 2026-11-26.

## 25. The basal input gate: does the model read its basal cells (2026-12-02)

- **Question.** The basal cell tokens are a residual on the basal mean token `t_0`: `h_g(c) = t_0 + Σ_i α_gi t_i`,
  and the cell token map starts at zero. In training, the 36 bulk-RNA training lines, the bulk-only fit lines of
  stage one and the cell dropout (0.25) read `t_0` alone; every validation and test line has cells. With one head
  (`full`), `t_0` alone and `t_0` with the cells differ by +0.008 validation / +0.005 test in the normalized AUPRC
  (§24: `embedding_mean_token` 0.282 / 0.300, `embedding` 0.290 / 0.305), inside the 0.02 noise of one training.
  So there is no evidence yet that the model reads the cells.
- **A control in every run.** `basal_input_controls` also scores each row on its own line without its cells
  (`no_cells`, `scores/embedding_no_cells.parquet`; no refit). The score minus this control is what the cells add
  in that trained model.
- **`cells.mean_token_dropout`** (`mean_token_kept` in `src.experiments.sl.embedding`). At a training step, a line
  that has cells after the cell dropout loses `t_0` at this rate and reads its cells alone, so no line loses both.
  Stage one and stage two use it. Scoring reads `t_0` and all the cells; at a rate of 1 a line with cells never
  reads `t_0`, in training and at scoring. A bulk-only line always has `t_0`. The rate is 0 in every earlier config,
  and at 0 no random number is drawn, so those configs train as before.
- **Arms** (each is `configs/sl/head_linear.yaml`, the default, with the stated change; run id `<config>_seed0_basal`):

  | Config | Change | Lines of stage two |
  | --- | --- | --- |
  | `head_linear` | none (the default, trained again at this commit) | 80 |
  | `basal_mean_token_dropout` | `mean_token_dropout: 0.5`: a line with cells reads `t_0` alone on 25% of the steps, the cells alone on 37.5%, both on 37.5% | 80 |
  | `basal_sc_lines_mean_token` | `bulk_training_lines: false`, `cell_embeddings: null` | 44 |
  | `basal_sc_lines_both` | `bulk_training_lines: false` | 44 |
  | `basal_sc_lines_cells` | `bulk_training_lines: false`, no cell dropout, `mean_token_dropout: 1.0` | 44 |

  The three arms on the 44 single-cell training lines keep the default's stage-one fit lines (a bulk-only fit line
  has `t_0` alone). They are a diagnostic: their training lines are not the default's, so only
  `basal_mean_token_dropout` can replace the default.
- **Comparisons** (`configs/sl/benchmark_basal_input.yaml`, by the arm rule of §8): each of `head_linear`,
  `basal_mean_token_dropout` and `basal_sc_lines_both` minus its `no_cells` control (does the trained model read its
  cells; does the dropout make it read them); `basal_mean_token_dropout` minus `head_linear` (is it a better model);
  on the 44 lines, the cells minus `t_0`, both minus `t_0`, the cells minus both. In the harness report the three
  44-line arms have no training column: the harness reads the 80 training lines.
- **Result** (seed 0, H20 port 30757, code `a48b41e`, harness run `benchmark_basal_input_seed0`; record
  `results/sl_basal_input_seed0/summary.html`). Validation (17 lines): the four metrics and their mean; test (16
  lines): the normalized AUPRC and the mean of the four. Mean over lines, all pairs; higher is better.

  | Run | Normalized AUPRC | AUROC | Recall @ top 10% | NDCG @ top 10% | Mean of the four | Test normalized AUPRC | Test mean of the four |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `head_linear` | 0.298 | 0.808 | 0.538 | 0.486 | 0.533 | 0.335 | 0.543 |
  | `head_linear`, scored without the cells | 0.300 | 0.809 | 0.535 | 0.486 | 0.532 | 0.340 | 0.543 |
  | `basal_mean_token_dropout` | 0.289 | 0.811 | 0.544 | 0.482 | 0.532 | 0.306 | 0.524 |
  | `basal_mean_token_dropout`, scored without the cells | 0.290 | 0.814 | 0.553 | 0.485 | 0.535 | 0.312 | 0.528 |
  | `basal_sc_lines_mean_token` | 0.288 | 0.801 | 0.516 | 0.473 | 0.519 | 0.305 | 0.512 |
  | `basal_sc_lines_both` | 0.288 | 0.800 | 0.535 | 0.485 | 0.527 | 0.313 | 0.520 |
  | `basal_sc_lines_both`, scored without the cells | 0.288 | 0.803 | 0.530 | 0.479 | 0.525 | 0.311 | 0.522 |
  | `basal_sc_lines_cells` | 0.266 | 0.797 | 0.508 | 0.460 | 0.508 | 0.293 | 0.514 |

  Paired differences in the mean of the four, validation then test, with a 95% interval over lines:
  `head_linear` minus its `no_cells` control +0.000 [−0.007, +0.007] and −0.000 [−0.009, +0.010];
  `basal_mean_token_dropout` minus its control −0.004 [−0.018, +0.009] and −0.005 [−0.017, +0.007];
  `basal_sc_lines_both` minus its control +0.002 [−0.003, +0.007] and −0.002 [−0.009, +0.005];
  `basal_mean_token_dropout` minus `head_linear` −0.001 [−0.019, +0.016] and −0.019 [−0.044, +0.007]
  (test normalized AUPRC −0.029 [−0.054, −0.005]);
  on the 44 lines, the cells minus `t_0` −0.012 [−0.035, +0.014] and +0.001 [−0.016, +0.018],
  both minus `t_0` +0.008 [−0.009, +0.027] and +0.008 [−0.003, +0.018],
  the cells minus both −0.019 [−0.039, +0.002] and −0.006 [−0.026, +0.013].
- **Reading.** (1) The trained default does not use its basal cells for the SL ranking: without the cells its four
  metrics are the same. (2) `t_0` does not mask the cells: with the dropout the scores of the model change more when
  the cells are removed (row correlation of the score with its `no_cells` control: 0.91, against 0.98 for the
  default), but the ranking does not improve, and the arm is not above the default. (3) Through this reader the
  cells carry about what `t_0` carries and no more: on the 44 lines the cells alone are not above `t_0` alone. (4)
  No arm replaces the default, so there is no run at seeds 1 and 2; the default is the base of the next gate. The
  next question on this route is the reader of the cells (how a gene vector and the basal tokens are fused), not
  the input. The rerun of the default gives the scores of `head_linear_seed0_auprc` (0.298 validation / 0.335 test
  normalized AUPRC): the new key at 0 does not change the training.
- **Not in this gate.** Tx1-3B on the bulk RNA of a bulk-only line: the bulk cache is log1p TPM and Tx1 reads raw
  UMI counts, so it needs a count file and a Tx1 pass; a second dropout rate.

## 27. The cell-embedding representation comparison: first and second order on SL (2026-12-03)

(§26 is the baseline fidelity record.)

- **Question.** On SL in held-out lines, is a first-order read of the Tx1-3B cell embeddings above the bulk-like
  basal mean token `t_0`, and is a second-order read (subgroups of the cells and their spread) above the first-order
  read. §25 read the cells only through the narrow readout (`RMSNorm → Linear(2560, 32)`, one attention head). The
  stage-one probes of 2026-12-02 made soft subgroups only to pool per-gene embeddings and scored them on GeneEffect.
  A stage-one result does not stand in for SL (§23–§24: a context input raises the stage-one reading and lowers the
  SL metrics), and no experiment read subgroups of the 2,560-D cell embeddings. Thus the comparison is on SL.
- **Soft subgroups of a line** (`cells.subgroups`; `subgroup_tokens` in `src.experiments.sl.embedding`, at load).
  The rule of the probe on the SL model's cache: each cell embedding at unit RMS; the line mean removed; two depth
  covariates removed by regression (the log total count and the number of detected genes on the cache's 2,000 HVG
  counts, `hvg.npy`); the line's first 32 principal components; a diagonal Gaussian mixture (`reg_covar` 1e-3, seed
  0 in every run). A line has `min(count, cells // 25)` subgroups and one at the least. Subgroup `k` has the centroid
  `c_k` (the responsibility-weighted mean of the cell embeddings) and the weight `π_k` (the mean responsibility); a
  subgroup with less than one cell of weight is dropped. The mixture reads the line's own cells and no label. With
  `count: 1` every line has one subgroup: its mean cell embedding.
- **The subgroup readout** (`src/model/sl_embedding.py`, `cell_readout`; the linear head, no line term):

  ```
  t_k      = T(c_k)             T: RMSNorm → Linear(2560, hidden) → GELU → Linear(hidden, 32), zero last layer
  a_g      = attention of q(u_g) over {t_k} in `heads` parts of the width, logits + log π_k
  μ        = Σ_k π_k t_k        v = Σ_k π_k (t_k − μ)²        x = max_k t_k − μ
  h_g(c)   = t_0 + a_g + S([v ; x])        S: linear, no bias
  s(c,A,B) = w · [V_A + V_B ; V_A ⊙ V_B ; u_A ⊙ u_B ⊙ v ; max_k (u_A ⊙ t_k)(u_B ⊙ t_k) − (u_A ⊙ μ)(u_B ⊙ μ) ; flag]
  ```

  `v` and `x` are the spread of the basal state across the subgroups. `u_A ⊙ u_B ⊙ v` is the covariance, across the
  subgroups, of the two genes' embeddings in a subgroup; the last pair term is the largest pair product in one
  subgroup over the pair product at the mean. The fusion `V = u_g ⊙ h_g(c)` does not change. The untrained model
  reads `μ` and predicts the gene mean. With one subgroup `a_g = t_1` and every spread term is exactly 0.
- **Arms** (each trains stage two on the 44 single-cell training lines, as the three arms of §25; stage one keeps
  the default's fit lines, and a bulk-only fit line reads `t_0`; run id `<config>_seed0_cellemb`):

  | Config | A line with cells reads |
  | --- | --- |
  | `basal_sc_lines_mean_token` | `t_0` alone (bulk-like, first order) |
  | `cell_embedding_mean` | no `t_0`; the subgroup readout with one subgroup: the mean cell embedding through `T` (first order) |
  | `cell_embedding_subgroups` | no `t_0`; the subgroup readout with at most 8 subgroups (second order) |
  | `basal_sc_lines_cells` | no `t_0`; raw cells through the narrow readout (the arm of §25, a reference) |

  The two `cell_embedding_*` configs are `basal_sc_lines_cells` with `cells.subgroups: {count, hidden: 256, heads:
  4}` and differ from each other only in `count` (1 and 8).
- **A control in the run.** With soft subgroups, `basal_input_controls` also scores each row with the subgroups of
  its line pooled to their weighted mean (`pooled_cells`, `scores/embedding_pooled_cells.parquet`; no refit). The
  score minus this control is what the trained model reads from the spread. `metrics.json` records, for each side,
  the lines at each number of subgroups and the mean largest responsibility of a cell (`counts.subgroups`,
  telemetry).
- **Comparisons** (`configs/sl/benchmark_cell_embedding.yaml`, by the arm rule of §8): the mean cell embedding minus
  `t_0`; the subgroups minus the mean cell embedding; the subgroups minus `t_0`; the subgroups minus their pooled
  control; the mean cell embedding minus the raw cells with the narrow readout.
- **Limits.** The arms train on 44 lines, so none can replace the default. The centroids are fixed at load: a line
  reads the same tokens at every step. The cached embeddings carry the noise of Tx1's random gene sample (a median
  28% of the within-line variance); a centroid is a mean over 25 cells or more on average. The depth covariates come
  from 2,000 HVG counts, not from the full count matrix that the probe used.
- **Result.** Not run yet.
