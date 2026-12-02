# Context inputs: comparison with PIE, and the study that ranks them

Date: 2026-12-01. Status: run on 2026-12-01; the record is SL protocol §23. Result: the linear pair head is the
default model, and no context input makes it better in unseen lines. §8 to §10 hold the user's decisions of
2026-12-01 that change §4: the success measure, the merge layers and the head study. The text ran with the open
encoder `BAAI/bge-m3` (the `text-embedding-3-large` source of §1 is gone and the OpenAI account has no credits). Builds on the gene-knowledge, cell-set model of
[SL protocol §18–§21](../04-sl-ranking-protocol.md) and on the
[design of 2026-11-24](2026-11-24-context-specific-sl-architecture-design.md), which deferred the global basal state
(its §7). The default training lines of §6 are in force now (SL protocol §22).

## 1. What the deep model reads today

The best SL model (`src/model/sl_embedding.py`, `configs/sl/embedding_direct.yaml`) reads **no text about the cell
line**. It reads the line through its basal expression only:

- a basal mean token from the line's bridged pseudo-bulk (6,523 genes; DepMap bulk RNA for a bulk-only line);
- one token for each cell, from the cell's frozen Tx1-3B embedding;
- in the line term, the line's own expression of the two genes.

The Cellosaurus text exists as a cache (`data/geneeffect_joint/v2/ladder/context_text/`, 1,108 lines, built by
`src/data/builders/cellosaurus_context.py`). Only two paths read it: the stage-one architecture arms
(`src/model/stage_one.py`) and the frozen PIE pass (`src/experiments/sl/pie_pass.py`). The SL model reads PIE's
output (`pie_change`) in one finished row, not PIE's inputs.

## 2. PIE's inputs against the deep model's inputs

| PIE input (figure of the preprint) | What it is | The deep SL model |
| --- | --- | --- |
| Context token: Cellosaurus entry | text of the line's Cellosaurus record, embedded with `text-embedding-3-large` | **not read** (cache exists) |
| Perturbation token: NCBI Gene Info, gene text | function text of the gene | read (`gene_text`) |
| Perturbation token: ESM2 | protein sequence embedding | read, with a newer encoder (`esmc_600m`); `esm3_open` is built and not read |
| Perturbation token: STRING | network position of the gene | read (`string_space`) |
| Perturbation token: DepMap | the gene's GeneEffect profile over DepMap lines | **excluded by a project rule** (no GeneEffect as model input, 2026-10-23) |
| Perturbation token: PubChem, SMILES (and the drug profiles of its config: L1000, PRISM, JUMP) | drug text, structure and profiles | not applicable (genetic screens only) |
| Evidence: unperturbed control mean | mean expression of the line's control cells | read (the basal mean token) |
| Evidence: same perturbation in other training contexts | the response to this perturbation where it was measured | not read as an input; the SL analogue is the pair's label in the training lines, which the pair head and the free gene deviation learn |
| Evidence: same context, other training perturbations | the line's response to other perturbations | not applicable (a held-out line has no label; PIE's unseen-context setting has none either) |
| Gene queries with NCBI Gene Info | one learned query for each output gene | the gene vector `u_g` |
| — | — | read, not in PIE: one token for each cell (Tx1-3B) |

One PIE context input is thus missing: the context text. Stage one tried it (GeneEffect protocol §16,
[record](../../results/stage_one_architecture/README.md)): the reader on the text alone gave a per-line residual
Spearman of 0.083 validation / 0.103 test, below the reader on lineage alone (0.109 / 0.143; text minus lineage
−0.026 [−0.065, +0.010] / −0.040 [−0.072, −0.011]). That is a GeneEffect result, not an SL result, and it gives the
study its first control: text against lineage.

## 3. Data on the line that the model does not read

PIE reads no omics of the line apart from expression. The list below is every basal data type of the line that the
project knows (source: the [DepMap survey of 2026-10-03](../notes/2026-10-03-depmap-context-data-survey.md), counts
over DepMap lines; "on the H20" means the file is there now).

| Data | File | Lines | Values | Grain | State |
| --- | --- | --- | --- | --- | --- |
| Context text (Cellosaurus) | `ladder/context_text/` | 1,108 | 3,072-wide vector | line | on the H20; HeLa S3 (`CVCL_0058`) and 293T (`CVCL_0063`) have no `Model.csv` row, so no text is expected for them (not checked on the H20) |
| Lineage and model metadata | `Model.csv` (lineage, subtype, sex, age, growth pattern, medium) | 2,154 | about 10 fields | line | on the H20 |
| Damaging and hotspot mutations | `OmicsSomaticMutationsMatrix{Damaging,Hotspot}.csv` | 1,968 | 19,578 / 554 genes | gene in line | on the H20; cache built; one finished row (§20) |
| Copy number | `PortalOmicsCNGeneLog2.csv` | 1,118 | 19,144 genes | gene in line | on the H20; cache built; the same finished row |
| Global DNA signatures (MSI, ploidy, genome doubling, aneuploidy, LoH share) | `OmicsGlobalSignatures.csv` | about 1,600 to 1,900 | 6 | line | to fetch |
| Absolute copy number, loss of heterozygosity | `OmicsAbsoluteCNGene.csv`, `OmicsLoH.csv` (24Q4) | 1,606 | 36,700 genes | gene in line | to fetch |
| Gene fusions | `OmicsFusionFiltered.csv` | 1,670 | one flag for each gene | gene in line | to fetch |
| Protein abundance, DIA (Sanger 2022) | `harmonized_Sanger_MS_2022.csv` | 949 | 8,498 proteins | gene in line | to fetch |
| Protein abundance, TMT (Gygi 2020) | `harmonized_MS_CCLE_Gygi.csv` | 375 | 12,755 proteins | gene in line | to fetch |
| Promoter methylation (RRBS) | `CCLE_RRBS_TSS1kb_20181022.txt.gz` | 843 | 21,338 promoters | gene in line | to fetch |
| Protein and phospho-protein array (RPPA) | `harmonized_RPPA_CCLE.csv` | 898 | 214 antibodies | line | to fetch |
| Metabolite levels | `CCLE_metabolomics_20190502.csv` | 926 | 225 metabolites | line | to fetch |
| miRNA | `CCLE_miRNA_20181103.gct` | 953 | 734 miRNAs | line | to fetch |
| Histone marks | `CCLE_GlobalChromatinProfiling_20181130.csv` | 896 | 42 marks | line | to fetch |

- **Coverage of the SL lines is known for two rows only.** Of the 86 labelled single-cell lines, 79 have mutation
  calls and 65 have copy number ([card](../data/gene-in-line-features.md)). The other counts are a task of §4.5.
- **Not inputs.** GeneEffect of any line, RNAi dependency (DEMETER2) and drug sensitivity (PRISM, GDSC, CTRP): each
  is a response to a perturbation, not a basal state of the line. They stay out.
- **Task framing.** The headline task reads the line from its basal single cells. A row with DepMap data is the
  multi-omic query mode of blueprint §3.2. No held-out line is dropped: a line without a source reads zeros and a
  presence flag of 0.

## 4. The study

The question of each row: does this data type make the SL score better in unseen lines, and does the gain come from
the line's own data?

### 4.1 Base

The default model, `configs/sl/embedding_direct_bulk_lines.yaml`: the best model with the bulk-RNA training lines
(§6), seed 0. It is trained two times under one code version (`_seed0` and `_seed0_again`). The difference between
the two is the noise of one training (SL protocol §8 records that one config's scores move between trainings). This is not a multi-seed stage; no other row is trained twice.

### 4.2 Where a new input enters

Two entry points, one for each grain. Both end in a zero layer, so the untrained row is the base.

- **A line-level input** `x(c)` (text, lineage, signatures, a profile in principal components) becomes one more
  token: `h_g(c) = t_0 + T(x(c)) + Σ_i α_gi t_i`. `T` is an MLP of the basal mean token's form. This is the first of the
  five merge layers of §9 (config `model.context_inputs`).
- **A gene-level context input** `x(c, g)` (mutation, copy number, protein, methylation) enters the embedding of the gene
  in the line: `h_g(c) = t_0 + Σ_i α_gi t_i + E(x(c, g))`, with `E` linear (config `model.gene_context_inputs`, merge
  `add`). The second form, `scale`, is `h_g(c) ⊙ (1 + E(x(c, g)))`.

Both entry points train in stage one and in stage two. Stage one has 928 fit lines, so a line-level vector cannot
name the line there as it can among 80 SL training lines (the reason the design of 2026-11-24 deferred it). The line
term of §19 stays as it is in the base. The finished row with mutations and copy number in the line term
(`cross_line_depmap_dna`, §20) is the record of the other entry point: no gain.

Fit rule: the principal components and the scaling of each input are fitted on the stage-one fit lines
(`assert_fit_eligible`). The text has 3,072 values and is read as 64 components; RPPA, metabolites, miRNA and
histone marks as 32.

### 4.3 Rows

Each row is the base with one input. Run id `<config>_seed0`.

| Row | Input | Entry | Data on the H20 |
| --- | --- | --- | --- |
| Base (two trainings) | — | — | yes |
| Context text | Cellosaurus text, 64 components | line | yes, after two lines are added (§4.5) |
| Lineage | one-hot over the fit lines' lineages | line | yes |
| Mutations | damaging and hotspot calls of the gene | gene in line | yes |
| Copy number | log2 copy-number ratio, deep-loss flag | gene in line | yes |
| Global DNA signatures | 6 values | line | after the fetch |
| Protein abundance (DIA) | the gene's protein level | gene in line | after the fetch |
| Promoter methylation | the gene's promoter methylation | gene in line | after the fetch |
| RPPA, metabolites, miRNA, histone marks | 32 components each, four rows | line | after the fetch |
| Combined | the inputs that pass §4.6, together | both | — |

The first five rows need no new data: they are the first wave. The rows after the fetch are the second wave. The
combined row is written after the single rows are read; its content is a person's decision.

### 4.4 Controls and measures

The lineage row is the trained control of the text row. The two controls of the first design (the new input absent,
the new input of another line) are not written: by the user's decision of 2026-12-01, line specificity is no
measure of this study (§8).

Measures: the four ranking metrics (recall in the top 10%, the headline; recall at 10% false positives; AUROC;
chance-corrected AUPRC) on the two test sets (SL protocol §22): every test line (16), and the test lines without
measured GeneEffect (5). Validation gives the same metrics for the choice. The run record also gives them on the
lines with and without the source and on new pairs. The cross-line ordering is not a measure of this study (the
user's decision of 2026-12-01).

### 4.5 Work before the runs

1. **Coverage table** (CPU): for each source of §3, the number of the 80 training, 17 validation and 16 test lines
   that have it. A source that fewer than half of the held-out lines have gets no row; the table says so.
2. **Text of the two lines without a ModelID** (`CVCL_0058`, `CVCL_0063`; on the Mac, as the cache was built), and
   of the bulk-only training lines that the cache lacks.
3. **Fetch of the second-wave files** through the Mac (the H20 does not reach figshare; the DepMap portal is not
   tested), with SHA-256 checks, then one data card for each.
4. **Code**: the two entry points and their config keys, the caches of the new inputs for the stage-one fit lines
   and the SL lines, the two new controls, the harness names of the new tables.
5. **The harness and the baselines on the 80 training lines** (§6).

Cost: one training is about two minutes on one GPU (§18); the first wave is six trainings and their controls.

### 4.6 How the rows are read

§8 replaces the three conditions of the first design. Test is scored once for each row and reported for every row
on both test sets; with five lines, the second set has no interval.

## 5. Lines with SL labels and no measured GeneEffect

The benchmark has them, and every harness run already scores them as the group `without_geneeffect`
(`configs/benchmarks/cell_line_sl_split.csv`; `summary.csv` and `metrics.json` of a harness run). The tables of the
records did not show the group.

- **Lines.** 16 single-cell lines: 6 training, 5 validation (PC-9, HeLa, SK-MEL-28, MCF 10A, HeLa S3), 5 test
  (SK-MEL-5, MeWo, HEK-293, MP41, 293T). Of the 36 bulk-RNA training lines, 4 have no GeneEffect.
- **The model reads no SL line's GeneEffect.** Stage one fits on lines without an SL label (§18), so a held-out line
  with GeneEffect and one without are read in the same way. The group is a different set of lines, not a different
  input.
- **Result** (recall in the top 10%, validation / test; harness run `benchmark_context_rows_seed0_select`; the
  published baselines from `sl_published_baselines_seed0`, another harness run):

  | Model | Lines with GeneEffect (12 / 11) | Lines without GeneEffect (5 / 5) |
  | --- | --- | --- |
  | Model with Tx1-3B basal cell tokens, PIE change in the line term | 0.616 / 0.527 | 0.406 / 0.445 |
  | Model without basal cell tokens, with the line term | 0.594 / 0.552 | 0.441 / 0.402 |
  | The wide row with the bulk-RNA training lines | 0.601 / 0.512 | 0.416 / **0.496** |
  | PromptCASL | 0.535 / 0.466 | 0.369 / 0.406 |
  | MuSL | 0.493 / 0.469 | 0.343 / 0.343 |
  | Kebabci classifier on predicted GeneEffect | 0.369 / 0.403 | 0.324 / 0.378 |
  | Random score | 0.110 / 0.136 | 0.083 / 0.097 |

- **Reading.** The model ranks SL pairs in lines without GeneEffect at four to five times the random level and at
  or above the best published baseline. Recall is lower there than in the lines with GeneEffect, and so is every
  baseline's and the random level: the lines differ (three are non-cancer lines, two are HeLa lines). For the model with cell
  tokens, the test AUROC is 0.779 in the lines without GeneEffect and 0.786 in the lines with it; on validation
  0.767 and 0.840. The score follows the line's input on validation and not on test: own input minus another
  line's input is +0.070 [+0.046, +0.098] / −0.006 [−0.029, +0.014] (the model without basal cell tokens). Five lines on
  each side: an interval between the two groups is not computed.
- **In the study.** The five test lines are the second test set (SL protocol §22): every row of §4 reports the
  four ranking metrics on it. No new data is needed.

## 6. The bulk-RNA lines are default training lines (2026-12-01)

By the user's decision, the split file's bulk-only lines with a labelled row are training lines of stage two in
every new config (`bulk_training_lines: true`): 80 training lines with a two-class genetic screen in place of 44.
The default model is `configs/sl/embedding_direct_bulk_lines.yaml`. The configs of the finished runs keep their
value: each is the record of its run.

- **Record of the one finished row** (§21, on the wide row): recall 0.525 / 0.498 against 0.511 / 0.488, inside the
  interval. In the runs trained again on 2026-11-26 (§5), the five test lines without GeneEffect score 0.496 with
  the bulk-RNA lines against 0.445 without; the five validation lines 0.416 against 0.429.
- **Not yet run**: the best model's config with these lines and with basal cell tokens. A bulk-only line has no cells.
- **Two consequences, part of §4.5.** The harness counts a pair as seen from the split's 44 training lines, so a
  pair that only a bulk-RNA line holds is a new pair there (`results.md` of a run gives the count); the harness
  must read the 80 lines (done: `bulk_training_lines` of a harness config). By their code, KG4SL, PromptCASL,
  SLMGAE, ESM4SL, MVGCN-iSL, MiT4SL, Cilantro-SL and the Kebabci classifier fit on the split file's `train` and
  `bulk_labelled` lines, so they already read the bulk-RNA lines with GeneEffect (76 of the 80 lines; MVGCN-iSL's
  record: 86 fit lines with a labelled row). MuSL fits on `train` alone because it reads a line's single cells. No
  baseline was trained again (SL protocol §23).

## 7. Not in the study

A change of the cell encoder, the cross-line loss, GeneEffect or any perturbation response as an input, PIE's
evidence channels, and a row that drops held-out lines without a source.

## 8. The success measure and the selection (the user's decisions of 2026-12-01)

One metric everywhere: recall in the top 10% of the genetic two-class screens, averaged over screens, studies, then
lines. Line specificity is in no choice and no table of this study.

1. **Inside one training** (epoch and phase): the highest validation recall (`choose_phase`; SL protocol §8).
2. **Between arms** (head, merge layer): validation recall, with the paired line bootstrap of the harness
   (`paired_differences`; the 17 validation lines are resampled, 95% interval).
   - Head (§10): from the arm with the highest validation recall, the chosen head is the simplest arm whose
     difference from it has an interval that holds zero. Order, simplest first: linear, factorization, small MLP,
     set head, the pair head of four transforms, that head with the line term; without own expression before with
     it.
   - Merge layer (§9): the added token is the reference. Another layer replaces it only if its validation
     difference from the added token has an interval above zero; among such layers, the highest validation recall.
3. **Is an arm better than the base**: test recall, arm minus base, with the same paired bootstrap over the 16 test
   lines. The 16 lines decide. The 5 lines without measured GeneEffect are reported beside them (the difference; no
   interval). The other three ranking metrics are reported on both sets.
4. **Training noise**: the difference between the two trainings of the base is printed beside every table, as a
   reference for the reader.

## 9. Merge layers of a context input

`x` is the context input with its presence flag; every layer ends in a zero layer (`src/model/sl_embedding.py`,
`CONTEXT_MERGES`).

| Merge layer | Formula | Trains in |
| --- | --- | --- |
| Added token (`token`) | `t_0 + T(x)` | stage one and two |
| FiLM on the basal state (`film`) | `(1 + γ(x)) ⊙ h_g(c) + β(x)` | stage one and two |
| Token in the cell attention (`attention`) | `T(x)` is one more token of the softmax over the line's cells | stage one and two |
| Gated sum (`gate`) | `t_0 + σ(G[t_0 ; x]) ⊙ T(x)` | stage one and two |
| FiLM on the pair head (`head_film`) | `(1 + γ(x)) ⊙ a + β(x)`, `a` the head's first-layer output | stage two only |

- The gate reads the basal mean token `t_0`, not `h_g(c)`: one gate for the line, not one for each gene.
- The attention token has the value zero when untrained and takes one share of the softmax (one cell among the
  line's cells), so this row is not exactly the base before training. A line without cells reads `t_0 + T(x)`.
- For the linear head, the head's FiLM scales its input; for the factorization head, the two genes' factors.
- The text and the lineage each run with all five layers. The layer chosen by §8 is the layer of the other
  line-level rows (DNA signatures, RPPA, metabolites, miRNA, histone marks).
- Left out: concatenation at the basal mean token's input (the weakest form), a low-rank hypernetwork on the head (the
  highest capacity for 80 lines) and conditional normalization (the base has no norm on the basal state).

## 10. The head study: a simpler stage-two predictor

The predictor of §19 of the SL protocol has a pair head on four transforms of the two gene-in-line embeddings and a
line term, a second head on the same transforms and on three transforms of the two genes' own expression, centred
on the training lines. The head study asks for the simplest predictor that ranks as well. Every arm has the
default inputs, the 80 training lines and the same training; a head gives the same score for (A, B) and (B, A) and
a score for an anchor without a gene vector (`model.head`, `HEADS`).

| Arm | Predictor |
| --- | --- |
| Default of 2026-12-01, two trainings | pair head of four transforms and the line term |
| `full` | the pair head of four transforms (sum, absolute difference, product, cell term → MLP), no line term |
| `linear` | `w · [V_A + V_B ; V_A ⊙ V_B]` |
| `factorization` | `w · [V_A + V_B ; P V_A ⊙ P V_B]`: a single-gene part and a low-rank interaction |
| `mlp` | `[V_A + V_B ; V_A ⊙ V_B]` → MLP (64) |
| `set` | `ρ(g(V_A) + g(V_B))`, `g` one layer, `ρ` an MLP (64) |

Each of the five single-head arms runs without and with the line's own expression of each gene at the gene-level
entry (`model.gene_context_inputs.expression`), the value the line term read: twelve trainings
(`configs/sl/head_*.yaml`, harness `configs/sl/benchmark_head_study.yaml`). The head chosen by §8, with its
own-expression setting, is the base of every later arm. A training under one seed gives the same numbers again on
the H20, so the spread between trainings is read from a second training with seed 1.
