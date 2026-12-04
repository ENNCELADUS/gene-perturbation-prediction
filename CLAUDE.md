# CLAUDE.md

## Research task and document authority

The task is context-specific synthetic-lethality (SL) prediction in held-out **cell lines**, read from their basal
profiles with a single-cell foundation model: stage one predicts DepMap GeneEffect, stage two ranks SL partners against
experimental SL-database labels (`docs/01-blueprint.md` §3). **The goal is SL performance in held-out lines.** Stage one is
a means: its accuracy is no goal and no bar for SL work. Report SL first, then the stage-one numbers of the reader behind
it. Spend effort on what separates this work from Cilantro-SL (one score per pair in every line, no line held out): a
score that changes with the cell line and holds in unseen lines, not only a different foundation model.

`docs/` outranks this file. Start at `docs/01-blueprint.md` (introduction, related work, task; no modelling); `docs/02-literature-review.md`
is the extended related work; `docs/03-geneeffect-protocol.md` (rules §5) and `docs/04-sl-ranking-protocol.md` (rules §3) are the executable protocols (trimmed and renumbered 2026-12-03; full history at `git show a2bdeca:<path>`). The expression space follows
`docs/specs/2026-10-02-expression-space-and-all-pipeline-design.md`. Read the `docs/data/` card before using a dataset. Results live in `results/`, local Mac only; `docs/specs/` is local only too (not tracked since 2026-12-02).

Name every model, head, arm, variant, run and stage by what it is ("shared MLP head", "the seed-0 joint backbone"), never by a
bare internal label (`A0`, `V1`, `Tier 3`). Where code uses a label, give it once in parentheses at first use.

Two words for what the model reads of a cell line `c` (blueprint §3.2). **Basal**: its scRNA-seq input, the core input (basal cells, basal cell tokens, basal mean token, basal state). **Context inputs**: the other data of the line (text, lineage, DNA, protein; `model.context_inputs`, and `model.gene_context_inputs` for a value of each gene). Never call the scRNA-seq input "the cell line", "the line input" or "the line state".

## Current state (2026-12-04)

- **Best SL model, and the default**: the contextual gene-embedding model (code and protocols: the gene-knowledge, cell-set model) with Tx1-3B basal cell tokens, a linear pair head (`w · [V_A + V_B ; V_A ⊙ V_B]`), no line term and the 80 training lines (`configs/sl/head_linear.yaml`, SL protocol §5–§6, [report](results/sl_auprc_selection_seed0/), `hpc/run.sh sl-embedding`). Normalized AUPRC: 0.298 validation / 0.335 on the 16 test lines / 0.324 on the 5 test lines without measured GeneEffect; recall in the top 10%: 0.538 / 0.538 / 0.492. Above every published baseline (PromptCASL: 0.240 / 0.238 / 0.202 and 0.486 / 0.447 / 0.406; the model minus it on the 16 test lines +0.097 [+0.044, +0.149] and +0.091 [+0.035, +0.146]; [model status](model-status.html); candidates not run yet in the [baseline review](docs/notes/2026-11-26-sl-baseline-literature-review.md): `SLformer`, `BioPathNet`, `Struct2SL`).
- **Selection and success** (the user's decision of 2026-12-02, SL protocol §3): the validation normalized AUPRC chooses the epoch and the phase inside a run. Arms are compared by the plain mean of the four validation metrics (normalized AUPRC, AUROC, recall and NDCG in the top 10%) with a paired line bootstrap (harness Tables 5 and 8): every arm at seed 0, then seeds 1 and 2 for an arm above the base. The studies up to §6 chose the arm by the normalized AUPRC. The test metrics on the two test sets are the result. **Reporting (the user's rule of 2026-12-04, `results-report` skill, SL protocol §3):** a result has two rows for each model, the mean of three seeds and the two-seed ensemble (`src.experiments.sl.late_fusion`), in two tables: the mean of the four metrics on validation / 16 test lines / 5 test lines, then every metric on the 16 and on the 5 test lines; a table of seed 0 alone is for arms in development only. Every variant and baseline was run again under this rule (run ids `<config>_seed0_auprc`, harness config `configs/sl/benchmark_auprc_selection.yaml`).
- **Head study** (SL protocol §6): on validation the linear head with the own expression of each gene is above the linear head (+0.013 [+0.002, +0.025]); on test it is not (−0.009 [−0.024, +0.002]). The default stays the linear head until the user decides; no other head is above it.
- **Context inputs: no gain on test** (SL protocol §5–§6): 21 arms (Cellosaurus text and lineage with five merge layers, mutations, copy number, DNA signatures, RPPA, metabolites, miRNA, histone marks, protein abundance, promoter methylation) give −0.066 to −0.003 in test normalized AUPRC against the base; two are above it on validation only. A context input raises the stage-one reading and that gain does not reach SL: the next question on this route is why. **One text encoder**: `Qwen/Qwen3-Embedding-8B` (open, on the H20) for the Cellosaurus text; `BAAI/bge-m3` is removed. The arm that reads the gene function text from it also (`configs/sl/text_qwen3.yaml`) is not different from PIE's OpenAI vectors (−0.014 [−0.048, +0.014] on test), so the default keeps PIE's gene text.
- **Next work**: the architecture review (`docs/specs/2026-12-02-sl-architecture-review-design.md`), six gates from the basal input to new encoders. Gate 1 is done (SL protocol §7, [report](results/sl_basal_input_seed0/summary.html)): the trained default does not use its basal cells (+0.000 [−0.007, +0.007] vs `no_cells`), `cells.mean_token_dropout` does not beat the default (−0.001 [−0.019, +0.016]), and on 44 single-cell lines cells alone do not beat `t_0` alone. Gate 2 Track A1 is done (SL protocol §8, 44 single-cell lines, `--tag cellemb`): mean cell embedding with wider map ties `t_0` on validation (0.518 vs 0.519; test 0.494 vs 0.512) and soft subgroups do not beat the mean (0.510 vs 0.518 val; 0.500 vs 0.494 test). Gate 2 Track B is done (SL protocol §9, [report](results/sl_fusion_seed0/summary.html), `--tag fusion`, 3 seeds, test mean of the four metrics on the 16 / 5 test lines): no arm with one basal input beats the default (0.532 / 0.511; `t_0` alone with FiLM 0.525 / 0.492; Tx1 mean cell embedding alone with the wider map, pseudo-cells for the bulk-only lines (`bulk_cell_embeddings`) and the conditional adapter 0.531 / 0.491). Tx1 alone ties the default, so Tx1 is not without use: the narrow map and `t_0` hid it. The two basal inputs together (SL protocol §10, `src/experiments/sl/late_fusion.py`, no training): the mean of the `t_0`-alone and Tx1-alone runs' scores equals a two-seed mean of one arm (+0.003 [+0.001, +0.005] validation, +0.000 [−0.002, +0.002] test), so the two inputs make the same errors; the joint-model runs are not run (the user's decision of 2026-12-04) and Gate 2 is closed with the default as the base. **Seed variance**: two seeds of one run agree at a rank correlation of only 0.67 to 0.74 in a line, and a two-seed mean of scores is above one run by +0.010 to +0.015 for every arm. Gate 3 is run (the knowledge stream, SL protocol §11, [report](results/sl_knowledge_seed0/summary.html), `model.knowledge_context`; the five arms that read the attention block have `--tag review`, the adapter and the bilinear arm `--tag knowledge`): the Cellosaurus text changes `u_g` as a function of the gene's knowledge tokens (conditional adapter, low-rank bilinear, attention; trained after the backbone in a second part of stage one, or jointly) or reads the pair in the pair head. No arm beats the default: over three seeds, arm minus the default in the mean of the four metrics (validation / 16 test lines) is +0.004 [−0.002, +0.012] / +0.001 [−0.005, +0.007] for the adapter and −0.003 [−0.011, +0.005] / −0.001 [−0.005, +0.004] for attention. The trained model uses the text (its score minus the same weights without the context token: +0.014 to +0.173 on test) and the sum is the default's score; joint training equals training after the backbone; the text lowers the stage-one loss on the frozen backbone (0.2073 to 0.197–0.199) and that does not reach SL; the text in the pair head lowers the held-out ranking (−0.059 [−0.110, −0.012] on test against its trained control with a constant token; cause open). A change of `u_g` that is the same for every gene equals the finished FiLM merges, so no such arm. The base of Gate 4 is the user's decision (by these results: the default). **Training review** (SL protocol §12, 2026-12-04; two code reviews, each finding checked against the code and the runs): the default's stage one has a loss spike in epoch 2 at every seed and stops at epoch 1 at two of three. A gradient norm limit (`stage_one.clip_norm`, `stage_two.clip_norm`; `model.input_norm` is the other new option) removes the spikes and lowers the stage-one loss, and SL is not higher: over three seeds, the limit in stage one alone minus the default is −0.006 [−0.017, +0.004] / −0.011 [−0.030, +0.005], in the two stages −0.002 [−0.013, +0.009] / −0.014 [−0.028, −0.001]. The options stay off. Code changes: `ContextRead` gives only what the knowledge tokens cause; the knowledge context keeps its weight decay in stage two; the model's scoring runs in evaluation mode and refuses a score that is not finite (the metrics leave such a row out; 175 finished runs have none); each part of the training has its own generator, so a study trains the default again at its code (`head_linear_seed{0,1,2}_review2`: 0.536 / 0.533, equal to the earlier default); the `no_cells` control keeps the line's mean-token decision.
- **Cell-set probes (2026-12-02; probe code not in the repo, H20 `outputs/probes/tx1_full_gene/`, 89 GB)**: Tx1 reads a random 2,047 of a cell's expressed genes; 97% of our cells are over that cap, and the choice is a median 28% of the within-line variance of the cached cell embeddings. With passes that hold every gene, on the 415 single-cell training lines with GeneEffect (per-line residual Spearman, folds of deposits): Tx1 gene embeddings of 8 soft subgroups read by attention are not above the embeddings pooled over all cells (−0.004 [−0.006, −0.001]), and full passes are equal to sampled passes for a pooled or a line-level reader. Subgroup pair features do not add to the default's SL score on validation (−0.003 [−0.007, +0.001]). 113 of the 421 single-cell training lines have 128 cells or fewer (Kinker, MIX-seq; the 33 Tahoe-100M lines are a 128-cell sample). Measure properties of the basal cells on these 421 lines, not on the lines with SL labels.
- **Baseline fidelity** (plan, local: `docs/specs/2026-12-02-baseline-fidelity-fixes-plan.md`): a review against the original code found score-changing differences in SLIdR, Kebabci, MiT4SL, KG4SL, PARIS, MVGCN-iSL and PromptCASL (the reference row), none in MuSL. The fixes are in the code (2026-12-02); the runs write to `_fidelity` folders and the harness config reads them, so the baseline rows of Table 1 are the old ones until that harness run. ESM4SL keeps its sorted gene order (declared in its `VENDORED.md`).
- **Benchmark** ([card](docs/data/sl-benchmark.html)): labels in `data/sl_studies/benchmark_v2` (H20); 77 lines, 44/17/16, and 36 bulk-RNA training lines (80 training lines with a two-class genetic screen). Headline = recall in the top 10% of genetic two-class screens (ceiling 1), averaged over screens, studies, then lines. **Two test sets**: every test line (16), and the test lines without measured GeneEffect (5, a part of the first); `model-status.html` Table 1 and the harness report's Table 7 give four ranking metrics on each (normalized AUPRC, AUROC, recall @ top 10%, NDCG @ top 10%).
- **Stage one**: no reader beats the linear model refitted on the frame (per-line residual Spearman 0.226 / 0.227; GeneEffect protocol §8). **Code cleanup (2026-12-02)**: removed, and readable with `git show c15f2c9:<path>`: the joint GeneEffect track (`all`, `revision`, `test`), the cell-state telemetry, the first stage-two study, the PIE editor scorer and the side analyses of the linear model. The baseline adapters share `hpc/common/sl_common.py` (one fill rule: an uncovered row gets the median of the covered held-out rows; labels store 23% of the rows with `gene_a > gene_b`, so a model that reads the gene order keeps the stored order). Harness run after it: `results/sl_auprc_selection_seed0_cleanup/` (the means of our models are equal; six baseline rows moved by at most 0.011).
- One config is one experiment at seed 0: train, select `best.pt` on **validation**, score it once on test. Two trainings of one config and seed can differ on the H20 (the Qwen3 text arm: equal to epoch 11, then 0.257 and 0.270 in test normalized AUPRC, 0.500 and 0.522 in test recall), so a test difference of about 0.02 between two arms is training noise. H20 on 2026-12-02: ports 30757 and 30838 both work (30838 is a new container: its git cannot pull, `libcurl-gnutls.so.4` is missing; pull through 30757, the checkout is shared; `hpc-execution` skill).

## Commands

Python 3.11–3.12, managed by `uv`, run from the repo root as modules (`-m`); imports are `src.*`. Every `hpc/run.sh`
subcommand and `python -m` entry point is in `hpc/README.md`; the module map is `src/README.md`.

```bash
uv sync                                                   # core deps + dev group (pytest, ruff)
uv run python -m pytest tests -q > pytest.txt 2>&1       # full suite; redirect — see rtk note
uv run python -m pytest tests/experiments/sl/test_embedding.py -q  # one file; -k for one test
.venv/bin/ruff check .                                    # lint (E,W,F only; import order not enforced)
.venv/bin/ruff format <files you touched>                 # never `ruff format .` — rewrites unrelated files
```

- **Local Mac has no GPU, no model weights, no raw data.** Preparation, training and evaluation run on the H20 container (`hpc-execution` skill), without a scheduler. Tests use synthetic fixtures and skip silently when gitignored data or `accelerate` is missing — an "it imports" check proves nothing about an asset-dependent path. Set `PYTHONPATH=third_party/pie/src` for vendored PIE tests.
- A global `rtk` hook rewrites Bash output: `ruff check .` prints `[]`, foreground pytest shows fake collection errors. Use `.venv/bin/ruff` and redirect pytest to a file. `rtk proxy <cmd>` when exact output matters.
- **Baseline the suite before changing code** (full run to a file) so a failure you cause is distinguishable from one you inherit.
- `tests/conftest.py` is load-bearing (`PYTORCH_ENABLE_MPS_FALLBACK`, `OMP_NUM_THREADS` before torch loads). Running a test file as a script segfaults; `-m` markers do nothing.

## Project rules

- When a change alters behaviour a doc describes, update that doc in the same change. Update this file and
  `README.md` in every conversation: replace old text (the current state holds the latest status only; history lives in
  `results/` and the protocols), and keep both short (this file under 100 lines). When a model design finishes its run, update `model-status.html` (its design, figure and SL-benchmark scores on the two test sets; test metrics only, validation stays in the run record).
- Experiment code reports results (format: `.claude/skills/results-report`); decisions are made by reading them, not in code.
- No formalism gates: do not add digest pinning, contract verifiers, eligibility ceremony or any check that blocks a run on
  model quality. Record provenance and proceed; model-quality signals are telemetry. The existing guards against silent wrong artifacts (below) fail closed and stay.
- GPU work needs the H20 container: finish everything local first (config, tests, commit, push) and end with the exact `hpc/run.sh` launch command.
- Sync code between machines through Git only: commit, push, then run `hpc/pull.sh` in the H20 checkout (HTTPS with retries, no agent forwarding). Never rsync/scp/tar working trees.
- Work done on its own branch or worktree is merged into `main` as soon as the feature is established as working — suite and
  lint pass, any requested review is adjudicated, and an asset-dependent path has run on the H20 host — then `main` is pushed and the branch
  deleted. Do not leave finished work on a side branch. These pushes of `main`, and the push before GPU work, are approved.
- Commits use Conventional Commits (`feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `chore`).
- Codex review runs **only when the user asks**, from Bash (the slash commands are `disable-model-invocation`), in a fresh
  `CODEX_HOME` with only `auth.json` and a `config.toml` (`model = "gpt-6.1-sol"`, `model_reasoning_effort = "high"`,
  `approval_policy = "never"`; recreate it per review, or Codex loads MCP servers and hangs). Background `codex review --base <sha>` to a file and adjudicate the findings against the code.

## Architecture rules

- `data` and `model` never import `training`, `eval` or `experiments`. Each track's commands live in `src/experiments/{linear_model,sl,stage_one}`;
  retired code is removed (cite `git show <sha>:<path>`). Tests mirror `src`; shared synthetic worlds live in `tests/fixtures/`.
- **Expression space.** Everything except Tx1's input is log space: whole-library `normalize_total` to a recorded target `T`,
  `log1p`, then STATE's HVG slice. Tx1 reads raw UMI, not CPM.
- **Preparation** (`src/experiments/prepare.py`) is the only place raw data is read. It writes fixed caches and a manifest
  recording `expression_space` under `data/geneeffect_joint/v2`; training opens those caches and never rebuilds them. An
  existing root grows by the lines it lacks, in the recorded space.
- `configs/benchmarks/cell_line_geneeffect_split.json` (the **final split**, [card](docs/data/cell-line-geneeffect-split.md)) is
  the sole membership authority (line counts in its card; bulk-only lines join the linear model's training side through bulk RNA).
  Gene means, selective genes, residual SD and context PCA fit on its labelled training lines; `src/data/splits.py:assert_fit_eligible` guards every fit.
- Checkpoint selection reads validation only: the normalized AUPRC for the SL model (SL protocol §3), the per-line residual
  Spearman for stage one (GeneEffect protocol §4). A run scores its chosen `best.pt` on test once.
- Only split, config, provenance files and the linear model's reference tables are tracked data.

## Pitfalls and claim boundaries

Mistakes here produce a complete-looking **wrong artifact**, not an exception.

- One null run with new data or a new foundation model does not close that route. Report it, find why it did not help
  (input, reader, training, scale), and test the next change on the same route.
- Never weaken the fail-closed loads: no `.get(key, default)` config reads, no bypass of the `expression_space` manifest
  check, no bare `load_state_dict(..., strict=False)`. Use a checkpoint only with the split it was trained on.
- Residuals: targets center on the fold-fit `mu_hat_g^(-c)`, predictions on `mu_bar`; centering a prediction on `mu_hat`
  scores Spearman +1.0 by construction.
- Join cell lines by DepMap ModelID (or the reviewed ID in `configs/benchmarks/sl_line_identities.csv`), never by names
  (`K-562` ≠ `K562`). Fit means, gene membership and normalization on labelled training lines only.
- Context claims need residual evaluation against context-blind baselines (GeneEffect protocol §5, SL protocol §3).
  Single-gene predictions are not SL evidence.