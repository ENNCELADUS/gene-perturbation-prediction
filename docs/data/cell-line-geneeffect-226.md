# Cell-Line GeneEffect Benchmark

**Status:** The held-out partition and the first training lines. Since 2026-10-12 it is an
input of the [final split](cell-line-geneeffect-split.md), which adds the 208 single-cell extras
to its training lines and is what every fit reads; validation and test are this split's. Before
then it was the only split, used by the final run of the historical staged GeneEffect protocol
(Exp13, result: `results/exp13_stage2_full/README.md`, removed with the history of `results/`) and by the seed-0 run of the
[GeneEffect protocol](../03-geneeffect-protocol.md), whose test has been observed once
(result: `results/joint_geneeffect_seed0/README.md`, removed with the history of `results/`).

## Fixed split

| Cohort | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Original basal/SL-context union | 46 | 0 | 1 |
| New single-cell atlas | 125 | 27 | 27 |
| Total membership | 171 | 27 | 28 |

The 47 original contexts are fixed in train. A549 (`ACH-000681`) was in test from 2026-10-11 to 2026-11-04. On 2026-11-04 the held-out lines PA-TU-8988S, SW 620 and A549, whose patients have other lines with data, moved to train with their patient groups; PK-45H (validation), ABC-1 and HT-55 (test) took their places (same lineage, a patient with no other DepMap line, drawn with seed 0). The JSON records the
moves under `moved_2026_11_04`. The 179 new
contexts retain the deterministic patient-grouped MILP partition; no PatientID crosses split
sides and GeneEffect values did not determine membership. Moving A549 leaves the
coverage gene universe unchanged (17,931 genes), so the prepared caches did not change.

## Labels and inputs

DepMap 26Q1 GeneEffect covers 224 of 226 members. PC9 (`ACH-000779`) and HeLa
(`ACH-001086`) remain train members as required but have no GeneEffect row, so they
cannot contribute supervised loss. Train therefore has 171 members and 169 labeled
contexts. Raw UMI, registered basal and processed CPM input semantics remain recorded
per row at the available source level; `registered_basal` is not a numeric matrix
semantic. **Resolved 2026-08-18:** the 152 `kinker_sccle` lines were published as
`processed_cpm`, and Tx1 does not read CPM like the counts underneath it (the shift survives
pooling; [result](../../results/exp13_stage0/README.md)). Raw UMI counts from
SCP542 now back all 152 lines — protocol §6, branch 1. Membership is unchanged.

Fitting and selection follow the [protocol rules](../03-geneeffect-protocol.md#11-rules). GeneEffect is single-gene
dependency, not SL. The two unlabeled train members are excluded from every supervised residual, context model and
nearest-label donor fit; they remain part of the requested train membership. The split declares exactly these two
IDs in `unlabeled_train`; any other missing train label, or any missing validation/test label, is a hard runtime
error.

## Artifacts

- `configs/benchmarks/cell_line_geneeffect_226_split.json`: the 226 split, an input of the final split.
- `configs/benchmarks/cell_line_geneeffect_226_split.csv`: row-level cohort, patient,
  source semantics and label availability.
- `configs/benchmarks/cell_line_geneeffect_226_split_audit.json`: counts.
- `src/data/builders/build_cell_line_geneeffect_226_split.py`: reproducible builder.
- The commands that built the raw-UMI basal h5ad files of the 47 original lines, the PC9 and HeLa basal counts, the
  UniProt cache and the ESM2 table are removed. Their outputs on the HPC stay in use. Read the code with
  `git show c15f2c9:<path>`: `src/data/builders/materialize_exp13_original47_raw_umi.py` (with its input
  `configs/benchmarks/context_screen_v2_basal_registry.json`), `src/data/builders/build_pc9_hela_basal.py`,
  `src/data/builders/bootstrap_exp13_uniprot_cache.py` (with its input
  `configs/benchmarks/exp13_uniprot_accession_aliases.json`) and `src/data/builders/precompute_esm2_embeddings.py`.
- HPC: `data/sl_dependency_v0/processed/cell_line_geneeffect_226/benchmark_split_v1/`.

The benchmark has 17,931 genes with at least five finite train labels and at least
three finite labels in validation and test. This is coverage, not the final
train-defined residual-variance gene universe. Coverage counts describe the split;
performance lives in the result notes.
