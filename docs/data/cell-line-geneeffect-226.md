# Cell-Line GeneEffect 226 Split

**Role:** Held-out partition (`val` / `test`) and initial training cohort feeding the [final split](cell-line-geneeffect-split.md).

## Partition

| Cohort | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Original basal/SL-context union | 46 | 0 | 1 |
| Single-cell atlas (patient-grouped MILP) | 125 | 27 | 27 |
| **Total** | **171** | **27** | **28** |

- 224 of 226 lines carry DepMap 26Q1 GeneEffect (`unlabeled_train`: PC9 `ACH-000779`, HeLa `ACH-001086`).
- No `PatientID` crosses cohorts (PA-TU-8988S, SW 620, and A549 moved to train on 2026-11-04; PK-45H, ABC-1, and HT-55 replaced them; recorded in `moved_2026_11_04`).
- All 152 `kinker_sccle` lines use raw UMI counts from SCP542 (never CPM). Coverage universe: 17,931 genes.
- Fitting and selection follow [GeneEffect protocol §5](../03-geneeffect-protocol.md#5-rules).

## Artifacts

- Tracked: `configs/benchmarks/cell_line_geneeffect_226_split.{json,csv}`, `cell_line_geneeffect_226_split_audit.json`, `src/data/builders/build_cell_line_geneeffect_226_split.py`.
- HPC: `data/sl_dependency_v0/processed/cell_line_geneeffect_226/benchmark_split_v1/`.
