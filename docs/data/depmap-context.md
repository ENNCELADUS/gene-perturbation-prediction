# DepMap Context Sources

**Location (H20):** Raw files in `data/sl_dependency_v0/raw/depmap_context/`; built into `data/sl_gene_in_line/v2/` via `hpc/run.sh sl-gene-in-line configs/sl/gene_in_line.yaml --steps STEP`. Study results: SL protocol §5–§6 (no gain on test). Mutations, copy number, lineage, and Cellosaurus text live in [gene-in-line-features.md](gene-in-line-features.md).

## Sources & Join Keys

| Name | Step | Raw File | Output | Join to `ModelID` (`Model.csv`) | Val / Test Coverage (17 / 16) |
| --- | --- | --- | --- | --- | --- |
| `dna_signatures` | `line_dna_signatures` | `OmicsSignatures_24Q4.csv` | `line_inputs/` (6 cols) | Column 1 (`ModelID`) | 15 / 14 |
| `rppa` | `line_rppa` | `CCLE_RPPA_20181003.csv` | `line_inputs/` (214 cols) | `CCLEName` | 10 / 12 |
| `metabolites` | `line_metabolites` | `CCLE_metabolomics_20190502.csv` | `line_inputs/` (225 cols) | `CCLEName` (ignores aliased `DepMap_ID`) | 11 / 13 |
| `mirna` | `line_mirna` | `CCLE_miRNA_20181103.gct` | `line_inputs/` (734 cols, `log2(1+x)`) | `CCLEName` | 11 / 13 |
| `histone` | `line_histone` | `CCLE_GlobalChromatinProfiling_20181130.csv` | `line_inputs/` (42 cols) | Column 2 (`ModelID`) | 9 / 13 |
| `protein_abundance` | `protein_abundance` | `ProCan-DepMapSanger_protein_matrix_8498_averaged.txt` | Gene cache (float16) | `SangerModelID`; UniProt → symbol via `esmc_600m.npz` | 11 / 12 |
| `promoter_methylation` | `promoter_methylation` | `CCLE_RRBS_TSS1kb_20181022.txt.gz` | Gene cache (float16) | `CCLEName`; mean over gene's 1 kb TSS windows | 9 / 12 |

## Format & Fit Rules

- Joins (`by_model`) keep unique `ACH-` ModelIDs only; ambiguous or missing keys are dropped.
- Line tables (`line_inputs/<name>.parquet`) and gene caches (`<name>/<ModelID>.npy`, axis = sorted genes of `benchmark_v2/labels.parquet`) fit nothing at build time.
- At model load (`src/experiments/sl/embedding.py`), scaling and PCA (32 PCs for RPPA/metabolites/miRNA/histone; raw columns for DNA signatures) fit on stage-one fit lines only; absent lines/genes read 0 with presence flag 0.
- **Limits:** Older CCLE/DepMap releases; 26Q1 global signatures and harmonized DepMap protein table require browser download and were not used.
