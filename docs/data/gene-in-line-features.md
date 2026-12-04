# Gene-in-Line and Context-Input Caches

**Location (H20):** `data/sl_gene_in_line/v2/` (active root; `v1/` preserved for pre-2026-11-25 runs). Built by `hpc/run.sh sl-gene-in-line configs/sl/gene_in_line.yaml --steps STEP` (`src/experiments/sl/gene_in_line.py`).

## Line Context Tables (`v2/line_inputs/`)

| Table | Step | Source | Shape | SL Coverage (train / val / test) |
| --- | --- | --- | --- | --- |
| `lineage` | `line_lineage` | DepMap `Model.csv` `OncotreeLineage` one-hot | 2,141 × 34 | 86/90 · 16/17 · 14/16 |
| `cellosaurus_text` | `line_cellosaurus_text` | Cellosaurus 57.0 text (`ladder/context_descriptions.json`) embedded with `Qwen/Qwen3-Embedding-8B` (`1d8ad4ca`, 4,096-D last token) | 1,120 × 4,096 | 88/90 · 17/17 · 16/16 |
| `dna_signatures`, `rppa`, `metabolites`, `mirna`, `histone` | `line_<name>` | DepMap/CCLE files | See [depmap-context.md](depmap-context.md) | See card |

## Gene-in-Line Caches (`v2/<name>/`)

Format: `genes.json` (sorted `gene_a`/`gene_b` of `benchmark_v2/labels.parquet`, 25,861 genes) and `<ModelID>.npy` (`genes × width`, float16; NaN where absent).

| Cache | Features per `(line, gene)` | Width | Scope |
| --- | --- | ---: | --- |
| `tx1_gene/` | Mean Tx1-3B contextual gene embedding (≤256 cells, 2,048-gene window) + detected share (linked from `v1`) | 2,561 | 86 SL lines |
| `pie_change/` | Frozen PIE predicted profile delta in 64 PCs fitted on SL train lines (linked from `v1`) | 64 | 86 SL lines |
| `wide_expression/` | Pseudo-bulk `log1p(CP10K)` + silenced flag (≤10th percentile across measuring SL train lines) | 2 | SL lines + 37 bulk-RNA lines (mapped via OLS) |
| `cell_spread/` | Detected cell fraction + expression SD minus depth-expected SD | 2 | SL single-cell lines (absent for bulk) |
| `paralog_buffer/`, `complex_buffer/`, `partner_low/` | Paralog min/sum/closest, complex mean, and low-partner share on wide expression | 3 / 1 / 1 | SL lines + 37 bulk-RNA lines |
| `depmap_mutation/` | Damaging and hotspot mutation calls (0/1/2) | 2 | All 1,724 split lines (1,641 covered) |
| `depmap_copy_number/` | `log2(relative CN + 1)` + deep-loss flag (`2^v - 1 < 2^-0.8`) | 2 | All 1,724 split lines (1,102 covered) |
| `protein_abundance/`, `promoter_methylation/` | Sanger DIA protein level; CCLE RRBS 1 kb TSS mean | 1 / 1 | All split lines ([depmap-context.md](depmap-context.md)) |

## Fit Rules & Known Limits

- 10th-percentile thresholds (`v2`) fit on SL training lines that measure the gene; model-time standardisation/PCA fits on stage-one fit lines (`read_context_input`, `read_in_line`); missing values read 0 with presence flag 0.
- `read_basal_source` strips Ensembl version suffixes (repaired `ACH-000696` on 2026-11-23).
- `tx1_gene` covers only genes sampled within Tx1-3B's 2,048-gene window; PIE was trained on 42 project lines (including A549).
