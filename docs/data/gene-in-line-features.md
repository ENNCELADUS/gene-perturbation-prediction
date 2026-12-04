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

## Cell-Embedding Cache of the Bulk-Only Lines (`bulk_tx1`, 2026-12-03)

`data/tx1_basal_embeddings/v2_bulk/real/<ModelID>/{embeddings.npy, hvg.npy, obs.parquet}` (H20), in the layout of the
single-cell Tx1 cache. Written by `hpc/run.sh sl-gene-in-line configs/sl/gene_in_line.yaml --steps bulk_tx1` (SL
protocol §9); an SL config reads it through `bulk_cell_embeddings`.

- **A row is a pseudo-cell, not a cell.** A line has 32, each a multinomial draw of 12,500 integer counts with the gene
  probabilities of the line's DepMap 26Q1 TPM (`2^value − 1` of `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv`),
  encoded by Tx1-3B as a real cell is. The config seed and the ModelID fix the draw. `obs.source` is `depmap_bulk_tpm`.
- **Lines (818):** the split file's bulk-only labelled lines, the bulk-only lines with an SL label, and each fourth
  single-cell line of the SL split with bulk RNA (110 check lines, which also have real cells in `v2_all`).
- **Limits.** Protein-coding genes only; no cell-to-cell state. TPM, not raw read counts: a draw from raw read counts
  gives embeddings with a larger offset from the single-cell ones (probe `outputs/probes/tpm_vs_rawcount_tx1.json`).
  The two inputs have a constant offset near to the spread of the lines; the SL model removes it on the fit lines with
  both inputs (`bulk_cell_centre`). `report.json` holds the check on the 110 lines (own line nearest for 77% after
  centring). `v2_bulk_counts/real` holds 193 lines of a stopped raw-count job; no config reads it.
