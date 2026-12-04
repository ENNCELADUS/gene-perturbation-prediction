# Stage-One Ladder Inputs

**Location (H20):** `data/geneeffect_joint/v2/ladder/` and `data/tx1_basal_embeddings/v2_all/`. Definitions in [GeneEffect protocol §7](../03-geneeffect-protocol.md#7-stage-one-inputs); read via `src/data/ladder_reader.py` (fail-closed against `manifest.json`, `lines.parquet`, and the decode panel).

## Contents

| Path | Contents | Counts / Provenance |
| --- | --- | --- |
| `lines.parquet` | Split lines, frame fold, lineage, patient, paired flag | Frame 981 (377 scRNA + 604 bulk-only), 343 paired, 27 val, 28 test |
| `genes.parquet` | Frame base `m_g`, 377-line mean, residual SD, selective/variable flags | 17,787 genes; 17,607 decode panel; 4,323 selective (4,269 in panel) |
| `cells/<ModelID>.npz` | PIE input, pseudo-bulk, spread vs depth-expected, QC, HVG cells | 434 lines, 573,532 cells, 19,277 source genes |
| `mean/` | Bridged mean channel + PIE input | 1,036 lines, 8,810 space genes |
| `summaries.parquet` | Program fractions/means and cluster shares (8, 16) | 434 lines × 70 features |
| `tx1_basal_embeddings/v2_all/` | Frozen Tx1-3B cell embeddings (`real/`, `shuffled/`) | Every cell of labelled scRNA lines (read by active SL model) |
| `gene_sources/` | `gene_text` (17,607), `esmc_600m` (17,708), `esm3_open` (17,449), `string_space` (17,503), `gene2vec` (15,922) | `arcinstitute/PIE_sources` (`cb1aaa4e`), UniProt `2026_03`, AlphaFold DB v6, ESM C / ESM3-open |
| `gene_sources_qwen3/` | PIE's 31,684 gene texts embedded with `Qwen/Qwen3-Embedding-8B` (`1d8ad4ca`, 4,096-D) | `configs/sl/text_qwen3.yaml` (SL protocol §6) |
| `pie/` | Frozen `PIE_replogle_xdataset` (`best_auprc.ckpt`, `depmap_gene_effect` masked) deltas | `dH`, `dE` (512 PCs + selective full panel), `dL` |

## Known Limitations

- Out-of-fold affine bridge median per-line Pearson with bulk is 0.44 (min −0.24).
- PIE was pretrained on 42 project lines (including A549, Tahoe-100M chemical exposures).
- 51 lines have <100 cells and no Scrublet doublet score; 299 proteins lack an ESM3-open entry due to fragmented/mismatched AlphaFold structures.
