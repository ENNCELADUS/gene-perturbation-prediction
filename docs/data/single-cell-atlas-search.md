# Single-Cell Extra Lines, DepMap 26Q1

**Role:** Public basal single-cell lines outside the [226 split](cell-line-geneeffect-226.md) ingested into the [final split](cell-line-geneeffect-split.md) as training-side lines (validation and test lines are unchanged).

- **Waves 1–2 (2026-10-11):** 62 sources, **208 labelled lines** (505,097 basal cells; median 844.5/line, range 11–58,324; 183 untreated/vehicle 2D, 12 control-guide, 13 Cas9 cutting-control; 24 lineages). Wave 1 read deposited raw count matrices (MIX-seq, Tahoe-100M, public GEO/EMTAB panels); Wave 2 recovered counts or re-counted 11 processed-only deposits with `kb count` (kallisto 0.52.0 / GENCODE v44) or Cell Ranger BAMs (Easy-Sci GSE311521, Ewing GSE236284, NAMALWA GSE314230, sci-Plex GSE261618, GSE142750, GSE202435, GSE202771, SEQC2, GSE247098, GSE206953, GSE328823).
- **Wave 3 (2026-11-04):** 15 sources adding basal scRNA for SL benchmark lines (including lines without GeneEffect such as hTERT-RPE1, 293T, HeLa S3, WA09, eHAP, HMLE, which join `unlabeled_train`): `replogle2022_rpe1`, `kinker_scp542`, `gse162045`, `gse114687`, `gse217779`, `gse319999`, `gse293316`, `gse144236`, `gse270292`, `gse237726`, `gse132044`, `tenx_293t`, `gse138814`, `gse291908`, `gse350646`.

## Identity Map & Membership Rules

- **Identity map** (`configs/benchmarks/single_cell_atlas_candidates.csv`): maps every `(source, identifier)` to a reviewed `ModelID` (or `SL-*` / `CVCL_*` from `sl_line_identities.csv`). `build_extra_single_cell_lines propose` resolves `ModelID`/`RRID`/unique name/Cellosaurus synonym; flagged rows (`ambiguous`, `no_match`, `problematic`, `derived`) are settled manually. Runtime builders never join by unreviewed names.
- **Source priority:** among `ok` rows in ingested waves: best `condition_class` (`basal_2d` > `control_guide` > `cutting_control`) → integer counts → most cells → source key.
- **Cell QC:** ≥200 detected genes, ≤25% mitochondrial UMI; genes mapped to Tx1 vocabulary via unique symbols; integer counts enforced (re-counted deposits use kallisto counts).
- **Membership** (`configs/benchmarks/extra_single_cell_lines_26Q1.json`, schema `extra-single-cell-lines-26q1-v3`): `labelled`, `unlabelled` (SL lines without GeneEffect), `pending`, `not_built`, and `excluded` (shares `PatientID` with a validation/test line).

## Artifacts & Rebuild

- Tracked: `configs/benchmarks/single_cell_atlas_candidates.csv`, `configs/data/extra_single_cell_sources_26Q1.json`, `configs/benchmarks/extra_single_cell_lines_26Q1.json`, `configs/data/second_source_lines_26Q1.json`.
- Builders: `src/data/builders/build_extra_single_cell_lines.py`, `build_extra_single_cell_sources.py`, `recount_extra_single_cell_sources.py` (H20 launch commands in `hpc/README.md`).
- H20 outputs: `data/sl_dependency_v0/processed/basal_raw_umi/<ModelID>.h5ad` and `qc/<source>.json` (never overwritten; superseded wave-1 files live in `data/superseded/extras_wave1_2026-10-11/`).

## Known Caveats

- Most single-source extras confound lab/chemistry with line identity; multi-line panels (MIX-seq, Easy-Sci, Tahoe-100M, Kinker) share chemistry across lines.
- MIX-seq Supplementary Table 1 has misaligned `DepMap ID` vs `CCLE Name` columns; per-cell `classifications.csv` `DepMap_ID` is authoritative.
- `gse350646` (PLC/PRF/5) is 10x Flex (18,083 probe-targeted genes), so whole-library `normalize_total` sums over a probe panel rather than poly-A whole transcriptome.
