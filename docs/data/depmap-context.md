# DepMap context sources

**Status:** seven context inputs of the SL model, from DepMap and CCLE files under
`data/sl_dependency_v0/raw/depmap_context/` on the H20 (`configs/sl/gene_in_line.yaml`: "fetched through the Mac on
2026-12-01"). The steps of `src/experiments/sl/gene_in_line.py` (`hpc/run.sh sl-gene-in-line
configs/sl/gene_in_line.yaml --steps STEP`, CPU) build one table or cache from each. Five are line tables
(`model.context_inputs`), two are caches of one value for each gene (`model.gene_context_inputs`). Study and results:
SL protocol §23 and §24 (no gain on test). DepMap's mutations, copy number, lineage and the Cellosaurus text are in
the [gene-in-line card](gene-in-line-features.md).

## Sources

| Name | Step | Source file (config key `context.*`) | Row of the output | Column of the output | Join to ModelID |
| --- | --- | --- | --- | --- | --- |
| `dna_signatures` | `line_dna_signatures` | `OmicsSignatures_24Q4.csv` (`signatures`): DepMap's global DNA signatures, 24Q4 release | a line | a signature of the file (the config names microsatellite instability, ploidy, loss of heterozygosity, genome doubling, chromosomal instability, aneuploidy) | the first column of the file is the ModelID |
| `rppa` | `line_rppa` | `CCLE_RPPA_20181003.csv` (`rppa`) | a line | an antibody of the protein and phospho-protein array (214 in the config) | the first column is the CCLE name, mapped through `CCLEName` of `Model.csv` |
| `metabolites` | `line_metabolites` | `CCLE_metabolomics_20190502.csv` (`metabolites`) | a line | a metabolite (225 in the config) | the first column (CCLE name) through `CCLEName`; the file's `DepMap_ID` column is not used, because one ID there is the alias of another line |
| `mirna` | `line_mirna` | `CCLE_miRNA_20181103.gct` (`mirna`), GCT 1.2 | a line | a miRNA (734 in the config), as `log2(1 + count)` | a column of the file is a CCLE name, mapped through `CCLEName` |
| `histone` | `line_histone` | `CCLE_GlobalChromatinProfiling_20181130.csv` (`histone`) | a line | a histone mark (42 in the config) | the second column of the file is read as the ModelID; `CellLineName` is dropped |
| `protein_abundance` | `protein_abundance` | `ProCan-DepMapSanger_protein_matrix_8498_averaged.txt` (`proteins`): the Sanger DIA protein matrix, averaged (Goncalves 2022) | a gene of the axis | one value: the protein level | a row `SIDM;name` is a line by its Sanger model ID, mapped through `SangerModelID` of `Model.csv` |
| `promoter_methylation` | `promoter_methylation` | `CCLE_RRBS_TSS1kb_20181022.txt.gz` (`methylation`): CCLE RRBS, 1 kb windows at the transcription start sites | a gene of the axis | one value: the mean of the gene's windows that have a value in the line | a column of the file is a CCLE name, mapped through `CCLEName` |

`Model.csv` is the config key `model` (`data/sl_dependency_v0/raw/depmap/Model.csv`, DepMap 26Q1,
[card](depmap-public-26q1.md)). The join (`by_model`) keeps only `ACH-` ModelIDs. It drops a key that gives no
ModelID or two ModelIDs, and it drops a ModelID that two keys give. Lines are never joined by name.

Gene columns of the two gene caches:

- `protein_abundance`: a column `accession;entry name` is a gene by its UniProt accession. The accession takes the
  symbol of the protein gene source (`context.protein_accessions`, `gene_sources/protein/esmc_600m.npz`, its
  `accessions` and `symbols`). A column without a symbol is dropped. The first column of a gene is used.
- `promoter_methylation`: a row `GENE_chromosome_start_end` is a window. The columns `CpG_sites_hg19` and
  `avg_coverage` are dropped; `NaN` and `NA` are missing values.
- A gene of the axis (the sorted genes of `data/sl_studies/benchmark_v2/labels.parquet`) takes the first source
  column of its upper-case symbol (`on_axis`).

## Outputs

Root: `out` of the config, `data/sl_gene_in_line/v2`.

- Line tables: `line_inputs/<name>.parquet` (ModelID x values, float32, every line that the source holds after the
  join) and `line_inputs/<name>.json` (the number of lines and columns, `sl_lines` and `sl_lines_with_source`: the
  labelled SL lines of each side of the SL split, and those of them that the table holds; the training side includes
  the split file's bulk-only lines with a labelled row).
- Gene caches: `<name>/genes.json` and `<name>/<ModelID>.npy` (axis genes x 1, float16) for every line of the split
  file, single-cell or bulk-only. A line without the source gets a file of NaN rows. `<name>/report.json` gives the
  number of lines, of lines with the source and of genes with a value, and the SL coverage as in the line tables.
- Each call writes its whole table or cache again.

## Fit rule

The cache steps fit nothing. The model fits on stage one's fit lines when it reads a source
(`src/experiments/sl/embedding.py`):

- A line table (`read_context_input`): a column that is constant over the fit lines in the table is dropped. Every
  other column is centred and scaled (SD, `ddof=0`) on them; a column of zeros and ones is read as it is. A missing
  value is the fit mean. With `components`, the scaled columns are read as that number of principal components of
  the fit lines, each with SD 1 there. A line outside the table reads zeros and a presence flag of 0.
- A gene cache (`read_in_line`): each column is centred and scaled (SD, `ddof=0`) on the present entries of the fit
  lines. An absent entry is zero, with a presence flag of 0.

## Configs that read it

- `configs/sl/gene_in_line.yaml`: builds all seven (key `context`).
- `configs/sl/dna_signatures_gate.yaml` (all columns, `components: null`), `configs/sl/rppa_gate.yaml`,
  `configs/sl/metabolites_gate.yaml`, `configs/sl/mirna_gate.yaml`, `configs/sl/histone_gate.yaml` (32 components
  each): one line table each, merge layer `gate` (gated sum).
- `configs/sl/protein_abundance_add.yaml`, `configs/sl/promoter_methylation_add.yaml`: one gene cache each, merge
  `add`.
- The harness configs `configs/sl/benchmark_line_context.yaml` and `configs/sl/benchmark_auprc_selection.yaml` score
  the runs of these arms.

## Coverage

Held-out SL lines with the source (17 validation / 16 test lines; SL protocol §23): DNA signatures 15 / 14, RPPA
10 / 12, metabolites 11 / 13, miRNA 11 / 13, histone marks 9 / 13, protein abundance 11 / 12, promoter methylation
9 / 12. This card does not record the number of lines and columns of each output or the training-side coverage:
they are in the `.json` and `report.json` files on the H20.

## Known limits

- The files are older releases. The newest releases of two of them (26Q1 global signatures, DepMap's harmonized
  protein table) need a browser download and were not used (SL protocol §23).
- The download dates and checksums of the files are not recorded in the repository.
