# DepMap Public 26Q1

**Role:** Pinned CRISPR GeneEffect labels (`CRISPRGeneEffect.csv`), bulk RNA, and omics tables for stage one and the SL protocol, joined strictly by DepMap `ModelID`.

## Files

Remote root (`data/sl_dependency_v0/raw/depmap/`):
- `CRISPRGeneEffect.csv` — continuous population-level gene-effect scores (columns: `SYMBOL (entrez)`).
- `Model.csv` — cell-line metadata (`ModelID`, `PatientID`, `OncotreeLineage`, `CCLEName`, `SangerModelID`, `RRID`).
- `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv` — bulk `log2(TPM + 1)` expression.
- `PortalOmicsCNGeneLog2.csv`, `OmicsSomaticMutationsMatrixHotspot.csv`, `OmicsSomaticMutationsMatrixDamaging.csv` — copy number and somatic mutation matrices.

## Pitfalls & Scope

- Never join by informal cell-line name (e.g. K562 is `ACH-000551`, `CellLineName = K-562`).
- DepMap GeneEffect is single-gene dependency, **never** an SL label ([blueprint §3.1](../01-blueprint.md#31-synthetic-lethality-two-operational-definitions)).
