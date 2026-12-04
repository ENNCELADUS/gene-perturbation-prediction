# Final Cell-Line Split

**Authority:** `configs/benchmarks/cell_line_geneeffect_split.json` and `.csv` — the sole membership authority for stage-one fitting and evaluation. Built from the [226 split](cell-line-geneeffect-226.md), [single-cell extras](single-cell-atlas-search.md), and [bulk extras](extra-bulk-lines-26q1.md).

## Roles

| Role | Lines | Definition |
| --- | ---: | --- |
| `train` | 400 | Single-cell training lines (171 from the 226 + built single-cell extras; 384 labelled, 16 `unlabeled_train` without 26Q1 GeneEffect: PC9, HeLa, and SL-only lines) |
| `val` | 27 | Held-out validation lines (PK-45H replaced PA-TU-8988S on 2026-11-04) |
| `test` | 28 | Held-out test lines (ABC-1 and HT-55 replaced A549 and SW 620 on 2026-11-04) |
| `bulk_labelled` | 708 | Bulk-only training lines with 26Q1 GeneEffect |
| `bulk_unlabelled` | 570 | Bulk-only lines without 26Q1 GeneEffect (encoder rows only) |
| `excluded` | 7 | Lines sharing a `PatientID` with a validation or test line; never read |

## Fit rules

- Gene means, variable/selective gene sets, residual SD, and models fit on labelled training lines only ([GeneEffect protocol §3.2, §5](../03-geneeffect-protocol.md#5-rules); `src/data/splits.py:assert_fit_eligible`).
- The linear model also trains on `bulk_labelled` lines outside dropped lineages (`Lymphoid`, `Myeloid`), bridging paired single-cell training lines ([GeneEffect protocol §6](../03-geneeffect-protocol.md#6-linear-model)).
- `cell_line_geneeffect_split.csv` stores `split`, `model_id`, `patient_id`, `lineage`, `expression_source` for all 434 single-cell lines.

## Rebuild

```bash
uv run python -m src.data.builders.build_cell_line_geneeffect_split \
    --split-226 configs/benchmarks/cell_line_geneeffect_226_split.json \
    --single-cell configs/benchmarks/extra_single_cell_lines_26Q1.json \
    --bulk configs/benchmarks/extra_bulk_lines_26Q1.json \
    --out configs/benchmarks/cell_line_geneeffect_split.json
```
