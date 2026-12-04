# Extra Bulk Lines, DepMap 26Q1

**Role:** DepMap lines outside the [226 split](cell-line-geneeffect-226.md) with 26Q1 bulk RNA; input to the [final split](cell-line-geneeffect-split.md) (708 `bulk_labelled`, 570 `bulk_unlabelled` after excluding lines with built single cells) for training the linear model ([GeneEffect protocol §6](../03-geneeffect-protocol.md#6-linear-model)) and stage-two bulk training lines.

## Membership (`configs/benchmarks/extra_bulk_lines_26Q1.json`)

| Group | Lines | Definition |
| --- | ---: | --- |
| Labelled | 918 | Outside 226, with 26Q1 bulk RNA and GeneEffect |
| Unlabelled | 576 | Outside 226, with 26Q1 bulk RNA only |
| Excluded | 12 | Shares a `PatientID` with a validation or test line (never read) |

- **Lineage exclusion:** `configs/linear_model/default_linear_model.yaml` drops `Lymphoid` and `Myeloid` (`OncotreeLineage`, 133 labelled lines) from the linear model's training side because validation/test contain no haematopoietic lines.
- **Query rule:** Validation bulk RNA is read only in labelled oracle rows; test bulk RNA is never read ([GeneEffect protocol §5](../03-geneeffect-protocol.md#5-rules)).

## Artifacts & Rebuild

- Files: `configs/benchmarks/extra_bulk_lines_26Q1.json`, `src/data/builders/build_extra_bulk_lines.py`, `src/data/extra_lines.py`.

```bash
uv run python -m src.data.builders.build_extra_bulk_lines \
    --model data/sl_dependency_v0/raw/depmap/Model.csv \
    --gene-effect data/sl_dependency_v0/raw/depmap/CRISPRGeneEffect.csv \
    --bulk data/sl_dependency_v0/raw/depmap/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv \
    --split configs/benchmarks/cell_line_geneeffect_226_split.json \
    --out configs/benchmarks/extra_bulk_lines_26Q1.json
```
