<div align="center">

  <h1>Generalizable Synthetic Lethality Prediction Across Unseen Contexts</h1>

  <h2>Context-specific synthetic-lethality ranking in held-out cancer cell lines.</h2>

  <a href="https://www.python.org/downloads/"><img alt="Python" src="https://img.shields.io/badge/python-3.11%E2%80%933.12-blue.svg"/></a>
  <a href="https://docs.astral.sh/uv/"><img alt="uv" src="https://img.shields.io/badge/managed%20with-uv-261230.svg"/></a>
  <a href="https://docs.astral.sh/ruff/"><img alt="Ruff" src="https://img.shields.io/badge/lint-ruff-orange.svg"/></a>

</div>

> Can a dependency profile predicted from a cell line's basal single-cell profile rank the synthetic-lethal partners of a gene lost in that line, when the line was excluded from every fitting and selection step, beyond what pan-essentiality, the partner's predicted dependency alone, pair identity and a context-ablated model already achieve?

Stage one predicts DepMap GeneEffect for held-out cell lines; stage two ranks SL partners against experimental SL-database labels ([blueprint](docs/01-blueprint.md), §3). The generalization axis is the **cell line**; genes are not held out.

## Quick start

```bash
git clone git@github.com:ENNCELADUS/generalizable-sl-prediction.git
cd generalizable-sl-prediction
uv sync                                                   # Python 3.11–3.12, project-local .venv
uv run python -m pytest tests -q > pytest.txt 2>&1        # synthetic fixtures, no external data
.venv/bin/ruff check .
```

Running the pipeline needs the raw single-cell data, DepMap labels and model weights, which live only on the GPU host and are not in git.

## Where things are

- [`docs/01-blueprint.md`](docs/01-blueprint.md): the research statement (start here). [`docs/02-literature-review.md`](docs/02-literature-review.md): related work; [`docs/notes/2026-11-26-sl-baseline-literature-review.md`](docs/notes/2026-11-26-sl-baseline-literature-review.md): net-new 2023–2026 SL baseline audit.
- [`docs/03-geneeffect-protocol.md`](docs/03-geneeffect-protocol.md) (rules §5) and [`docs/04-sl-ranking-protocol.md`](docs/04-sl-ranking-protocol.md) (rules §3): the active executable protocols and their rules. `docs/specs/` (local only, not tracked): live designs/plans (`history/` for completed designs); `docs/notes/` (local only): active literature & encoder reviews.
- [`docs/data/`](docs/data/): one card per dataset; read it before using the data.
- [`src/README.md`](src/README.md): one line per module. [`hpc/README.md`](hpc/README.md): every command, run on the H20 host.
- [`results/`](results/) (local only, not tracked): one record per finished run (`summary.html`; older runs have a `README.md`).
- [`CLAUDE.md`](CLAUDE.md): rules and the current state, for coding agents.

## Data roles

| Source | Role |
| --- | --- |
| Basal single-cell atlases | Context input: the basal cells of every single-cell line ([split card](docs/data/cell-line-geneeffect-split.md), [atlas search](docs/data/single-cell-atlas-search.md)). |
| DepMap 26Q1 | GeneEffect labels and bulk expression, joined by ModelID ([card](docs/data/depmap-public-26q1.md)). |
| Perturb-seq anchors | Response data that the preparation still writes (K562, HepG2, Jurkat, HCT116); the joint GeneEffect model that read it is removed. |
| Multi-line SL screens | Multi-study SL benchmark: 58 studies, 310 screens, 135 lines (15 without a ModelID join by Cellosaurus ID), 76 lines in the genetic-screen headline, SL split ([card](docs/data/sl-benchmark.html), [design](docs/specs/2026-10-29-multi-study-sl-benchmark-design.md), [baselines](results/sl_study_benchmark/summary.html), [model status](model-status.html)). |
