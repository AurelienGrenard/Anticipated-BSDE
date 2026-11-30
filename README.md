# Markovian anticipated BSDEs — reproducibility project

This repository contains the reproducibility code and retained numerical
outputs for:

> Cyril Bénézet, Stéphane Crépey, and Aurélien Grenard,  
> *Markovian Anticipated BSDEs, Their Feynman-Kac Representation, and Their Time-Discretization*, 2026.

Two independent numerical studies share one implementation of normalized
Hermite regression: the three Peng--Yang benchmarks used to test the time
scheme, and the initial-margin MKABSDE with conditional CVaR.

## Preprint

[Markovian Anticipated BSDEs, Their Feynman-Kac Representation, and Their Time-Discretization](Markovian%20Anticipated%20BSDEs%2C%20Their%20Feynman-Kac%20Representation%20and%20the%20Convergence%20Rate%20of%20Their%20Time-Discretization.pdf) (PDF, 28 November 2026).

Preprint, 2026; not yet submitted.

## Project layout

```text
./
├── hermite/                shared Hermite basis and FP64 ridge regression
├── peng_yang/              three explicit ABSDE benchmarks
│   ├── README.md
│   ├── notebooks/
│   ├── results/
│   └── figures/
├── initial_margin/         direct CVaR MKABSDE and its two proxy BSDEs
│   ├── README.md
│   ├── risk/               quadrature, nested MC, and VaR/ES learning
│   ├── notebooks/
│   └── results/
├── tests/                  common, solver, artifact, and benchmark checks
├── reproducibility/        artifact checksums and figure correspondence
├── tools/                  artifact verification and manuscript table export
├── environment.yml         pinned Conda/Python entry point
├── pyproject.toml          package metadata and command-line entry points
├── requirements.txt        exact Python dependency versions
├── CITATION.cff
└── LICENSE
```

The shared package is intentionally small. It contains only the orthonormal
Hermite basis, the scalar ridge solve, and prediction from fitted coefficients.
State normalization, equations, simulations, and backward updates remain inside
their respective experiments.

The current preprint is linked above. Manuscript sources and reference articles
are kept outside this repository.

## Installation

The reference environment uses Python 3.11.15 and the exact package versions
in `requirements.txt`:

```bash
conda env create -f environment.yml
conda activate anticipated-bsde
python -m pip install --no-deps -e .
```

A standard Python 3.11 virtual environment followed by
`python -m pip install -r requirements.txt` is equivalent.

The pinned environment is the reference environment. Complete reproduction is
intended for a CUDA-capable GPU; all tests and smoke campaigns also run on CPU.

## Complete reproduction

First verify the retained release from the repository root:

```bash
pytest -q
python tools/verify_artifacts.py
```

The following commands deliberately replace its retained results. Use a
separate checkout for a complete reproduction; fresh timings and notebook
metadata will not match the release checksums.

```bash
python -m peng_yang.run_campaign --device cuda
python -m peng_yang.make_figures
python -m initial_margin.run_campaign --device cuda
python -m initial_margin.compare_risk_estimators --device cuda \
  --deltas 0.02 0.10 0.50 --output /tmp/absde-es-reproduction.json
python -m initial_margin.deterministic_reference \
  --output initial_margin/results/deterministic_reference.json
```

The first command retrains all three Peng--Yang examples on six time grids and
three seeds. The third command recomputes both initial-margin products on three
grids and ten seeds. The intervening comparison runs three conditional-CVaR
estimators inside the same direct MKABSDE at the finest grid for each of
the three horizons; it refuses to overwrite an existing output. No training
command reads a checkpoint as an input.

For inexpensive pipeline checks:

```bash
python -m peng_yang.run_campaign --quick --device cpu
python -m initial_margin.run_campaign --quick --device cpu
python -m initial_margin.compare_risk_estimators --quick --device cpu
```

Smoke outputs are written under `/tmp` and never replace the retained paper
artifacts.

The larger-margin-period table has its own reproducible command:

```bash
python -m initial_margin.margin_periods --device cuda --output-dir /tmp/absde-margin-table
```

This runs both products at `Delta = 0.02, 0.10, 0.50` with degree-two Hermite
regression, 200 time steps, 200,000 paths and three seeds. Use a new output
directory for each reproduction. The independent space/time/quadrature checks
and their commands are documented in [initial_margin/README.md](initial_margin/README.md#larger-margin-periods).

## Executed result notebooks

- `peng_yang/notebooks/peng_yang_results.ipynb` records the full command,
  convergence tables, and six supplementary benchmark figures.
- `initial_margin/notebooks/initial_margin_results.ipynb` records the full
  commands, the call/butterfly relative-MVA tables, and the three-estimator
  direct-MKABSDE comparison, plus the larger-margin-period table and its checks.

The notebooks are presentation layers only: they read committed JSON and PNG
artifacts and contain no solver implementation.

The four initial-margin tables in the preprint and the supplementary spatial-grid comparison can be regenerated with
`python tools/export_initial_margin_tables.py --output-dir /tmp/absde-paper-tables`.
CPU tests and retained-artifact checks run automatically on pull requests;
they do not rerun the full GPU campaigns.

## Integrity and interpretation

`reproducibility/artifacts.sha256` identifies the exact checkpoints, JSON files,
figures, and executed notebooks retained with this release. The portable
verification command above checks it without relying on a platform-specific
`sha256sum` executable. Recompute the manifest only after a deliberate full
reproduction.

Fixed seeds make each campaign repeatable on a fixed software stack and GPU.
Floating-point reductions may vary slightly across devices and PyTorch/CUDA
versions. The initial-margin direct solution has no external closed form. Its
one-dimensional deterministic reference uses the same time-discrete scheme and
CVaR rule; only the conditional functions are evaluated by state-grid
quadrature instead of Monte Carlo regression. Their difference provides a
fixed-grid check that also includes interpolation and quadrature errors; it
does not isolate the regression error or provide an exact solution.

Both initial-margin payoffs use 256 full-law Gauss--Legendre nodes and Hermite
degree two. For the direct price at the paper rates there are two Hermite fits
(continuation and updated MVA); the ES enters the pathwise update directly.
Only the nonlinear proxy needs a fitted control. Reproduce into fresh outputs with `--output-directory` (main
campaign), `--output` (method comparison and deterministic reference), or
`--output-dir` (larger-margin campaigns). Retained-file checksums are an
integrity check, not an equality criterion for fresh runtime metadata.

The code is released under the BSD 3-Clause License. Citation metadata are in
`CITATION.cff`.
