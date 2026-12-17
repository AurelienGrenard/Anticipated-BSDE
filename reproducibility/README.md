# Reproducing the submission

The release is designed to work unpacked, including offline. The PDF, executed
notebook, summary tables and raw prices are in the archive. No TeX installation,
API key, pretrained network, private dataset or Git checkout is needed.

## Archived results versus simulation

From the repository root:

```bash
python tools/verify_artifacts.py
python -m initial_margin.tables --check --output reruns/export
```

The SHA-256 manifest identifies the submission PDF, code, environment files,
notebook, prices and reference report. Table regeneration uses only Python's
standard library and the unrounded total prices in
[`runs.json`](../initial_margin/results/runs.json). The expected Markdown report
is read only for the final comparison. The four exported LaTeX fragments
contain the rows, in paper order, without the tabular environment.

The [reference protocol](../initial_margin/paper.py) has 82 cases:

| Study | N | θ (years) | Seeds per product | Cases |
| --- | --- | --- | --- | ---: |
| Tables 1–2 | 50, 100, 200 | 0.02 | 42–51 | 60 |
| Tables 3–4 | 200 | 0.02, 0.10, 0.50 | 42–44 | 18 |
| Section 7.1 time check | 400 | 0.10, 0.50 | 42 | 4 |

Each case records the product, number of steps, horizon, seed, analytic
Black–Scholes price and total prices. All rows use 200,000 outer paths.
The call and butterfly are separate products. Within a case the simulated
paths are shared across methods. The horizon study shares the quadrature
price between Tables 3 and 4, not the ten-seed average from Tables 1–2.

For each seed we compute 100 × (price − BS) / BS. The SD divides by the
number of seeds minus one. For the one-seed time check no SD is reported.
`comparisons.json` contains signed relative gaps, using the proxy **mean**
as denominator. The reference prices for the *Article* rows are the
nonlinear/linear prices at strike 20 published by Agarwal et al. (2019):
2.1959 / 2.1971 for the call and 0.3112 / 0.3112 for the butterfly.
The percentages use the unrounded analytic BS price, not the rounded
2.1741 or 0.3090. The nonlinear call uses the Black–Scholes representation
in Remark 4.1 and Table 1, not the finite-difference column.

## Fresh run

Reference machine: NVIDIA GeForce RTX 4090 Laptop GPU, Python 3.11.15,
PyTorch 2.12.1+cu130, CUDA 13.0, NumPy 2.4.6, four CPU threads.
The original runtime metadata and source fingerprints are preserved in
`runs.json`. On Linux with a compatible NVIDIA driver, in an isolated
Python 3.11 environment:

```bash
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pytest -q
python -m initial_margin.run_campaign --device cuda --output reruns/full
python -m initial_margin.tables --runs reruns/full/runs.json --output reruns/full/report --check
```

For one full-size case, use `python -m initial_margin.check_case STUDY PRODUCT`
with `--steps`, `--theta` and `--seed` from the protocol above. For example,
`python -m initial_margin.check_case refinement call --theta 0.50` checks
the 400-step call on seed 42. The command reports every price difference
and returns a nonzero exit status for any difference before rounding.

A full run is substantially more expensive than the CPU check. Each completed
case is saved atomically. To continue an interrupted run in the same environment:

```bash
python -m initial_margin.run_campaign --device cuda --output reruns/full --resume
```

Use a new directory for each independent run or export. The simulator never
reads the archived prices. With `--quick --device cpu` it uses 512 paths,
50 steps and reduced inner/learning budgets. Such output is rejected by the
paper table exporter. CPU and CUDA random number generators are not interchangeable.

The numerical scheme and Hermite solves use float64. The VaR network uses
float32, three Softplus layers of width 32, Adam (learning rate 0.001), batches
of 131,072, 2,048 initial updates and 128 warm-started updates per earlier
positive date. The frozen-feature ES ridge is 10⁻⁵. Nested and learning seeds
use offsets of 200,000 and 400,000 from the common outer seed, respectively.
See [risk/](../initial_margin/risk/) for date and batch substreams. Floating-point
reductions and training can vary with platform. The comparison uses displayed
precision, not equality of file hashes across fresh runs.

## Provenance

The submission reorganizes previously computed prices; it does not replace
them with newly fitted or hand-entered numbers. The original source hashes
in the archive refer to the **historical** code, not to the submission's
new runner. In a Git checkout, the provenance check is:

```bash
python legacy/tools/verify_artifacts.py
python legacy/extract_paper_runs.py | diff -u initial_margin/results/runs.json -
```

The second command checks the original code fingerprints, joins the archived
runs by their configurations, and verifies the shared quadrature prices exactly.
The reviewer ZIP does not need this historical material. To open the optional
notebook interactively, install JupyterLab 4.6.1 and ipykernel 7.3.0 separately.
