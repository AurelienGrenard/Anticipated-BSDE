# Markovian Anticipated Backward Stochastic Differential Equations and Their Time Discretization

Cyril Bénézet, Stéphane Crépey and Aurélien Grenard · Submission package · December 2026

[![Zenodo DOI: 10.5281/zenodo.25331791](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25331791-blue)](https://doi.org/10.5281/zenodo.25331791) · [Paper on arXiv](https://arxiv.org/abs/2612.22065) · [Tables 1–4](initial_margin/results/tables.md) · [Executed notebook](initial_margin/notebooks/initial_margin_results.ipynb) · [Numerical method](initial_margin/README.md)

## Check the paper in seconds

From the repository root, with Python 3.11 and **no dependencies or GPU**:

```bash
python tools/verify_artifacts.py
python -m initial_margin.tables --check
```

The first command verifies the SHA-256 manifest. The second rebuilds the four
tables from unrounded, per-seed prices, prints them and checks every displayed
digit. It does not run a solver. To also save the four LaTeX table bodies,
Markdown and the relative gaps quoted in the text, use a **new** directory:

```bash
python -m initial_margin.tables --check --output reruns/tables
```

| Where to look in the paper | What to reproduce |
| --- | --- |
| Example 4.4 | Two exact calculations with conditional expectations. No simulation or fitted coefficients. |
| Sections 5–6 | [MVA solver](initial_margin/solvers.py), [Hermite regression](hermite/regression.py) and [conditional ES](initial_margin/risk/) |
| Tables 1–2 | Call and butterfly, 50/100/200 time steps, ten seeds |
| Table 3 and Section 7.1 | Three margin periods at 200 steps, plus a separate 400-step check |
| Table 4 | Gauss–Legendre, VaR/ES learning and nested Monte Carlo on common paths |

The numbers are **MVA percentages**, not total prices. Tables 1–2 use ten
seeds; Tables 3–4 use the first three. This explains the slightly different
means at the same horizon. The rows marked *Article* come from published
proxy prices, not from our simulations.

## Run the solvers

Use Python 3.11 in a fresh virtual environment. Run all commands from the
project root. Alternatively, use `conda env create -f environment.yml` and
`conda activate anticipated-bsde` instead of the pip installation below.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m initial_margin.run_campaign --quick --device cpu --output reruns/smoke
```

The smoke test exercises both products and all five pricing methods with
reduced settings. It is not a reproduction of the published numbers.

To check **one seed at full size** on the reference GPU, without writing files:

```bash
python -m initial_margin.check_case baseline call
python -m initial_margin.check_case horizons butterfly --theta 0.02 --seed 42
```

These compare unrounded total prices, not the means across seeds. The second
also trains the VaR/ES network and runs nested Monte Carlo. This exact check
is stricter than comparing the displayed digits.

For a **full rerun**, use the [reference CUDA environment](reproducibility/README.md).
The following commands simulate all 82 cases from scratch, export the results
and compare them with the paper. They never overwrite the archive.

```bash
python -m initial_margin.run_campaign --device cuda --output reruns/full
python -m initial_margin.tables --runs reruns/full/runs.json --output reruns/full/tables --check
```

If interrupted, repeat the first command with `--resume`. Different hardware
or numerical libraries can change the last digits, especially for neural
network training. The comparison prints any differences without replacing
the new estimates. See [Reproducibility](reproducibility/README.md) for seeds,
hardware, provenance and archive checks.

The code is licensed under [BSD-3-Clause](LICENSE). See [CITATION.cff](CITATION.cff)
for citation metadata.
