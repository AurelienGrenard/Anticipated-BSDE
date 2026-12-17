# Legacy experiments (not part of the submission)

This directory preserves the earlier numerical project at
[faaca79](https://github.com/AurelienGrenard/Anticipated-BSDE/tree/faaca79e10ea1d60dd77dd80dedf31ba20b2d33b),
without the superseded PDF. The simulated Peng–Yang figures, the third example
and the deterministic spatial-grid and quadrature refinements do **not** enter
the current paper. The legacy package names refer to this directory. Use a
separate environment and work from here if inspecting the historical code.

The original individual GPU outputs and their provenance are retained here
for traceability. From the repository root, `python legacy/extract_paper_runs.py`
prints the unrounded price archive used for the submission. It verifies
historical solver fingerprints, joins the horizon and ES files on matching
cases and checks equality of the shared quadrature prices before combining them.
The current package, tests and table reader need no files from this directory.
Release ZIPs exclude it.
