"""Recompute one full-size case from Section 7 and compare its unrounded prices."""

import argparse

import torch

from .paper import Case, PRODUCTS, paper_cases
from .run_campaign import run_case
from .tables import ARCHIVE, read_runs


def main() -> None:
    """Check one paper seed, without writing files or using archived values in the solver."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("baseline", "horizons", "refinement"))
    parser.add_argument("product", choices=PRODUCTS)
    parser.add_argument("--steps", type=int, help="default 200, or 400 for refinement")
    parser.add_argument("--theta", type=float, default=0.02, help="margin period in years")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    steps = args.steps if args.steps is not None else (400 if args.study == "refinement" else 200)
    case = Case(args.study, args.product, steps, args.theta, args.seed)
    if case not in paper_cases():
        parser.error("this combination is not in the paper; see reproducibility/README.md")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; CPU random streams differ from the paper")
    torch.set_num_threads(4)
    print(f"Running {case} on {args.device}, 200,000 paths", flush=True)
    actual = run_case(case, torch.device(args.device))
    expected = read_runs(ARCHIVE / "runs.json")[case]
    print(f"{'Price':<17} {'Recomputed':>20} {'Archived':>20} {'Difference':>13}")
    for method in ("black_scholes", *case.methods):
        if method == "black_scholes":
            x, y = actual[method], expected[method]
        else:
            x, y = actual["prices"][method], expected["prices"][method]
        print(f"{method:<17} {x:20.16f} {y:20.16f} {x-y:+13.4e}")
    if actual != expected:
        raise SystemExit("Not bit-identical. Check device, software versions and differences above.")
    print("All unrounded prices match exactly.")


if __name__ == "__main__":
    main()
