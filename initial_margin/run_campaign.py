"""Run the experiments in Section 7 without reading any archived estimates."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import torch

from .config import ExperimentConfig
from .paper import Case, PRODUCTS, paper_cases
from .problem import black_scholes_product_value
from .reproducibility import provenance
from .risk import RiskEstimatorConfig, paper_risk_config
from .simulation import simulate_paths
from .solvers import solve_direct, solve_proxy


def settings(method: str, product: str, quick: bool) -> RiskEstimatorConfig:
    """Use the archived ES settings except in the small CPU smoke test."""
    cfg = paper_risk_config(method, product)
    if quick and method == "nested_mc":
        return replace(cfg, nested_inner_samples=512, nested_training_states=128)
    if quick and method == "learning":
        return replace(cfg, learning_width=8, learning_initial_updates=16,
                       learning_updates_per_date=2, learning_batch_size=512)
    return cfg


def run_case(case: Case, device: torch.device) -> dict:
    """Price all equations of one run using the very same simulated paths."""
    quick = case.study == "smoke"
    cfg = ExperimentConfig(product=case.product, time_steps=case.steps, seed=case.seed,
                           margin_period=case.theta, paths=512 if quick else 200_000)
    paths = simulate_paths(cfg, device)
    # Match the original floating-point evaluation of the analytic denominator.
    # Tables 1–2 used the CPU; the horizon and refinement studies used the GPU.
    spot = torch.tensor([cfg.spot], dtype=torch.float64,
                        device="cpu" if case.study == "baseline" else device)
    base = float(black_scholes_product_value(0.0, spot, cfg)[0])
    prices = {}
    for method in case.methods:
        if method in ("nonlinear", "linear"):
            result = solve_proxy(cfg, *paths, linear=method == "linear")
        else:
            risk = settings(method, case.product, quick)
            result = solve_direct(cfg, *paths, risk_settings=risk)
        prices[method] = float(result.y_values[0, 0])
        del result
    return {**asdict(case), "black_scholes": base, "prices": prices}


def save(path: Path, data: dict) -> None:
    """Atomically checkpoint complete cases, never partial prices."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main() -> None:
    """Run all paper cases or check both payoffs on a small grid."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new directory for results")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--quick", action="store_true", help="smoke test only, not paper values")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; try --quick --device cpu")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    plan = ([Case("smoke", p, 50, 0.02, 42) for p in PRODUCTS]
            if args.quick else paper_cases())
    path = args.output / "runs.json"
    runtime = provenance(device)
    data = {"runtime": runtime, "quick": args.quick, "complete": False, "rows": []}
    if args.resume:
        data = json.loads(path.read_text())
        if data["complete"] or args.quick != data["quick"] or runtime != data["runtime"]:
            parser.error("only an incomplete run with the same code, device and settings can resume")
        done = [Case(**{k: row[k] for k in Case.__annotations__}) for row in data["rows"]]
        if len(done) >= len(plan) or done != plan[:len(done)]:
            parser.error("checkpoint does not match the campaign")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        save(path, data)

    start = len(data["rows"])
    for i, case in enumerate(plan[start:], start=start + 1):
        print(f"[{i}/{len(plan)}] {case}", flush=True)
        data["rows"].append(run_case(case, device))
        data["complete"] = i == len(plan)
        save(path, data)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
