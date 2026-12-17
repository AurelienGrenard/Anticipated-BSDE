"""Extract raw prices, not summaries, from the archived CUDA campaigns.

Run from the repository root with: python legacy/extract_paper_runs.py
The November scripts are used only for the historical data format.
"""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "initial_margin/results"


def load(name):
    """Check that the code used to produce this archive is still available."""
    payload = json.loads((DATA / name).read_text())
    for path, digest in payload["runtime"]["source_sha256"].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name}: source mismatch for {path}")
    if not payload.get("complete", True):
        raise ValueError(f"{name}: incomplete campaign")
    return payload


def case(study, cfg, base, prices):
    """Retain the identification variables and every unrounded price."""
    return dict(study=study, product=cfg["product"], steps=cfg["time_steps"],
                theta=cfg["margin_period"], seed=cfg["seed"], black_scholes=base, prices=prices)


def extract():
    """Join the two three-seed studies only after verifying identical quadrature prices."""
    rows, sources, audits = [], {}, {}
    for product in ("call", "butterfly"):
        name = f"atm_{product}_experiment.json"
        payload = load(name)
        sources[name] = payload["runtime"]["git_revision"]
        for record in payload["rows"]:
            met = record["metrics"]
            prices = {k: met[v]["price"] for k, v in (
                ("quadrature", "direct_mkabsde"), ("nonlinear", "nonlinear_proxy"),
                ("linear", "linear_proxy"))}
            rows.append(case("baseline", record["config"], met["black_scholes_no_im"]["price"], prices))
    for name in ("cvar_method_comparison.json", "cvar_method_long_horizons.json"):
        payload = load(name)
        sources[name] = payload["runtime"]["git_revision"]
        for record in payload["rows"]:
            key = record["product"], record["margin_period"], record["seed"]
            if key in audits:
                raise ValueError(f"duplicate ES case {key}")
            audits[key] = record
    for study, folder in (("horizons", "margin_periods"), ("refinement", "margin_period_time_check")):
        name = folder + "/metadata.json"
        metadata = load(name)
        sources[name] = metadata["runtime"]["git_revision"]
        for line in (DATA / folder / "runs.jsonl").read_text().splitlines():
            record = json.loads(line)
            cfg, result = record["config"], record["result"]
            prices = {k: result["methods"][v]["price"] for k, v in (
                ("quadrature", "direct"), ("nonlinear", "nonlinear"), ("linear", "linear"))}
            base = result["black_scholes_price"]
            if study == "horizons":
                audit = audits.pop((cfg["product"], cfg["margin_period"], cfg["seed"]))
                if (audit["config"] != cfg or audit["black_scholes_price"] != base
                        or audit["methods"]["quadrature"]["price"] != prices["quadrature"]):
                    raise ValueError(f"unmatched ES and proxy experiments: {cfg}")
                for method in ("learning", "nested_mc"):
                    prices[method] = audit["methods"][method]["price"]
            rows.append(case(study, cfg, base, prices))
    if audits:
        raise ValueError("unmatched ES runs")
    runtime = metadata["runtime"]
    runtime.pop("git_revision")
    runtime["original_revisions"] = sources
    return {"runtime": runtime, "quick": False, "complete": True, "rows": rows}


if __name__ == "__main__":
    json.dump(extract(), sys.stdout, indent=2, allow_nan=False)
    print()
