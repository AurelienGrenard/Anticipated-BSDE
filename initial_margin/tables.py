"""Rebuild Section 7 from individual prices. Only the Python standard library is needed."""

import argparse
from collections import defaultdict
from difflib import unified_diff
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from .paper import ARTICLE_PRICES, ESTIMATORS, GRIDS, HORIZONS, PRODUCTS, PROXIES, Case, paper_cases

ARCHIVE = Path(__file__).resolve().parent / "results"
NAMES = ("call", "butterfly", "margins", "methods")
HEADERS = (
    ("N", "MVA ABSDE", "Nonlinear proxy", "Linear proxy"),
    ("N", "MVA ABSDE", "Nonlinear proxy", "Linear proxy"),
    ("Product", "θ", "Direct MVA ABSDE", "Nonlinear proxy", "Linear proxy"),
    ("Product", "θ", "Gauss–Legendre", "VaR/ES learning", "Nested MC"),
)
TITLES = ("ATM call", "ATM butterfly", "Larger margin periods", "Changing the ES estimator")


def read_runs(path: Path) -> dict:
    """Reject missing, duplicate or smoke-test cases before aggregating prices."""
    data = json.loads(path.read_text())
    if not data["complete"] or data["quick"]:
        raise ValueError("expected a complete paper campaign, not partial or smoke results")
    runs = {}
    for row in data["rows"]:
        key = Case(**{name: row[name] for name in Case.__annotations__})
        if key in runs or set(row["prices"]) != set(key.methods):
            raise ValueError(f"duplicate case or incorrect method set: {key}")
        if not all(isfinite(x) and x > 0 for x in (row["black_scholes"], *row["prices"].values())):
            raise ValueError(f"invalid option price: {key}")
        runs[key] = row
    if set(runs) != set(paper_cases()):
        raise ValueError("cases do not match the paper grids, horizons and seeds")
    return runs


def summarize(runs: dict) -> dict:
    """Compute each run's MVA percentage before taking means and sample SDs."""
    groups = defaultdict(lambda: defaultdict(list))
    for case, row in runs.items():
        base = row["black_scholes"]
        for method, price in row["prices"].items():
            groups[case.study, case.product, case.steps, case.theta][method].append(
                100 * (price - base) / base
            )
    return {key: {method: (mean(xs), stdev(xs) if len(xs) > 1 else None)
                  for method, xs in group.items()} for key, group in groups.items()}


def baseline_cell(avg: float, sd: float) -> str:
    """Use the precision and scientific notation of Tables 1 and 2."""
    mantissa, exponent = f"{sd:.2e}".split("e")
    return f"{avg:.6f} ± {mantissa} × 10^{int(exponent)}"


def table_rows(runs: dict) -> list:
    """Return all four table bodies in manuscript order, including published prices."""
    stats = summarize(runs)
    tables = [[], [], [], []]
    for i, product in enumerate(PRODUCTS):
        for n in GRIDS:
            group = stats["baseline", product, n, 0.02]
            tables[i].append([str(n), *(baseline_cell(*group[m]) for m in PROXIES)])
        base = runs[Case("baseline", product, 50, 0.02, 42)]["black_scholes"]
        published = [f"≈ {100 * (price - base) / base:.2f}" for price in ARTICLE_PRICES[product]]
        tables[i].append(["Article", "–", *published])
        for theta in HORIZONS:
            group = stats["horizons", product, 200, theta]
            label = [product.capitalize(), f"{theta:.2f}"]
            tables[2].append([*label, *(f"{group[m][0]:.4f}" for m in PROXIES)])
            tables[3].append([*label, *(f"{group[m][0]:.4f} ± {group[m][1]:.4f}"
                                       for m in ESTIMATORS)])
    return tables


def markdown(tables: list) -> str:
    """Generate a readable report with identical numbers to the paper."""
    lines = ["# Section 7 — MVA as a percentage of the Black–Scholes price", "",
             "Tables 1–2: ten seeds. Tables 3–4: three seeds at N = 200. "
             "± denotes a sample SD in percentage points. Article rows are approximate.", ""]
    for i, rows in enumerate(tables):
        lines.extend([f"## Table {i+1}. {TITLES[i]}", ""])
        for row in [HEADERS[i], ["---"] + ["---:"] * (len(HEADERS[i])-1), *rows]:
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines)


def latex(rows: list) -> str:
    """Format the same data as tabular rows with a single product label per group."""
    output = []
    previous = None
    for label, *values in rows:
        if label == "Article" or (label == "Butterfly" and previous == "Call"):
            output.append(r"\addlinespace")
        cells = [label if label != previous else ""]
        for value in values:
            number = value.replace("±", r"\pm").replace("≈", r"\approx")
            if " × 10^" in number:
                significand, exponent = number.split(" × 10^")
                number = significand + r"\times10^{" + exponent + "}"
            cells.append("--" if number == "–" else f"${number}$")
        output.append(" & ".join(cells) + r"\\")
        previous = label
    return "\n".join(output) + "\n"


def comparisons(runs: dict) -> list:
    """Compute the signed relative gaps in the text, including the N=400 check."""
    records = []
    for (study, product, steps, theta), group in sorted(summarize(runs).items()):
        if study == "baseline" and steps != 200:
            continue
        gaps = {method: {proxy: 100 * (group[method][0] / group[proxy][0] - 1)
                         for proxy in ("nonlinear", "linear")}
                for method in ESTIMATORS if method in group}
        records.append(dict(study=study, product=product, steps=steps, theta=theta,
                            relative_gap_percent=gaps))
    return records


def main() -> None:
    """Display the tables, optionally export them and verify all printed digits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ARCHIVE / "runs.json")
    parser.add_argument("--output", type=Path, help="new directory for Markdown, TeX and gaps")
    parser.add_argument("--check", action="store_true", help="compare with the paper at printed precision")
    args = parser.parse_args()
    runs = read_runs(args.runs)
    tables = table_rows(runs)
    report = markdown(tables)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "tables.md").write_text(report)
        for i, (name, rows) in enumerate(zip(NAMES, tables), 1):
            (args.output / f"table_{i}_{name}.tex").write_text(latex(rows))
        (args.output / "comparisons.json").write_text(json.dumps(comparisons(runs), indent=2) + "\n")
    else:
        print(report)
    if args.check:
        expected = (ARCHIVE / "tables.md").read_text()
        if report != expected:
            diff = unified_diff(expected.splitlines(), report.splitlines(), "paper", "recomputed")
            raise SystemExit("\n".join(diff))
        print("Tables 1–4 match the paper at printed precision.")


if __name__ == "__main__":
    main()
