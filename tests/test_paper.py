"""Audit every Section 7 table and the numerical statements in the text."""

from dataclasses import replace
import json
from statistics import mean, stdev

import pytest

from initial_margin.paper import Case, ESTIMATORS, PROXIES, paper_cases
from initial_margin.tables import ARCHIVE, comparisons, latex, markdown, read_runs, summarize, table_rows

RUNS = read_runs(ARCHIVE / "runs.json")


def test_complete_paper_design_and_matched_paths():
    """The two independent campaigns overlap on six sets of outer paths."""
    assert len(RUNS) == len(set(paper_cases())) == 82
    assert sum(len(row["prices"]) for row in RUNS.values()) == 282
    for case, row in RUNS.items():
        if case.study == "horizons" and case.theta == 0.02:
            other = RUNS[replace(case, study="baseline")]
            for m in PROXIES:
                assert row["prices"][m] == other["prices"][m]


def test_fields_are_recomputed_at_paper_precision():
    """Rebuild the four published tables, not a stored set of summaries."""
    tables = table_rows(RUNS)
    assert markdown(tables) == (ARCHIVE / "tables.md").read_text()
    assert [len(t) for t in tables] == [4, 4, 6, 6]
    assert tables[0][-1] == ["Article", "–", "≈ 1.00", "≈ 1.06"]
    assert tables[1][-1] == ["Article", "–", "≈ 0.70", "≈ 0.70"]
    assert tables[3][-1][2:] == ["2.0144 ± 0.0010", "2.0746 ± 0.0117", "2.0173 ± 0.0174"]
    assert r"0.858423 \pm 1.10\times10^{-3}" in latex(tables[0])
    assert [latex(t).count(r"\\") for t in tables] == [4, 4, 6, 6]


def test_dispersion_is_the_sample_sd_of_percentages():
    """Use sample SD across seeds, not standard error or variation of total prices."""
    grouped = summarize(RUNS)
    for (study, product, steps, theta), group in grouped.items():
        matching = [r for c, r in RUNS.items()
                    if (c.study, c.product, c.steps, c.theta) == (study, product, steps, theta)]
        assert len(matching) == {"baseline": 10, "horizons": 3, "refinement": 1}[study]
        for method, (avg, sd) in group.items():
            percentages = [100 * (r["prices"][method] / r["black_scholes"] - 1) for r in matching]
            assert avg == pytest.approx(mean(percentages), abs=1e-12)
            if study == "refinement":
                assert sd is None
            else:
                assert sd == pytest.approx(stdev(percentages), abs=1e-12)
            if study == "horizons" and method in PROXIES:
                assert sd < 0.006


def test_main_comparisons_and_time_refinement():
    """Check signs, denominators and rounded relative gaps quoted in Sections 1 and 7."""
    gaps = {(r["study"], r["product"], r["theta"]): r["relative_gap_percent"]
            for r in comparisons(RUNS)}
    for product, baseline, large, refined in [
        ("call", [-14.7, -14.4], -55.8, -55.8),
        ("butterfly", [5.5, 5.7], -18.4, -18.3),
    ]:
        base = gaps["baseline", product, 0.02]["quadrature"]
        assert [round(base[m], 1) for m in ("nonlinear", "linear")] == baseline
        assert round(gaps["horizons", product, 0.50]["quadrature"]["nonlinear"], 1) == large
        assert round(gaps["refinement", product, 0.50]["quadrature"]["nonlinear"], 1) == refined
        for method in ESTIMATORS:
            gap = gaps["horizons", product, 0.50][method]["nonlinear"]
            assert round(gap) in (range(-56, -54) if product == "call" else range(-18, -15))


def test_estimator_sensitive_butterfly_and_nested_comparisons():
    """At theta=0.10 the learned mean crosses both proxies; the other two do not."""
    groups = summarize(RUNS)
    b = groups["horizons", "butterfly", 200, 0.10]
    for proxy in ("nonlinear", "linear"):
        assert max(b["quadrature"][0], b["nested_mc"][0]) < b[proxy][0] < b["learning"][0]
    for key, group in groups.items():
        if key[0] == "horizons":
            nested = group["nested_mc"][0]
            assert abs(group["quadrature"][0] - nested) < abs(group["learning"][0] - nested)


@pytest.mark.parametrize("error", ["duplicate", "missing", "incomplete", "smoke", "nonfinite"])
def test_exports_fail_closed(tmp_path, error):
    """Do not publish partial or incompatible experiments as the manuscript tables."""
    data = json.loads((ARCHIVE / "runs.json").read_text())
    if error == "duplicate":
        data["rows"].append(data["rows"][0])
    elif error == "missing":
        data["rows"].pop()
    elif error == "incomplete":
        data["complete"] = False
    elif error == "smoke":
        data["quick"] = True
    else:
        data["rows"][0]["prices"]["linear"] = float("nan")
    path = tmp_path / "runs.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        read_runs(path)


def test_notebook_displays_the_verified_tables():
    """Catch stale executed outputs even when the underlying prices are correct."""
    notebook = json.loads((ARCHIVE.parent / "notebooks/initial_margin_results.ipynb").read_text())
    outputs = [out for cell in notebook["cells"] for out in cell.get("outputs", [])]
    assert not any(out["output_type"] == "error" for out in outputs)
    displayed = ["".join(out["data"]["text/markdown"]) for out in outputs
                 if "text/markdown" in out.get("data", {})]
    assert displayed == [markdown(table_rows(RUNS))]
