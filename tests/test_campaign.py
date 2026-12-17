"""Check the article protocol and the restart behavior without a full GPU campaign."""

from dataclasses import asdict
import json
import sys

import pytest

from initial_margin import run_campaign
from initial_margin.config import ExperimentConfig
from initial_margin.paper import paper_cases
from initial_margin.run_campaign import settings


def test_paper_parameters():
    """Check all production settings against the protocol used for the retained runs."""
    cfg = ExperimentConfig()
    assert (cfg.spot, cfg.strike, cfg.butterfly_half_width, cfg.maturity) == (20, 20, 2, 1)
    assert cfg.funding_spread == cfg.rate == cfg.drift == 0.02
    assert (cfg.alpha, cfg.volatility, cfg.paths) == (0.99, 0.25, 200_000)
    assert (cfg.hermite_degree, cfg.ridge, cfg.dtype) == (2, 1e-10, "float64")
    for p in ("call", "butterfly"):
        assert settings("quadrature", p, False).quadrature_nodes == 256
        nested = settings("nested_mc", p, False)
        assert nested.nested_antithetic
        assert (nested.nested_training_states, nested.nested_inner_samples) == (2048, 32768)
        net = settings("learning", p, False)
        assert (net.learning_hidden_layers, net.learning_width, net.learning_batch_size) == (3, 32, 131072)
        assert (net.learning_rate, net.learning_initial_updates, net.learning_updates_per_date,
                net.learning_es_ridge, net.learning_dtype) == (1e-3, 2048, 128, 1e-5, "float32")


def test_resume_runs_only_the_missing_cases(tmp_path, monkeypatch):
    """Simulate an interruption and protect both partial and complete datasets."""
    folder = tmp_path / "run"
    path = folder / "runs.json"
    commands = ["campaign", "--output", str(folder), "--quick", "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", commands)
    seen = []

    def interrupted(case, device):
        """Interrupt the second case once, leaving the first one on disk."""
        seen.append(case)
        if len(seen) == 2:
            raise InterruptedError
        return {**asdict(case), "black_scholes": 1.0, "prices": dict.fromkeys(case.methods, 1.1)}

    monkeypatch.setattr(run_campaign, "run_case", interrupted)
    with pytest.raises(InterruptedError):
        run_campaign.main()
    partial = json.loads(path.read_text())
    assert len(partial["rows"]) == 1 and not partial["complete"]
    with pytest.raises(FileExistsError):
        run_campaign.main()
    monkeypatch.setattr(sys, "argv", commands + ["--resume"])
    run_campaign.main()
    assert [case.product for case in seen] == ["call", "butterfly", "butterfly"]
    assert json.loads(path.read_text())["complete"]
    with pytest.raises(SystemExit):
        run_campaign.main()


def test_positive_delay_and_alignment():
    """All paper delays move strictly forward by a whole number of steps."""
    for case in paper_cases():
        cfg = ExperimentConfig(time_steps=case.steps, margin_period=case.theta)
        assert cfg.delay_steps >= 1
        assert cfg.delay_steps * cfg.dt == pytest.approx(case.theta)
    with pytest.raises(ValueError, match="integer"):
        ExperimentConfig(time_steps=50, margin_period=0.03)


def test_case_checker_compares_raw_prices(monkeypatch, capsys):
    """Report differences even when they disappear at manuscript precision."""
    from initial_margin import check_case
    from initial_margin.tables import ARCHIVE, read_runs

    archive = read_runs(ARCHIVE / "runs.json")
    argv = ["check_case", "horizons", "butterfly", "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(check_case, "run_case", lambda case, device: archive[case])
    check_case.main()
    assert "match exactly" in capsys.readouterr().out
    case = next(c for c in archive if c.study == "horizons" and c.product == "butterfly"
                and c.seed == 42 and c.theta == 0.02)
    archive[case]["prices"]["learning"] += 1e-12
    with pytest.raises(SystemExit, match="Not bit-identical"):
        check_case.main()
    monkeypatch.setattr(sys, "argv", argv + ["--seed", "99"])
    with pytest.raises(SystemExit):
        check_case.main()
