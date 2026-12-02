"""Check the matched bootstrap and the checkpoint-to-plot workflow."""

import csv
from importlib import import_module
import json
import subprocess
import sys

import numpy as np
import pytest

sweep = import_module("experiments.wider-positions-drivers.fine_volatility_sweep")


def test_peak_frequency_resamples_one_batch_selection_for_every_cell():
    # Choosing batch A twice gives peaks [10, 11, 12], B twice [11, 12, 12].
    # A+B ties the first two widths in market 1 and the last two in market 2.
    # Narrower wins both exact ties, so A+B also has strict peaks [10, 11, 12].
    means = np.array([[[2, 0, 0], [0, 2, 0], [0, 0, 2]],
                      [[0, 2, 0], [0, 0, 2], [0, 0, 2]]])
    pooled, observed, bootstrap = sweep.peak_statistics(means, [10, 11, 12], 500, 43)
    np.testing.assert_array_equal(pooled, [10, 11, 12])
    np.testing.assert_array_equal(observed, [[10, 11, 12], [11, 12, 12]])
    np.testing.assert_array_equal(sweep.strictly_increasing(observed), [True, False])
    counts = np.random.default_rng(43).multinomial(2, [0.5, 0.5], size=500)
    np.testing.assert_array_equal(sweep.strictly_increasing(bootstrap), counts[:, 0] > 0)
    np.testing.assert_array_equal(bootstrap, np.where(counts[:, :1] > 0, observed[0], observed[1]))


def test_fine_sweep_design():
    assert sweep.SIGMAS == (0.03, 0.035, 0.04, 0.045, 0.05)
    assert sweep.WIDTHS == tuple(range(10, 36))
    assert len(sweep.BATCH_SEEDS) == 20 and min(np.diff(sweep.BATCH_SEEDS)) > 4
    assert sweep.PATHS_PER_BATCH == 100 and sweep.BOOTSTRAP_DRAWS == 10000
    markets, widths = sweep.market_grid("background-liquidity")
    config, levels, default_widths, _ = sweep.periodic.sweep_defaults("background-liquidity")
    assert tuple(levels) == (50_000, 40_000, 30_000, 20_000, 10_000)
    assert config["nominal_sigma"] == 0.07 and markets == [(0.07, level) for level in levels]
    assert widths == default_widths == (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 85, 100, 125, 150)


def test_informed_flow_design_holds_the_baseline_market_fixed():
    config, levels, widths, _ = sweep.periodic.sweep_defaults("informed-flow")
    baseline, *_ = sweep.periodic.sweep_defaults("volatility")
    assert config == baseline
    markets, fine_widths = sweep.market_grid("informed-flow")
    assert levels == (0, 500, 1000, 2000, 4000, 8000)
    assert markets == [(0.03, 30000, alpha3) for alpha3 in levels]
    assert widths == fine_widths and min(widths) == 1 and max(widths) == 150


def test_informed_flow_paired_intervals_cancel_common_batch_shocks(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "BOOTSTRAP_DRAWS", 100)
    monkeypatch.setattr(sweep.periodic, "plot_widths", lambda *args: None)
    # A large batch shock affects every cell. Increasing alpha3 changes the
    # advantage of +/-40 over +/-20 from -2 to +3, identically in both batches.
    means = np.array([[[100, 98], [90, 93]], [[-100, -102], [-110, -107]]])
    sweep.write_analysis(tmp_path, means, "informed-flow", [0, 8000], [20, 40], [1, 11], 3)
    with (tmp_path / "width_grid.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    wide_high = rows[-1]
    assert wide_high["n_paths"] == "6"
    for suffix in ("", "_ci_low", "_ci_high"):
        assert float(wide_high["change_in_width_advantage_vs_alpha3_zero" + suffix]) == pytest.approx(5)
        assert float(wide_high["pnl_difference_vs_reference_width" + suffix]) == pytest.approx(3)
    assert float(wide_high["mean_pnl_ci_high"]) - float(wide_high["mean_pnl_ci_low"]) > 100


def test_second_writer_exits_and_interrupted_slurm_run_resumes(tmp_path, monkeypatch):
    config, *_ = sweep.periodic.sweep_defaults("volatility")
    config.update(n_steps=10, terminal_time=0.01, periodic_rebalance_every=5)
    monkeypatch.setattr(sweep.periodic, "sweep_defaults", lambda driver: (config, None, None, None))
    monkeypatch.setattr(sweep, "SIGMAS", (0.03, 0.05))
    monkeypatch.setattr(sweep, "WIDTHS", (10, 11))
    monkeypatch.setattr(sweep, "BATCH_SEEDS", (200042, 200052))
    monkeypatch.setattr(sweep, "PATHS_PER_BATCH", 2)
    monkeypatch.setattr(sweep, "BOOTSTRAP_DRAWS", 100)
    simulate = sweep.periodic.simulate
    calls = []

    def interrupt_second_batch(driver, settings, levels, widths, workers, directory):
        calls.append(settings["evaluation_seed"])
        if len(calls) == 2:
            before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
            contender = subprocess.run(
                [sys.executable, sweep.__file__, "--driver", "background-liquidity",
                 "--output-dir", str(tmp_path)], capture_output=True, text=True, timeout=30,
            )
            assert contender.returncode != 0
            assert "already running" in contender.stderr
            assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
            raise InterruptedError("stop during the second batch")
        return simulate(driver, settings, levels, widths, workers, directory)

    monkeypatch.setattr(sweep.periodic, "simulate", interrupt_second_batch)
    with pytest.raises(InterruptedError, match="second batch"):
        sweep.run(tmp_path, 1)
    assert [p.name for p in (tmp_path / "batches").iterdir()] == ["seed_200042.csv"]
    sweep.run(tmp_path, 1)
    assert calls == [200042, 200052, 200052]
    assert json.loads((tmp_path / "peak_order.json").read_text())["batches"] == 2


@pytest.mark.parametrize("driver", ["volatility", "background-liquidity", "informed-flow"])
def test_simulate_analyze_and_resume_real_batches(tmp_path, monkeypatch, driver):
    config, *_ = sweep.periodic.sweep_defaults(driver)
    config.update(n_steps=10, terminal_time=0.01, periodic_rebalance_every=5)
    monkeypatch.setattr(sweep.periodic, "sweep_defaults", lambda driver: (config, None, None, None))
    monkeypatch.setattr(sweep, "SIGMAS", (0.03, 0.05))
    monkeypatch.setattr(sweep, "WIDTHS", (10, 11, 12))
    monkeypatch.setattr(sweep.periodic, "LIQUIDITY_LEVELS", (50_000, 10_000))
    monkeypatch.setattr(sweep.periodic, "LIQUIDITY_WIDTHS", (10, 60, 150))
    monkeypatch.setattr(sweep.periodic, "ALPHA3_LEVELS", (0, 8000))
    monkeypatch.setattr(sweep.periodic, "ALPHA3_WIDTHS", (10, 20, 150))
    monkeypatch.setattr(sweep, "BATCH_SEEDS", (200042, 200052))
    monkeypatch.setattr(sweep, "PATHS_PER_BATCH", 3)
    monkeypatch.setattr(sweep, "BOOTSTRAP_DRAWS", 100)
    sweep.run(tmp_path, 1, driver)

    settings = json.loads((tmp_path / "config.json").read_text())
    if driver == "volatility":
        assert settings["base_environment"]["background_liquidity"] == 30000
    elif driver == "background-liquidity":
        assert settings["base_environment"]["nominal_sigma"] == 0.07
        assert settings["base_environment"]["tau"] >= 150
    else:
        assert settings["base_environment"]["nominal_sigma"] == 0.03
        assert settings["base_environment"]["background_liquidity"] == 30000
        assert settings["alpha3"] == [0, 8000]
    summary = json.loads((tmp_path / "peak_order.json").read_text())
    with (tmp_path / "width_grid.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6 and {r["n_paths"] for r in rows} == {"6"}
    parameter = sweep.periodic.PARAMETERS[driver]
    assert summary[parameter] == settings[parameter] == list(dict.fromkeys(float(r["parameter_value"]) for r in rows))
    assert summary["pooled_peak_half_widths"] == [int(r["half_width_ticks"]) for r in rows if r["peak"]]
    with (tmp_path / "batch_peaks.csv").open() as stream:
        peaks = list(csv.DictReader(stream))
    assert [int(r["episode_seed"]) for r in peaks] == list(sweep.BATCH_SEEDS)
    assert sum(r["strictly_increasing"] == "True" for r in peaks) == summary["strict_batches"]
    assert summary["strict_bootstrap_fraction"] == summary["strict_bootstrap_draws"] / 100
    assert (tmp_path / "width_curves.png").read_bytes().startswith(b"\x89PNG")
    if driver == "informed-flow":
        for row in rows:
            assert float(row["mean_pnl_ci_low"]) <= float(row["mean_pnl"]) <= float(row["mean_pnl_ci_high"])
            if float(row["parameter_value"]) == 0:
                assert float(row["pnl_difference_vs_alpha3_zero"]) == 0
            if int(row["half_width_ticks"]) == 20:
                assert float(row["pnl_difference_vs_reference_width_ci_low"]) == 0
                assert float(row["pnl_difference_vs_reference_width_ci_high"]) == 0
    monkeypatch.setattr(sweep.periodic, "simulate", lambda *args: pytest.fail("recomputed a saved batch"))
    sweep.run(tmp_path, 1, driver)
    assert json.loads((tmp_path / "peak_order.json").read_text()) == summary
    path = tmp_path / "batches/seed_200052.csv"
    with pytest.raises(ValueError, match="Invalid observation"):
        sweep.read_batch(path, seed=200042, driver=driver)
    if driver == "background-liquidity":
        with pytest.raises(ValueError, match="Invalid observation"):
            sweep.read_batch(path, seed=200052, driver="volatility")
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError, match="Incomplete matched batch"):
        sweep.run(tmp_path, 1, driver)
