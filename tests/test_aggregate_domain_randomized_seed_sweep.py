import csv
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.domain_randomization_rl.aggregate_domain_randomized_seed_sweep import (
    GAP_COLUMNS,
    aggregate_seed_sweep,
    discover_seed_runs,
    parse_args,
)
from experiments.domain_randomization_rl.policy_behavior_diagnostics import (
    BEHAVIOR_DIAGNOSTIC_COLUMNS,
    cash_behavior_diagnostics,
    zero_behavior_diagnostics,
)


POLICIES = (
    "domain_randomized_ppo",
    "nominal_ppo",
    "periodic_rebalance",
    "cash",
)
GRID_AXES = {
    "eval_in_distribution_sigma_values": [0.055],
    "eval_in_distribution_arrival_rate_values": [125.0],
    "eval_stress_sigma_values": [0.10],
    "eval_stress_arrival_rate_values": [300.0],
}
MULTI_GRID_AXES = {
    "eval_in_distribution_sigma_values": [0.0, 0.055],
    "eval_in_distribution_arrival_rate_values": [100.0, 125.0],
    "eval_stress_sigma_values": [0.10, 0.12],
    "eval_stress_arrival_rate_values": [300.0, 400.0],
}


def _policy_values(seed_index: int, evaluation_set: str) -> dict[str, float]:
    if evaluation_set == "in_distribution":
        return {
            "domain_randomized_ppo": 3.0 + 2.0 * seed_index,
            "nominal_ppo": 1.0 + seed_index,
            "periodic_rebalance": -1.0,
            "cash": 0.0,
        }
    if evaluation_set == "sigma_only_stress":
        return {
            "domain_randomized_ppo": -6.0 + 2.0 * seed_index,
            "nominal_ppo": -8.0 + seed_index,
            "periodic_rebalance": -9.0,
            "cash": 0.0,
        }
    if evaluation_set == "arrival_only_stress":
        return {
            "domain_randomized_ppo": 8.0 + 2.0 * seed_index,
            "nominal_ppo": 7.0 + seed_index,
            "periodic_rebalance": 2.0,
            "cash": 0.0,
        }
    return {
        "domain_randomized_ppo": -2.0 + 2.0 * seed_index,
        "nominal_ppo": -3.0 + 2.0 * seed_index,
        "periodic_rebalance": -4.0,
        "cash": 0.0,
    }


def _behavior_values(
    policy: str,
    objective: float,
    seed_index: int,
) -> dict[str, float]:
    if policy == "cash":
        return cash_behavior_diagnostics()

    diagnostics = zero_behavior_diagnostics()
    seed_variation = seed_index if policy in {
        "domain_randomized_ppo",
        "nominal_ppo",
    } else 0
    diagnostics.update({
        "never_deployed_fraction": 0.1 * seed_variation,
        "hold_action_fraction": 0.5 + 0.05 * seed_variation,
        "rebalance_action_fraction": 0.5 - 0.05 * seed_variation,
        "mean_rebalances_after_deployment_per_path": 2.0 + seed_variation,
        "mean_selected_range_width_ticks": 4.0,
        "mean_active_range_width_ticks": 4.0,
        "mean_gas_spend_per_path": 3.0,
        "mean_fee_income_token1_per_path": 8.0,
        "mean_inventory_penalty_per_path": 2.0,
        "mean_in_range_fraction_among_deployed_paths": 0.75,
    })
    diagnostics["mean_pnl_per_path"] = (
        objective + diagnostics["mean_inventory_penalty_per_path"]
    )
    return diagnostics


def _make_rows(
    training_seed: int,
    evaluation_seed: int,
    seed_index: int,
    n_evaluation_paths: int,
    grid_axes: dict,
) -> list[dict]:
    rows = []
    grids = [
        ("in_distribution", "in_distribution", "in_distribution"),
        ("stress", "stress", "stress"),
    ]
    if grid_axes.get("evaluation_grid_version") == 2:
        grids += [
            ("arrival_only_stress", "in_distribution", "stress"),
            ("sigma_only_stress", "stress", "in_distribution"),
        ]
    for evaluation_set, params in [
        (evaluation_set, (sigma, arrival_rate))
        for evaluation_set, sigma_set, arrival_set in grids
        for sigma in grid_axes[f"eval_{sigma_set}_sigma_values"]
        for arrival_rate in grid_axes[f"eval_{arrival_set}_arrival_rate_values"]
    ]:
        values = _policy_values(seed_index, evaluation_set)
        gaps = {
            "domain_randomized_vs_nominal_mean_running_inventory_objective_gap": (
                values["domain_randomized_ppo"] - values["nominal_ppo"]
            ),
            (
                "domain_randomized_vs_periodic_rebalance_"
                "mean_running_inventory_objective_gap"
            ): (
                values["domain_randomized_ppo"] - values["periodic_rebalance"]
            ),
            "domain_randomized_vs_cash_mean_running_inventory_objective_gap": (
                values["domain_randomized_ppo"] - values["cash"]
            ),
        }
        for policy in POLICIES:
            behavior = _behavior_values(policy, values[policy], seed_index)
            rows.append({
                "evaluation_set": evaluation_set,
                "training_seed": training_seed,
                "evaluation_seed": evaluation_seed,
                "policy": policy,
                "sigma": params[0],
                "arrival_rate": params[1],
                "mean_running_inventory_objective": values[policy],
                "evaluation_path_std_running_inventory_objective": (
                    0.0
                    if policy == "cash"
                    else 10.0 + seed_index
                ),
                "n_evaluation_paths": n_evaluation_paths,
                **behavior,
                **gaps,
            })
    return rows


def _write_seed_run(
    root: Path,
    directory_name: str,
    training_seed: int,
    seed_index: int,
    *,
    evaluation_seed: int = 100042,
    n_evaluation_paths: int = 6,
    drop_last_row: bool = False,
    legacy_schema: bool = False,
    missing_behavior_schema: bool = False,
    grid_axes: dict | None = None,
    evaluation_grid_version: int | None = None,
) -> Path:
    run_dir = root / directory_name / "run_20260802_000000"
    run_dir.mkdir(parents=True)
    config = {
        "seed": training_seed,
        "evaluation_seed": evaluation_seed,
        "output_dir": str(root / directory_name),
        "n_eval_episodes": 2,
        "num_trajectories": 3,
        "evaluation_design": "test_fixture",
        **GRID_AXES,
        **(grid_axes or {}),
    }
    if evaluation_grid_version is not None:
        config["evaluation_grid_version"] = evaluation_grid_version
        config.setdefault("train_sigma_range", [0.0, 0.06])
        config.setdefault("train_arrival_rate_range", [100.0, 200.0])
    (run_dir / "config.json").write_text(json.dumps(config))

    rows = _make_rows(
        training_seed,
        evaluation_seed,
        seed_index,
        n_evaluation_paths,
        config,
    )
    if drop_last_row:
        rows.pop()
    if legacy_schema:
        for row in rows:
            row["std_running_inventory_objective"] = row.pop(
                "evaluation_path_std_running_inventory_objective"
            )
            row["n_samples"] = row.pop("n_evaluation_paths")
    if missing_behavior_schema:
        for row in rows:
            row.pop("never_deployed_fraction")

    _write_csv(run_dir / "evaluation_grid.csv", rows)
    return run_dir


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_aggregator_parser_defaults():
    args = parse_args(["--input-dir", "/tmp/results"])

    assert args.output_dir is None
    assert args.bootstrap_resamples == 10_000
    assert args.bootstrap_seed == 42
    assert args.confidence_level == 0.95


def test_seed_sweep_aggregation_reports_training_and_path_variation(tmp_path):
    for seed_index, training_seed in enumerate([43, 44, 45]):
        _write_seed_run(
            tmp_path,
            f"seed_{training_seed}",
            training_seed,
            seed_index,
        )

    first_output = tmp_path / "aggregate_a"
    args = parse_args([
        "--input-dir",
        str(tmp_path),
        "--output-dir",
        str(first_output),
        "--bootstrap-resamples",
        "2000",
        "--bootstrap-seed",
        "9",
    ])

    assert aggregate_seed_sweep(args) == first_output.resolve()

    regime_rows = _read_csv(first_output / "training_seed_regime_summary.csv")
    in_distribution_dr = next(
        row
        for row in regime_rows
        if row["evaluation_set"] == "in_distribution"
        and row["policy"] == "domain_randomized_ppo"
    )
    assert int(in_distribution_dr["n_training_seeds"]) == 3
    assert int(in_distribution_dr["n_evaluation_paths_per_training_seed"]) == 6
    assert float(
        in_distribution_dr[
            "mean_running_inventory_objective_across_training_seeds"
        ]
    ) == 5.0
    assert float(
        in_distribution_dr["training_seed_std_running_inventory_objective"]
    ) == 2.0
    assert float(
        in_distribution_dr[
            "training_seed_standard_error_running_inventory_objective"
        ]
    ) == pytest.approx(2.0 / np.sqrt(3.0))
    assert float(
        in_distribution_dr[
            "mean_evaluation_path_std_running_inventory_objective"
        ]
    ) == 11.0

    behavior_rows = _read_csv(
        first_output / "training_seed_behavior_summary.csv"
    )
    never_deployed = next(
        row
        for row in behavior_rows
        if row["evaluation_set"] == "in_distribution"
        and row["policy"] == "domain_randomized_ppo"
        and row["diagnostic"] == "never_deployed_fraction"
    )
    assert float(never_deployed["mean_across_training_seeds"]) == pytest.approx(
        0.1
    )
    assert float(never_deployed["training_seed_sample_std"]) == pytest.approx(
        0.1
    )
    assert len(behavior_rows) == 2 * len(POLICIES) * len(
        BEHAVIOR_DIAGNOSTIC_COLUMNS
    )

    for baseline_policy in ["cash", "periodic_rebalance"]:
        baseline_row = next(
            row
            for row in regime_rows
            if row["evaluation_set"] == "in_distribution"
            and row["policy"] == baseline_policy
        )
        assert float(
            baseline_row["training_seed_std_running_inventory_objective"]
        ) == 0.0
        interval_lower = float(
            baseline_row[
                "training_seed_confidence_interval_lower_running_inventory_objective"
            ]
        )
        interval_upper = float(
            baseline_row[
                "training_seed_confidence_interval_upper_running_inventory_objective"
            ]
        )
        assert interval_lower == interval_upper

    gap_rows = _read_csv(first_output / "training_seed_gap_summary.csv")
    nominal_gap = next(
        row
        for row in gap_rows
        if row["evaluation_set"] == "in_distribution"
        and row["comparison"] == "domain_randomized_vs_nominal"
    )
    assert float(nominal_gap["mean_gap_across_training_seeds"]) == 3.0
    assert float(nominal_gap["training_seed_std_gap"]) == 1.0

    summary = json.loads(
        (first_output / "training_seed_summary.json").read_text()
    )
    assert summary["summary_scope"] == "training_seed_aggregate"
    assert summary["training_seeds"] == [43, 44, 45]
    assert summary["evaluation_seed"] == 100042
    assert summary["bootstrap"] == {
        "method": "percentile",
        "resamples": 2000,
        "seed": 9,
        "confidence_level": 0.95,
    }
    set_stats = summary["policies"]["domain_randomized_ppo"][
        "in_distribution"
    ]["mean_of_regime_mean_running_inventory_objective"]
    assert set_stats["mean_across_training_seeds"] == 5.0
    assert set_stats["training_seed_sample_std"] == 2.0
    behavior_stats = summary["policies"]["domain_randomized_ppo"][
        "in_distribution"
    ]["behavior_diagnostics_mean_across_regimes"][
        "never_deployed_fraction"
    ]
    assert behavior_stats["mean_across_training_seeds"] == pytest.approx(0.1)
    assert behavior_stats["training_seed_sample_std"] == pytest.approx(0.1)

    second_output = tmp_path / "aggregate_b"
    second_args = parse_args([
        "--input-dir",
        str(tmp_path),
        "--output-dir",
        str(second_output),
        "--bootstrap-resamples",
        "2000",
        "--bootstrap-seed",
        "9",
    ])
    aggregate_seed_sweep(second_args)
    assert (
        first_output / "training_seed_regime_summary.csv"
    ).read_text() == (
        second_output / "training_seed_regime_summary.csv"
    ).read_text()
    assert (
        first_output / "training_seed_behavior_summary.csv"
    ).read_text() == (
        second_output / "training_seed_behavior_summary.csv"
    ).read_text()
    assert (
        first_output / "training_seed_gap_summary.csv"
    ).read_text() == (
        second_output / "training_seed_gap_summary.csv"
    ).read_text()


def test_discovery_rejects_duplicate_training_seeds(tmp_path):
    _write_seed_run(tmp_path, "first", 43, 0)
    _write_seed_run(tmp_path, "second", 43, 1)

    with pytest.raises(ValueError, match="duplicate training seed"):
        discover_seed_runs(tmp_path)


def test_paired_transfer_reduces_cells_before_pairing_and_bootstraps_seeds(tmp_path):
    for i, seed in enumerate([43, 44]):
        _write_seed_run(
            tmp_path, f"seed_{seed}", seed, i, evaluation_grid_version=2,
            grid_axes={"nominal_sigma": .055, "nominal_arrival_rate": 125., "nominal_gas_cost": 2.},
        )
    output = aggregate_seed_sweep(parse_args(["--input-dir", str(tmp_path)]))
    rows = {
        (row["scope"], row["metric"]): row
        for row in _read_csv(output / "training_seed_transfer_summary.csv")
    }
    nominal = rows["nominal", "mean_reward"]
    assert float(nominal["mean_gap"]) == 2.5
    assert ("in_support_non_nominal", "mean_reward") not in rows
    assert ("nominal", "reward_change_from_nominal") not in rows
    outside = rows["out_of_support", "mean_reward"]
    assert int(outside["n_regimes"]) == 3
    assert int(outside["n_training_seeds"]) == int(outside["seeds_positive"]) == 2
    assert float(outside["mean_gap"]) == pytest.approx((2.5 + 1.5 + 1.) / 3)
    assert float(outside["periodic_mean"]) == pytest.approx((-9. + 2. - 4.) / 3)
    assert float(outside["cash_mean"]) == 0
    assert float(outside["gap_ci_lower"]) == pytest.approx(4 / 3)
    assert float(outside["gap_ci_upper"]) == pytest.approx(2.)
    assert float(outside["leave_one_out_min_gap"]) == pytest.approx(4 / 3)
    assert float(outside["leave_one_out_max_gap"]) == pytest.approx(2.)
    pairs = [row for row in _read_csv(output / "training_seed_pairs.csv") if row["scope"] == "out_of_support"]
    assert [row["training_seed"] for row in pairs] == ["43", "44"]
    assert [float(row["gap"]) for row in pairs] == pytest.approx([4 / 3, 2.])
    assert int(rows["sigma_above_support", "mean_reward"]["n_regimes"]) == 2
    assert ("sigma_below_support", "mean_reward") not in rows
    change = rows["out_of_support", "reward_change_from_nominal"]
    assert float(change["mean_gap"]) == pytest.approx(5 / 3 - 2.5)
    assert int(change["seeds_negative"]) == 2
    assert float(change["gap_ci_lower"]) == pytest.approx(-1.)
    assert float(change["gap_ci_upper"]) == pytest.approx(-2 / 3)
    assert float(rows["out_of_support", "worst_regime_reward"]["mean_gap"]) == 2.5
    assert int(rows["out_of_support", "mean_inventory_penalty"]["seeds_tied"]) == 2
    report = (output / "training_seed_report.md").read_text()
    assert outside["interval_scope"] == "descriptive_only"
    assert "Legacy seeds" in report and "descriptive only" in report
    assert "equivalent to +0.83 gas charges per path" in report
    assert "| All outside markets | 3 | -3.67 | 0.00 |" in report


def test_overlapping_original_grids_keep_both_results_and_one_nominal_reference(tmp_path):
    for index, seed in enumerate([43, 44]):
        _write_seed_run(tmp_path, f"seed_{seed}", seed, index, grid_axes={
            "nominal_sigma": .055, "nominal_arrival_rate": 125.,
            "eval_stress_sigma_values": [.055, .10], "eval_stress_arrival_rate_values": [125.],
        })
    output = aggregate_seed_sweep(parse_args(["--input-dir", str(tmp_path)]))
    rows = {(r["scope"], r["metric"]): r for r in _read_csv(output / "training_seed_transfer_summary.csv")}
    assert int(rows["nominal", "mean_reward"]["n_regimes"]) == 1
    assert float(rows["stress", "reward_change_from_nominal"]["mean_gap"]) == -1.5
    assert ("out_of_support", "mean_reward") not in rows
    report = (output / "training_seed_report.md").read_text()
    assert "+2.50 / +1.00" in report and "Joint stress" not in report


def test_market_response_contrasts_match_in_range_endpoints_before_bootstrapping(tmp_path):
    for index, seed in enumerate((43, 44)):
        run = _write_seed_run(tmp_path, f"seed_{seed}", seed, index, evaluation_grid_version=2,
                              grid_axes=MULTI_GRID_AXES)
        path = run / "evaluation_grid.csv"
        rows = _read_csv(path)
        for row in rows:
            if row["evaluation_set"] != "in_distribution":
                row["mean_active_range_width_ticks"] = 888
                continue
            randomized = row["policy"] == "domain_randomized_ppo"
            # The common seed effect and changes along the other axis cancel.
            width = 20 + index * 70
            if float(row["sigma"]) > 0:
                width += 15 if randomized else 5
            if float(row["arrival_rate"]) == 125:
                width -= 6 if randomized else 3
            if row["policy"].endswith("_ppo"):
                row["mean_active_range_width_ticks"] = width
        _write_csv(path, rows)
    output = aggregate_seed_sweep(parse_args(["--input-dir", str(tmp_path)]))
    rows = {
        r["scope"]: r for r in _read_csv(output / "training_seed_transfer_summary.csv")
        if r["metric"] == "mean_active_width_ticks"
    }
    for scope, expected in (("sigma_high_minus_low", 10), ("arrival_rate_high_minus_low", -3)):
        assert int(rows[scope]["n_regimes"]) == 4
        for key in ("mean_gap", "gap_ci_lower", "gap_ci_upper"):
            assert float(rows[scope][key]) == expected
    report = (output / "training_seed_report.md").read_text()
    assert "| Volatility 0 → 0.055 | Active width in ticks | +5.000 | +15.000 | +10.000 |" in report
    assert "| Arrivals 100 → 125 | Active width in ticks | -3.000 | -6.000 | -3.000 |" in report


def _write_control_run(root, seed, index, mode):
    run = _write_seed_run(
        root, f"seed_{seed}", seed, index, evaluation_grid_version=2,
        grid_axes={
            **MULTI_GRID_AXES, "nominal_sigma": .055, "nominal_arrival_rate": 125.,
            "action_probe_version": 1, "max_agent_decisions_per_episode": 10,
            "observation_mode": mode, "seed_protocol": "paired",
        },
    )
    path = run / "evaluation_grid.csv"
    rows = _read_csv(path)
    for row in rows:
        ppo = row["policy"].endswith("_ppo")
        row.update({
            "same_state_action_disagreement_fraction": .65 if ppo else "",
            "same_state_hold_disagreement_fraction": .2 if ppo else "",
            "agent_hold_decision_fraction": .25 if ppo else "",
            "history_action_change_fraction": .4 if ppo and mode == "market_history" else "",
        })
    _write_csv(path, rows)
    return run


def test_snapshot_interaction_uses_same_seed_and_propagates_probe_metrics(tmp_path):
    for i, seed in enumerate((43, 44, 45)):
        _write_control_run(tmp_path / "history", seed, i + 1, "market_history")
        _write_control_run(tmp_path / "control", seed, i, "snapshot")
    output = aggregate_seed_sweep(parse_args([
        "--input-dir", str(tmp_path / "history"), "--snapshot-input-dir", str(tmp_path / "control"),
        "--bootstrap-resamples", "50",
    ]))
    rows = {
        (row["scope"], row["metric"]): row
        for row in _read_csv(output / "training_seed_transfer_summary.csv")
    }
    row = rows["in_support_non_nominal", "mean_reward"]
    assert int(row["n_regimes"]) == 3
    assert float(row["snapshot_gap"]) == 3
    assert float(row["snapshot_domain_randomized_mean"]) - float(row["snapshot_nominal_mean"]) == 3
    assert float(row["mean_gap"]) == 4
    for field in ("history_minus_snapshot_gap", "interaction_ci_lower", "interaction_ci_upper"):
        assert float(row[field]) == 1
    pairs = [r for r in _read_csv(output / "training_seed_pairs.csv") if r["scope"] == "nominal"]
    assert [float(r["snapshot_gap"]) for r in pairs] == [2., 3., 4.]
    assert [float(r["history_minus_snapshot_gap"]) for r in pairs] == [1., 1., 1.]
    row = rows["out_of_support", "history_action_change_fraction"]
    assert float(row["domain_randomized_mean"]) == pytest.approx(.4)
    assert row["periodic_mean"] == row["cash_mean"] == ""
    assert row["history_minus_snapshot_gap"] == ""
    behavior = _read_csv(output / "training_seed_behavior_summary.csv")
    probes = [r for r in behavior if r["diagnostic"] == "same_state_action_disagreement_fraction"]
    assert len(probes) == 32
    assert all(float(r["mean_across_training_seeds"]) == pytest.approx(.65) for r in probes)
    report = (output / "training_seed_report.md").read_text()
    assert row["interval_scope"] == "fixed_evaluation_paths"
    assert "Legacy seeds" not in report
    assert "| Other in-range markets | 3 |" in report
    assert "65.0% of nominal-policy states" in report
    assert "| Nominal point | +3.00 | +4.00 | +1.00 | [+1.00, +1.00] |" in report


@pytest.mark.parametrize("problem", ["seed", "different_settings", "invalid_probe"])
def test_snapshot_control_rejects_unmatched_sweeps_before_writing(tmp_path, problem):
    for i, seed in enumerate((43, 44)):
        _write_control_run(tmp_path / "history", seed, i, "market_history")
        run = _write_control_run(tmp_path / "control", seed + int(problem == "seed"), i, "snapshot")
        if problem == "different_settings":
            config = json.loads((run / "config.json").read_text())
            (run / "config.json").write_text(json.dumps({**config, "tau": 123}))
        if problem == "invalid_probe":
            path = run / "evaluation_grid.csv"
            rows = _read_csv(path)
            rows[0]["same_state_hold_disagreement_fraction"] = "0.9"
            _write_csv(path, rows)
    with pytest.raises(ValueError, match="same training seeds|must match|hold disagreements"):
        aggregate_seed_sweep(parse_args([
            "--input-dir", str(tmp_path / "history"), "--snapshot-input-dir", str(tmp_path / "control"),
        ]))
    assert not (tmp_path / "history" / "aggregate").exists()


def test_discovery_rejects_inconsistent_evaluation_seed(tmp_path):
    _write_seed_run(tmp_path, "seed_43", 43, 0)
    _write_seed_run(
        tmp_path,
        "seed_44",
        44,
        1,
        evaluation_seed=100043,
    )

    with pytest.raises(ValueError, match="incompatible run configuration"):
        discover_seed_runs(tmp_path)


@pytest.mark.parametrize(
    ("keyword_args", "error"),
    [
        ({"drop_last_row": True}, "expected"),
        ({"n_evaluation_paths": 7}, "path counts"),
        ({"legacy_schema": True}, "legacy result schema"),
        ({"missing_behavior_schema": True}, "missing columns"),
    ],
)
def test_discovery_rejects_incomplete_or_incompatible_results(
    tmp_path,
    keyword_args,
    error,
):
    _write_seed_run(tmp_path, "seed_43", 43, 0)
    _write_seed_run(tmp_path, "seed_44", 44, 1, **keyword_args)

    with pytest.raises(ValueError, match=error):
        discover_seed_runs(tmp_path)


def test_discovery_requires_at_least_two_training_seeds(tmp_path):
    _write_seed_run(tmp_path, "seed_43", 43, 0)

    with pytest.raises(ValueError, match="at least two"):
        discover_seed_runs(tmp_path)


@pytest.mark.parametrize("episodes,trajectories", [(1, 1), (2, 3), (4, 5)])
def test_aggregation_accepts_complete_multi_axis_grids(tmp_path, episodes, trajectories):
    for seed_index, seed in enumerate([43, 44]):
        run_dir = _write_seed_run(
            tmp_path, f"seed_{seed}", seed, seed_index,
            n_evaluation_paths=episodes * trajectories,
            grid_axes=MULTI_GRID_AXES,
        )
        config_path = run_dir / "config.json"
        config = json.loads(config_path.read_text())
        config.update(n_eval_episodes=episodes, num_trajectories=trajectories)
        config_path.write_text(json.dumps(config))

    runs = discover_seed_runs(tmp_path)
    for run in runs:
        assert len(run.rows_by_key) == 32
        assert ("in_distribution", "nominal_ppo", 0.0, 125.0) in run.rows_by_key
        assert ("stress", "cash", 0.12, 400.0) in run.rows_by_key
    output = aggregate_seed_sweep(parse_args([
        "--input-dir", str(tmp_path), "--bootstrap-resamples", "20",
    ]))
    regime_rows = _read_csv(output / "training_seed_regime_summary.csv")
    assert len(regime_rows) == 32
    assert all(
        int(row["n_evaluation_paths_per_training_seed"]) == episodes * trajectories
        for row in regime_rows
    )
    assert len(_read_csv(output / "training_seed_gap_summary.csv")) == 24


def test_full_grid_aggregation_keeps_four_groups_and_policy_gaps_separate(tmp_path):
    axes = {
        "eval_in_distribution_sigma_values": [.015, .03, .045],
        "eval_in_distribution_arrival_rate_values": [250., 300., 350.],
        "eval_stress_sigma_values": [.065, .08],
        "eval_stress_arrival_rate_values": [150., 450.],
        "train_sigma_range": [.01, .05],
        "train_arrival_rate_range": [200., 400.],
    }
    for i, seed in enumerate([43, 44]):
        _write_seed_run(
            tmp_path, f"seed_{seed}", seed, i,
            grid_axes=axes, evaluation_grid_version=2,
        )
    runs = discover_seed_runs(tmp_path)
    assert all(len(run.rows_by_key) == 100 for run in runs)
    output = aggregate_seed_sweep(parse_args([
        "--input-dir", str(tmp_path), "--bootstrap-resamples", "20",
    ]))
    regimes = _read_csv(output / "training_seed_regime_summary.csv")
    gaps = _read_csv(output / "training_seed_gap_summary.csv")
    behavior = _read_csv(output / "training_seed_behavior_summary.csv")
    assert len(regimes) == 100
    assert len(gaps) == 75
    assert len(behavior) == 100 * len(BEHAVIOR_DIAGNOSTIC_COLUMNS)
    summary = json.loads((output / "training_seed_summary.json").read_text())
    expected_means = {
        "in_distribution": 4.0, "stress": -1.0,
        "sigma_only_stress": -5.0, "arrival_only_stress": 9.0,
    }
    assert set(summary["policies"]["domain_randomized_ppo"]) == set(expected_means)
    for group, expected_mean in expected_means.items():
        actual = summary["policies"]["domain_randomized_ppo"][group]
        objective_stats = actual["mean_of_regime_mean_running_inventory_objective"]
        assert objective_stats["mean_across_training_seeds"] == expected_mean
        penalty_stats = actual["behavior_diagnostics_mean_across_regimes"][
            "mean_inventory_penalty_per_path"
        ]
        assert penalty_stats["mean_across_training_seeds"] == 2.0
    expected_gaps = {
        "in_distribution": 2.5, "stress": 1.0,
        "sigma_only_stress": 2.5, "arrival_only_stress": 1.5,
    }
    for row in gaps:
        if row["comparison"] == "domain_randomized_vs_nominal":
            assert float(row["mean_gap_across_training_seeds"]) == expected_gaps[
                row["evaluation_set"]
            ]


@pytest.mark.parametrize("group", ["sigma_only_stress", "arrival_only_stress"])
@pytest.mark.parametrize("corruption", ["missing", "mislabeled", "duplicate"])
def test_full_grid_rejects_corrupted_mixed_groups(tmp_path, group, corruption):
    for i, seed in enumerate([43, 44]):
        run = _write_seed_run(tmp_path, f"seed_{seed}", seed, i, evaluation_grid_version=2)
        path = run / "evaluation_grid.csv"
        rows = _read_csv(path)
        if corruption == "missing":
            rows = [row for row in rows if row["evaluation_set"] != group]
        elif corruption == "mislabeled":
            for row in rows:
                if row["evaluation_set"] == group:
                    row["evaluation_set"] = "stress"
        else:
            rows.append(dict(next(row for row in rows if row["evaluation_set"] == group)))
        _write_csv(path, rows)
    with pytest.raises(ValueError, match="regime coverage|duplicate regime-policy"):
        discover_seed_runs(tmp_path)


def test_aggregation_rejects_mixing_legacy_and_full_grid_versions(tmp_path):
    _write_seed_run(tmp_path, "seed_43", 43, 0)
    _write_seed_run(tmp_path, "seed_44", 44, 1, evaluation_grid_version=2)
    with pytest.raises(ValueError, match="incompatible"):
        discover_seed_runs(tmp_path)


@pytest.mark.parametrize("version", [0, 3, "2", True, 2.0])
def test_aggregation_rejects_unsupported_grid_versions(tmp_path, version):
    run = _write_seed_run(tmp_path, "seed_43", 43, 0)
    path = run / "config.json"
    config = json.loads(path.read_text())
    config["evaluation_grid_version"] = version
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="evaluation_grid_version"):
        discover_seed_runs(tmp_path)


@pytest.mark.parametrize("field", ["train_sigma_range", "train_arrival_rate_range"])
def test_full_grid_requires_training_bounds_for_classification(tmp_path, field):
    run = _write_seed_run(tmp_path, "seed_43", 43, 0, evaluation_grid_version=2)
    path = run / "config.json"
    config = json.loads(path.read_text())
    del config[field]
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=field):
        discover_seed_runs(tmp_path)


@pytest.mark.parametrize("evaluation_set", ["in_distribution", "stress"])
def test_discovery_rejects_same_missing_regime_in_every_seed(tmp_path, evaluation_set):
    sigma = MULTI_GRID_AXES[f"eval_{evaluation_set}_sigma_values"][0]
    arrival_rate = MULTI_GRID_AXES[f"eval_{evaluation_set}_arrival_rate_values"][0]
    for seed_index, seed in enumerate([43, 44]):
        run_dir = _write_seed_run(
            tmp_path, f"seed_{seed}", seed, seed_index,
            grid_axes=MULTI_GRID_AXES,
        )
        path = run_dir / "evaluation_grid.csv"
        rows = [
            row for row in _read_csv(path)
            if not (
                row["evaluation_set"] == evaluation_set
                and float(row["sigma"]) == sigma
                and float(row["arrival_rate"]) == arrival_rate
            )
        ]
        _write_csv(path, rows)

    with pytest.raises(ValueError, match="missing rows") as error:
        discover_seed_runs(tmp_path)
    assert "seed_43" in str(error.value)
    assert str((evaluation_set, "cash", sigma, arrival_rate)) in str(error.value)


@pytest.mark.parametrize("duplicate", [False, True])
def test_discovery_rejects_unexpected_or_duplicate_rows(tmp_path, duplicate):
    run_dir = _write_seed_run(tmp_path, "seed_43", 43, 0)
    _write_seed_run(tmp_path, "seed_44", 44, 1)
    path = run_dir / "evaluation_grid.csv"
    rows = _read_csv(path)
    extra_rows = [dict(row) for row in rows[:4]]
    if not duplicate:
        for row in extra_rows:
            row["sigma"] = 0.056
    _write_csv(path, rows + extra_rows)

    message = "duplicate regime-policy row" if duplicate else "unexpected rows"
    with pytest.raises(ValueError, match=message) as error:
        discover_seed_runs(tmp_path)
    assert str(path) in str(error.value)


@pytest.mark.parametrize("field", [*GRID_AXES, "n_eval_episodes", "num_trajectories"])
def test_discovery_requires_grid_and_path_count_configuration(tmp_path, field):
    run_dir = _write_seed_run(tmp_path, "seed_43", 43, 0)
    path = run_dir / "config.json"
    config = json.loads(path.read_text())
    del config[field]
    path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match=f"missing required {field}") as error:
        discover_seed_runs(tmp_path)
    assert str(path) in str(error.value)


@pytest.mark.parametrize("field", GRID_AXES)
@pytest.mark.parametrize("value", [
    None, [], 0.055, [[0.055]], [0.055, 0.055], [-0.1],
    [float("inf")], [float("nan")], ["0.055"], [True], [10**400],
])
def test_discovery_rejects_malformed_grid_axes(tmp_path, field, value):
    run_dir = _write_seed_run(tmp_path, "seed_43", 43, 0)
    path = run_dir / "config.json"
    config = json.loads(path.read_text())
    config[field] = value
    path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match=field) as error:
        discover_seed_runs(tmp_path)
    assert str(path) in str(error.value)


@pytest.mark.parametrize("field", ["n_eval_episodes", "num_trajectories"])
@pytest.mark.parametrize("value", [None, 0, -1, 1.5, 2.0, True, "2"])
def test_discovery_requires_positive_integer_path_configuration(tmp_path, field, value):
    run_dir = _write_seed_run(tmp_path, "seed_43", 43, 0)
    path = run_dir / "config.json"
    config = json.loads(path.read_text())
    config[field] = value
    path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match=f"{field}.*positive integer"):
        discover_seed_runs(tmp_path)


def test_discovery_rejects_same_incorrect_path_counts_in_every_seed(tmp_path):
    for seed_index, seed in enumerate([43, 44]):
        _write_seed_run(
            tmp_path, f"seed_{seed}", seed, seed_index, n_evaluation_paths=7,
        )

    with pytest.raises(ValueError, match="got 7, expected 6"):
        discover_seed_runs(tmp_path)


@pytest.mark.parametrize("comparison", GAP_COLUMNS)
@pytest.mark.parametrize("all_policies", [False, True])
def test_discovery_verifies_every_saved_gap_against_policy_means(
    tmp_path, comparison, all_policies,
):
    gap_column = GAP_COLUMNS[comparison]
    for seed_index, seed in enumerate([43, 44]):
        run_dir = _write_seed_run(tmp_path, f"seed_{seed}", seed, seed_index)
        path = run_dir / "evaluation_grid.csv"
        rows = _read_csv(path)
        for row in rows:
            if row["evaluation_set"] == "in_distribution" and (
                all_policies or row["policy"] == "nominal_ppo"
            ):
                row[gap_column] = float(row[gap_column]) + 1.0
        _write_csv(path, rows)

    with pytest.raises(ValueError, match=f"incorrect {gap_column}") as error:
        discover_seed_runs(tmp_path)
    assert "seed_43" in str(error.value)
    assert "expected" in str(error.value)
    assert "from policy means" in str(error.value)


@pytest.mark.parametrize("comparison,baseline", [
    ("domain_randomized_vs_nominal", "nominal_ppo"),
    ("domain_randomized_vs_periodic_rebalance", "periodic_rebalance"),
    ("domain_randomized_vs_cash", "cash"),
])
def test_aggregation_tolerates_rounding_but_computes_gaps_from_policy_means(
    tmp_path, comparison, baseline,
):
    originals = {}
    for seed_index, seed in enumerate([43, 44]):
        run_dir = _write_seed_run(tmp_path, f"seed_{seed}", seed, seed_index)
        path = run_dir / "evaluation_grid.csv"
        rows = _read_csv(path)
        for index, row in enumerate(rows):
            column = GAP_COLUMNS[comparison]
            row[column] = float(row[column]) + (index + 1) * 1e-9
        _write_csv(path, rows)
        originals[path] = path.read_bytes()

    output = aggregate_seed_sweep(parse_args([
        "--input-dir", str(tmp_path), "--bootstrap-resamples", "20",
    ]))
    gaps = _read_csv(output / "training_seed_gap_summary.csv")
    for evaluation_set in ("in_distribution", "stress"):
        values = [_policy_values(index, evaluation_set) for index in (0, 1)]
        expected = np.mean([
            value["domain_randomized_ppo"] - value[baseline] for value in values
        ])
        actual = next(
            row for row in gaps
            if row["comparison"] == comparison
            and row["evaluation_set"] == evaluation_set
        )
        assert float(actual["mean_gap_across_training_seeds"]) == expected
    for path, contents in originals.items():
        assert path.read_bytes() == contents


@pytest.mark.parametrize("existing_output", [False, True])
@pytest.mark.parametrize("invalid_artifact", ["grid", "gap"])
def test_invalid_runs_do_not_create_or_overwrite_outputs(
    tmp_path, existing_output, invalid_artifact,
):
    run_dir = _write_seed_run(tmp_path, "seed_43", 43, 0)
    _write_seed_run(tmp_path, "seed_44", 44, 1)
    if invalid_artifact == "grid":
        path = run_dir / "config.json"
        config = json.loads(path.read_text())
        config["eval_stress_sigma_values"].append(0.12)
        path.write_text(json.dumps(config))
    else:
        path = run_dir / "evaluation_grid.csv"
        rows = _read_csv(path)
        for row in rows:
            row[GAP_COLUMNS["domain_randomized_vs_nominal"]] = 999.0
        _write_csv(path, rows)
    original = path.read_bytes()
    output = tmp_path / "aggregate"
    filenames = (
        "training_seed_regime_summary.csv", "training_seed_gap_summary.csv",
        "training_seed_behavior_summary.csv", "training_seed_summary.json",
    )
    if existing_output:
        output.mkdir()
        for filename in filenames:
            (output / filename).write_text("existing output")

    with pytest.raises(ValueError):
        aggregate_seed_sweep(parse_args(["--input-dir", str(tmp_path)]))

    assert path.read_bytes() == original
    if existing_output:
        assert {path.name for path in output.iterdir()} == set(filenames)
        for filename in filenames:
            assert (output / filename).read_text() == "existing output"
    else:
        assert not output.exists()
