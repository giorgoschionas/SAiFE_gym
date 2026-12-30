"""Aggregate domain-randomized PPO results across independent training seeds."""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.domain_randomization_rl.evaluation_grid import (
    EVALUATION_GRID_VERSION,
    configured_evaluation_grid,
)
from experiments.domain_randomization_rl.transfer_report import render_report
from experiments.domain_randomization_rl.policy_behavior_diagnostics import (
    BEHAVIOR_DIAGNOSTIC_COLUMNS,
    FRACTION_BEHAVIOR_DIAGNOSTIC_COLUMNS,
    NONNEGATIVE_BEHAVIOR_DIAGNOSTIC_COLUMNS,
    PEER_PROBE_COLUMNS,
    validate_action_probes,
)


RESULT_FILENAME = "evaluation_grid.csv"
CONFIG_FILENAME = "config.json"
EXPECTED_POLICIES = {
    "cash",
    "domain_randomized_ppo",
    "nominal_ppo",
    "periodic_rebalance",
}
REGIME_FIELDS = (
    "evaluation_set",
    "policy",
    "sigma",
    "arrival_rate",
)
DOMAIN_FIELDS = (
    "evaluation_set",
    "sigma",
    "arrival_rate",
)
REQUIRED_RESULT_COLUMNS = {
    *REGIME_FIELDS,
    "training_seed",
    "evaluation_seed",
    "mean_running_inventory_objective",
    "evaluation_path_std_running_inventory_objective",
    "n_evaluation_paths",
    *BEHAVIOR_DIAGNOSTIC_COLUMNS,
    "domain_randomized_vs_nominal_mean_running_inventory_objective_gap",
    (
        "domain_randomized_vs_periodic_rebalance_"
        "mean_running_inventory_objective_gap"
    ),
    "domain_randomized_vs_cash_mean_running_inventory_objective_gap",
}
LEGACY_RESULT_COLUMNS = {
    "std_running_inventory_objective",
    "n_samples",
}
GAP_COLUMNS = {
    "domain_randomized_vs_nominal": (
        "domain_randomized_vs_nominal_mean_running_inventory_objective_gap"
    ),
    "domain_randomized_vs_periodic_rebalance": (
        "domain_randomized_vs_periodic_rebalance_"
        "mean_running_inventory_objective_gap"
    ),
    "domain_randomized_vs_cash": (
        "domain_randomized_vs_cash_mean_running_inventory_objective_gap"
    ),
}
GAP_BASELINE_POLICIES = {
    "domain_randomized_vs_nominal": "nominal_ppo",
    "domain_randomized_vs_periodic_rebalance": "periodic_rebalance",
    "domain_randomized_vs_cash": "cash",
}
SET_METRICS = {
    "mean_of_regime_mean_running_inventory_objective": np.mean,
    "minimum_regime_mean_running_inventory_objective": np.min,
    "maximum_regime_mean_running_inventory_objective": np.max,
}


@dataclass(frozen=True)
class SeedRun:
    run_dir: Path
    config: dict
    training_seed: int
    evaluation_seed: int
    rows_by_key: dict[tuple, dict]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate evaluation results across independent PPO training seeds."
        )
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument(
        "--snapshot-input-dir",
        help="Optional matched snapshot sweep for estimating how history changes the paired gap.",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    return parser.parse_args(argv)


def validate_aggregation_args(args: argparse.Namespace) -> None:
    if args.bootstrap_resamples < 1:
        raise ValueError("bootstrap_resamples must be at least 1")
    if args.bootstrap_seed < 0:
        raise ValueError("bootstrap_seed must be non-negative")
    if not 0.0 < args.confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between 0 and 1")


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f"missing required run artifact: {path}")
    with path.open() as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return payload


def _parse_int(value: str, name: str, result_path: Path) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {name} in {result_path}: {value!r}") from exc
    return parsed


def _parse_float(value: str, name: str, result_path: Path) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {name} in {result_path}: {value!r}") from exc
    if not np.isfinite(parsed):
        raise ValueError(f"non-finite {name} in {result_path}: {value!r}")
    return parsed


def _probe_metrics(config: dict) -> tuple[str, ...]:
    if "action_probe_version" not in config:
        return ()
    if type(config["action_probe_version"]) is not int or config["action_probe_version"] != 1:
        raise ValueError("unsupported action_probe_version")
    if config.get("observation_mode") not in ("snapshot", "market_history"):
        raise ValueError("action probes require a valid observation_mode")
    decisions = config.get("max_agent_decisions_per_episode")
    if type(decisions) is not int or decisions < 1:
        raise ValueError("action probes require positive max_agent_decisions_per_episode")
    metrics = ("agent_hold_decision_fraction", *PEER_PROBE_COLUMNS)
    if config["observation_mode"] == "market_history" and decisions > 1:
        metrics += ("history_action_change_fraction",)
    return metrics


def _read_result_rows(result_path: Path, config: dict) -> list[dict]:
    probe_metrics = _probe_metrics(config)
    with result_path.open(newline="") as f:
        reader = csv.DictReader(f)
        columns = set(reader.fieldnames or [])
        legacy = columns & LEGACY_RESULT_COLUMNS
        if legacy:
            raise ValueError(
                f"legacy result schema in {result_path}; unsupported columns: "
                f"{sorted(legacy)}"
            )
        missing = (REQUIRED_RESULT_COLUMNS | set(probe_metrics)) - columns
        if missing:
            raise ValueError(
                f"incomplete result schema in {result_path}; missing columns: "
                f"{sorted(missing)}"
            )

        rows = []
        for raw_row in reader:
            row = {
                "evaluation_set": raw_row["evaluation_set"],
                "training_seed": _parse_int(
                    raw_row["training_seed"], "training_seed", result_path
                ),
                "evaluation_seed": _parse_int(
                    raw_row["evaluation_seed"], "evaluation_seed", result_path
                ),
                "policy": raw_row["policy"],
                "sigma": _parse_float(raw_row["sigma"], "sigma", result_path),
                "arrival_rate": _parse_float(
                    raw_row["arrival_rate"], "arrival_rate", result_path
                ),
                "mean_running_inventory_objective": _parse_float(
                    raw_row["mean_running_inventory_objective"],
                    "mean_running_inventory_objective",
                    result_path,
                ),
                "evaluation_path_std_running_inventory_objective": _parse_float(
                    raw_row["evaluation_path_std_running_inventory_objective"],
                    "evaluation_path_std_running_inventory_objective",
                    result_path,
                ),
                "n_evaluation_paths": _parse_int(
                    raw_row["n_evaluation_paths"],
                    "n_evaluation_paths",
                    result_path,
                ),
            }
            for gap_column in GAP_COLUMNS.values():
                row[gap_column] = _parse_float(
                    raw_row[gap_column], gap_column, result_path
                )
            for diagnostic in BEHAVIOR_DIAGNOSTIC_COLUMNS:
                row[diagnostic] = _parse_float(
                    raw_row[diagnostic], diagnostic, result_path
                )
            if probe_metrics and row["policy"] in ("nominal_ppo", "domain_randomized_ppo"):
                for name in probe_metrics:
                    row[name] = _parse_float(raw_row[name], name, result_path)
                if not 0 <= row["agent_hold_decision_fraction"] <= 1:
                    raise ValueError(f"agent_hold_decision_fraction must lie in [0, 1] in {result_path}")
                validate_action_probes(row, peer=True, history="history_action_change_fraction" in probe_metrics)
            if row["evaluation_path_std_running_inventory_objective"] < 0.0:
                raise ValueError(
                    "evaluation path standard deviation must be non-negative "
                    f"in {result_path}"
                )
            if row["n_evaluation_paths"] < 1:
                raise ValueError(
                    f"n_evaluation_paths must be positive in {result_path}"
                )
            for diagnostic in NONNEGATIVE_BEHAVIOR_DIAGNOSTIC_COLUMNS:
                if row[diagnostic] < -1e-10:
                    raise ValueError(
                        f"{diagnostic} must be non-negative in {result_path}"
                    )
            for diagnostic in FRACTION_BEHAVIOR_DIAGNOSTIC_COLUMNS:
                if not -1e-10 <= row[diagnostic] <= 1.0 + 1e-10:
                    raise ValueError(
                        f"{diagnostic} must lie in [0, 1] in {result_path}"
                    )
            decomposed_objective = (
                row["mean_pnl_per_path"]
                - row["mean_inventory_penalty_per_path"]
            )
            if not np.isclose(
                row["mean_running_inventory_objective"],
                decomposed_objective,
                rtol=1e-9,
                atol=1e-7,
            ):
                raise ValueError(
                    "objective does not equal PnL minus inventory penalty in "
                    f"{result_path}"
                )
            rows.append(row)

    if not rows:
        raise ValueError(f"no result rows found in {result_path}")
    return rows


def _configured_run_layout(config: dict, result_path: Path) -> tuple[set, int]:
    config_path = result_path.parent / CONFIG_FILENAME
    try:
        regimes = configured_evaluation_grid(config)
    except ValueError as exc:
        raise ValueError(f"{exc} in {config_path}") from exc
    expected_keys = {
        (evaluation_set, policy, sigma, arrival)
        for evaluation_set, sigma, arrival in regimes
        for policy in EXPECTED_POLICIES
    }

    expected_path_count = 1
    for name in ("n_eval_episodes", "num_trajectories"):
        if name not in config:
            raise ValueError(f"missing required {name} in {config_path}")
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} in {config_path} must be a positive integer")
        expected_path_count *= value
    return expected_keys, expected_path_count


def _gap_from_policy_means(
    rows_by_key: dict[tuple, dict], domain_key: tuple, comparison: str,
) -> float:
    evaluation_set, sigma, arrival_rate = domain_key
    randomized_key = (evaluation_set, "domain_randomized_ppo", sigma, arrival_rate)
    baseline_key = (
        evaluation_set, GAP_BASELINE_POLICIES[comparison], sigma, arrival_rate,
    )
    return (
        rows_by_key[randomized_key]["mean_running_inventory_objective"]
        - rows_by_key[baseline_key]["mean_running_inventory_objective"]
    )


def _validate_run_rows(
    rows: list[dict],
    config: dict,
    result_path: Path,
) -> dict[tuple, dict]:
    if "seed" not in config or "evaluation_seed" not in config:
        raise ValueError(
            f"config in {result_path.parent} must contain seed and evaluation_seed"
        )
    training_seed = int(config["seed"])
    evaluation_seed = int(config["evaluation_seed"])
    expected_keys, expected_path_count = _configured_run_layout(config, result_path)
    rows_by_key = {}
    domain_rows: dict[tuple, list[dict]] = {}

    for row in rows:
        if row["training_seed"] != training_seed:
            raise ValueError(
                f"row training_seed does not match config in {result_path}"
            )
        if row["evaluation_seed"] != evaluation_seed:
            raise ValueError(
                f"row evaluation_seed does not match config in {result_path}"
            )
        key = tuple(row[field] for field in REGIME_FIELDS)
        if key in rows_by_key:
            raise ValueError(f"duplicate regime-policy row {key} in {result_path}")
        if row["n_evaluation_paths"] != expected_path_count:
            raise ValueError(
                f"mismatched evaluation path counts for {key} in {result_path}: "
                f"got {row['n_evaluation_paths']}, expected {expected_path_count} "
                "(n_eval_episodes * num_trajectories)"
            )
        rows_by_key[key] = row
        domain_key = tuple(row[field] for field in DOMAIN_FIELDS)
        domain_rows.setdefault(domain_key, []).append(row)

    actual_keys = set(rows_by_key)
    if actual_keys != expected_keys:
        raise ValueError(
            f"regime coverage in {result_path} does not match the expected "
            f"configured grid; missing rows: {sorted(expected_keys - actual_keys)}; "
            f"unexpected rows: {sorted(actual_keys - expected_keys)}"
        )

    for domain_key, grouped_rows in domain_rows.items():
        for comparison, gap_column in GAP_COLUMNS.items():
            expected_gap = _gap_from_policy_means(rows_by_key, domain_key, comparison)
            for row in grouped_rows:
                if not np.isclose(
                    row[gap_column], expected_gap, rtol=1e-9, atol=1e-7,
                ):
                    raise ValueError(
                        f"incorrect {gap_column} for domain {domain_key}, "
                        f"policy {row['policy']} in {result_path}: "
                        f"got {row[gap_column]}, expected {expected_gap} "
                        "from policy means"
                    )

    return rows_by_key


def _config_signature(config: dict) -> dict:
    return {
        key: value
        for key, value in config.items()
        if key not in {"seed", "output_dir"}
    }


def discover_seed_runs(input_dir: Path) -> list[SeedRun]:
    if not input_dir.is_dir():
        raise ValueError(f"input directory does not exist: {input_dir}")
    result_paths = sorted(input_dir.rglob(RESULT_FILENAME))
    if not result_paths:
        raise ValueError(f"no {RESULT_FILENAME} files found under {input_dir}")

    runs = []
    seen_training_seeds = set()
    reference_signature = None
    reference_keys = None
    reference_path_counts = None

    for result_path in result_paths:
        config = _load_json(result_path.parent / CONFIG_FILENAME)
        rows = _read_result_rows(result_path, config)
        rows_by_key = _validate_run_rows(rows, config, result_path)
        training_seed = int(config["seed"])
        evaluation_seed = int(config["evaluation_seed"])

        if training_seed in seen_training_seeds:
            raise ValueError(f"duplicate training seed discovered: {training_seed}")
        seen_training_seeds.add(training_seed)

        signature = _config_signature(config)
        if reference_signature is None:
            reference_signature = signature
        elif signature != reference_signature:
            differing_keys = sorted({
                key
                for key in set(signature) | set(reference_signature)
                if signature.get(key) != reference_signature.get(key)
            })
            raise ValueError(
                f"incompatible run configuration for seed {training_seed}; "
                f"differing keys: {differing_keys}"
            )

        keys = set(rows_by_key)
        path_counts = {
            key: row["n_evaluation_paths"] for key, row in rows_by_key.items()
        }
        if reference_keys is None:
            reference_keys = keys
            reference_path_counts = path_counts
        elif keys != reference_keys:
            raise ValueError(
                f"incomplete or inconsistent regime coverage for seed {training_seed}"
            )
        elif path_counts != reference_path_counts:
            raise ValueError(
                f"mismatched evaluation path counts for seed {training_seed}"
            )

        runs.append(
            SeedRun(
                run_dir=result_path.parent,
                config=config,
                training_seed=training_seed,
                evaluation_seed=evaluation_seed,
                rows_by_key=rows_by_key,
            )
        )

    if len(runs) < 2:
        raise ValueError("at least two distinct training-seed runs are required")
    return sorted(runs, key=lambda run: run.training_seed)


def make_bootstrap_indices(
    num_training_seeds: int,
    num_resamples: int,
    bootstrap_seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(bootstrap_seed)
    return rng.integers(
        0,
        num_training_seeds,
        size=(num_resamples, num_training_seeds),
    )


def summarize_seed_values(
    values: np.ndarray,
    bootstrap_indices: np.ndarray,
    confidence_level: float,
) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("seed-level values must be one-dimensional with size >= 2")
    bootstrap_means = values[bootstrap_indices].mean(axis=1)
    alpha = 1.0 - confidence_level
    lower, upper = np.quantile(
        bootstrap_means,
        [alpha / 2.0, 1.0 - alpha / 2.0],
    )
    sample_std = float(np.std(values, ddof=1))
    return {
        "n_training_seeds": int(values.size),
        "mean_across_training_seeds": float(np.mean(values)),
        "training_seed_sample_std": sample_std,
        "training_seed_standard_error": float(sample_std / np.sqrt(values.size)),
        "confidence_level": float(confidence_level),
        "training_seed_confidence_interval_lower": float(lower),
        "training_seed_confidence_interval_upper": float(upper),
    }


def aggregate_regimes(
    runs: list[SeedRun],
    bootstrap_indices: np.ndarray,
    confidence_level: float,
) -> list[dict]:
    rows = []
    for key in sorted(runs[0].rows_by_key):
        seed_rows = [run.rows_by_key[key] for run in runs]
        values = np.array([
            row["mean_running_inventory_objective"] for row in seed_rows
        ])
        stats = summarize_seed_values(values, bootstrap_indices, confidence_level)
        rows.append({
            **{field: value for field, value in zip(REGIME_FIELDS, key)},
            "n_training_seeds": stats["n_training_seeds"],
            "n_evaluation_paths_per_training_seed": seed_rows[0][
                "n_evaluation_paths"
            ],
            "mean_running_inventory_objective_across_training_seeds": stats[
                "mean_across_training_seeds"
            ],
            "training_seed_std_running_inventory_objective": stats[
                "training_seed_sample_std"
            ],
            "training_seed_standard_error_running_inventory_objective": stats[
                "training_seed_standard_error"
            ],
            "confidence_level": stats["confidence_level"],
            "training_seed_confidence_interval_lower_running_inventory_objective": (
                stats["training_seed_confidence_interval_lower"]
            ),
            "training_seed_confidence_interval_upper_running_inventory_objective": (
                stats["training_seed_confidence_interval_upper"]
            ),
            "mean_evaluation_path_std_running_inventory_objective": float(
                np.mean([
                    row["evaluation_path_std_running_inventory_objective"]
                    for row in seed_rows
                ])
            ),
        })
    return rows


def aggregate_gaps(
    runs: list[SeedRun],
    bootstrap_indices: np.ndarray,
    confidence_level: float,
) -> list[dict]:
    domain_keys = sorted({
        tuple(row[field] for field in DOMAIN_FIELDS)
        for row in runs[0].rows_by_key.values()
    })
    rows = []
    for domain_key in domain_keys:
        domain_mapping = dict(zip(DOMAIN_FIELDS, domain_key))
        for comparison in GAP_COLUMNS:
            values = np.array([
                _gap_from_policy_means(run.rows_by_key, domain_key, comparison)
                for run in runs
            ])
            stats = summarize_seed_values(
                values,
                bootstrap_indices,
                confidence_level,
            )
            rows.append({
                **domain_mapping,
                "comparison": comparison,
                "n_training_seeds": stats["n_training_seeds"],
                "mean_gap_across_training_seeds": stats[
                    "mean_across_training_seeds"
                ],
                "training_seed_std_gap": stats["training_seed_sample_std"],
                "training_seed_standard_error_gap": stats[
                    "training_seed_standard_error"
                ],
                "confidence_level": stats["confidence_level"],
                "training_seed_confidence_interval_lower_gap": stats[
                    "training_seed_confidence_interval_lower"
                ],
                "training_seed_confidence_interval_upper_gap": stats[
                    "training_seed_confidence_interval_upper"
                ],
            })
    return rows


def aggregate_behavior_diagnostics(
    runs: list[SeedRun],
    bootstrap_indices: np.ndarray,
    confidence_level: float,
) -> list[dict]:
    """Return long-form training-seed statistics for every behavior metric."""
    rows = []
    for key in sorted(runs[0].rows_by_key):
        seed_rows = [run.rows_by_key[key] for run in runs]
        regime_mapping = dict(zip(REGIME_FIELDS, key))
        diagnostics = list(BEHAVIOR_DIAGNOSTIC_COLUMNS)
        if key[1] in ("domain_randomized_ppo", "nominal_ppo"):
            diagnostics.extend(_probe_metrics(runs[0].config))
        for diagnostic in diagnostics:
            values = np.array([row[diagnostic] for row in seed_rows])
            stats = summarize_seed_values(
                values,
                bootstrap_indices,
                confidence_level,
            )
            rows.append({
                **regime_mapping,
                "diagnostic": diagnostic,
                "n_training_seeds": stats["n_training_seeds"],
                "mean_across_training_seeds": stats[
                    "mean_across_training_seeds"
                ],
                "training_seed_sample_std": stats[
                    "training_seed_sample_std"
                ],
                "training_seed_standard_error": stats[
                    "training_seed_standard_error"
                ],
                "confidence_level": stats["confidence_level"],
                "training_seed_confidence_interval_lower": stats[
                    "training_seed_confidence_interval_lower"
                ],
                "training_seed_confidence_interval_upper": stats[
                    "training_seed_confidence_interval_upper"
                ],
            })
    return rows


def market_groups(config, domains, *, crossed_grid):
    """Keep both directions of a volatility shift visible, including the corners."""
    # Legacy grids can label the same coordinate twice. Prefer the first
    # (in-distribution) occurrence as the single reference for both policies.
    anchor = (config.get("nominal_sigma"), config.get("nominal_arrival_rate"))
    nominal = [i for i, domain in enumerate(domains) if domain[1:] == anchor][:1]
    groups = {"nominal": nominal}
    for index, (group, sigma, _) in enumerate(domains):
        groups.setdefault(group, []).append(index)
        # Only the crossed grid validates the labels against training support.
        if not crossed_grid:
            continue
        if group != "in_distribution":
            groups.setdefault("out_of_support", []).append(index)
            low, high = config["train_sigma_range"]
            if sigma < low:
                groups.setdefault("sigma_below_support", []).append(index)
            elif sigma > high:
                groups.setdefault("sigma_above_support", []).append(index)
        elif nominal and index not in nominal:
            groups.setdefault("in_support_non_nominal", []).append(index)
    return groups


def transfer_measurements(runs: list[SeedRun]) -> dict:
    """Reduce fixed cells within each policy and seed before pairing the policies."""
    config = runs[0].config
    domains = sorted((group, sigma, rate) for group, policy, sigma, rate in runs[0].rows_by_key
                     if policy == "nominal_ppo")
    crossed_grid = config.get("evaluation_grid_version", 1) == EVALUATION_GRID_VERSION
    groups = market_groups(config, domains, crossed_grid=crossed_grid)
    nominal = groups["nominal"]

    def policy_values(field, *, baselines=False):
        policies = ("domain_randomized_ppo", "nominal_ppo")
        if baselines:
            policies += ("periodic_rebalance", "cash")
        return {
            policy: np.array([
                [run.rows_by_key[(group, policy, sigma, rate)][field] for group, sigma, rate in domains]
                for run in runs
            ]) for policy in policies
        }

    reward = policy_values("mean_running_inventory_objective", baselines=True)
    metrics = {
        "mean_reward": (reward, np.mean),
        "worst_regime_reward": (reward, np.min),
    }
    for metric, column in (
        ("mean_pnl", "mean_pnl_per_path"),
        ("mean_inventory_penalty", "mean_inventory_penalty_per_path"),
        ("mean_fee_income", "mean_fee_income_token1_per_path"),
        ("mean_gas_spend", "mean_gas_spend_per_path"),
        ("mean_active_width_ticks", "mean_active_range_width_ticks"),
        ("mean_rebalances", "mean_rebalances_after_deployment_per_path"),
        ("never_deployed_fraction", "never_deployed_fraction"),
    ):
        metrics[metric] = (policy_values(column, baselines=True), np.mean)
    if nominal:
        change = {policy: values - values[:, nominal] for policy, values in reward.items()}
        metrics["reward_change_from_nominal"] = (change, np.mean)
    for field in _probe_metrics(config):
        metrics[field] = (policy_values(field), np.mean)

    measurements = {}
    for group, indices in groups.items():
        if not indices:
            continue
        for name, (values, reducer) in metrics.items():
            if name == "reward_change_from_nominal" and group == "nominal":
                continue
            measurements[group, name] = (len(indices), {
                policy: reducer(matrix[:, indices], axis=1) for policy, matrix in values.items()
            })

    # The crossed grid pairs the high and low endpoints at identical values
    # of the other parameter. Look for different reactions even if means tie.
    if crossed_grid:
        inside = groups["in_distribution"]
        for axis, name in ((1, "sigma"), (2, "arrival_rate")):
            endpoints = [domains[i][axis] for i in inside]
            low, high = min(endpoints), max(endpoints)
            if low == high:
                continue
            lower = [i for i in inside if domains[i][axis] == low]
            upper = [i for i in inside if domains[i][axis] == high]
            for metric, (values, _) in metrics.items():
                if metric in ("worst_regime_reward", "reward_change_from_nominal"):
                    continue
                delta = {
                    policy: (matrix[:, upper] - matrix[:, lower]).mean(axis=1)
                    for policy, matrix in values.items()
                }
                measurements[f"{name}_high_minus_low", metric] = (len(lower) + len(upper), delta)
    return measurements


def validate_snapshot_control(runs: list[SeedRun], controls: list[SeedRun]) -> None:
    if [r.training_seed for r in runs] != [r.training_seed for r in controls]:
        raise ValueError("snapshot control must contain the same training seeds")
    history = _config_signature(runs[0].config)
    snapshot = _config_signature(controls[0].config)
    if history.pop("observation_mode", None) != "market_history" or snapshot.pop("observation_mode", None) != "snapshot":
        raise ValueError("expected market_history input and a snapshot control")
    for signature in (history, snapshot):
        signature.pop("policy_observation_keys", None)
    if history != snapshot:
        raise ValueError("snapshot control must match the experiment except for observations")


def paired_statistics(scores, bootstrap_indices, confidence_level, protocol):
    randomized, fixed = scores["domain_randomized_ppo"], scores["nominal_ppo"]
    gaps = randomized - fixed
    stats = summarize_seed_values(gaps, bootstrap_indices, confidence_level)
    omit_one = (gaps.sum() - gaps) / (len(gaps) - 1)
    return {
        "n_training_seeds": len(gaps),
        "seed_protocol": protocol,
        "interval_scope": "fixed_evaluation_paths" if protocol == "paired" else "descriptive_only",
        "domain_randomized_mean": float(randomized.mean()),
        "nominal_mean": float(fixed.mean()),
        "mean_gap": stats["mean_across_training_seeds"],
        "confidence_level": confidence_level,
        "gap_ci_lower": stats["training_seed_confidence_interval_lower"],
        "gap_ci_upper": stats["training_seed_confidence_interval_upper"],
        "leave_one_out_min_gap": float(omit_one.min()),
        "leave_one_out_max_gap": float(omit_one.max()),
        "seeds_positive": int(np.count_nonzero(gaps > 0)),
        "seeds_tied": int(np.count_nonzero(gaps == 0)),
        "seeds_negative": int(np.count_nonzero(gaps < 0)),
    }


def aggregate_transfer(
    runs: list[SeedRun], bootstrap_indices: np.ndarray, confidence_level: float,
    controls: Optional[list[SeedRun]] = None,
) -> tuple[list[dict], list[dict]]:
    snapshot = transfer_measurements(controls) if controls else {}
    protocol = runs[0].config.get("seed_protocol", "legacy")
    rows = []
    pairs = []
    for (group, name), (size, scores) in transfer_measurements(runs).items():
        randomized, fixed = scores["domain_randomized_ppo"], scores["nominal_ppo"]
        gaps = randomized - fixed
        row = {
            "scope": group,
            "metric": name,
            "n_regimes": size,
            **paired_statistics(scores, bootstrap_indices, confidence_level, protocol),
            "periodic_mean": float(scores["periodic_rebalance"].mean()) if "periodic_rebalance" in scores else "",
            "cash_mean": float(scores["cash"].mean()) if "cash" in scores else "",
        }
        if (group, name) in snapshot:
            _, control = snapshot[group, name]
            randomized_control, fixed_control = control["domain_randomized_ppo"], control["nominal_ppo"]
            control_gaps = randomized_control - fixed_control
            interaction = summarize_seed_values(gaps - control_gaps, bootstrap_indices, confidence_level)
            row.update(
                snapshot_domain_randomized_mean=float(randomized_control.mean()),
                snapshot_nominal_mean=float(fixed_control.mean()),
                snapshot_gap=float(control_gaps.mean()),
                history_minus_snapshot_gap=interaction["mean_across_training_seeds"],
                interaction_ci_lower=interaction["training_seed_confidence_interval_lower"],
                interaction_ci_upper=interaction["training_seed_confidence_interval_upper"],
            )
        if name == "mean_reward":
            for i, run in enumerate(runs):
                pair = {
                    "scope": group, "training_seed": run.training_seed, "n_regimes": size,
                    "nominal_reward": fixed[i], "domain_randomized_reward": randomized[i],
                    "gap": gaps[i],
                }
                if controls:
                    pair.update(snapshot_gap=control_gaps[i], history_minus_snapshot_gap=gaps[i] - control_gaps[i])
                pairs.append(pair)
        rows.append(row)
    return rows, pairs


def aggregate_set_summaries(
    runs: list[SeedRun],
    bootstrap_indices: np.ndarray,
    confidence_level: float,
) -> dict:
    policies = sorted({key[1] for key in runs[0].rows_by_key})
    evaluation_sets = sorted({key[0] for key in runs[0].rows_by_key})
    summary = {}
    for policy in policies:
        summary[policy] = {}
        for evaluation_set in evaluation_sets:
            seed_regime_values = []
            for run in runs:
                seed_regime_values.append([
                    row["mean_running_inventory_objective"]
                    for key, row in run.rows_by_key.items()
                    if key[0] == evaluation_set and key[1] == policy
                ])
            summary[policy][evaluation_set] = {}
            for metric_name, reducer in SET_METRICS.items():
                values = np.array([
                    reducer(regime_values)
                    for regime_values in seed_regime_values
                ])
                summary[policy][evaluation_set][metric_name] = (
                    summarize_seed_values(
                        values,
                        bootstrap_indices,
                        confidence_level,
                    )
                )
            summary[policy][evaluation_set][
                "behavior_diagnostics_mean_across_regimes"
            ] = {
                diagnostic: summarize_seed_values(
                    np.array([
                        np.mean([
                            row[diagnostic]
                            for key, row in run.rows_by_key.items()
                            if key[0] == evaluation_set and key[1] == policy
                        ])
                        for run in runs
                    ]),
                    bootstrap_indices,
                    confidence_level,
                )
                for diagnostic in BEHAVIOR_DIAGNOSTIC_COLUMNS
            }
    return summary


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, payload: dict) -> None:
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def aggregate_seed_sweep(args: argparse.Namespace) -> Path:
    validate_aggregation_args(args)
    input_dir = Path(args.input_dir).resolve()
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir is not None
        else input_dir / "aggregate"
    )
    runs = discover_seed_runs(input_dir)
    controls = None
    if args.snapshot_input_dir:
        controls = discover_seed_runs(Path(args.snapshot_input_dir).resolve())
        validate_snapshot_control(runs, controls)
    bootstrap_indices = make_bootstrap_indices(
        len(runs),
        args.bootstrap_resamples,
        args.bootstrap_seed,
    )
    regime_rows = aggregate_regimes(
        runs,
        bootstrap_indices,
        args.confidence_level,
    )
    gap_rows = aggregate_gaps(
        runs,
        bootstrap_indices,
        args.confidence_level,
    )
    behavior_rows = aggregate_behavior_diagnostics(
        runs,
        bootstrap_indices,
        args.confidence_level,
    )
    transfer_rows, pairs = aggregate_transfer(runs, bootstrap_indices, args.confidence_level, controls)
    summary = {
        "summary_scope": "training_seed_aggregate",
        "seed_protocol": transfer_rows[0]["seed_protocol"],
        "interval_scope": transfer_rows[0]["interval_scope"],
        "n_training_seeds": len(runs),
        "training_seeds": [run.training_seed for run in runs],
        "evaluation_seed": runs[0].evaluation_seed,
        "bootstrap": {
            "method": "percentile",
            "resamples": args.bootstrap_resamples,
            "seed": args.bootstrap_seed,
            "confidence_level": args.confidence_level,
        },
        "source_runs": [
            {
                "training_seed": run.training_seed,
                "run_dir": str(run.run_dir.relative_to(input_dir)),
            }
            for run in runs
        ],
        "policies": aggregate_set_summaries(
            runs,
            bootstrap_indices,
            args.confidence_level,
        ),
    }
    if controls:
        summary["snapshot_control_runs"] = [str(run.run_dir) for run in controls]
    report = render_report(transfer_rows, gap_rows, runs[0].config)

    output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(output_dir / "training_seed_regime_summary.csv", regime_rows)
    save_csv(output_dir / "training_seed_gap_summary.csv", gap_rows)
    save_csv(output_dir / "training_seed_behavior_summary.csv", behavior_rows)
    save_csv(output_dir / "training_seed_transfer_summary.csv", transfer_rows)
    save_csv(output_dir / "training_seed_pairs.csv", pairs)
    save_json(output_dir / "training_seed_summary.json", summary)
    (output_dir / "training_seed_report.md").write_text(report, encoding="utf-8")
    return output_dir


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    output_dir = aggregate_seed_sweep(args)
    print(f"Saved training-seed aggregate artifacts to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
