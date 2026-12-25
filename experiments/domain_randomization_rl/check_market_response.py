"""Check the transfer profile using only market observations and fixed LP rules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import multiprocessing
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.domain_randomization_rl import train_domain_randomization_lp_agent as experiment
from experiments.domain_randomization_rl.evaluation_grid import episode_seed_stride
from SAiFE_gym.gym.index_names import (
    LP_LOWER_OFFSET_KEY, LP_UPPER_OFFSET_KEY, MISPRICING_KEY, PENDING_FEE_SHARE_KEY,
)
from SAiFE_gym.gym.observation_features import compute_sb3_observation_features


HALF_WIDTHS = (25, 50, 100, 150)


class ObservedWidthRule:
    """Recenter at ±50 or ±100 using only the policy's realized volatility signal."""

    def __init__(self, args):
        self.center = args.tau // args.tick_stride
        self.width = args.periodic_width // args.tick_stride
        self.signal = experiment.policy_observation_keys(args).index("realized_volatility_deviation")

    def predict(self, obs, deterministic):
        # Zero at reset and whenever the realized volatility equals the reference.
        wider = obs[:, self.signal] > 0
        actions = np.zeros((len(obs), 3), dtype=np.int64)
        actions[:, 0] = self.center
        actions[:, 1] = np.where(wider, 2 * self.width, self.width) - 1
        return actions, None


def correlation(x, y):
    """Skip constant counts and two-point samples that always give |r| = 1."""
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def check_signals(args):
    """Score what is observable just before decision two, after a common first quote."""
    market = experiment.policy_market(experiment.make_domain_randomized_env(args), args)
    width = args.periodic_width
    deploy = np.tile([-width, width, -1.], (args.num_trajectories, 1))
    hold = np.tile(experiment.FORCED_HOLD_ACTION, (args.num_trajectories, 1))
    batches = []
    for _ in range(args.n_eval_episodes):
        market.reset()
        for step in range(args.decision_stride):
            market.step(deploy if step == 0 else hold)
        signals = market.features()
        snapshot = compute_sb3_observation_features(market.state)
        displacement = (snapshot[LP_LOWER_OFFSET_KEY] - snapshot[LP_UPPER_OFFSET_KEY]) / 2
        # Use hidden quantities only to score the observations after the fact.
        dynamics = market.model_dynamics
        sigma = dynamics.midprice_model.episode_volatility[:, 0]
        arrival = dynamics.arrival_model.episode_baseline_intensity[:, 0]
        batches.append(np.column_stack((
            sigma, arrival, signals, np.abs(snapshot[MISPRICING_KEY]),
            np.abs(displacement), snapshot[PENDING_FEE_SHARE_KEY],
        )))
    sigma, arrival, volatility_signal, flow_signal, gap, distance, fees = np.concatenate(batches).T
    return {
        "profile": args.profile,
        "seed": args.seed,
        "n_batches": args.n_eval_episodes,
        "paths_per_batch": args.num_trajectories,
        "observed_steps": args.decision_stride,
        "sigma_correlation": correlation(sigma, volatility_signal),
        "arrival_rate_correlation": correlation(arrival, flow_signal),
        "snapshot_absolute_mispricing_vs_sigma": correlation(sigma, gap),
        "snapshot_absolute_displacement_vs_sigma": correlation(sigma, distance),
        "snapshot_pending_fee_share_vs_arrival_rate": correlation(arrival, fees),
    }


def evaluate_widths(job):
    args, regime, seed, widths = job
    results = []
    for width in widths:
        fixed = argparse.Namespace(**vars(args))
        fixed.periodic_width = width
        fixed.n_eval_episodes = 1
        row = experiment.evaluate_periodic_rebalance(
            regime.parameters, regime.evaluation_set, fixed, seed,
        )
        results.append([row["mean_running_inventory_objective"], row["mean_pnl_per_path"], 0.])
    # Use the actual decision pipeline, including neutral history at reset,
    # forced holds, and the structured action mapping. No weights are fitted.
    single = argparse.Namespace(**vars(args))
    single.n_eval_episodes = 1
    row = experiment.evaluate_ppo(
        "observed_width", ObservedWidthRule(single), None,
        regime.parameters, regime.evaluation_set, single, seed,
    )
    results.append([row["mean_running_inventory_objective"], row["mean_pnl_per_path"],
                    row["history_action_change_fraction"]])
    return np.asarray(results)


def response_rows(args, workers, widths=HALF_WIDTHS):
    cells = [(i, regime) for i, regime in enumerate(experiment.evaluation_regimes(args))
             if regime.evaluation_set == "in_distribution"]
    jobs = [
        (args, regime, experiment.evaluation_regime_seed(args, i)
         + batch * episode_seed_stride(vars(args)), widths)
        for (i, regime), batch in product(cells, range(args.n_eval_episodes))
    ]

    def collect(iterator):
        results = []
        for count, result in enumerate(iterator, 1):
            results.append(result)
            if count % args.n_eval_episodes == 0:
                print(f"Evaluated {count // args.n_eval_episodes}/{len(cells)} markets", flush=True)
        return np.asarray(results).reshape(len(cells), args.n_eval_episodes, len(widths) + 1, 3)

    if workers == 1:
        values = collect(map(evaluate_widths, jobs))
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            values = collect(pool.map(evaluate_widths, jobs))
    rows = []
    reference = widths.index(args.periodic_width)
    for (_, regime), scores in zip(cells, values):
        for index, width in enumerate((*widths, None)):
            gaps = scores[:, index, 0] - scores[:, reference, 0]
            rows.append({
                **regime.parameters.to_dict(),
                "strategy": "fixed" if width is not None else "observed_volatility",
                "half_width": width if width is not None else "",
                "mean_reward": float(scores[:, index, 0].mean()),
                "mean_pnl": float(scores[:, index, 1].mean()),
                "reward_gap_vs_50": float(gaps.mean()),
                "paired_batch_se": float(gaps.std(ddof=1) / np.sqrt(len(gaps))),
                "wide_fraction_after_first": float(scores[:, index, 2].mean()) if width is None else "",
            })
    return rows


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--batches", type=int, default=10)
    cli.add_argument("--paths", type=int, default=100)
    cli.add_argument("--seed", type=int, default=3_000_042)
    options = cli.parse_args(argv)
    if options.workers < 1 or options.batches < 2 or options.paths < 1:
        cli.error("use positive workers and paths and at least two batches")
    args = experiment.parse_args([
        "--profile", "transfer", "--seed", str(options.seed), "--evaluation-seed", str(options.seed),
        "--n-eval-episodes", str(options.batches), "--num-trajectories", str(options.paths),
    ])
    experiment.validate_evaluation_configuration(args)
    options.output_dir.mkdir(parents=True, exist_ok=False)
    signals = check_signals(args)
    experiment.save_json(options.output_dir / "market_signals.json", signals)
    print(signals, flush=True)
    rows = response_rows(args, options.workers)
    experiment.save_csv(options.output_dir / "width_response.csv", rows)
    print(f"Saved {len(rows)} rule-based comparisons to {options.output_dir}", flush=True)


if __name__ == "__main__":
    main()
