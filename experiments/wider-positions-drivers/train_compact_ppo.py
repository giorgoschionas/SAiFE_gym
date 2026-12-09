"""Train one fixed-market PPO policy using the volatility width-sweep market.

Reuse the existing PPO/save/evaluation pipeline, but optimize net PnL and do
not train a second domain-randomized policy. Run with --smoke-test to verify
the pipeline locally before submitting the full Slurm job.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.domain_randomization_rl import train_domain_randomization_lp_agent as training


SOURCE_CONFIG = Path(__file__).resolve().parent / "volatility/environment.json"
DEFAULT_OUTPUT = "experiments/results/wider_positions_ppo/bg30000_sigma003"


def configuration(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--total-timesteps", type=int, default=100_000_000,
                        help="Simulator-step budget across all trajectories.")
    parser.add_argument("--decision-stride", type=int, default=10)
    for name in ("num-trajectories", "n-steps", "seed", "evaluation-seed", "n-eval-episodes",
                 "convergence-eval-every-rollouts", "convergence-n-eval-episodes",
                 "tau", "tick-stride", "periodic-width", "periodic-rebalance-every"):
        parser.add_argument(f"--{name}", type=int)
    for name in ("nominal-sigma", "background-liquidity", "learning-rate"):
        parser.add_argument(f"--{name}", type=float)
    parser.add_argument("--smoke-test", action="store_true")
    overrides = vars(parser.parse_args(argv))
    source = json.loads(SOURCE_CONFIG.read_text())
    args = argparse.Namespace(**(vars(training.parse_args([])) | source | overrides))
    training.apply_smoke_overrides(args)
    args.action_mode = "compact"
    # RunningInventoryPenalty(phi=0) is exactly the change in marked-to-market
    # wealth, including fees and gas: the net-PnL objective of the market sweeps.
    args.inventory_phi = 0.0
    args.reward = "net_pnl"
    args.training_scope = "nominal_only"
    args.evaluation_scope = "nominal_only"
    args.source_configuration = str(SOURCE_CONFIG.relative_to(ROOT))
    args.train_domains_per_reset = 1
    args.train_sigma_range = [args.nominal_sigma, args.nominal_sigma]
    args.train_arrival_rate_range = [args.nominal_arrival_rate, args.nominal_arrival_rate]
    args.eval_in_distribution_sigma_values = [args.nominal_sigma]
    args.eval_in_distribution_arrival_rate_values = [args.nominal_arrival_rate]
    args.evaluation_grid_version = training.EVALUATION_GRID_VERSION
    args.behavior_diagnostics_schema_version = training.BEHAVIOR_DIAGNOSTICS_SCHEMA_VERSION
    training.validate_and_derive_decision_timing(args)
    training.resolve_train_domains_per_reset(args)
    training.validate_evaluation_configuration(args)
    return args


def main(argv=None):
    args = configuration(argv)
    params = training.DomainParameters(args.nominal_sigma, args.nominal_arrival_rate)
    # Build before creating artifacts so invalid market settings fail early.
    environment_seed = args.seed + 20_000
    env = training.make_fixed_env(args, params, seed=environment_seed)
    run_dir = training.make_run_dir(args.output_dir, args.smoke_test)
    training.save_json(run_dir / "config.json", vars(args))
    print(f"Training compact PPO at sigma={args.nominal_sigma}, "
          f"background_liquidity={args.background_liquidity}, reward=net_pnl", flush=True)
    print(f"Simulator steps/episode={args.n_steps}; decision stride={args.decision_stride}; "
          f"PPO decisions/episode={args.ppo_n_steps}; "
          f"PPO decision-transition budget={args.ppo_total_timesteps}", flush=True)
    model, normalization = training.train_and_save(
        "nominal", env, args, run_dir, environment_seed=environment_seed,
    )
    try:
        rows = [
            training.evaluate_ppo("nominal_ppo", model, normalization, params,
                                  "in_distribution", args, args.evaluation_seed),
            training.evaluate_periodic_rebalance(params, "in_distribution", args,
                                                 args.evaluation_seed),
            training.evaluate_cash(params, "in_distribution", args),
        ]
        training.save_csv(run_dir / "evaluation.csv", rows)
        training.save_json(run_dir / "summary.json", training.summarize_single_training_seed(
            rows, training_seed=args.seed, evaluation_seed=args.evaluation_seed,
        ))
    finally:
        model.get_env().close()
    print(f"Saved compact PPO model, normalization and evaluations to: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
