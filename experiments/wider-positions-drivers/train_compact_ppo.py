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
from experiments.domain_randomization_rl import ppo_checkpoints as checkpoints


SOURCE_CONFIG = Path(__file__).resolve().parent / "volatility/environment.json"
DEFAULT_OUTPUT = "experiments/results/wider_positions_ppo/bg30000_sigma003"


def configuration(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--output-dir")
    parser.add_argument("--action-mode", choices=("compact", "structured"),
                        help="compact: Discrete ranges (default); structured: MultiDiscrete center/width/hold.")
    parser.add_argument("--total-timesteps", type=int,
                        help="Total simulator-transition target, including previously completed training.")
    parser.add_argument("--decision-stride", type=int)
    parser.add_argument("--resume-from", help="Previous run directory, latest.json, or checkpoint directory.")
    parser.add_argument("--checkpoint-every-rollouts", type=int,
                        help="Save after this many completed PPO updates (default: 5).")
    parser.add_argument("--validation-seed", type=int,
                        help="Seed for selecting the best policy, separate from final evaluation.")
    for name in ("num-trajectories", "n-steps", "seed", "evaluation-seed", "n-eval-episodes",
                 "convergence-eval-every-rollouts", "convergence-n-eval-episodes",
                 "tau", "tick-stride", "periodic-width", "periodic-rebalance-every"):
        parser.add_argument(f"--{name}", type=int)
    for name in ("nominal-sigma", "background-liquidity", "learning-rate"):
        parser.add_argument(f"--{name}", type=float)
    parser.add_argument("--smoke-test", action="store_true")
    overrides = vars(parser.parse_args(argv))
    source = json.loads(SOURCE_CONFIG.read_text())
    defaults = vars(training.parse_args([])) | source | {
        "output_dir": DEFAULT_OUTPUT, "total_timesteps": 100_000_000,
        "decision_stride": 10, "checkpoint_every_rollouts": 5, "resume_from": None,
    }
    resume = None
    if overrides.get("resume_from"):
        resume = checkpoints.read_checkpoint(overrides["resume_from"])
        defaults = resume[1]["config"]
        overrides["resume_from"] = str(resume[0])
    args = argparse.Namespace(**(defaults | overrides))
    if not resume:
        training.apply_smoke_overrides(args)
    if not hasattr(args, "validation_seed"):
        args.validation_seed = args.evaluation_seed + 1_000_000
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
    if args.checkpoint_every_rollouts < 1:
        raise ValueError("checkpoint_every_rollouts must be positive")
    if not args.normalise_obs:
        raise ValueError("The fixed-market PPO checkpoint runner requires observation normalization")
    if args.total_timesteps % (args.n_steps * args.num_trajectories):
        raise ValueError("total_timesteps must be a multiple of n_steps * num_trajectories "
                         "so the target ends at a completed PPO update")
    if args.validation_seed < 0:
        raise ValueError("validation_seed must be non-negative")
    if (args.validation_seed < args.evaluation_seed + args.n_eval_episodes
            and args.evaluation_seed < args.validation_seed + args.convergence_n_eval_episodes):
        raise ValueError("Validation and final evaluation seed ranges must not overlap")
    if resume:
        checkpoints.validate_resume(args, resume[1])
    return args


def main(argv=None):
    args = configuration(argv)
    resume = checkpoints.read_checkpoint(args.resume_from) if args.resume_from else None
    params = training.DomainParameters(args.nominal_sigma, args.nominal_arrival_rate)
    # Build before creating artifacts so invalid market settings fail early.
    environment_seed = args.seed + 20_000
    env = training.make_fixed_env(args, params, seed=environment_seed)
    run_dir = training.make_run_dir(args.output_dir, args.smoke_test)
    training.save_json(run_dir / "config.json", vars(args))
    if resume:
        # Keep the previous run intact, and make the new segment's lineage clear.
        training.save_json(run_dir / "resume.json", {
            "source_checkpoint": str(resume[0]),
            "completed_simulator_timesteps": resume[1]["num_simulator_timesteps"],
            "target_simulator_timesteps": args.total_timesteps,
        })
    print(f"Training {args.action_mode} PPO at sigma={args.nominal_sigma}, "
          f"background_liquidity={args.background_liquidity}, reward=net_pnl", flush=True)
    print(f"Simulator steps/episode={args.n_steps}; decision stride={args.decision_stride}; "
          f"PPO decisions/episode={args.ppo_n_steps}; "
          f"PPO decision-transition budget={args.ppo_total_timesteps}", flush=True)
    model, normalization = checkpoints.train_with_checkpoints(env, args, run_dir, resume)
    try:
        rows = [
            training.evaluate_ppo("nominal_ppo", model, normalization, params,
                                  "in_distribution", args, args.evaluation_seed),
            training.evaluate_periodic_rebalance(params, "in_distribution", args,
                                                 args.evaluation_seed),
            training.evaluate_cash(params, "in_distribution", args),
        ]
        if (run_dir / "best_nominal_ppo.zip").is_file():
            best_model = training.PPO.load(run_dir / "best_nominal_ppo.zip", device="cpu")
            best_env = training.wrap_env(training.make_fixed_env(
                args, params, seed=args.evaluation_seed), normalise_obs=False)
            best_normalization = training.VecNormalize.load(
                run_dir / "best_nominal_vecnormalize.pkl", best_env)
            best_normalization.training = False
            try:
                rows.append(training.evaluate_ppo(
                    "best_nominal_ppo", best_model, best_normalization, params,
                    "in_distribution", args, args.evaluation_seed,
                ))
            finally:
                best_normalization.close()
        training.save_csv(run_dir / "evaluation.csv", rows)
        training.save_json(run_dir / "summary.json", training.summarize_single_training_seed(
            rows, training_seed=args.seed, evaluation_seed=args.evaluation_seed,
        ))
    finally:
        model.get_env().close()
    print(f"Saved {args.action_mode} PPO model, normalization and evaluations to: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
