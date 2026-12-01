"""Train one nominal PPO checkpoint and compare it with periodic LPs."""

import argparse
import csv
import errno
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.domain_randomization_rl import train_domain_randomization_lp_agent as trainer
from experiments.domain_randomization_rl.policy_behavior_diagnostics import PolicyBehaviorAccumulator
from SAiFE_gym.agents.BaselineAgents import PeriodicRebalanceAgent
from SAiFE_gym.gym.StableBaselinesAMMEnvironment import StableBaselinesAMMEnvironment
from SAiFE_gym.gym.index_names import PORTFOLIO_VALUE_KEY
from SAiFE_gym.rewards.RewardFunctions import DenseExponentialUtility

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize


def market(args, seed):
    params = trainer.DomainParameters(args.nominal_sigma, args.nominal_arrival_rate)
    reward = DenseExponentialUtility(args.risk_aversion) if args.risk_aversion is not None else None
    return trainer.make_fixed_env(args, params, seed, reward_function=reward)


def episode_seeds(base_seed, count):
    # AMMEnvironment.seed reserves offsets 0 through 4 for market components.
    return range(base_seed, base_seed + 5 * count, 5)


def rollout(args, seed, batch_count, *, model=None, normalization=None, width=None):
    """Return arrays indexed by episode seed and trajectory, plus pooled diagnostics."""
    env = market(args, seed)
    adapter = StableBaselinesAMMEnvironment(env)
    actions = trainer.policy_action_wrapper(adapter, args)
    hold = np.tile(trainer.FORCED_HOLD_ACTION, (args.num_trajectories, 1))
    periodic = PeriodicRebalanceAgent(env, args.periodic_rebalance_every, width) if width is not None else None
    pnl = np.empty((batch_count, args.num_trajectories))
    reward = np.zeros_like(pnl)
    behavior = PolicyBehaviorAccumulator()
    try:
        for batch, episode_seed in enumerate(episode_seeds(seed, batch_count)):
            obs, _ = env.reset(seed=episode_seed)
            behavior.begin_episode(args.num_trajectories)
            for step in range(args.n_steps):
                if periodic is not None:
                    action = periodic.get_action(obs)
                elif step % args.decision_stride == 0:
                    features = trainer.normalize_obs(adapter._flatten_obs(obs), normalization)
                    indices, _ = model.predict(features, deterministic=True)
                    action = actions.unscale(indices)
                else:
                    action = hold
                before = behavior.before_step(obs, action)
                obs, increments, terminated, truncated, _ = env.step(action)
                reward[batch] += increments
                # The accounting helper infers an inventory charge from PnL minus
                # reward. CARA utility has no such charge.
                accounting = (increments if args.risk_aversion is None else
                              obs[PORTFOLIO_VALUE_KEY] - before.portfolio_value)
                behavior.after_step(before, obs, accounting)
                if (terminated | truncated).all():
                    if step + 1 != args.n_steps:
                        raise RuntimeError("Unexpected early end of evaluation episode")
                    break
            else:
                raise RuntimeError("Evaluation exceeded its configured horizon")
            behavior.finish_episode(obs)
            pnl[batch] = obs[PORTFOLIO_VALUE_KEY] - args.initial_wealth
    finally:
        env.close()
    if not (np.isfinite(pnl).all() and np.isfinite(reward).all()):
        raise FloatingPointError("Non-finite evaluation PnL or reward")
    diagnostics = behavior.summarize()
    # A policy that never deploys has no observed width.
    for key in ("mean_selected_range_width_ticks", "mean_active_range_width_ticks"):
        if diagnostics[key] == 0:
            diagnostics[key] = None
    return pnl, reward, diagnostics


class ValidationCallback(BaseCallback):
    """Monitor a deterministic policy on the archive's fixed validation seeds."""

    def __init__(self, args, normalization, directory):
        super().__init__()
        self.args = args
        self.normalization = normalization
        self.path = directory / "validation.csv"
        self.rollouts = 0

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        self.rollouts += 1
        if self.rollouts % self.args.convergence_eval_every_rollouts == 0:
            self.record_validation("before_update")

    def _on_training_end(self):
        self.record_validation("final")

    def record_validation(self, stage):
        pnl, rewards, diagnostics = rollout(
            self.args, self.args.validation_seed, self.args.convergence_n_eval_episodes,
            model=self.model, normalization=self.normalization,
        )
        row = {"stage": stage, "simulator_timesteps": self.num_timesteps * self.args.decision_stride,
               "validation_seed": self.args.validation_seed, "mean_pnl": pnl.mean(),
               "mean_reward": rewards.mean(), "full_width_ticks": diagnostics["mean_active_range_width_ticks"]}
        with self.path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)


def require_files(directory, names):
    for name in names:
        if not (directory / name).is_file():
            raise FileNotFoundError(directory / name)


def check_checkpoint(directory, cell):
    if json.loads((directory / "config.json").read_text()) != cell:
        raise ValueError(f"Settings changed for {directory}. Choose a new output directory.")
    required = ["ppo.zip", "vecnormalize.pkl"] if cell["normalise_obs"] else ["ppo.zip"]
    require_files(directory, required)


def publish_stage(pending, destination):
    """Keep the first complete directory when overlapping array tasks finish."""
    try:
        pending.rename(destination)
    except OSError as error:
        if error.errno not in (errno.ENOTEMPTY, errno.EEXIST) or not destination.is_dir():
            raise
        # The caller validates the published artifacts before reporting success.


def train(cell, directory):
    if directory.exists():
        check_checkpoint(directory, cell)
        print("Using completed training checkpoint.")
        return
    args = argparse.Namespace(**cell)
    trainer.validate_and_derive_decision_timing(args)
    directory.parent.mkdir(parents=True, exist_ok=True)
    # Publish the model, its exact normalizer and config together.
    with TemporaryDirectory(dir=directory.parent, prefix=".train-") as scratch:
        pending = Path(scratch) / "checkpoint"
        pending.mkdir()
        env = market(args, args.seed)
        model, vec_env, normalization = trainer.build_ppo(env, args)
        try:
            callback = (ValidationCallback(args, normalization, pending)
                        if args.convergence_eval_every_rollouts else None)
            model.learn(total_timesteps=args.ppo_total_timesteps, callback=callback)
            model.save(pending / "ppo.zip")
            if normalization is not None:
                normalization.save(pending / "vecnormalize.pkl")
            (pending / "config.json").write_text(json.dumps(cell, indent=2) + "\n")
        finally:
            vec_env.close()
        publish_stage(pending, directory)
        check_checkpoint(directory, cell)


def certainty_equivalent(pnl, risk):
    if risk == 0:
        return float(pnl.mean())
    return float(-(np.logaddexp.reduce(-risk * pnl.ravel()) - np.log(pnl.size)) / risk)


def compare(args, label, width, learned, baseline):
    pnl, reward, behavior = learned
    periodic_pnl, periodic_reward, periodic_behavior = baseline
    gap = pnl - periodic_pnl
    row = {
        "suite": args.suite, "level": args.level, "training_seed": args.seed,
        "sigma": args.nominal_sigma, "background_liquidity": args.background_liquidity,
        "evaluation_seed": args.evaluation_seed, "baseline": label, "half_width": width,
        "n_paths": pnl.size, "objective": args.objective,
        "ppo_mean_pnl": pnl.mean(), "periodic_mean_pnl": periodic_pnl.mean(),
        "pnl_gap": gap.mean(), "paired_pnl_win_fraction": np.mean(gap > 0),
        "pnl_gap_batch_se": gap.mean(axis=1).std(ddof=1) / np.sqrt(len(gap)) if len(gap) > 1 else None,
        "ppo_mean_reward": reward.mean(), "periodic_mean_reward": periodic_reward.mean(),
        "reward_gap": (reward - periodic_reward).mean(), "ppo_ce": None, "periodic_ce": None, "ce_gap": None,
    }
    if args.risk_aversion is not None:
        row["ppo_ce"] = certainty_equivalent(pnl, args.risk_aversion)
        row["periodic_ce"] = certainty_equivalent(periodic_pnl, args.risk_aversion)
        row["ce_gap"] = row["ppo_ce"] - row["periodic_ce"]
    for prefix, diagnostics in (("ppo", behavior), ("periodic", periodic_behavior)):
        row.update({f"{prefix}_{k}": v for k, v in diagnostics.items() if k != "mean_pnl_per_path"})
    return row


def evaluate(cell, directory):
    check_checkpoint(directory, cell)
    output = directory / "evaluation"
    artifacts = ["paths.npz", "comparison.csv"]
    if output.is_dir():
        require_files(output, artifacts)
        print(f"Using completed evaluation in {output}")
        return
    args = argparse.Namespace(**cell)
    model = PPO.load(directory / "ppo.zip", device="cpu")
    normalization = None
    if args.normalise_obs:
        adapter = StableBaselinesAMMEnvironment(market(args, args.evaluation_seed))
        normalization = VecNormalize.load(directory / "vecnormalize.pkl", adapter)
        normalization.training = False
        normalization.norm_reward = False
    try:
        learned = rollout(args, args.evaluation_seed, args.n_eval_episodes,
                          model=model, normalization=normalization)
    finally:
        if normalization is not None:
            normalization.close()
    paths = {"episode_seeds": np.array(episode_seeds(args.evaluation_seed, args.n_eval_episodes)),
             "ppo_pnl": learned[0], "ppo_reward": learned[1]}
    rows, baselines = [], {}
    for label, width in (("default", args.periodic_width), ("archive", args.reference_width)):
        if width not in baselines:
            baselines[width] = rollout(args, args.evaluation_seed, args.n_eval_episodes, width=width)
            paths[f"periodic_{width}_pnl"], paths[f"periodic_{width}_reward"] = baselines[width][:2]
        rows.append(compare(args, label, width, learned, baselines[width]))
    with TemporaryDirectory(dir=directory, prefix=".eval-") as scratch:
        pending = Path(scratch) / "evaluation"
        pending.mkdir()
        np.savez_compressed(pending / "paths.npz", **paths)
        trainer.save_csv(pending / "comparison.csv", rows)
        publish_stage(pending, output)
        require_files(output, artifacts)
    print(output / "comparison.csv")
