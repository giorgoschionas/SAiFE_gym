"""Complete, atomic PPO checkpoints for the fixed-market HPC runner.

Snapshots are taken between completed PPO updates. Resuming restores learning
state but starts fresh simulator episodes, rather than reproducing an interrupted
simulation bit for bit. Each snapshot also carries the best validation policy.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import VecNormalize

from SAiFE_gym.gym.StableBaselinesAMMEnvironment import DEFAULT_OBS_KEYS
from SAiFE_gym.wrappers import (
    _half_width_grid, _offset_grid, _validate_action_table_args,
    build_compact_action_table,
)
from experiments.domain_randomization_rl import train_domain_randomization_lp_agent as training


CHECKPOINT_VERSION = 1
RESUME_OVERRIDES = {
    "output_dir", "resume_from", "total_timesteps", "ppo_total_timesteps",
    "checkpoint_every_rollouts", "convergence_eval_every_rollouts",
}


def interface(args):
    # Keep the compact schema unchanged so existing HPC snapshots still resume.
    if args.action_mode == "compact":
        return {
            "observation_keys": DEFAULT_OBS_KEYS,
            "action_table": build_compact_action_table(args.tau, args.tick_stride).tolist(),
        }
    if args.action_mode == "structured":
        # Use the same ordered grids as StructuredMultiDiscreteVecEnv. Equal
        # head sizes alone cannot detect a change in an index's meaning.
        tau, stride = _validate_action_table_args(args.tau, args.tick_stride)
        centers = _offset_grid(tau, stride).tolist()
        widths = _half_width_grid(tau, stride).tolist()
        return {
            "observation_keys": DEFAULT_OBS_KEYS,
            "action_heads": ["center", "half_width", "hold"],
            "nvec": [len(centers), len(widths), 2],
            "center_offsets": centers,
            "half_widths": widths,
            "hold_flags": [-1.0, 1.0],
        }
    raise ValueError(f"Unknown checkpoint action_mode: {args.action_mode!r}")


def read_checkpoint(path):
    """Accept an immutable snapshot directory or a run's latest.json pointer."""
    path = Path(path).resolve()
    if path.is_dir() and (path / "latest.json").is_file():
        path = path / "latest.json"
    if path.is_file() and path.name == "latest.json":
        path = path.parent / json.loads(path.read_text())["checkpoint"]
    state = json.loads((path / "state.json").read_text())
    if state.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported PPO checkpoint version")
    args = argparse.Namespace(**state["config"])
    if state["interface"] != interface(args):
        raise ValueError("Checkpoint action/observation interface differs from this code")
    for name in ("nominal_ppo.zip", "nominal_vecnormalize.pkl"):
        if not (path / name).is_file():
            raise ValueError(f"Incomplete checkpoint: missing {name}")
    if state["best_mean_pnl"] is not None:
        for name in ("best_nominal_ppo.zip", "best_nominal_vecnormalize.pkl"):
            if not (path / name).is_file():
                raise ValueError(f"Incomplete checkpoint: missing {name}")
    return path, state


def validate_resume(args, state):
    current = vars(args)
    changed = [name for name in current.keys() | state["config"].keys()
               if name not in RESUME_OVERRIDES
               and current.get(name) != state["config"].get(name)]
    if changed:
        raise ValueError("Resume configuration differs: " + ", ".join(sorted(changed)))
    completed = state["num_decision_timesteps"]
    rollout_size = args.ppo_n_steps * args.num_trajectories
    if completed <= 0 or completed % rollout_size:
        raise ValueError("Checkpoint is not at a completed PPO update boundary")
    if state["num_simulator_timesteps"] != completed * args.decision_stride:
        raise ValueError("Checkpoint simulator/decision counters disagree")
    if args.ppo_total_timesteps < completed:
        raise ValueError("Total training target is below the checkpoint's completed budget")


def load_model(env, args, checkpoint, state):
    vec = training.wrap_env(env, normalise_obs=False)
    normalization = VecNormalize.load(checkpoint / "nominal_vecnormalize.pkl", vec)
    normalization.training = True
    normalization.norm_reward = False
    decision_env = training.DecisionStrideVecEnv(normalization, args.decision_stride)
    ppo_env = training.make_action_env(decision_env, args)
    try:
        model = PPO.load(checkpoint / "nominal_ppo.zip", env=ppo_env, device="cpu")
        if (model.num_timesteps != state["num_decision_timesteps"]
                or model._n_updates != state["optimizer_epochs"]
                or model.n_steps != args.ppo_n_steps):
            raise ValueError("Checkpoint model and training counters disagree")
        # A new segment uses fresh, reproducible streams; it does not replay the
        # initial market paths or claim to restore the simulator's full state.
        completed_rollouts = model.num_timesteps // (model.n_steps * model.n_envs)
        set_random_seed(args.seed + completed_rollouts)
        ppo_env.seed(args.seed + 20_000 + completed_rollouts)
        return model, normalization
    except BaseException:
        ppo_env.close()
        raise


def publish_latest(run_dir, checkpoint):
    with tempfile.NamedTemporaryFile(mode="w", dir=run_dir, delete=False) as stream:
        json.dump({"checkpoint": str(checkpoint.relative_to(run_dir))}, stream)
        temporary = stream.name
    os.replace(temporary, run_dir / "latest.json")


class CheckpointCallback(BaseCallback):
    """Save and validate after PPO.train(), at the next rollout start or end."""

    def __init__(self, args, run_dir, normalization, resume=None):
        super().__init__()
        self.args = args
        self.run_dir = Path(run_dir)
        self.normalization = normalization
        self.previous_checkpoint = resume[0] if resume else None
        state = resume[1] if resume else {}
        self.best_mean_pnl = state.get("best_mean_pnl")
        self.best_num_timesteps = state.get("best_num_decision_timesteps")
        self.last_processed = state.get("num_decision_timesteps", 0)
        self.last_checkpoint = None

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        self.after_update(final=False)

    def _on_training_end(self):
        self.after_update(final=True)

    def evaluate(self, final):
        eval_args = argparse.Namespace(**vars(self.args))
        eval_args.n_eval_episodes = self.args.convergence_n_eval_episodes
        eval_args.evaluation_seed = self.args.validation_seed
        row = training.evaluate_ppo(
            "nominal_ppo", self.model, self.normalization,
            training.DomainParameters(self.args.nominal_sigma, self.args.nominal_arrival_rate),
            "convergence_validation_final" if final else "convergence_validation",
            eval_args, self.args.validation_seed,
        )
        row = {
            "num_timesteps": self.model.num_timesteps * self.args.decision_stride,
            "num_decision_timesteps": self.model.num_timesteps,
            "rollouts_completed": self.model.num_timesteps // (self.model.n_steps * self.model.n_envs),
            **row,
        }
        # Reuse the CSV writer/schema, but evaluate after the optimizer update.
        writer = training.ConvergenceEvaluationCallback(
            "nominal_ppo", self.normalization, self.args,
            self.run_dir / "nominal_convergence.csv",
        )
        writer._append_row(row)
        score = row["mean_pnl_per_path"]
        return score if np.isfinite(score) else None

    def save(self, new_best=False):
        steps = int(self.model.num_timesteps)
        checkpoints = self.run_dir / "checkpoints"
        checkpoints.mkdir(exist_ok=True)
        destination = checkpoints / f"step_{steps * self.args.decision_stride:012d}"
        temporary = Path(tempfile.mkdtemp(prefix=".partial-", dir=checkpoints))
        try:
            self.model.save(temporary / "nominal_ppo.zip")
            self.normalization.save(temporary / "nominal_vecnormalize.pkl")
            if self.best_mean_pnl is not None:
                for suffix in ("ppo.zip", "vecnormalize.pkl"):
                    source = (temporary / f"nominal_{suffix}" if new_best else
                              self.previous_checkpoint / f"best_nominal_{suffix}")
                    shutil.copy2(source, temporary / f"best_nominal_{suffix}")
            training.save_json(temporary / "state.json", {
                "checkpoint_version": CHECKPOINT_VERSION,
                "config": vars(self.args),
                "interface": interface(self.args),
                "num_decision_timesteps": steps,
                "num_simulator_timesteps": steps * self.args.decision_stride,
                "optimizer_epochs": self.model._n_updates,
                "best_mean_pnl": self.best_mean_pnl,
                "best_num_decision_timesteps": self.best_num_timesteps,
            })
            # Publish the whole directory first, then move the latest pointer.
            # An interrupted write leaves the preceding complete snapshot usable.
            os.rename(temporary, destination)
            publish_latest(self.run_dir, destination)
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
        self.previous_checkpoint = self.last_checkpoint = destination
        print(f"Saved checkpoint after {steps * self.args.decision_stride:,} simulator transitions: "
              f"{destination}", flush=True)

    def after_update(self, final):
        steps = self.model.num_timesteps
        if steps == self.last_processed and not final:
            return
        rollouts = steps // (self.model.n_steps * self.model.n_envs)
        frequency = self.args.convergence_eval_every_rollouts
        new_best = False
        if frequency and (final or rollouts % frequency == 0):
            score = self.evaluate(final)
            if score is not None and (self.best_mean_pnl is None or score > self.best_mean_pnl):
                self.best_mean_pnl = score
                self.best_num_timesteps = steps
                new_best = True
        if final or new_best or rollouts % self.args.checkpoint_every_rollouts == 0:
            self.save(new_best)
        self.last_processed = steps


def train_with_checkpoints(env, args, run_dir, resume=None):
    if resume:
        model, normalization = load_model(env, args, *resume)
    else:
        model, ppo_env, normalization = training.build_ppo(env, args)
        ppo_env.seed(args.seed + 20_000)
    callback = CheckpointCallback(args, run_dir, normalization, resume)
    try:
        remaining = args.ppo_total_timesteps - model.num_timesteps
        print(f"Completed simulator transitions={model.num_timesteps * args.decision_stride:,}; "
              f"remaining={remaining * args.decision_stride:,}", flush=True)
        if remaining:
            model.learn(total_timesteps=remaining, callback=callback, reset_num_timesteps=False)
        else:
            callback.init_callback(model)
            callback.after_update(final=True)
        # Preserve the existing evaluator's filenames, with a matching model and
        # normalization pair exported from the final immutable snapshot.
        for name in ("nominal_ppo.zip", "nominal_vecnormalize.pkl",
                     "best_nominal_ppo.zip", "best_nominal_vecnormalize.pkl"):
            source = callback.last_checkpoint / name
            if source.exists():
                shutil.copy2(source, run_dir / name)
        normalization.training = False
        return model, normalization
    except BaseException:
        model.get_env().close()
        raise
