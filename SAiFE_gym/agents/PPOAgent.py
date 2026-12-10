"""Use a saved compact PPO policy through the native LP Agent interface."""

import json
from pathlib import Path

from gymnasium import spaces
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from SAiFE_gym.agents.Agent import Agent
from SAiFE_gym.gym.AMMEnvironment import AMMEnvironment
from SAiFE_gym.gym.StableBaselinesAMMEnvironment import (
    DEFAULT_OBS_KEYS,
    StableBaselinesAMMEnvironment,
)
from SAiFE_gym.gym.index_names import TIME_KEY
from SAiFE_gym.wrappers import build_compact_action_table


class PPOAgent(Agent):
    """Inference adapter for compact LP checkpoints, with frozen normalization.

    ``get_action(state)`` accepts the raw batched simulator Dict and returns
    float32 actions of shape ``(num_trajectories, 3)``. Call it every simulator
    step: between the saved decision opportunities it returns HOLD. Timing is
    derived from state, so calls are stateless and env.reset() needs no agent
    reset. Deterministic inference matches the experiment's evaluation policy.

    ``run_dir`` accepts a completed run, a checkpoint directory, or latest.json.
    A run with latest.json loads its latest complete snapshot. ``policy='best'``
    selects that snapshot's best validation policy and its matching statistics;
    ``policy='final'`` selects the snapshot's current policy. Legacy run folders
    with config.json and the paired model/statistics files also work.

    This runs the trained neural network; it does not fit an approximate rule.
    Only compact actions and the current default eight observation features are
    supported. Trajectory count may differ from training. The simulator's tau,
    episode length and time resolution must match the saved configuration.
    """

    def __init__(
        self,
        env: AMMEnvironment,
        run_dir: str | Path,
        *,
        policy: str = "best",
        deterministic: bool = True,
        device: str = "cpu",
    ):
        if policy not in ("best", "final"):
            raise ValueError("policy must be 'best' or 'final'")
        directory = Path(run_dir)
        if directory.is_dir() and (directory / "latest.json").is_file():
            directory = directory / "latest.json"
        if directory.is_file() and directory.name == "latest.json":
            pointer = json.loads(directory.read_text())
            directory = directory.parent / pointer["checkpoint"]
        metadata = None
        if (directory / "state.json").is_file():
            metadata = json.loads((directory / "state.json").read_text())
            if metadata.get("checkpoint_version") != 1:
                raise ValueError("Unsupported PPO checkpoint version")
            config = metadata["config"]
        else:
            config = json.loads((directory / "config.json").read_text())
        if config.get("action_mode") != "compact":
            raise ValueError("PPOAgent requires a compact-action LP policy")
        if env.model_dynamics.tau != config["tau"]:
            raise ValueError("Environment tau differs from the saved policy")
        if (env.n_steps != config["n_steps"] or not np.isclose(
                env.terminal_time, config["terminal_time"], rtol=1e-12, atol=0)):
            raise ValueError("Environment n_steps/terminal_time must match the saved decision timing")
        stride = config["decision_stride"]
        if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
            raise ValueError("Saved decision_stride must be a positive integer")
        self.action_table = build_compact_action_table(config["tau"], config["tick_stride"])
        if metadata is not None and metadata["interface"] != {
            "observation_keys": DEFAULT_OBS_KEYS,
            "action_table": self.action_table.tolist(),
        }:
            raise ValueError("Saved action/observation interface differs from this code")

        self.num_trajectories = env.num_trajectories
        self.step_size = env.step_size
        self.decision_stride = stride
        self.deterministic = deterministic
        self.config = config
        self.source_dir = directory
        self._observation_adapter = StableBaselinesAMMEnvironment(env)
        prefix = "best_nominal" if policy == "best" else "nominal"
        model_path = directory / f"{prefix}_ppo.zip"
        normalization_path = directory / f"{prefix}_vecnormalize.pkl"
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing {policy} PPO model: {model_path}")
        if config["normalise_obs"] and not normalization_path.is_file():
            raise FileNotFoundError(f"Missing matching normalization: {normalization_path}")
        # Loading without env avoids PPO seeding/resetting the caller's simulator.
        self.model = PPO.load(model_path, device=device)
        if self.model.action_space != spaces.Discrete(len(self.action_table)):
            raise ValueError("Saved policy action space does not match the compact action table")
        if self.model.observation_space != self._observation_adapter.observation_space:
            raise ValueError("Saved policy observation space does not match the current features")
        self.normalization = None
        if config["normalise_obs"]:
            self.normalization = VecNormalize.load(normalization_path, self._observation_adapter)
            self.normalization.training = False
            self.normalization.norm_reward = False
            if not self.normalization.norm_obs:
                raise ValueError("Saved normalization does not normalize observations")

    def get_action(self, state: dict) -> np.ndarray:
        """Return raw LP actions without stepping/resetting the environment.

        Off-cadence steps and PPO's discrete HOLD both return ``[0, 1, 1]``.
        Rebalances return ``[lower_offset, upper_offset, -1]`` relative to the
        current pool tick. The output remains batched even for one trajectory.
        """
        times = np.asarray(state[TIME_KEY])
        if times.shape != (self.num_trajectories,):
            raise ValueError(f"Expected time shape ({self.num_trajectories},), got {times.shape}")
        if not np.all(np.isfinite(times)) or np.any(times < 0):
            raise ValueError("State times must be finite and nonnegative")
        step_indices = np.rint(times / self.step_size).astype(np.int64)
        decide = step_indices % self.decision_stride == 0
        actions = np.tile(self.action_table[0], (self.num_trajectories, 1))
        if np.any(decide):
            observations = self._observation_adapter._flatten_obs(state)[decide]
            if self.normalization is not None:
                observations = self.normalization.normalize_obs(observations)
            action_ids, _ = self.model.predict(observations, deterministic=self.deterministic)
            actions[decide] = self.action_table[action_ids]
        return actions
