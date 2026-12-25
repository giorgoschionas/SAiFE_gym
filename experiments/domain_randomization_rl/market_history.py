"""Causal, trajectory-local market observations for the paired LP experiment."""

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import VecEnvWrapper

from SAiFE_gym.gym.index_names import ASSET_PRICE_KEY, POOL_SQRT_PRICE_KEY


HISTORY_FEATURES = ("realized_volatility_deviation", "quiet_side_flow_deviation")


class MarketHistory:
    """Track the observed market tape between decisions, including forced holds.

    Both agents use the same fixed units and nominal reference. Neither the
    sampled parameters nor the arrival model's latent intensities are observed.
    Raw state, rewards and RNG consumption are unchanged.
    """

    def __init__(self, env, nominal_sigma: float, nominal_arrival_rate: float):
        self.env = env
        self.nominal_sigma = nominal_sigma
        self.nominal_flow = -np.expm1(-nominal_arrival_rate * env.step_size) / env.step_size
        self.terminal_features = None

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _remember_market(self, state):
        self._price = state[ASSET_PRICE_KEY].copy()
        self._sell_side = self._price >= state[POOL_SQRT_PRICE_KEY] ** 2

    def reset(self, seed=None, options=None):
        state, info = self.env.reset(seed=seed, options=options)
        self._remember_market(state)
        self._squared_returns = np.zeros(self.num_trajectories)
        self._arrivals = np.zeros(self.num_trajectories, dtype=np.int64)
        self._steps = 0
        return state, info

    def step(self, action):
        state, rewards, terminated, truncated, info = self.env.step(action)
        self._squared_returns += np.square(state[ASSET_PRICE_KEY] / self._price - 1.0)
        arrivals = self.model_dynamics.last_arrivals
        # The pre-step price gap determines which side gets no arbitrage boost.
        self._arrivals += np.where(self._sell_side, arrivals[:, 0], arrivals[:, 1])
        self._steps += 1
        self._remember_market(state)
        if (terminated | truncated).all():
            self.terminal_features = self.features()
        return state, rewards, terminated, truncated, info

    def features(self) -> np.ndarray:
        """Return centered volatility in percentage points and flow in hundreds."""
        if not self._steps:
            return np.zeros((self.num_trajectories, len(HISTORY_FEATURES)), dtype=np.float32)
        elapsed = self._steps * self.step_size
        volatility = np.sqrt(self._squared_returns / elapsed)
        flow = self._arrivals / elapsed
        return np.column_stack((
            (volatility - self.nominal_sigma) * 100,
            (flow - self.nominal_flow) / 100,
        )).astype(np.float32)

    def append_to(self, observations: np.ndarray, *, neutral=False) -> np.ndarray:
        history = self.features()
        if neutral:
            history.fill(0)
        return np.concatenate((observations, history), axis=1)


class MarketHistoryVecEnv(VecEnvWrapper):
    """Append history *after* normalizing the usual eight SB3 features.

    A nominal-only running variance could make ordinary changes in volatility
    look like extreme outliers. Fixed scales avoid this asymmetry and keep
    VecNormalize files compatible with the underlying snapshot adapter.
    """

    def __init__(self, venv, history: MarketHistory):
        self.history = history
        size = venv.observation_space.shape[0] + len(HISTORY_FEATURES)
        space = gym.spaces.Box(-np.inf, np.inf, (size,), dtype=np.float32)
        super().__init__(venv, observation_space=space)

    def reset(self):
        return self.history.append_to(self.venv.reset())

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        if dones.all() and "terminal_observation" in infos[0]:
            # The SB3 adapter already reset the shared simulator. Only its
            # per-environment info dictionaries refer to the previous episode.
            terminal = np.stack([info["terminal_observation"] for info in infos])
            terminal = np.concatenate((terminal, self.history.terminal_features), axis=1)
            for info, row in zip(infos, terminal):
                info["terminal_observation"] = row
        return self.history.append_to(obs), rewards, dones, infos
