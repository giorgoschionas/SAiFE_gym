"""Keep fixed-market PPO comparable to the wider-position market sweeps."""

import csv
from importlib import import_module
import json

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from SAiFE_gym.gym.StableBaselinesAMMEnvironment import StableBaselinesAMMEnvironment
from SAiFE_gym.gym.index_names import PORTFOLIO_VALUE_KEY
from SAiFE_gym.rewards.RewardFunctions import DenseExponentialUtility
from SAiFE_gym.wrappers import CompactDiscreteVecEnv

runner = import_module("experiments.wider-positions-drivers.train_compact_ppo")
training = runner.training


def test_defaults_preserve_the_recorded_market_and_requested_training_setup():
    args = runner.configuration([])
    source = json.loads(runner.SOURCE_CONFIG.read_text())
    for name in (
        "terminal_time", "n_steps", "tau", "tick_stride", "alpha3", "initial_wealth",
        "background_liquidity", "nominal_sigma", "nominal_arrival_rate", "nominal_gas_cost",
        "arrival_alpha2", "kernel_beta", "kernel_window", "liquidity_scale",
        "trade_size_notional", "price_impact_depth_window", "price_impact_min_depth",
        "periodic_rebalance_every", "periodic_width", "normalise_obs",
    ):
        assert getattr(args, name) == source[name], name
    assert args.nominal_sigma == 0.03 and args.background_liquidity == 30000
    assert args.n_steps == 10000 and args.decision_stride == 10
    assert args.ppo_n_steps == 1000 and args.ppo_total_timesteps == 10_000_000
    assert args.action_mode == "compact" and args.inventory_phi == 0
    assert args.train_sigma_range == [0.03, 0.03]
    assert args.train_arrival_rate_range == [300, 300]
    assert args.training_scope == args.evaluation_scope == "nominal_only"


@pytest.mark.parametrize("paths", [1, 3])
def test_net_pnl_reward_matches_the_width_sweep_for_identical_market_paths(paths):
    args = runner.configuration(["--num-trajectories", str(paths)])
    params = training.DomainParameters(args.nominal_sigma, args.nominal_arrival_rate)
    ppo_env = training.make_fixed_env(args, params, seed=123)
    sweep_env = training.make_fixed_env(args, params, seed=123,
                                       reward_function=DenseExponentialUtility(0))
    ppo_env.reset(seed=123)
    sweep_env.reset(seed=123)
    total = np.zeros(paths)
    for step in range(30):
        action = np.tile([-20, 20, -1 if step % 10 == 0 else 1], (paths, 1))
        state, reward, *_ = ppo_env.step(action)
        reference, reference_reward, *_ = sweep_env.step(action)
        np.testing.assert_array_equal(state[PORTFOLIO_VALUE_KEY], reference[PORTFOLIO_VALUE_KEY])
        np.testing.assert_allclose(reward, reference_reward)
        total += reward
    np.testing.assert_allclose(total, state[PORTFOLIO_VALUE_KEY] - args.initial_wealth)
    wrapper = training.make_action_env(StableBaselinesAMMEnvironment(ppo_env), args)
    assert isinstance(wrapper, CompactDiscreteVecEnv) and wrapper.action_space.n == 121
    wrapper.close()
    sweep_env.close()


@pytest.mark.parametrize("options", [
    ["--decision-stride", "0"], ["--decision-stride", "3"],
    ["--background-liquidity", "-1"], ["--num-trajectories", "0"],
])
def test_invalid_configuration_does_not_create_results(tmp_path, options):
    output = tmp_path / "output"
    with pytest.raises(ValueError):
        runner.main(["--output-dir", str(output), *options])
    assert not output.exists()


def test_smoke_trains_only_fixed_policy_and_saved_artifacts_reload(tmp_path, monkeypatch):
    def no_randomization(*args, **kwargs):
        pytest.fail("fixed-market job must not train a domain-randomized policy")
    monkeypatch.setattr(training, "make_domain_randomized_env", no_randomization)
    assert runner.main([
        "--smoke-test", "--output-dir", str(tmp_path),
        "--convergence-eval-every-rollouts", "1",
    ]) == 0
    directory, = tmp_path.iterdir()
    config = json.loads((directory / "config.json").read_text())
    assert config["action_mode"] == "compact" and config["inventory_phi"] == 0
    assert config["nominal_sigma"] == 0.03 and config["background_liquidity"] == 30000
    assert config["decision_stride"] == 10
    assert not (directory / "domain_randomized_ppo.zip").exists()
    assert (directory / "nominal_convergence.csv").is_file()
    with (directory / "evaluation.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert {row["policy"] for row in rows} == {"nominal_ppo", "periodic_rebalance", "cash"}
    for row in rows:
        assert float(row["mean_inventory_penalty_per_path"]) == 0
        assert float(row["mean_running_inventory_objective"]) == pytest.approx(float(row["mean_pnl_per_path"]))
    assert json.loads((directory / "summary.json").read_text())["training_seed"] == 42
    args = runner.configuration(["--smoke-test"])
    params = training.DomainParameters(args.nominal_sigma, args.nominal_arrival_rate)
    env = training.make_fixed_env(args, params, seed=42)
    normalized = VecNormalize.load(directory / "nominal_vecnormalize.pkl", StableBaselinesAMMEnvironment(env))
    normalized.training = False
    wrapped = training.make_action_env(normalized, args)
    model = PPO.load(directory / "nominal_ppo.zip", env=wrapped)
    actions, _ = model.predict(wrapped.reset(), deterministic=True)
    _, rewards, _, _ = wrapped.step(actions)
    assert np.all(np.isfinite(rewards))
    wrapped.close()
