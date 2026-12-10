"""Keep fixed-market PPO comparable to the wider-position market sweeps."""

import csv
from importlib import import_module
import json
import pickle
import shutil

import numpy as np
import pytest
from gymnasium import spaces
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
    assert args.total_timesteps == 100_000_000 and args.checkpoint_every_rollouts == 5
    assert args.train_sigma_range == [0.03, 0.03]
    assert args.train_arrival_rate_range == [300, 300]
    assert args.training_scope == args.evaluation_scope == "nominal_only"


def test_multidiscrete_changes_only_the_action_representation():
    compact = vars(runner.configuration([]))
    structured = vars(runner.configuration(["--action-mode", "structured"]))
    assert structured == compact | {"action_mode": "structured"}


@pytest.mark.parametrize("paths", [1, 3])
def test_net_pnl_reward_matches_the_width_sweep_for_identical_market_paths(paths):
    args = runner.configuration(["--num-trajectories", str(paths),
                                 "--total-timesteps", str(paths * 10_000)])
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
    ["--checkpoint-every-rollouts", "0"], ["--total-timesteps", "1000010"],
    ["--validation-seed", "100042"],
    ["--validation-seed", "-1"],
])
def test_invalid_configuration_does_not_create_results(tmp_path, options):
    output = tmp_path / "output"
    with pytest.raises(ValueError):
        runner.main(["--output-dir", str(output), *options])
    assert not output.exists()


@pytest.mark.parametrize("action_mode", ["compact", "structured"])
def test_smoke_trains_only_fixed_policy_and_saved_artifacts_reload(tmp_path, monkeypatch, action_mode):
    def no_randomization(*args, **kwargs):
        pytest.fail("fixed-market job must not train a domain-randomized policy")
    monkeypatch.setattr(training, "make_domain_randomized_env", no_randomization)
    assert runner.main([
        "--smoke-test", "--output-dir", str(tmp_path),
        "--convergence-eval-every-rollouts", "1", "--action-mode", action_mode,
    ]) == 0
    directory, = tmp_path.iterdir()
    config = json.loads((directory / "config.json").read_text())
    assert config["action_mode"] == action_mode and config["inventory_phi"] == 0
    assert config["nominal_sigma"] == 0.03 and config["background_liquidity"] == 30000
    assert config["decision_stride"] == 10
    assert not (directory / "domain_randomized_ppo.zip").exists()
    assert (directory / "nominal_convergence.csv").is_file()
    with (directory / "evaluation.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert {row["policy"] for row in rows} == {
        "nominal_ppo", "best_nominal_ppo", "periodic_rebalance", "cash",
    }
    for row in rows:
        assert float(row["mean_inventory_penalty_per_path"]) == 0
        assert float(row["mean_running_inventory_objective"]) == pytest.approx(float(row["mean_pnl_per_path"]))
    assert json.loads((directory / "summary.json").read_text())["training_seed"] == 42
    args = runner.configuration(["--smoke-test", "--action-mode", action_mode])
    params = training.DomainParameters(args.nominal_sigma, args.nominal_arrival_rate)
    env = training.make_fixed_env(args, params, seed=42)
    normalized = VecNormalize.load(directory / "nominal_vecnormalize.pkl", StableBaselinesAMMEnvironment(env))
    normalized.training = False
    wrapped = training.make_action_env(normalized, args)
    model = PPO.load(directory / "nominal_ppo.zip", env=wrapped)
    expected_space = spaces.Discrete(121) if action_mode == "compact" else spaces.MultiDiscrete([21, 10, 2])
    assert model.action_space == expected_space
    actions, _ = model.predict(wrapped.reset(), deterministic=True)
    assert actions.shape == ((2,) if action_mode == "compact" else (2, 3))
    _, rewards, _, _ = wrapped.step(actions)
    assert np.all(np.isfinite(rewards))
    wrapped.close()


def tiny_run(output, *options):
    return runner.main([
        "--output-dir", str(output), "--num-trajectories", "2", "--n-steps", "20",
        "--total-timesteps", "80", "--n-eval-episodes", "1",
        "--convergence-eval-every-rollouts", "1", *options,
    ])


@pytest.mark.parametrize("action_mode", ["compact", "structured"])
def test_resume_restores_optimizer_normalization_and_only_trains_remaining_budget(tmp_path, monkeypatch, action_mode):
    assert tiny_run(tmp_path / "first", "--action-mode", action_mode) == 0
    first, = (tmp_path / "first").iterdir()
    checkpoint, state = runner.checkpoints.read_checkpoint(first)
    original = PPO.load(checkpoint / "nominal_ppo.zip", device="cpu")
    config = json.loads((first / "config.json").read_text())
    with (first / "nominal_convergence.csv").open() as stream:
        validation = list(csv.DictReader(stream))
    assert {int(row["evaluation_seed"]) for row in validation} == {
        config["validation_seed"],
    }
    assert original.num_timesteps == 8 and original._n_updates == 20
    assert original.action_space == (spaces.Discrete(121) if action_mode == "compact"
                                     else spaces.MultiDiscrete([21, 10, 2]))
    with (checkpoint / "nominal_vecnormalize.pkl").open("rb") as stream:
        saved_count = pickle.load(stream).obs_rms.count
    calls = []
    original_learn = PPO.learn

    def learn(model, total_timesteps, **kwargs):
        calls.append(total_timesteps)
        assert total_timesteps == 8 and kwargs["reset_num_timesteps"] is False
        assert model.num_timesteps == original.num_timesteps
        assert model._n_updates == original._n_updates
        normalization = kwargs["callback"].normalization
        assert model.get_env()._wrapped._wrapped is normalization
        assert normalization.training
        assert normalization.obs_rms.count == saved_count
        for name, parameter in model.policy.state_dict().items():
            np.testing.assert_array_equal(parameter.cpu(), original.policy.state_dict()[name].cpu())
        for key, value in model.policy.optimizer.state_dict()["state"].items():
            for name, item in value.items():
                np.testing.assert_array_equal(item.cpu(),
                    original.policy.optimizer.state_dict()["state"][key][name].cpu())
        return original_learn(model, total_timesteps, **kwargs)

    monkeypatch.setattr(PPO, "learn", learn)
    assert runner.main([
        "--resume-from", str(first), "--output-dir", str(tmp_path / "second"),
        "--total-timesteps", "160",
    ]) == 0
    second, = (tmp_path / "second").iterdir()
    resumed = PPO.load(second / "nominal_ppo.zip", device="cpu")
    assert resumed.action_space == original.action_space
    assert json.loads((second / "config.json").read_text())["action_mode"] == action_mode
    assert calls == [8]
    assert resumed.num_timesteps == 16 and resumed._n_updates == 40
    assert runner.checkpoints.read_checkpoint(second)[1]["num_simulator_timesteps"] == 160
    assert json.loads((second / "resume.json").read_text())["completed_simulator_timesteps"] == 80
    assert runner.checkpoints.read_checkpoint(first)[1] == state


def test_interrupted_checkpoint_keeps_previous_completed_update_and_can_resume(tmp_path, monkeypatch):
    original_save = VecNormalize.save
    saved = 0

    def fail_second_save(normalization, path):
        nonlocal saved
        saved += 1
        if saved == 2:
            raise OSError("simulated interruption while writing checkpoint")
        return original_save(normalization, path)

    monkeypatch.setattr(VecNormalize, "save", fail_second_save)
    with pytest.raises(OSError, match="simulated interruption"):
        tiny_run(tmp_path / "first", "--total-timesteps", "240",
                 "--convergence-eval-every-rollouts", "0")
    first, = (tmp_path / "first").iterdir()
    checkpoint, state = runner.checkpoints.read_checkpoint(first)
    assert state["num_simulator_timesteps"] == 200  # five full updates
    assert state["optimizer_epochs"] == 50
    assert PPO.load(checkpoint / "nominal_ppo.zip")._n_updates == 50
    assert not list((first / "checkpoints").glob(".partial-*"))
    assert not (first / "nominal_ppo.zip").exists()
    monkeypatch.setattr(VecNormalize, "save", original_save)
    assert runner.main(["--resume-from", str(first), "--output-dir", str(tmp_path / "recovered")]) == 0
    recovered, = (tmp_path / "recovered").iterdir()
    assert runner.checkpoints.read_checkpoint(recovered)[1]["num_simulator_timesteps"] == 240
    assert PPO.load(recovered / "nominal_ppo.zip")._n_updates == 60


@pytest.mark.parametrize("action_mode", ["compact", "structured"])
def test_resume_rejects_changed_experiment_and_lower_target_and_skips_finished_training(tmp_path, monkeypatch, action_mode):
    tiny_run(tmp_path / "first", "--convergence-eval-every-rollouts", "0", "--action-mode", action_mode)
    first, = (tmp_path / "first").iterdir()
    other_mode = "structured" if action_mode == "compact" else "compact"
    for override in (["--nominal-sigma", "0.04"], ["--decision-stride", "5"],
                     ["--seed", "43"], ["--tau", "60"],
                     ["--action-mode", other_mode],
                     ["--total-timesteps", "40"]):
        with pytest.raises(ValueError, match="differs|below"):
            runner.main(["--resume-from", str(first), "--output-dir", str(tmp_path / "invalid"), *override])
    assert not (tmp_path / "invalid").exists()

    def unexpected_learn(*args, **kwargs):
        pytest.fail("already completed target must not train again")
    monkeypatch.setattr(PPO, "learn", unexpected_learn)
    assert runner.main(["--resume-from", str(first), "--output-dir", str(tmp_path / "finished")]) == 0
    finished, = (tmp_path / "finished").iterdir()
    assert PPO.load(finished / "nominal_ppo.zip").num_timesteps == 8


def test_best_policy_is_preserved_with_matching_normalization_across_resume(tmp_path, monkeypatch):
    original_evaluate = training.evaluate_ppo
    scores = iter([10.0, 5.0, 2.0])

    def controlled_validation(*args, **kwargs):
        row = original_evaluate(*args, **kwargs)
        if str(args[4]).startswith("convergence_validation"):
            row["mean_pnl_per_path"] = next(scores)
        return row
    monkeypatch.setattr(training, "evaluate_ppo", controlled_validation)
    tiny_run(tmp_path / "first")
    first, = (tmp_path / "first").iterdir()
    checkpoint, state = runner.checkpoints.read_checkpoint(first)
    assert state["best_mean_pnl"] == 10.0 and state["best_num_decision_timesteps"] == 4
    assert PPO.load(first / "best_nominal_ppo.zip")._n_updates == 10
    assert PPO.load(first / "nominal_ppo.zip")._n_updates == 20
    assert runner.main(["--resume-from", str(checkpoint), "--output-dir", str(tmp_path / "next"),
                        "--total-timesteps", "120"]) == 0
    following, = (tmp_path / "next").iterdir()
    for name in ("best_nominal_ppo.zip", "best_nominal_vecnormalize.pkl"):
        assert (following / name).read_bytes() == (first / name).read_bytes()
    assert runner.checkpoints.read_checkpoint(following)[1]["best_mean_pnl"] == 10.0


def test_resume_rejects_incomplete_snapshot_or_changed_observation_interface(tmp_path):
    tiny_run(tmp_path / "first", "--convergence-eval-every-rollouts", "0")
    first, = (tmp_path / "first").iterdir()
    checkpoint, state = runner.checkpoints.read_checkpoint(first / "latest.json")
    broken = tmp_path / "broken"
    shutil.copytree(checkpoint, broken)
    (broken / "nominal_vecnormalize.pkl").unlink()
    with pytest.raises(ValueError, match="Incomplete checkpoint"):
        runner.configuration(["--resume-from", str(broken)])
    shutil.copy2(checkpoint / "nominal_vecnormalize.pkl", broken)
    state["interface"]["observation_keys"].reverse()
    (broken / "state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="interface differs"):
        runner.configuration(["--resume-from", str(broken)])


def test_structured_checkpoint_records_and_validates_ordered_action_heads(tmp_path):
    tiny_run(tmp_path / "first", "--action-mode", "structured", "--convergence-eval-every-rollouts", "0")
    first, = (tmp_path / "first").iterdir()
    checkpoint, state = runner.checkpoints.read_checkpoint(first)
    interface = state["interface"]
    assert interface["action_heads"] == ["center", "half_width", "hold"]
    assert interface["nvec"] == [21, 10, 2]
    assert interface["center_offsets"] == list(range(-50, 51, 5))
    assert interface["half_widths"] == list(range(5, 51, 5))
    assert interface["hold_flags"] == [-1.0, 1.0]
    interface["center_offsets"].reverse()
    (checkpoint / "state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="interface differs"):
        runner.configuration(["--resume-from", str(first)])
