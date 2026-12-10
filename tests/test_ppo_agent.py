"""Native get_action inference must reproduce the saved PPO evaluation pipeline."""

from copy import deepcopy
import json
import shutil

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from SAiFE_gym.agents.PPOAgent import PPOAgent
from SAiFE_gym.gym.StableBaselinesAMMEnvironment import (
    DEFAULT_OBS_KEYS, StableBaselinesAMMEnvironment,
)
from SAiFE_gym.gym.index_names import TIME_KEY, PORTFOLIO_VALUE_KEY
from SAiFE_gym.wrappers import build_compact_action_table
from experiments.domain_randomization_rl import train_domain_randomization_lp_agent as training


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "NUM_TICKS", 1024)
    args = training.parse_args([
        "--n-steps", "40", "--decision-stride", "10", "--num-trajectories", "2",
        "--action-mode", "compact", "--total-timesteps", "80", "--inventory-phi", "0",
    ])
    training.validate_and_derive_decision_timing(args)
    params = training.DomainParameters(args.nominal_sigma, args.nominal_arrival_rate)
    model, vec, normalization = training.build_ppo(training.make_fixed_env(args, params, seed=123), args)
    model.learn(total_timesteps=args.ppo_total_timesteps)
    # Make decoding observable, including the difference between final and best.
    # Reference comparisons still run genuine SB3 preprocessing and prediction.
    with training.torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()
        model.policy.action_net.bias[86] = 10
    model.save(tmp_path / "nominal_ppo.zip")
    normalization.save(tmp_path / "nominal_vecnormalize.pkl")
    with training.torch.no_grad():
        model.policy.action_net.bias.zero_()
        model.policy.action_net.bias[20] = 10
    normalization.obs_rms.mean += 0.25
    model.save(tmp_path / "best_nominal_ppo.zip")
    normalization.save(tmp_path / "best_nominal_vecnormalize.pkl")
    training.save_json(tmp_path / "config.json", vars(args))
    vec.close()

    def make_env(paths=2, **changes):
        config = vars(args) | {"num_trajectories": paths} | changes
        return training.make_fixed_env(training.argparse.Namespace(**config), params, seed=456)

    return tmp_path, args, make_env


@pytest.mark.parametrize("paths", [1, 3])
@pytest.mark.parametrize("policy", ["final", "best"])
def test_raw_actions_and_wealth_match_reference_across_resets(artifacts, paths, policy):
    directory, args, make_env = artifacts
    env, reference_env = make_env(paths), make_env(paths)
    state, _ = env.reset(seed=77)
    before = deepcopy(state)
    rng_before = deepcopy(env.model_dynamics.rng.bit_generator.state)
    agent = PPOAgent(env, directory, policy=policy)
    assert env.model_dynamics.rng.bit_generator.state == rng_before
    for key in state:
        np.testing.assert_array_equal(state[key], before[key])
    prefix = "nominal" if policy == "final" else "best_nominal"
    sb3 = StableBaselinesAMMEnvironment(reference_env)
    normalization = VecNormalize.load(directory / f"{prefix}_vecnormalize.pkl", sb3)
    normalization.training = False
    model = PPO.load(directory / f"{prefix}_ppo.zip", device="cpu")
    table = build_compact_action_table(args.tau, args.tick_stride)
    stats_before = deepcopy(vars(agent.normalization.obs_rms))
    for seed in (77, 78):
        state, _ = env.reset(seed=seed)
        reference, _ = reference_env.reset(seed=seed)
        for step in range(args.n_steps):
            expected = np.tile(table[0], (paths, 1))
            if step % args.decision_stride == 0:
                ids, _ = model.predict(normalization.normalize_obs(sb3._flatten_obs(reference)), deterministic=True)
                expected = table[ids]
            action = agent.get_action(state)
            np.testing.assert_array_equal(action, expected)
            np.testing.assert_array_equal(agent.get_action(state), action)
            assert action.shape == (paths, 3) and action.dtype == np.float32
            state, reward, *_ = env.step(action)
            reference, reference_reward, *_ = reference_env.step(expected)
            np.testing.assert_array_equal(reward, reference_reward)
            np.testing.assert_array_equal(state[PORTFOLIO_VALUE_KEY], reference[PORTFOLIO_VALUE_KEY])
    assert agent.normalization.training is False
    assert agent.normalization.norm_reward is False
    for key, value in stats_before.items():
        np.testing.assert_array_equal(vars(agent.normalization.obs_rms)[key], value)


def test_only_due_paths_are_normalized_and_predicted_without_mutating_state(artifacts, monkeypatch):
    directory, _, make_env = artifacts
    env = make_env(3)
    state, _ = env.reset()
    agent = PPOAgent(env, directory, policy="final")
    state[TIME_KEY] = np.array([0, 1, 10], dtype=float) * env.step_size
    before = deepcopy(state)
    expected_obs = agent.normalization.normalize_obs(agent._observation_adapter._flatten_obs(state)[[0, 2]])
    calls = []

    def predict(obs, deterministic):
        calls.append(obs.copy())
        assert deterministic
        return np.array([86, 0]), None
    monkeypatch.setattr(agent.model, "predict", predict)
    actions = agent.get_action(state)
    np.testing.assert_array_equal(actions, agent.action_table[[86, 0, 0]])
    np.testing.assert_array_equal(calls[0], expected_obs)
    assert calls[0].dtype == np.float32 and calls[0].shape == (2, 8)
    for key in state:
        np.testing.assert_array_equal(state[key], before[key])
    actions[:] = 999
    np.testing.assert_array_equal(agent.get_action(state), agent.action_table[[86, 0, 0]])
    state[TIME_KEY][:] = env.step_size
    agent.get_action(state)
    assert len(calls) == 2  # the all-HOLD call performs no inference


@pytest.mark.parametrize("changes", [{"n_steps": 80}, {"terminal_time": 2}, {"tau": 55}])
def test_incompatible_environment_is_rejected(artifacts, changes):
    directory, _, make_env = artifacts
    with pytest.raises(ValueError, match="tau|timing"):
        PPOAgent(make_env(**changes), directory)


def test_checkpoint_and_latest_pointer_validate_action_semantics(artifacts):
    directory, args, make_env = artifacts
    snapshot = directory / "checkpoints" / "step_000000000080"
    snapshot.mkdir(parents=True)
    for source in directory.iterdir():
        if source.suffix in (".zip", ".pkl"):
            shutil.copy2(source, snapshot / source.name)
    metadata = {"checkpoint_version": 1, "config": vars(args), "interface": {
        "observation_keys": DEFAULT_OBS_KEYS,
        "action_table": build_compact_action_table(args.tau, args.tick_stride).tolist(),
    }}
    training.save_json(snapshot / "state.json", metadata)
    training.save_json(directory / "latest.json", {"checkpoint": str(snapshot.relative_to(directory))})
    for path in (directory, directory / "latest.json", snapshot):
        agent = PPOAgent(make_env(), path)
        assert agent.source_dir == snapshot
    metadata["interface"]["action_table"][1:3] = metadata["interface"]["action_table"][1:3][::-1]
    training.save_json(snapshot / "state.json", metadata)
    with pytest.raises(ValueError, match="interface"):
        PPOAgent(make_env(), directory)


def test_missing_statistics_and_legacy_action_mode_fail_clearly(artifacts):
    directory, args, make_env = artifacts
    (directory / "best_nominal_vecnormalize.pkl").unlink()
    with pytest.raises(FileNotFoundError, match="normalization"):
        PPOAgent(make_env(), directory)
    config = vars(args) | {"action_mode": "structured"}
    (directory / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="compact-action"):
        PPOAgent(make_env(), directory, policy="final")
