"""Probe the LP decision interface with fixed policies, without calling learn."""

from argparse import Namespace
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from experiments.domain_randomization_rl import evaluate_domain_randomization_lp_agents as evaluation
from experiments.domain_randomization_rl import aggregate_domain_randomized_seed_sweep as aggregation
from experiments.domain_randomization_rl import check_market_response as check
from experiments.domain_randomization_rl import train_domain_randomization_lp_agent as training
from experiments.domain_randomization_rl.market_history import MarketHistory
from experiments.domain_randomization_rl.policy_behavior_diagnostics import action_disagreements
from SAiFE_gym.gym.domain_randomization import UniformDomainRandomizationConfig
from SAiFE_gym.gym.index_names import ASSET_PRICE_KEY, POOL_SQRT_PRICE_KEY


def settings(n=3, *extra):
    args = training.parse_args([
        "--num-trajectories", str(n), "--n-steps", "8", "--decision-stride", "2",
        "--n-eval-episodes", "2", "--periodic-rebalance-every", "2",
        "--observation-mode", "market_history", "--seed-protocol", "paired",
        *extra,
    ])
    training.validate_and_derive_decision_timing(args)
    training.validate_evaluation_configuration(args)
    return args


@pytest.mark.parametrize("n", [1, 4])
def test_history_uses_pre_step_side_and_all_past_returns_only(n):
    args = settings(n)
    env = training.make_fixed_env(args, training.DomainParameters(.023, 320), 20)
    history = MarketHistory(env, args.nominal_sigma, args.nominal_arrival_rate)
    state, _ = history.reset()
    np.testing.assert_array_equal(history.features(), np.zeros((n, 2)))
    arrivals = np.zeros(n)
    variance = np.zeros(n)
    for step in range(1, args.n_steps + 1):
        old_price = state[ASSET_PRICE_KEY].copy()
        sell = old_price >= state[POOL_SQRT_PRICE_KEY] ** 2
        state, *_ = history.step(np.tile(training.FORCED_HOLD_ACTION, (n, 1)))
        arrivals += env.model_dynamics.last_arrivals[np.arange(n), (~sell).astype(int)]
        variance += (state[ASSET_PRICE_KEY] / old_price - 1) ** 2
        dt = env.step_size
        expected = np.column_stack((
            100 * (np.sqrt(variance / (step * dt)) - .03),
            (arrivals / step - (1 - np.exp(-300 * dt))) / (100 * dt),
        ))
        np.testing.assert_allclose(history.features(), expected, atol=1e-6)
    history.reset()
    np.testing.assert_array_equal(history.features(), 0)


def test_flow_uses_side_without_arbitrage_boost_and_not_the_next_gap():
    state = {ASSET_PRICE_KEY: np.array([101., 99.]), POOL_SQRT_PRICE_KEY: np.array([10., 10.])}
    following = {**state, ASSET_PRICE_KEY: np.array([99., 101.])}
    arrivals = np.array([[1, 0], [1, 0]], dtype=bool)
    env = Namespace(num_trajectories=2, step_size=.001, model_dynamics=Namespace(last_arrivals=arrivals))
    env.reset = lambda **kwargs: (state, {})
    env.step = lambda action: (following, None, np.zeros(2, bool), np.zeros(2, bool), {})
    history = MarketHistory(env, .03, 300)
    history.reset()
    history.step(None)
    np.testing.assert_allclose(history.features()[:, 1], 10 * (np.array([1., 0.]) + np.expm1(-.3)))


@pytest.mark.parametrize("n", [1, 3])
@pytest.mark.parametrize("normalized", [False, True])
def test_history_preserves_snapshot_rewards_seeds_and_same_step_autoreset(n, normalized):
    args = settings(n)
    args.normalise_obs = normalized
    snapshot = Namespace(**{**vars(args), "observation_mode": "snapshot"})
    raw = training.make_domain_randomized_env(args)
    other = training.make_domain_randomized_env(snapshot)
    env, normalizer = training.build_policy_env(raw, args)
    reference, _ = training.build_policy_env(other, snapshot)
    assert (normalizer is not None) == normalized
    assert env.observation_space.shape == (10,)
    np.testing.assert_array_equal(env.action_space.nvec, reference.action_space.nvec)
    obs = env.reset()
    np.testing.assert_array_equal(obs[:, :8], reference.reset())
    np.testing.assert_array_equal(obs[:, 8:], 0)
    for step in range(2 * args.max_agent_decisions_per_episode):
        action = np.tile([10, 4, step % 2], (n, 1))
        obs, rewards, dones, infos = env.step(action)
        other_obs, other_rewards, other_dones, other_infos = reference.step(action)
        np.testing.assert_array_equal(obs[:, :8], other_obs)
        np.testing.assert_array_equal(rewards, other_rewards)
        np.testing.assert_array_equal(dones, other_dones)
        np.testing.assert_array_equal(raw.state[ASSET_PRICE_KEY], other.state[ASSET_PRICE_KEY])
        if dones.all():
            np.testing.assert_array_equal(obs[:, 8:], 0)
            terminal = np.stack([info["terminal_observation"] for info in infos])
            np.testing.assert_array_equal(
                terminal[:, :8], [info["terminal_observation"] for info in other_infos],
            )
            assert terminal.shape == (n, 10) and np.any(terminal[:, 8:])
        else:
            assert np.any(obs[:, 8:])


def test_action_disagreement_ignores_unused_hold_offsets():
    first = np.array([[0, 1, 1], [0, 1, 1], [0, 1, -1], [0, 1, -1]])
    second = np.array([[-2, 2, 1], [0, 1, -1], [-1, 1, -1], [0, 1, -1]])
    np.testing.assert_array_equal(action_disagreements(first, second), [False, True, True, False])


class FixedDecision:
    def __init__(self, use_history=False):
        self.use_history = use_history
        self.inputs = []

    def predict(self, obs, deterministic):
        assert deterministic
        self.inputs.append(obs.copy())
        actions = np.tile([10, 4, 0], (len(obs), 1))
        if self.use_history:
            actions[:, 2] = obs[:, -2] != 0
        return actions, None


def test_ppo_evaluation_uses_the_decision_interface_and_noninvasive_probes():
    args = settings()
    args.n_eval_episodes = 1
    params = training.DomainParameters(.05, 260)
    model, peer = FixedDecision(True), FixedDecision()
    seed = 100123
    env, normalizer = training.build_policy_env(training.make_fixed_env(args, params, seed), args)
    normalizer.training = False
    obs = env.reset()
    expected = []
    for decision in range(args.max_agent_decisions_per_episode):
        expected.append(obs)
        obs, *_ = env.step(np.tile([10, 4, int(decision > 0)], (args.num_trajectories, 1)))
    row = training.evaluate_ppo(
        "domain_randomized_ppo", model, normalizer, params, "in_distribution", args,
        seed, peer=(peer, normalizer),
    )
    np.testing.assert_array_equal(expected, peer.inputs)
    assert row["same_state_action_disagreement_fraction"] == .75
    assert row["same_state_hold_disagreement_fraction"] == .75
    assert row["history_action_change_fraction"] == 1
    baseline = training.evaluate_ppo(
        "domain_randomized_ppo", FixedDecision(True), normalizer, params, "in_distribution", args, seed,
    )
    assert baseline["mean_running_inventory_objective"] == row["mean_running_inventory_objective"]

    # Executing the neutral alternative should reproduce the always-recenter
    # control, including its fees, penalties and subsequent observations.
    neutral_model = FixedDecision(True)
    neutral = training.evaluate_ppo(
        "domain_randomized_ppo", neutral_model, normalizer, params, "in_distribution", args, seed,
        neutral_history=True,
    )
    control = training.evaluate_ppo(
        "nominal_ppo", FixedDecision(), normalizer, params, "in_distribution", args, seed,
    )
    np.testing.assert_array_equal(np.stack(neutral_model.inputs)[:, :, -2:], 0)
    assert neutral["history_action_change_fraction"] == ""
    assert neutral["agent_hold_decision_fraction"] == 0
    assert row["agent_hold_decision_fraction"] == .75
    for key in (evaluation.REWARD, *training.BEHAVIOR_DIAGNOSTIC_COLUMNS):
        assert neutral[key] == control[key]


def test_abbreviated_profile_cannot_mislabel_original_defaults():
    with pytest.raises(SystemExit):
        training.parse_args(["--prof", "transfer"])


def test_paired_seed_protocol_separates_component_streams_and_matches_markets():
    args = settings()
    seed = training.training_market_seed(args, randomized=True)
    assert seed == training.training_market_seed(args, randomized=False)
    other = settings(3, "--seed", str(args.seed + 1))
    assert training.training_market_seed(other, randomized=True) > seed + 5
    domains = training.make_domain_randomized_env(args)
    assert domains.domain_seed_ == seed + 5
    vec, _ = training.build_policy_env(domains, args)
    vec.seed(args.seed)
    vec.seed(seed)
    vec.reset()
    assert domains.domain_seed_ == seed + 5
    assert domains.model_dynamics.midprice_model.seed_ == seed
    validation = training.validation_seed(args)
    grid = training.evaluation_regimes(args)
    starts = [training.evaluation_regime_seed(args, index) for index in range(len(grid))]
    assert all(b - a >= 10000 for a, b in zip(starts, starts[1:] + [validation]))
    assert validation < seed


def test_transfer_starts_both_untrained_policies_identically_before_domains_diverge():
    args = settings(4, "--profile", "transfer")
    seed = training.training_market_seed(args, randomized=False)
    fixed = training.make_fixed_env(
        args, training.DomainParameters(args.nominal_sigma, args.nominal_arrival_rate), seed,
    )
    randomized = training.make_domain_randomized_env(args)
    first, env_a, _ = training.build_ppo(randomized, args)
    second, env_b, _ = training.build_ppo(fixed, args)
    assert first.num_timesteps == second.num_timesteps == 0
    for key, weights in first.policy.state_dict().items():
        assert weights.equal(second.policy.state_dict()[key])
    env_a.seed(seed)
    env_b.seed(seed)
    np.testing.assert_array_equal(env_a.reset(), env_b.reset())
    assert training.rollout_domain_summary(fixed.model_dynamics)["unique_domains"] == 1
    assert training.rollout_domain_summary(randomized.model_dynamics)["unique_domains"] == 4
    command = np.tile([6, 1, 0], (4, 1))
    a, *_ = env_a.step(command)
    b, *_ = env_b.step(command)
    assert not np.array_equal(a[:, -2], b[:, -2])
    env_a.close()
    env_b.close()


@pytest.mark.parametrize("domains,rows,cols", [(1, 1, 1), (6, 2, 3), (11, 3, 3), (100, 10, 10)])
def test_stratification_covers_cells_reproducibly_with_balanced_groups(domains, rows, cols):
    config = UniformDomainRandomizationConfig((0., 1.), (0., 1.), sampling="stratified")
    rng = np.random.default_rng(41)
    n = 2 * domains + 1
    batch = config.sample_batch(rng, n, domains)
    replay = config.sample_batch(np.random.default_rng(41), n, domains)
    np.testing.assert_array_equal(batch.sigma, replay.sigma)
    np.testing.assert_array_equal(batch.arrival_rate, replay.arrival_rate)
    np.testing.assert_array_equal(batch.arrival_rate[:, 0], batch.arrival_rate[:, 1])
    assert np.ptp(np.bincount(batch.domain_id)) <= 1
    assert not np.array_equal(batch.sigma, config.sample_batch(rng, n, domains).sigma)
    _, first = np.unique(batch.domain_id, return_index=True)
    counts, *_ = np.histogram2d(
        batch.sigma[first, 0], batch.arrival_rate[first, 0],
        bins=(rows, cols), range=((0., 1.), (0., 1.)),
    )
    assert counts.min() == 1 and counts.max() <= 2


def test_rollout_exposure_log_reads_realized_parameters_before_reset(tmp_path):
    args = settings(4, "--domain-sampling", "stratified", "--convergence-eval-every-rollouts", "0")
    raw = training.make_domain_randomized_env(args)
    vec, normalizer = training.build_policy_env(raw, args)
    callback = training.ConvergenceEvaluationCallback(
        "domain_randomized_ppo", normalizer, args, tmp_path / "convergence.csv",
    )
    callback.init_callback(Namespace(get_env=lambda: vec))
    actual = []
    for _ in range(2):
        vec.reset()
        actual.append(raw.last_domain_parameters.sigma.mean())
        callback.on_rollout_start()
        callback.on_rollout_end()
    assert not (tmp_path / "convergence.csv").exists()
    with (tmp_path / "training_domains.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [r["rollout"] for r in rows] == ["1", "2"]
    assert [float(r["sigma_mean"]) for r in rows] == actual
    assert all(r["unique_domains"] == "4" for r in rows)
    assert all(int(r["midprice_seed"]) == raw.seed_ for r in rows)
    assert all(int(r["arrival_seed"]) == raw.seed_ + 1 for r in rows)


@pytest.mark.parametrize("profile,markets", [("transfer", 3), ("original", 1)])
def test_convergence_records_pre_and_post_update_markets_without_touching_training(tmp_path, profile, markets):
    args = settings(2, "--profile", profile, "--convergence-eval-every-rollouts", "1")
    raw = training.make_domain_randomized_env(args)
    vec, _ = training.build_policy_env(raw, args)
    vec.reset()
    sampled = raw.last_domain_parameters.sigma.copy()
    observed = raw.state[ASSET_PRICE_KEY].copy()
    model = FixedDecision()
    model.get_env = lambda: vec
    model.num_timesteps = 8
    path = tmp_path / "convergence.csv"
    callback = training.ConvergenceEvaluationCallback("domain_randomized_ppo", None, args, path)
    callback.init_callback(model)
    callback.on_rollout_start()
    callback.on_rollout_end()
    callback.record_validation(final=True)
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 * markets
    assert [int(r["updates_completed"]) for r in rows] == [0] * markets + [1] * markets
    assert len({r["validation_market"] for r in rows}) == markets
    assert len({r["regime_seed"] for r in rows}) == markets
    assert rows[0]["validation_market"] == "nominal"
    assert float(rows[0]["sigma"]) == args.nominal_sigma
    assert all(int(r["regime_seed"]) >= training.validation_seed(args) for r in rows)
    if profile == "transfer":
        assert [float(r["sigma"]) for r in rows[:3]] == pytest.approx([.04, .025, .055])
        assert [float(r["arrival_rate"]) for r in rows[:3]] == [300., 375., 225.]
    for before, after in zip(rows[:markets], rows[markets:]):
        assert before["mean_running_inventory_objective"] == after["mean_running_inventory_objective"]
    np.testing.assert_array_equal(raw.state[ASSET_PRICE_KEY], observed)
    np.testing.assert_array_equal(raw.last_domain_parameters.sigma, sampled)


def test_paired_fixed_support_is_a_negative_control_for_domain_randomization():
    args = settings(4, "--domain-sampling", "stratified")
    args.train_sigma_range = [args.nominal_sigma] * 2
    args.train_arrival_rate_range = [args.nominal_arrival_rate] * 2
    randomized = training.make_domain_randomized_env(args)
    nominal = training.make_fixed_env(
        args, training.DomainParameters(args.nominal_sigma, args.nominal_arrival_rate),
        training.training_market_seed(args, randomized=False),
    )
    first, _ = training.build_policy_env(randomized, args)
    second, _ = training.build_policy_env(nominal, args)
    np.testing.assert_array_equal(first.reset(), second.reset())
    for step in range(2 * args.max_agent_decisions_per_episode):
        action = np.tile([10, step, step % 2], (args.num_trajectories, 1))
        x, reward_x, *_ = first.step(action)
        y, reward_y, *_ = second.step(action)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(reward_x, reward_y)


def test_saved_history_resolution_and_seed_schedule_round_trip(tmp_path):
    args = settings()
    args.evaluation_grid_version = 2
    args.policy_observation_keys = training.policy_observation_keys(args)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(vars(args)))
    cli = evaluation.parse_args([
        "--run-dirs", str(tmp_path), "--output-dir", str(tmp_path / "diag"),
        "--sigma-values", ".03", "--arrival-rate-values", "300",
        "--n-steps-values", "16", "--episode-offset", "1", "--bootstrap-resamples", "20",
    ])
    _, jobs = evaluation.build_jobs(cli)
    job, = jobs
    assert job["args"]["decision_stride"] == 4
    assert job["args"]["observation_mode"] == "market_history"
    assert job["regime_seed"] == training.evaluation_regime_seed(args, 4)
    assert evaluation.main([
        "--run-dirs", str(tmp_path), "--output-dir", str(tmp_path / "diag"),
        "--sigma-values", ".03", "--arrival-rate-values", "300",
        "--n-steps-values", "16", "--episode-offset", "1", "--bootstrap-resamples", "20", "--no-plots",
    ]) == 0
    with open(job["episode_path"]) as handle:
        assert [int(r["episode_seed"]) for r in csv.DictReader(handle)] == [
            job["regime_seed"] + 10, job["regime_seed"] + 20,
        ]
    assert len(evaluation.read_episode_checkpoint(job)) == 2
    args.policy_observation_keys.reverse()
    path.write_text(json.dumps(vars(args)))
    with pytest.raises(ValueError, match="layout"):
        evaluation.load_config(tmp_path)


@pytest.mark.parametrize("normalized,legacy,decompose", [
    (True, False, False), (False, False, False), (True, True, False), (True, False, True),
])
def test_untrained_checkpoint_loads_with_matching_history_and_action_grid(
    tmp_path, normalized, legacy, decompose, monkeypatch,
):
    monkeypatch.setattr(training.PPO, "learn", lambda *a, **kw: pytest.fail("must not learn"))
    if legacy:
        args = settings(3, "--observation-mode", "snapshot", "--seed-protocol", "legacy")
    else:
        args = settings(3, "--profile", "transfer")
    args.normalise_obs = normalized
    args.evaluation_grid_version = 2
    args.policy_observation_keys = training.policy_observation_keys(args)
    source = tmp_path / "source"
    source.mkdir()
    config = vars(args).copy()
    if legacy:
        for key in ("observation_mode", "policy_observation_keys", "profile", "seed_protocol", "domain_sampling"):
            del config[key]
    (source / "config.json").write_text(json.dumps(config))
    params = training.DomainParameters(args.nominal_sigma, args.nominal_arrival_rate)
    model, vec, normalizer = training.build_ppo(training.make_domain_randomized_env(args), args)
    assert model.num_timesteps == 0
    assert model.observation_space.shape == ((8,) if legacy else (10,))
    np.testing.assert_array_equal(model.action_space.nvec, [21, 10, 2] if legacy else [13, 6, 2])
    model.save(source / "nominal_ppo")
    model.save(source / "domain_randomized_ppo")
    if normalizer is not None:
        normalizer.training = False
        normalizer.save(source / "nominal_vecnormalize.pkl")
        normalizer.save(source / "domain_randomized_vecnormalize.pkl")
    argv = [
        "--run-dirs", str(source), "--output-dir", str(tmp_path / "output"),
        "--policies", "nominal_ppo", "domain_randomized_ppo", "--sigma-values", str(params.sigma),
        "--arrival-rate-values", str(params.arrival_rate), "--bootstrap-resamples", "10", "--no-plots",
    ]
    if not legacy:
        argv.append("--decompose-history" if decompose else "--ablate-history")
    cli = evaluation.parse_args(argv)
    _, jobs = evaluation.build_jobs(cli)
    job, _ = jobs
    expected = training.evaluate_ppo(
        "nominal_ppo", model, normalizer, params, "in_distribution", args, job["regime_seed"],
    )
    assert evaluation.main(argv) == 0
    saved = evaluation.evaluate_job(job)
    assert saved["mean_running_inventory_objective"] == pytest.approx(expected["mean_running_inventory_objective"])
    assert saved["same_state_action_disagreement_fraction"] == 0
    if legacy:
        assert "history_action_change_fraction" not in saved and "history_reward_effect" not in saved
    else:
        assert saved["history_action_change_fraction"] == expected["history_action_change_fraction"]
        assert saved["history_reward_effect"] == pytest.approx(
            saved[evaluation.REWARD] - saved["neutral_history_reward"],
        )
    if decompose:
        for label in evaluation.SIGNAL_OUTCOMES:
            assert saved[f"volatility_{label}_effect"] + saved[f"flow_{label}_effect"] == pytest.approx(
                saved[f"history_{label}_effect"],
            )
    with (cli.output_dir / "paired_policy_summary.csv").open() as handle:
        pair, = csv.DictReader(handle)
    metrics = ["reward_gap", "pnl_gap", "same_state_action_disagreement_fraction",
               "same_state_hold_disagreement_fraction"]
    assert int(pair["n_episodes"]) == args.n_eval_episodes
    if legacy:
        assert pair["n_independent_episodes"] == ""
        assert pair["reward_gap_ci_upper"] == pair["reward_gap_ci_lower"] == ""
    else:
        assert int(pair["n_independent_episodes"]) == args.n_eval_episodes
        metrics.extend(["reward_gap_ci_upper", "reward_gap_ci_lower"])
        metrics.extend(["history_reward_gap_effect", "history_pnl_gap_effect", "neutral_history_reward_gap"])
    if decompose:
        metrics.extend(f"{signal}_{label}_gap_effect" for signal in ("flow", "volatility")
                       for label in evaluation.SIGNAL_OUTCOMES)
    for name in metrics:
        assert float(pair[name]) == 0
    assert evaluation.main([*argv, "--resume"]) == 0
    if not legacy:
        with pytest.raises(ValueError, match="same policies"):
            evaluation.main([*argv[:-1], "--resume"])
    if decompose:
        with pytest.raises(ValueError, match="same policies"):
            evaluation.main([*argv[:-1], "--ablate-history", "--resume"])
        checkpoint = Path(job["episode_path"])
        rows = evaluation.read_episode_checkpoint(job)
        rows[0]["flow_only_reward"] = float("nan")
        evaluation.write_csv(checkpoint, rows)
        with pytest.raises(ValueError, match="flow_only_reward"):
            evaluation.read_episode_checkpoint(job)
    artifact = "nominal_vecnormalize.pkl" if normalized else "domain_randomized_ppo.zip"
    (source / artifact).write_bytes(b"changed")
    with pytest.raises(ValueError, match="unchanged PPO"):
        evaluation.main([*argv, "--resume"])
    assert model.num_timesteps == 0
    vec.close()


@pytest.mark.parametrize("mode,expected", [
    ("volatility_only", [8., 0.]), ("flow_only", [0., 9.]),
])
def test_single_signal_masks_only_other_signal_without_mutating_observations(mode, expected):
    class Echo:
        def predict(self, observation, deterministic):
            assert deterministic
            return observation, None

    args = settings(1, "--profile", "transfer")
    policy = evaluation.SingleSignalPolicy(Echo(), args, evaluation.SINGLE_SIGNALS[mode])
    observations = np.arange(10, dtype=np.float32)[None, :]
    masked, _ = policy.predict(observations, deterministic=True)
    np.testing.assert_array_equal(masked[0], [*range(8), *expected])
    np.testing.assert_array_equal(observations[0], np.arange(10))


def test_signal_contributions_split_interaction_and_pair_before_resampling():
    def batch(base, scale):
        row = {}
        for label, field in evaluation.SIGNAL_OUTCOMES.items():
            row[field] = base + 14 * scale
            row[f"neutral_history_{label}"] = base
            row[f"volatility_only_{label}"] = base + 2 * scale
            row[f"flow_only_{label}"] = base + 6 * scale
        return row
    randomized = [batch(base, 3) for base in (-100, 4, 90)]
    nominal = [batch(base, 1) for base in (35, 101, 13)]
    indices = np.random.default_rng(42).integers(3, size=(100, 3))
    result = {}
    evaluation.add_replay_effects(result, randomized, indices, peer=nominal)
    assert result["reward_gap_ci_lower"] < 0 < result["reward_gap_ci_upper"]
    for suffix in ("", "_ci_lower", "_ci_upper"):
        # Interaction of six per unit scale is shared equally.
        assert result["history_reward_gap_effect" + suffix] == 28
        assert result["volatility_reward_gap_effect" + suffix] == 10
        assert result["flow_reward_gap_effect" + suffix] == 18


def test_replay_groups_match_policies_before_resampling_training_seeds():
    rows = []
    for seed, change in [(43, 3), (44, -1), (45, 1)]:
        for policy in evaluation.PEERS:
            for sigma, rate, scale, group in [
                (.04, 300., 100, "in_distribution"),
                (.005, 300., -3, "sigma_only_stress"),
                (.005, 500., 1, "stress"),
                (.08, 500., 4, "stress"),
                (.04, 500., 2, "arrival_only_stress"),
            ]:
                row = dict(n_steps=1000, policy=policy, sigma=sigma, arrival_rate=rate,
                           source_training_seed=seed, evaluation_set=group)
                base = 100 * seed
                gap = scale * change if policy == "domain_randomized_ppo" else 0
                for label, field in evaluation.SIGNAL_OUTCOMES.items():
                    row[field] = base + gap
                    row[f"neutral_history_{label}"] = base
                    row[f"history_{label}_effect"] = gap
                    for signal, fraction in (("volatility", .75), ("flow", .25)):
                        row[f"{signal}_only_{label}"] = base + gap * fraction
                        row[f"{signal}_{label}_effect"] = gap * fraction
                rows.append(row)
    config = vars(settings(1, "--profile", "transfer"))
    stats = evaluation.aggregate_replays(rows[::-1], config, 1000, 42)
    summary = {(r["scope"], r["metric"]): r for r in stats}
    outside = summary["out_of_support", "reward"]
    assert outside["n_training_seeds"] == 3 and outside["n_regimes"] == 4
    assert outside["mean_gap"] == 1
    assert outside["leave_one_out_min_gap"] == 0
    assert outside["leave_one_out_max_gap"] == 2
    assert outside["interval_scope"] == "fixed_evaluation_paths"
    assert summary["out_of_support", "volatility_reward_effect"]["mean_gap"] == .75
    assert summary["sigma_below_support", "reward"]["mean_gap"] == -1
    assert summary["sigma_above_support", "reward"]["mean_gap"] == 4
    assert summary["arrival_only_stress", "reward"]["mean_gap"] == 2
    assert summary["nominal", "reward"]["mean_gap"] == 100
    with pytest.raises(ValueError, match="same grid"):
        evaluation.aggregate_replays(rows[1:], config, 1000, 42)
    with pytest.raises(ValueError, match="duplicate policy replay"):
        evaluation.aggregate_replays(rows + rows[:1], config, 1000, 42)


def test_matched_history_effects_are_formed_before_batch_resampling(monkeypatch):
    jobs = []
    records = {}
    for policy, difference in (("nominal_ppo", 2), ("domain_randomized_ppo", 7)):
        jobs.append({
            "run_dir": "run", "policy": policy, "peer_policy": evaluation.PEERS[policy],
            "args": {"n_steps": 1000, "n_eval_episodes": 3}, "sigma": .04, "arrival": 300,
            "ablate_history": True, "bootstrap_seed": 1234, "bootstrap_resamples": 200,
        })
        records[policy] = [{
            "episode_seed": i * 10, "source_training_seed": 42, "source_run_dir": "run",
            "evaluation_set": "in_distribution", "sigma": .04, "arrival_rate": 300,
            "n_steps": 1000, "decision_stride": 100, "regime_seed": 0, "episode_offset": 0,
            "num_trajectories": 100, "same_state_action_disagreement_fraction": .5,
            "same_state_hold_disagreement_fraction": .2,
            evaluation.REWARD: value * difference + difference,
            "neutral_history_reward": value * difference,
            "mean_pnl_per_path": value * difference + 2 * difference,
            "neutral_history_pnl": value * difference,
        } for i, value in enumerate([-100, 4, 90])]
    monkeypatch.setattr(evaluation, "read_episode_checkpoint", lambda job: records[job["policy"]])
    result, = evaluation.paired_policy_summary(jobs)
    assert result["reward_gap_ci_lower"] < 0 < result["reward_gap_ci_upper"]
    for suffix in ("", "_ci_lower", "_ci_upper"):
        assert result["history_reward_gap_effect" + suffix] == 5
        assert result["history_pnl_gap_effect" + suffix] == 10


def test_fixed_decisions_through_final_grid_and_report(tmp_path, monkeypatch):
    def fixed_policy(label, env, args, run_dir, *, environment_seed):
        assert environment_seed == training.training_market_seed(args, randomized=True)
        assert env.model_dynamics.midprice_model.seed_ == environment_seed
        return FixedDecision(args.observation_mode == "market_history" and label == "domain_randomized"), None

    monkeypatch.setattr(training, "train_and_save", fixed_policy)
    for mode in ("market_history", "snapshot"):
        for seed in (43, 44):
            output = tmp_path / mode / str(seed)
            monkeypatch.setattr(sys, "argv", [
                "experiment", "--profile", "transfer", "--observation-mode", mode,
                "--output-dir", str(output), "--seed", str(seed),
                "--smoke-test", "--decision-stride", "2", "--periodic-rebalance-every", "2",
            ])
            assert training.main() == 0
            run, = output.iterdir()
            with (run / "evaluation_grid.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            assert len(rows) == 16
            for row in rows:
                if row["policy"].endswith("_ppo"):
                    assert float(row["same_state_action_disagreement_fraction"]) == (
                        .5 if mode == "market_history" else 0.
                    )
                else:
                    assert row["same_state_action_disagreement_fraction"] == ""
    dest = aggregation.aggregate_seed_sweep(aggregation.parse_args([
        "--input-dir", str(tmp_path / "market_history"),
        "--snapshot-input-dir", str(tmp_path / "snapshot"), "--bootstrap-resamples", "10",
    ]))
    report = (dest / "training_seed_report.md").read_text()
    assert "History control" in report and "50.0% of nominal-policy states" in report


def test_response_check_pairs_batches_and_uses_the_configured_grid(monkeypatch):
    args = training.parse_args(["--profile", "transfer", "--n-eval-episodes", "2"])
    observed = []

    def periodic(params, group, fixed, seed):
        observed.append((params, group, seed, fixed.periodic_width))
        assert fixed.n_eval_episodes == 1
        value = fixed.periodic_width + seed
        return {"mean_running_inventory_objective": value, "mean_pnl_per_path": value + 5}

    def adaptive(policy, rule, normalizer, params, group, fixed, seed):
        assert isinstance(rule, check.ObservedWidthRule) and normalizer is None
        assert observed[-1][:3] == (params, group, seed)
        assert fixed.periodic_width == 50 and fixed.n_eval_episodes == 1
        return {"mean_running_inventory_objective": seed + 60, "mean_pnl_per_path": seed + 65,
                "history_action_change_fraction": .8}

    monkeypatch.setattr(training, "evaluate_periodic_rebalance", periodic)
    monkeypatch.setattr(training, "evaluate_ppo", adaptive)
    rows = check.response_rows(args, workers=1)
    assert len(rows) == 9 * 5
    assert len({seed for _, _, seed, _ in observed}) == 18
    assert {group for _, group, _, _ in observed} == {"in_distribution"}
    fixed = [row for row in rows if row["strategy"] == "fixed"]
    adaptive = [row for row in rows if row["strategy"] == "observed_volatility"]
    assert len(fixed) == 36 and len(adaptive) == 9
    assert all(row["reward_gap_vs_50"] == row["half_width"] - 50 for row in fixed)
    assert all(row["reward_gap_vs_50"] == 10 and row["wide_fraction_after_first"] == .8
               for row in adaptive)
    assert all(row["paired_batch_se"] == 0 for row in rows)


def test_market_signal_diagnostic_is_reproducible_and_handles_constant_counts():
    args = settings(4, "--profile", "transfer", "--n-steps", "1000", "--decision-stride", "20")
    scores = check.check_signals(args)
    assert scores == check.check_signals(args)
    assert scores["observed_steps"] == 20 and scores["paths_per_batch"] == 4
    for key in ("sigma_correlation", "arrival_rate_correlation",
                "snapshot_absolute_displacement_vs_sigma", "snapshot_absolute_mispricing_vs_sigma",
                "snapshot_pending_fee_share_vs_arrival_rate"):
        assert -1 <= scores[key] <= 1
    assert check.correlation([1, 2, 3], [10, 10, 10]) is None
    assert check.correlation([1, 2], [3, 1]) is None


def test_observed_width_rule_uses_only_completed_volatility_and_matches_periodic_when_quiet():
    args = settings(3, "--profile", "transfer")
    rule = check.ObservedWidthRule(args)
    env, _ = training.build_policy_env(training.make_domain_randomized_env(args), args)
    inputs = env.reset()
    inputs[:, -2] = [-1, 0, 1]
    inputs[:, -1] = [1, 1, -1]
    command, _ = rule.predict(inputs, deterministic=True)
    np.testing.assert_array_equal(
        env.unscale(command), [[-50, 50, -1], [-50, 50, -1], [-100, 100, -1]],
    )
    params = training.DomainParameters(0., 300.)
    observed = training.evaluate_ppo("rule", rule, None, params, "in_distribution", args, 30)
    fixed = training.evaluate_periodic_rebalance(params, "in_distribution", args, 30)
    assert observed["history_action_change_fraction"] == 0
    assert observed["mean_running_inventory_objective"] == fixed["mean_running_inventory_objective"]
