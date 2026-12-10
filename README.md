# SAiFE Gym

`SAiFE_gym` is a module that provides a collection of Gymnasium environments for training reinforcement learning (RL) agents for dynamic liquidity provision (LP) in automated market makers (AMMs) with concentrated liquidity (CL), like Uniswap v3. The microstructure of AMMs with CL is decomposed in interactive components that allow researchers and practitioners to combine them and capture various economic settings. The module is vectorized end-to-end which allows faster training of RL agents.

The associated paper was accepted at ICAIF'26 and it can be found at [https://arxiv.org/abs/2609.17788](https://arxiv.org/abs/2609.17788)

## Features

- **Mechanics of AMMs with CL**. The module replicates the mechanics of AMMs with CL through a tick-level liquidity array, pool price evolution and pro-rate fee accounting.
- **High modularity in market components**. The module provides various external midprice models, order arrival models (that capture uninformed traders, liquidity-attracted traders and informed traders) and gas cost models whose combination can capture a wide range of economic settings.
- **LP agents**. Baseline agents for liquidity provision in AMMs with CL.
- **Rewards**. Pure PnL, risk aversion through exponential utility and risk aversion through inventory penalties.
- **Vectorized rollouts**. State, actions, rewards and market components are batched across `num_trajectories`. for efficient experimentation.
- **Support for Gymnasium API**. The module supports the latest standards in Gymnasium API, facilitating easy integration and expansion.


## Experiments

- **Wider positions drivers**. Test the payoff of baseline LP agents payoffs across position widths as midprice volatility, background liquidity and CARA risk aversion change.
- **Domain Randomization**. Train RL agents under uncertainty in midprice volatility and baseline arrival rate.

PPO training now defaults to a compact discrete action menu and a decision at
every simulator step. Action `0` holds the current position without paying gas;
each other action selects a unique range relative to the current pool tick.
With `tau=50` and `tick_stride=5`, this is **121 actions** (one HOLD and 120
ranges), preserving every range reachable by the former 420 center/width/hold
combinations. Boundary clipping is retained when building the menu, and its
duplicate ranges are removed. The policy learns when to rebalance from the
existing reward, including gas costs; HOLD can also defer initial deployment.

```bash
python experiments/domain_randomization_rl/train_domain_randomization_lp_agent.py \
  --action-mode compact --decision-stride 1
```

The categorical head starts with approximately 50% HOLD probability and 50%
spread across ranges. Both are freely learned thereafter. This removes
irrelevant center/width choices on HOLD and lets the policy model range choices
jointly. It does not guarantee higher returns or faster training: the output
head has 121 logits instead of 33, and stride 1 makes 100 times as many policy
decisions as the former default stride 100 for the same simulator budget.
PPO's GAE lambda remains 0.95 per decision, so its physical-time credit horizon
also changes with stride. Compare rewards, gas spend, hold rate and wall time
across seeds before choosing an experiment configuration.

Use `--action-mode structured --decision-stride 100` to reproduce the former
action representation and cadence. New compact policies require retraining;
saved configurations without `action_mode` still evaluate as structured.
Larger decision strides remain available and force holds between decisions.
The HPC launchers expose the same options as `ACTION_MODE` and `DECISION_STRIDE`.

## Installation

```bash
git clone https://github.com/giorgoschionas/SAiFE_gym.git
cd SAiFE_gym
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Architecture

```text
SAiFE_gym/
├── SAiFE_gym/
│   ├── agents/
│   │   ├── Agent.py
│   │   ├── BaselineAgents.py
│   │   ├── PolicyGradientAgent.py
│   │   ├── PPOAgent.py
│   │   └── SbAgent.py
│   ├── gym/
│   │   ├── AMMEnvironment.py
│   │   ├── ArbitrageurEnvironment.py
│   │   ├── GymnasiumAMMEnvironment.py
│   │   ├── ModelDynamics.py
│   │   ├── StableBaselinesAMMEnvironment.py
│   │   ├── domain_randomization.py
│   │   ├── index_names.py
│   │   ├── observation_features.py
│   │   ├── simulation_core.py
│   │   └── helpers/AMM_utils.py
│   ├── rewards/RewardFunctions.py
│   ├── stochastic_processes/
│   │   ├── StochasticProcessModel.py
│   │   ├── arrival_models.py
│   │   ├── fee_accounting_models.py
│   │   ├── midprice_models.py
│   │   └── price_impact_models.py
│   └── wrappers.py
├── experiments/
│   ├── helpers.py
│   ├── domain_randomization_rl/
│   │   ├── aggregate_domain_randomized_seed_sweep.py
│   │   ├── evaluate_domain_randomization_lp_agents.py
│   │   ├── evaluation_grid.py
│   │   ├── fast_lp_evaluation.py
│   │   ├── policy_behavior_diagnostics.py
│   │   └── train_domain_randomization_lp_agent.py
│   └── sweep_dense_exponential_width.py
├── hpc/
│   ├── .env.example
│   ├── README.md
│   ├── sbatch_aggregate_domain_randomized_seed_sweep.sh
│   ├── sbatch_domain_randomization_lp_seed_sweep_cpu.sh
│   ├── sbatch_domain_randomization_lp_smoke.sh
│   ├── sbatch_train_domain_randomization_lp_agent_cpu.sh
│   └── setup_env.sh
├── skills/
├── tests/
└── requirements.txt
```

## Citation

If you find the repository useful, please cite the study:

```bibtex
@inproceedings{chionas2026saife,
  title={SAiFE-gym: Model-based Environments for Automated Market Making with Concentrated Liquidity},
  author={Chionas, Georgios and Kleitsikas, Charalampos and Leonardos, Stefanos and S{\'a}nchez-Betancourt, Leandro and Ventre, Carmine},
  booktitle={Proceedings of the 7th ACM International Conference on AI in Finance},
  pages={604--612},
  year={2026}
}
```

## License

Original contributions to SAiFE_gym are licensed under the [MIT License](LICENSE).
Reused code from `mbt_gym` retains its BSD-3-Clause terms. See
[third-party notices](THIRD_PARTY_NOTICES.md) for attribution and the full upstream
license.
