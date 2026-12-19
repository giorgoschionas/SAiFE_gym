# SAiFE Gym

`SAiFE_gym` is a module that provides a collection of Gymnasium environments for training reinforcement learning (RL) agents for dynamic liquidity provision (LP) in automated market makers (AMMs) with concentrated liquidity (CL), like Uniswap v3. The microstructure of AMMs with CL is decomposed in interactive components that allow researchers and practitioners to combine them and capture various economic settings. The module is vectorized end-to-end which allows faster training of RL agents.

The associated paper was accepted at ICAIF'26 and it can be found at [https://arxiv.org/abs/2609.17788](https://arxiv.org/abs/2609.17788)

## Features

- **Mechanics of AMMs with CL**. The module replicates the mechanics of AMMs with CL and stores its state by maintaining a tick-level liquidity and fee array and the pool price evolution.
- **High modularity in market components**. The module provides various external midprice models, order arrival models (that capture uninformed traders, liquidity-attracted traders and informed traders) and gas cost models whose combination can capture a wide range of economic settings.
- **LP agents**. Baseline agents for liquidity provision in AMMs with CL.
- **Rewards**. Pure PnL, risk aversion through exponential utility and risk aversion through inventory penalties.
- **Vectorized rollouts**. State, actions, rewards and market components are batched across `num_trajectories` and run in parallel which enables efficient experimentation.
- **Support for Gymnasium API**. The module supports the latest standards in Gymnasium API, facilitating easy integration and expansion.


## Experiments

- **Wider positions drivers**. Test the payoff of baseline LP agents payoffs across position widths as midprice volatility, background liquidity and CARA risk aversion change.
- **Domain Randomization**. Train RL agents under uncertainty in midprice volatility and baseline arrival rate.

## Installation

```bash
git clone https://github.com/giorgoschionas/SAiFE_gym.git
cd SAiFE_gym
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Benchmarking model dynamics

Numba compiles the batch calculations the first time each input type is used.
The benchmark runs ten warm-up steps, resets the seeded environment, then
times the episode. `dynamics_seconds` measures time inside `update_state()`.
`seconds` covers the full environment, including market updates and rewards.

```bash
python experiments/benchmark_lp_simulator.py --policy hold-heavy --time-dynamics
python experiments/benchmark_lp_simulator.py --policy frequent --time-dynamics
```

Add `--one-tick` to benchmark the default one-tick model. Both commands use
the trainer's liquidity-depth model otherwise. Use `--root <checkout>` to
compare another revision with the same benchmark script. Run `--trace`
separately to compare hashes of every transition, since hashing the state
arrays adds substantial time.

## Architecture

```text
SAiFE_gym/
├── SAiFE_gym/
│   ├── agents/
│   │   ├── Agent.py
│   │   ├── BaselineAgents.py
│   │   ├── PolicyGradientAgent.py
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
│   │   └── helpers/
│   │       ├── AMM_utils.py
│   │       ├── lp_fees.py
│   │       └── positions.py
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
