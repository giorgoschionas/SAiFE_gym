# What drives an LP towards wider positions?

We test a baseline agent [PeriodicRebalanceAgent](../../SAiFE_gym/agents/BaselineAgents.py).
Every 100 simulator steps, the baseline agent recenters a symmetric position around the current pool tick. We vary its half-width to see which range performs best at each level of volatility, background liquidity, and risk aversion.

![Three payoff-versus-half-width panels. The marked peaks shift from 17 to 25 ticks as volatility rises, from 10 to 85 ticks as background liquidity falls, and from 50 to 100 ticks as CARA risk aversion rises.](payoff_curves.png)

Each dot is a tested half-width. A half-width of 15 spans 30 tick intervals,
from −15 to +15 around the pool tick. Each **diamond** marks the highest sampled
payoff on its curve. The volatility and liquidity panels show mean net PnL
across 20 matched batches of 100 paths each. The third shows
the certainty-equivalent PnL of the same policies under different risk
preferences. [Vector figure](payoff_curves.pdf)

| Driver | What happens to the periodic LP? |
| --- | --- |
| Higher midprice volatility | As σ rises from 0.030 to 0.050 in steps of 0.005, the pooled peaks move through **17, 20, 22, 24 and 25 ticks**. The tops are broad. At σ = 0.040, the ±22 policy beats ±21 by just 0.019 token1 on average. |
| Less background liquidity | As liquidity per tick falls from 50,000 to 10,000 in steps of 10,000, the pooled curves peak at half-widths of **10, 25, 35, 55 and 85 ticks**. The best sampled half-width increases at every step in all 20 batches and all 10,000 paired bootstrap resamples. |
| Greater CARA risk aversion | At a fixed width, changing risk aversion leaves the simulated PnLs identical. The certainty-equivalent curves put more weight on losses as risk aversion increases. The preferred half-width moves from **50 ticks** at zero risk aversion to **100 ticks** at 0.1 per token1. [CARA results](risk-aversion/cara/reward_grid.csv) |

## What each curve measures

For the two market drivers, the height is **mean net PnL**. On each path, take
the terminal marked-to-market wealth, including fees and gas, and subtract the
initial wealth. For risk aversion the height is **certainty-equivalent PnL**,
the sure profit the LP values as highly as that distribution of payoffs.
The zero-aversion curve is the ordinary mean net PnL. The other curves score
the very same path payoffs under CARA utility.

| Input varied | Fixed market setting | Scheduled deployments per horizon | Paths per width and level |
| --- | --- | ---: | ---: |
| Volatility, 5 levels × 26 widths | Background liquidity 30,000 per tick | 100 | 2,000 |
| Background liquidity, 5 levels × 17 widths | Volatility 0.07 | 100 | 2,000 |
| CARA risk aversion, 9 levels × 13 widths | Volatility 0.03, background 30,000 | 10 | 5,000 |

Each sweep changes one input at a time and pairs the external price shocks
across widths. All three sweeps start with 1,000 token1 and use a horizon of 1, a gross trade
notional of 250 token1, a baseline arrival-rate parameter of 300 per side and
gas of 2 token1 per paid rebalance. The first deployment is free. Each LP
recenters every 100 simulator steps. The market sweeps have 10,000 steps per
horizon and the risk sweep has 1,000, so compare widths **within a sweep**.

## Reproduce the results

Run the commands from the repository root with the project dependencies installed.
[Installation](../../README.md#installation)

### Train compact-action PPO in the same market

To train one PPO policy at volatility 0.03 and background liquidity 30,000:

```bash
mkdir -p logs
sbatch hpc/sbatch_train_wider_positions_ppo.sh
```

This uses the recorded volatility market with 10,000 simulator steps per
horizon, compact `Discrete(121)` actions, and a PPO decision every 10 steps.
The reward is net PnL, matching the market-driver curves. The 100-million-step
simulator budget gives 10 million PPO decision transitions across 100 paths.
Checkpoints are saved every five completed PPO updates, and `--resume-from`
continues from a previous run toward the requested total budget. The best policy
is selected on validation paths separate from the final evaluation paths.
The periodic comparison retains half-width 50 and a 100-step rebalance interval.
[Job settings, smoke check, and saved outputs](../../hpc/README.md#compact-ppo-in-the-wider-positions-market)

### Train MultiDiscrete PPO for comparison

```bash
mkdir -p logs
sbatch hpc/sbatch_train_wider_positions_multidiscrete_ppo.sh
```

This trains a fresh `MultiDiscrete([21, 10, 2])` policy: center, half-width, and
HOLD/rebalance. It preserves the compact experiment's market, net-PnL reward,
100-million-transition simulator budget, 100 trajectories, seeds, and 10-step
decision cadence. Checkpointing, resume, and final/best-policy evaluations are
retained, with results under
`experiments/results/wider_positions_ppo_multidiscrete/bg30000_sigma003/`.
[Action grids, job settings and resume](../../hpc/README.md#compare-against-multidiscrete-ppo)

### Use a trained PPO through `get_action`

`PPOAgent` loads a saved compact policy and its matching observation normalization.
It accepts the raw simulator state and returns batched
`[lower_offset, upper_offset, hold_flag]` actions, like the baseline agents:

```python
import json
from argparse import Namespace
from pathlib import Path

from SAiFE_gym.agents.PPOAgent import PPOAgent
from experiments.domain_randomization_rl.train_domain_randomization_lp_agent import (
    DomainParameters, make_fixed_env,
)

run = Path("/path/to/copied/run_directory")
args = Namespace(**json.loads((run / "config.json").read_text()))
env = make_fixed_env(
    args, DomainParameters(args.nominal_sigma, args.nominal_arrival_rate),
    seed=args.evaluation_seed,
)
agent = PPOAgent(env, run, policy="final")

state, _ = env.reset(seed=args.evaluation_seed)
for _ in range(env.n_steps):
    action = agent.get_action(state)
    state, rewards, terminated, truncated, info = env.step(action)
    if (terminated | truncated).all():
        break
env.close()
```

Use `policy="final"` for the latest/current checkpoint or `policy="best"` (the
default) for the best validation policy. Both select the matching normalization
file. A run with `latest.json` loads its latest complete snapshot; a specific
checkpoint directory or `latest.json` can also be passed directly.

Call `get_action` every simulator step. It infers the step from state time and
returns HOLD between the saved decision opportunities (every 10 steps for this
experiment). It runs deterministic neural-network inference by default, freezes
normalization statistics, and neither steps nor resets the environment. Output
shape is `(num_trajectories, 3)`, including `(1, 3)` for a single trajectory.
Resetting the environment automatically resets the cadence. Evaluation batch
size may differ from training; `tau`, `n_steps`, and `terminal_time` must match
the saved configuration. This adapter uses the trained network directly.

### Volatility and background liquidity

On a configured Slurm cluster, submit one job per driver. Each job evaluates
20 matched batches of 100 paths at every combination of width and driver level.
[Cluster setup](../../hpc/README.md#private-cluster-settings)

```bash
mkdir -p logs
sbatch hpc/sbatch_fine_volatility_sweep.sh
sbatch hpc/sbatch_background_liquidity_sweep.sh
```

Under `experiments/results/periodic_widths/`, the jobs write to
`fine_volatility/<job-id>/` and `background_liquidity_50k/<job-id>/`,
respectively. In each directory, `width_grid.csv` contains the pooled PnL
curves and `peak_order.json` reports how often the peaks strictly increase.
The figure uses volatility job `11552634` and liquidity job `11553706`.
[Volatility grid](volatility/fine_grid_11552634.csv) · [Liquidity grid](background-liquidity/width_grid_11553706.csv)

### CARA risk aversion

For each of 13 half-widths, simulate 50 batches of 100 paths using consecutive
episode seeds starting at 100042. Score the same payoffs at all nine risk
aversion levels. [Recorded configuration](risk-aversion/cara/config.json)

```bash
python experiments/sweep_dense_exponential_width.py \
  --half-widths 25 40 50 60 70 80 90 100 110 125 150 200 250 \
  --risk-aversion-values 0 0.003 0.01 0.02 0.03 0.04 0.05 0.075 0.1 \
  --n-eval-episodes 50 --num-trajectories 100 --evaluation-seed 100042 \
  --nominal-sigma 0.03 --background-liquidity 30000 --n-steps 1000 \
  --periodic-rebalance-every 100 --tau 250 --price-impact-depth-window 15 \
  --workers 4 --bootstrap-resamples 2000 --bootstrap-seed 98765 \
  --output-dir experiments/results/periodic_width_cara
```

The runner writes `reward_grid.csv` with the certainty-equivalent PnL for each
risk level and width under `experiments/results/periodic_width_cara/run_<timestamp>/`.

### Redraw the figure

To regenerate `payoff_curves.png` and `payoff_curves.pdf` from the three grids
saved in this repository, run the plotting script.

```bash
python experiments/wider-positions-drivers/plot_payoff_curves.py
```
