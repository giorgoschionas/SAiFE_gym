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

### Informed order flow: alpha3

The `informed-flow` driver varies **only the mispricing coefficient alpha3**
across `0, 500, 1000, 2000, 4000, 8000`, at half-widths
`1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150` ticks. It uses the volatility
sweep's baseline market: GBM volatility 0.03, background liquidity 30,000,
baseline arrivals 300 per side, alpha2 = 0, trade notional 250, fee tier 0.003,
initial wealth 1,000 and gas 2. The horizon is 1 with 10,000 steps; the periodic
LP recenters every 100 steps. Initial deployment is free, followed by 99 paid
rebalances if the LP stays solvent. All widths use the same action bound,
tau = 150. PnL is terminal marked-to-market wealth minus initial wealth,
including fees and gas, without an inventory penalty or utility transform.

With external price S and pool price Z, the liquidity-kernel arrival model uses
`lambda_sell = 300 + alpha3 * max(Z-S, 0)` and
`lambda_buy = 300 + alpha3 * max(S-Z, 0)` in this setting. The zero control
removes the mispricing-driven component. Alpha3 measures sensitivity to the
price gap, rather than an observed informed-trader fraction. The arrival
probability per side per step is `1 - exp(-lambda * dt)` with `dt = 0.0001`.
The simulator permits at most one arrival per side per step. Changes in pool
mispricing and total volume are endogenous responses to alpha3.

Run the full design (20 independent batches × 100 paths per cell):

```bash
python experiments/wider-positions-drivers/fine_volatility_sweep.py \
  --driver informed-flow --workers 8 \
  --output-dir experiments/results/periodic_widths/informed_flow_alpha3/full
# Or on the configured Slurm cluster:
sbatch hpc/sbatch_informed_flow_sweep.sh
```

For a smaller local run, add `--batches 20 --paths-per-batch 10` and choose a
separate output directory. Repeating an identical command resumes completed
batches; changing the saved configuration is rejected. Shared seeds pair
external price shocks across every alpha3 and width. Endogenous execution
paths may diverge. Batch seeds start at 200042, spaced by 10 to avoid overlapping
component RNG seeds.

The outputs include raw `batches/seed_*.csv`, `config.json`, `width_grid.csv`,
`batch_peaks.csv`, `peak_order.json`, and PNG/PDF payoff plots. The grid reports
95% pointwise intervals from 10,000 paired whole-batch bootstrap resamples for:

- Mean net PnL at each alpha3 and width.
- PnL differences from alpha3 = 0 at the same width.
- PnL differences from the preselected ±20-tick policy at the same alpha3.
- The change in that width advantage relative to alpha3 = 0.

These comparisons distinguish a change in overall profitability from a change
in the incentive to widen. Peak widths are sampled grid maxima, with exact ties
resolved toward the narrower range. The bootstrap also reports strict widening,
nondecreasing peaks and whether the highest-alpha3 peak exceeds the zero-flow
peak. Pointwise intervals are not simultaneous confidence bands; selecting a
maximum introduces selection bias, and peak frequencies are not probabilities
that a width is optimal in the population.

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
