# What drives a periodic LP toward a wider position?

At each scheduled rebalance, a periodic LP recenters its position around the
pool tick. Which width pays best? In these sweeps, the peak moves toward wider
positions as volatility rises, background liquidity falls, or the LP becomes
more risk averse.

![Three payoff-versus-half-width panels. The marked peaks shift from 17 to 25 ticks as volatility rises, from 15 to 85 as background liquidity falls in the pilot, and from 50 to 100 as CARA risk aversion rises.](payoff_curves.png)

Each dot is a tested half-width. A half-width of 15 spans 30 tick intervals,
from −15 to +15 around the pool tick. Each **diamond** marks the highest sampled
payoff on its curve. The first two panels show mean net PnL. The third shows
the certainty-equivalent PnL of the same policies under different risk
preferences. [Vector figure](payoff_curves.pdf)

| Driver | What happens to the periodic LP? |
| --- | --- |
| Higher midprice volatility | As σ rises from 0.030 to 0.050 in steps of 0.005, the pooled peaks move through **17, 20, 22, 24 and 25 ticks**. The tops are broad. At σ = 0.040, the ±22 policy beats ±21 by just 0.019 token1 on average. [Fine volatility grid, HPC job 11552634](volatility/fine_grid_11552634.csv) |
| Less background liquidity | At 50,000, 40,000, 30,000, 20,000 and 10,000 liquidity per tick, the pilot peaks at **15, 25, 40, 60 and 85 ticks**. Even in the shallowest pool, widening beyond the peak costs PnL. [Liquidity pilot grid, seed 100042](background-liquidity/pilot_grid_100042.csv) |
| Greater CARA risk aversion | At a fixed width, changing risk aversion leaves the simulated PnLs identical. The certainty-equivalent curves put more weight on losses as risk aversion increases. The preferred half-width moves from **50 ticks** at zero risk aversion to **100 ticks** at 0.1 per token1. [CARA results](risk-aversion/README.md) |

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
| Background liquidity pilot, 5 levels × 17 widths | Volatility 0.07 | 100 | 100 |
| CARA risk aversion, 9 levels × 13 widths | Volatility 0.03, background 30,000 | 10 | 5,000 |

Each sweep changes one input at a time and pairs the external price shocks
across widths. Trade arrivals and pool prices can differ because the LP changes
the liquidity in the pool. All three sweeps start with 1,000 token1 and use a horizon of 1, a gross trade
notional of 250 token1, a baseline arrival-rate parameter of 300 per side and
gas of 2 token1 per paid rebalance. The first deployment is free. Each LP
recenters every 100 simulator steps. The market sweeps have 10,000 steps per
horizon and the risk sweep has 1,000, so compare widths **within a sweep**.

The volatility panel pools 20 matched batches. The liquidity panel uses one
100-path pilot batch. The follow-up HPC job tests the same liquidity levels
and widths over 20 fresh batches. The CARA grid scores 50 batches of 100 paths
at each risk preference. [Liquidity job](background-liquidity/README.md#five-level-periodic-lp-sweep) ·
[CARA width rankings](risk-aversion/cara/best_widths.csv)

## Run the experiments

To redraw the lead figure from its saved scores, run the command below from
the repository root. [Figure source](plot_payoff_curves.py)

```bash
python experiments/wider-positions-drivers/plot_payoff_curves.py
```

To run fresh simulations, the commands below use the original coarse volatility
grid, the 50,000-to-10,000 liquidity grid and the CARA grid, respectively.
Use the fine volatility job to repeat the first panel's 20-batch experiment.
[Installation](../../README.md#installation) · [Fine volatility job](volatility/README.md#test-the-peak-ordering-on-a-finer-grid)

```bash
python experiments/wider-positions-drivers/periodic_width_sweep.py volatility --workers 4
python experiments/wider-positions-drivers/periodic_width_sweep.py background-liquidity --workers 4
python experiments/wider-positions-drivers/periodic_width_sweep.py risk-aversion --workers 4
```

To explore a smaller grid or add independent episode batches, set the driver
levels and half-widths explicitly.

```bash
python experiments/wider-positions-drivers/periodic_width_sweep.py volatility \
  --levels 0.03 0.05 --half-widths 10 15 20 25 30 --episodes 3 --workers 4
```

Each run writes its configuration, path-level PnLs, scored width grid and figure
to a new directory under `experiments/results/periodic_widths/`. Use
`--output-dir` to choose a destination. The runner reuses the simulator's periodic
agent and dense CARA reward. [Sweep runner](periodic_width_sweep.py) ·
[Simulator rollout](../sweep_dense_exponential_width.py)

To rebuild the historical overview from the six original snapshots, run the
command below. Add `--no-plots` to rebuild the CSV using only the Python
standard library. [Snapshot manifest](manifest.json)

```bash
python experiments/wider-positions-drivers/summarize_results.py
```

The driver pages also cover learned PPO policies and the fee and inventory
effects of widening a position. For a two-width simulator example, run
`compare_ranges.py` with `volatility` or `background-liquidity`.
[Periodic and PPO width summary](overview.csv) · [Two-width example](compare_ranges.py)
