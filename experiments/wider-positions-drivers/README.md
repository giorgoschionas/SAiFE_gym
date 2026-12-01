# What drives LPs toward wider positions?



| Change within a sweep | What happens in these simulations? |
| --- | --- |
| [Less background liquidity](background-liquidity/README.md) | For a fixed initial capital, policies trained in thinner pools deploy wider ranges on average. For a periodic LP, spreading its capital across more ticks gives up less fee income as the pool gets thinner. |
| [Higher midprice volatility](volatility/README.md)| Policies trained in the more volatile markets deploy wider ranges on average. The wider of two periodic ranges spends more time in range and overtakes the narrower one in mean net PnL as volatility rises. |
| [Greater LP risk aversion through exponential utility](risk-aversion/README.md) | A wider periodic range gives up some mean profit for a less variable payoff. An LP that puts more weight on poor outcomes can prefer that trade. |

![PPO policies deploy wider ranges at lower liquidity and higher volatility. The value of widening a fixed range changes from negative to positive as risk aversion increases.](overview.png)

The first two panels show the mean **full width** over the steps on which the LP
has a position, including time spent out of range. A separate policy was trained
for each market level and seed using proximal policy optimization (PPO).
The liquidity result uses one training seed. The thin volatility lines follow
the three training seeds, and the thick line is their mean. The last panel compares
two periodic policies. Above zero, the wider range has a higher certainty-equivalent
PnL, the sure profit the LP would value as highly as the simulated payoff.

## Try it with the simulator

Give two periodic LPs 1,000 token1 each. One deploys 15 ticks on either side of
the pool price (±15, a full width of 30 ticks), the other ±25. A tick here is about
0.01% in price. Both agents recenter every 0.01 time units. Hold background
liquidity at 30,000, move volatility from 0.03 to 0.05 and compare mean net
PnL over the same external price shocks.

| Volatility | Mean PnL at ±15 (token1) | Mean PnL at ±25 (token1) | Paths where widening paid |
| ---: | ---: | ---: | ---: |
| 0.03 | 121.33 | 117.03 | 34 of 100 |
| 0.05 | 30.32 | 36.60 | 72 of 100 |

Both policies earn less in the more volatile market. Within that market, widening
buys more time in range (59% to 72%) and increases mean net PnL by about 6 token1.
[Per-path PnLs](volatility/fixed-width-bg30000/pnl_by_path.npz) ·
[Policy diagnostics](volatility/fixed-width-bg30000/summary.csv)

With the [repository dependencies](../../README.md#installation) installed, run either
comparison from the repository root.

```bash
python experiments/wider-positions-drivers/compare_ranges.py volatility
python experiments/wider-positions-drivers/compare_ranges.py background-liquidity
```

Each command starts from one saved market configuration, changes the named input
and prints time in range, fees, gas and net PnL for the same two ranges. The
example calls the existing rollout, which couples a geometric Brownian midprice
to a Uniswap v3 pool with liquidity-dependent price impact. It steps a periodic
LP through a batch of 100 trajectories at the same evaluation seed. See the
[example](compare_ranges.py), [rollout](../sweep_dense_exponential_width.py)
and [periodic agent](../../SAiFE_gym/agents/BaselineAgents.py).

## What stays fixed?

The sweeps share a horizon of 1, starting wealth of 1,000 token1, gross trade
notional of 250 token1, a baseline arrival-rate parameter of 300 per side, and a gas
cost of 2 per paid rebalance. Compare levels **within a row**. Matching the external
shocks lets us compare LP rules on the same market noise while swaps and pool
prices respond to each position's liquidity.

| Sweep | Input varied | Fixed market setting | LP decisions per horizon | Evaluation and objective |
| --- | --- | --- | --- | --- |
| Liquidity, periodic | Background liquidity | Volatility 0.07 | 100 scheduled deployments | 100 paths per width and level, mean net PnL |
| Liquidity, PPO | Background liquidity | Volatility 0.03 | 10 opportunities to hold or choose both range bounds | 1 training seed, 1,000 evaluation paths per policy, inventory penalty with `phi=0.4` |
| Volatility, periodic | Midprice volatility | Background 30,000 | 100 scheduled deployments | 100 paths per width and level, mean net PnL |
| Volatility, PPO | Midprice volatility | Background 30,000 | 100 scheduled symmetric deployments | 3 training seeds, 1,000 evaluation paths per policy, net PnL |
| Risk preference, periodic | CARA risk aversion | Volatility 0.03, background 30,000 | 10 scheduled deployments | 5,000 paths per width, same payoffs scored at each risk aversion |

All rows use a 100-step decision interval. The 100-deployment rows have 10,000
simulator steps per horizon and the 10-decision rows have 1,000. The two market
grids each recorded one batch of 100 paths per cell. CARA uses 50 batches of 100
and resamples paired batches to assess uncertainty.

## Saved results and rebuilding

Each driver page links its configurations, full width grids and evaluation data.
The [overview CSV](overview.csv) retains the best sampled fixed widths and the
mean deployed PPO widths for quantitative lookup. The [manifest](manifest.json)
records the six source directories, artifact checksums and omitted files
(including model checkpoints). Use the settings saved with each run.

```bash
python experiments/wider-positions-drivers/summarize_results.py
```

This verifies the snapshots and rebuilds the CSV and the PNG/PDF figure. Pass
`--no-plots` to verify and rebuild the CSV using only the standard library.

## Train PPO and compare it with a Periodic LP

The Slurm workflow trains one nominal PPO policy per row level and training seed.
Each evaluation reloads the final checkpoint and its observation normalization statistics.

| Suite | Trained policies | PPO decisions | Reward |
| --- | ---: | --- | --- |
| `liquidity-ppo` | 5 backgrounds × seed 42 | Hold or choose a center and half-width at 10 decision times | PnL less the running inventory penalty, `phi=0.4` |
| `volatility-ppo` | 5 volatilities × seeds 43–45 | Choose a symmetric half-width at 100 scheduled deployments | Net PnL |
| `liquidity-grid` | 5 backgrounds × seed 42 | Choose from the periodic width grid at 100 scheduled deployments, volatility 0.07 | Net PnL |
| `volatility-grid` | 5 volatilities × seed 42 | Choose from the periodic width grid at 100 scheduled deployments, price-impact depth window 10 | Net PnL |
| `cara` | 9 risk aversions × seed 42 | Choose from the 13 recorded half-widths at 10 scheduled deployments | Dense CARA utility at the chosen risk aversion |

The last three suites extend the archived periodic experiments with new PPO policies.
The two volatility suites use different depth windows (15 for `volatility-ppo`).
Each liquidity PPO run uses 100 million simulator timesteps. Each other run uses
10 million. A PPO decision spans 100 simulator timesteps. The budgets count
steps across all 100 trajectories.

### Submit from the HPC checkout

From the checkout root, set up the cluster environment once. If you use a Python
module, partition, account or shared virtual environment, enter those settings
in your private `hpc/.env` before sourcing it. [Cluster setup](../../hpc/README.md#private-cluster-settings)

```bash
cp -n hpc/.env.example hpc/.env
# Edit hpc/.env for this cluster.
source hpc/.env
bash hpc/setup_env.sh
```

```bash
# Exercise every stage with two short rollouts in one cell per suite.
sbatch hpc/submit_wider_positions_ppo.sh --smoke-test

# Submit the full 39-policy experiment.
sbatch hpc/submit_wider_positions_ppo.sh
```

To run a single suite, for example the 15 volatility PPO policies, use
`sbatch hpc/submit_wider_positions_ppo.sh --suite volatility-ppo`. The returned
job ID identifies the short submission job. Its `slurm-<job_id>.out` in the
submission directory lists the result directory and the training, evaluation and
summary job IDs. Each evaluation waits
for its corresponding training task. The summary waits for all evaluations.
The default limit is five simultaneous tasks per array. Set `MAX_CONCURRENT`
to change it. Training and evaluation each request one task with two CPUs,
4 GB and 48 hours. Set the usual `SBATCH_*` environment variables for site limits.

You can also submit each stage directly from the login node. This example runs
the full sweep. Use the same run directory and array indices for both arrays.

```bash
mkdir -p logs experiments/results/wider_positions_ppo
run_dir=$(mktemp -d experiments/results/wider_positions_ppo/run_XXXXXXXX)
job=hpc/sbatch_wider_positions_ppo.sh
train=$(sbatch --parsable --array=0-38%5 "$job" train --output-dir "$run_dir")
eval_job=$(sbatch --parsable --array=0-38%5 --dependency="aftercorr:${train%%;*}" "$job" evaluate --output-dir "$run_dir")
sbatch --dependency="afterok:${eval_job%%;*}" --time=00:10:00 "$job" summarize --output-dir "$run_dir"
```

To inspect the task indices for a suite, run
`python experiments/wider-positions-drivers/ppo_sweep.py list --suite volatility-ppo`
in the project environment.

### Read the comparison

Open `summary/all/comparison.csv` in the printed result directory. A single-suite
run uses `summary/<suite>/comparison.csv`, and smoke results live under `smoke/`.
Each row compares PPO with a periodic LP that recenters every 100 simulator steps.
The `default` row uses ±50 ticks. The `archive` row uses the reference half-width
chosen in the saved study. For `liquidity-ppo` that width matched the archived
PPO policy. For the market grids and volatility PPO it maximized sampled PnL on
the original grid. For CARA it maximized sampled expected utility.

Both policies receive the same held-out external price shocks beginning at seed
300042, independently of training and validation. Episode seeds advance by five
so each batch has its own simulator random streams. Their liquidity decisions can
produce different swaps and pool prices. Each policy sees 1,000 paths, or 5,000
for CARA. Positive `pnl_gap`, `reward_gap` and `ce_gap` favor PPO. PnL and
certainty equivalent (CE) are in token1. For CARA, CE expresses expected utility
as the equivalent sure profit. For liquidity PPO, `reward_gap` includes the
inventory penalty. Each training seed has equal weight in the comparison.

`per_seed.csv` retains the individual comparisons, fees, gas, deployed widths,
and the standard error of the paired PnL gap across episode batches. Each cell
also contains `config.json`, `ppo.zip`, `vecnormalize.pkl`, `validation.csv` and
`evaluation/paths.npz` with net PnL and reward indexed by episode and trajectory.
To retry interrupted tasks, resubmit the same suite with `--output-dir` set to
the previous result directory. Completed training and evaluation stages are
reused. An interrupted training task restarts that policy from its seed.

To reevaluate a trained cell whose evaluation is pending, use the Python entry
point in the project environment. Task indices are relative to the selected suite.

```bash
python experiments/wider-positions-drivers/ppo_sweep.py evaluate \
  --suite volatility-ppo --task-index 0 --output-dir "$RUN_DIR"
```
