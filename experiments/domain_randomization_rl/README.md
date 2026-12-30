# Does domain randomization improve LP decisions?

The **transfer** profile compares PPO trained in a single market with PPO
trained across a distribution of markets. Both policies get the same inputs,
action choices, optimizer settings, reward, training budget and market seed.
Only the randomized policy gets different market parameters at reset. The
parameters themselves are hidden from both policies.

Start with the **out-of-support mean reward gap** in
`aggregate/training_seed_report.md`. Check the nominal point, worst market,
PnL and how often each policy stays in cash. A smaller loss in adverse markets
can come at the expense of profitable markets. The report breaks these out.

## Run on Slurm

Use a fresh shell with the [cluster configuration](../../hpc/README.md#private-cluster-settings)
and dependencies installed. From the checkout root, first check that both
models can be trained, saved and evaluated on a compute node.

```bash
if [[ -f hpc/.env ]]; then source hpc/.env; fi
cd "${SAIFE_PROJECT_DIR:-$PWD}"
mkdir -p logs
DR_PROFILE=transfer sbatch -n 1 hpc/sbatch_domain_randomization_lp_smoke.sh
```

The smoke job uses four paths, two decisions, and a 2 × 2 grid. Check for two
model ZIPs, two normalization files, `training_domains.csv` and 16 rows in
`evaluation_grid.csv` under `experiments/results/domain_randomized_ppo/transfer/market_history/smoke`.
Smoke scores have no statistical interpretation.

### Submit the full study

From the same shell, preview the submissions, then run the second command
once. Omitting both mode flags also previews the plan.

```bash
bash hpc/submit_domain_randomization_transfer.sh --dry-run
bash hpc/submit_domain_randomization_transfer.sh --submit
```

This queues **60 policies** in three arrays of ten pairs. The first uses
market history, the second removes it, and the third uses fresh training
seeds, paths and grid coordinates. Slurm also schedules the three summaries,
the matched history comparison and the saved-policy replay on fresh paths.
Each follow-up waits for all its source array tasks to succeed.

To include the exploratory 30-million-step check, append `--with-long-run`
to the preview and submission commands above. It adds 20 policies and a
separate summary. It keeps the primary seeds, markets and evaluation paths.
Use this to check whether the gap changes with a larger training budget.

Append `--with-action-control` to train another ten pairs with the original
action choices. Both policies use a maximum offset of 50 ticks with a stride
of 5. They keep the transfer observations, training markets, seeds, 10M-step
budget and test paths. Compare the **absolute rewards** of both policies in
`actions_summary` and `history_summary` alongside the gaps. A larger gap can
result from a lower nominal reward. The range and spacing change together,
as does the size of the policy output layer.

To reproduce all five sweeps (100 policies), six summaries and the replay,
use these two commands in place of the core submission above.

```bash
bash hpc/submit_domain_randomization_transfer.sh --dry-run --with-long-run --with-action-control
bash hpc/submit_domain_randomization_transfer.sh --submit --with-long-run --with-action-control
```

The launcher prints and records each submitted ID and output directory in
`logs/transfer_<history_job_id>.tsv`. Keep that file if you disconnect.
The `history_summary`, `snapshot_summary`, `matched`, `replication_summary`,
and optional `longer_summary` and `actions_summary` directories each contain a
`training_seed_report.md`. The `replay` directory contains
`training_seed_replay_summary.csv`. A partial submission leaves prior jobs
in the queue. Check the recorded IDs before submitting any missing stages.

This launcher uses the study defaults, clearing experiment-specific overrides
such as `OUTPUT_DIR`, `N_EVAL_EPISODES`, and `SEED_START`. It retains your
cluster, project and virtual environment settings. Use the individual
commands below for a custom study or a subset of the runs.

### Submit just the primary comparison

The following queues ten paired seeds and aggregates them after the array succeeds.

```bash
base=experiments/results/domain_randomized_ppo/transfer
sweep=hpc/sbatch_domain_randomization_lp_seed_sweep_cpu.sh
aggregate=hpc/sbatch_aggregate_domain_randomized_seed_sweep.sh
history=$(DR_PROFILE=transfer OBSERVATION_MODE=market_history sbatch --parsable -n 1 -t 08:00:00 "$sweep")
history=${history%%;*}
history_dir="$base/market_history/seed_sweep/$history"
INPUT_DIR="$history_dir" sbatch --dependency="afterok:$history" "$aggregate"
```

The commands use one CPU per pair on a CPU compute node and assume a clean
shell with no exported `OUTPUT_DIR` or other experiment overrides.
Each array uses its Slurm job ID for a fresh directory. The ten tasks train
seeds 43–52, one model of each type per task. For a single pair use
`DR_PROFILE=transfer sbatch hpc/sbatch_train_domain_randomization_lp_agent_cpu.sh`.

### Optional snapshot control

In the same shell, submit a second sweep that drops only the two history inputs
from both policies. This costs another ten pairs. The two sweeps use the same
training seeds, market parameters, action grid, budget and evaluation paths.

```bash
snapshot=$(DR_PROFILE=transfer OBSERVATION_MODE=snapshot sbatch --parsable -n 1 -t 08:00:00 "$sweep")
snapshot=${snapshot%%;*}
snapshot_dir="$base/snapshot/seed_sweep/$snapshot"
INPUT_DIR="$history_dir" SNAPSHOT_INPUT_DIR="$snapshot_dir" \
  OUTPUT_DIR="$history_dir/with_snapshot_control" \
  sbatch --dependency="afterok:$history:$snapshot" "$aggregate"
```

The control report subtracts the snapshot gap from the history gap **within
each training seed**, then resamples these paired differences. A positive
interaction means adding history helps the randomized policy relative to
the nominal policy. The transfer CSV includes both snapshot-policy means so
you can distinguish improvement in one policy from deterioration in the other.
The original profile changes several settings together and cannot isolate
this interaction.

### Add only the original action choices to an existing study

If you already ran the primary sweep without `--with-action-control`, the
following submits just that additional array and its summary from the same
clean shell. The array ID separates its output from the primary study.

```bash
mkdir -p logs
actions=$(DR_PROFILE=transfer OBSERVATION_MODE=market_history TAU=50 TICK_STRIDE=5 \
  sbatch --parsable -n 1 -t 08:00:00 hpc/sbatch_domain_randomization_lp_seed_sweep_cpu.sh)
actions=${actions%%;*}
actions_dir="experiments/results/domain_randomized_ppo/transfer/market_history/seed_sweep/$actions"
INPUT_DIR="$actions_dir" sbatch --dependency="afterok:$actions" hpc/sbatch_aggregate_domain_randomized_seed_sweep.sh
```

### Replicate with fresh seeds and markets

The following keeps the training distribution, architecture and optimization
fixed. It tests seeds 143–152 on new evaluation paths, moving the grid closer
to the training rectangle. All 16 outside coordinates change. Treat this as
a separate replication because the test markets also change.

```bash
rep=$(DR_PROFILE=transfer OBSERVATION_MODE=market_history SEED_START=143 EVALUATION_SEED=4000042 \
  EVAL_IN_DISTRIBUTION_SIGMA_VALUES="0.02 0.04 0.06" \
  EVAL_IN_DISTRIBUTION_ARRIVAL_RATE_VALUES="200 300 400" \
  EVAL_STRESS_SIGMA_VALUES="0.0075 0.075" EVAL_STRESS_ARRIVAL_RATE_VALUES="125 475" \
  sbatch --parsable -n 1 -t 08:00:00 "$sweep")
rep=${rep%%;*}
rep_dir="$base/market_history/seed_sweep/$rep"
INPUT_DIR="$rep_dir" sbatch --dependency="afterok:$rep" "$aggregate"
```

### Replay both policies with each history signal

To isolate the role of the two inputs in the fitted policies, replay every
saved pair on the same grid using fresh batches. The job below uses ten CPU
workers, with the original simulator accounting. It loads the final weights
and normalization statistics and never runs PPO updates.

```bash
INPUT_DIR="$history_dir" sbatch --dependency="afterok:$history" \
  hpc/sbatch_replay_domain_randomized_seed_sweep.sh
```

For an already completed sweep, set `INPUT_DIR` to its path and omit the
dependency. Results go into `$INPUT_DIR/replay/<job_id>/`. The defaults use
batches 20–29. Set `EPISODE_OFFSET` at least as large as the original
`n_eval_episodes` when you need disjoint paths. For a replication replay
use `INPUT_DIR="$rep_dir"` and the matching job ID.

## Experiment design

| Setting | Original profile | Transfer profile |
| --- | --- | --- |
| Nominal volatility σ and baseline arrival α₁ per side | 0.03 and 300 | 0.04 and 300 |
| Randomized σ | [0.01, 0.05] | [0.01, 0.07] |
| Randomized α₁ | [200, 400] | [150, 450] |
| Batch sampling | Independent uniform draws | Stratified uniform draws |
| Policy observation | Eight snapshot features | Snapshot plus two causal estimates |
| Maximum offset and tick stride | 50 and 5 | 150 and 25 |
| Center, half-width, hold choices | 21 × 10 × 2 | 13 × 6 × 2 |
| Training market seeds | Separate | Paired |

Omitting `DR_PROFILE` keeps the original settings. The corresponding Python
option is `--profile transfer`. Explicit flags take precedence over the
profile, including `--observation-mode`, `--domain-sampling`, `--seed-protocol`
and `--tick-stride`. Their Slurm equivalents are `OBSERVATION_MODE`,
`DOMAIN_SAMPLING`, `SEED_PROTOCOL` and `TICK_STRIDE`.

- The randomized training rectangle is centered on the nominal market. Each
  reset draws one point uniformly inside each cell of a 10 × 10 partition,
  shuffles assignment over 100 trajectories, and holds the parameters fixed
  for the episode. Other batch sizes use a near-square partition with any
  remaining draws spread over randomly selected cells. With one domain the
  batch shares a uniform draw.
- Each policy gets 10 million simulator-equivalent steps, or 100,000 PPO
  decisions at stride 100. Each horizon of length 1 has 1,000 simulator steps
  and ten decisions. Both policies can hold or select a center and half-width
  with the same clipped, structured action mapping. Centered ranges run from
  ±25 to ±150 ticks. The periodic benchmark always recenters at ±50 every
  100 steps. The cash benchmark never deploys.
- Both start with 1,000 token1, background liquidity 30,000 per tick, trades
  of 250 token1 notional, gas 2, and inventory aversion 0.4. The objective
  sums marked-to-market PnL after gas minus `0.4 × dt × token0_inventory²`.
  Report PnL and the inventory penalty separately.
- The final grid crosses σ = 0.005, 0.015, 0.04, 0.065, 0.08 with
  α₁ = 100, 175, 300, 425, 500. Nine cells lie inside the randomized range,
  including the nominal point. Six have only volatility outside, six have
  only arrivals outside and four have both outside. Outside markets include
  favorable shifts. Each cell uses ten batches of 100 paths per policy.

### What the policy can observe

The first eight features and their `VecNormalize` statistics retain the
standard SB3 layout. The history wrapper appends two float32 features with
the same fixed scales for both agents. This avoids scaling a given change
by the much smaller dispersion that a nominal policy might see in training.
Both features are zero at reset. They use every completed simulator step,
including forced holds, and no future observations.

1. **Realized volatility** uses the square root of the sum of squared
   fractional external price returns divided by elapsed time. The feature
   subtracts nominal σ and scales the deviation by 100.
2. **Order flow** counts the arrival indicator on the side without an
   arbitrage boost, using the price gap *before* that step. Count sells when
   the midprice is at or above the pool price and buys otherwise. Divide by
   elapsed time, subtract the nominal indicator rate
   `(1 − exp(−α₁_nominal × dt)) / dt`, then divide by 100. The profile sets
   the liquidity coefficient to zero. With a nonzero coefficient this signal
   also reflects liquidity. Indicators are limited to one per side per step.

The wrapper assumes that past midprices and side-specific order arrivals are
observable. It never reads the hidden volatility or intensity for decisions.
The saved normalizer covers only the snapshot. The saved policy expects the
layout recorded in `policy_observation_keys`. Changing the layout requires
fresh models on the cluster.

### Pairing and diagnostics

The paired protocol uses training market seed `2**36 + 10 × training_seed`
for both arms and offset 5 for domain draws. Midprice innovations and arrival
uniforms start from common streams. Executed trades, pool prices, fees and
swap ordering can diverge as actions and domains differ. Evaluation starts
at `evaluation_seed + 10000 × cell_index + 10 × batch_index`. The validation
blocks follow the full grid. These spacings separate component seeds.
Runs without a protocol marker retain their historical seed mapping. Legacy
replay advances seeds by one, so consecutive episodes share random streams.
Saved-policy summaries still report means and `n_episodes`, but leave
episode intervals and `n_independent_episodes` blank for these runs.
Legacy training with consecutive seeds also reuses simulator streams between
replicates. The aggregator retains those historical statistics for comparison
and labels their intervals as descriptive only.

Every ten rollouts, the transfer profile checks the nominal market and two
in-range markets at opposite quartiles, (0.025, 375) and (0.055, 225).
These checks use the same validation batches each time. The convergence
CSVs record the market and number of completed PPO updates. The last row
for each market uses the final post-update policy. Final evaluation uses
that policy regardless of the validation scores.

| File | What to inspect |
| --- | --- |
| `training_domains.csv` | Actual volatility and baseline arrival summaries at the start of each rollout. Expect one unique nominal market and 100 randomized markets by default. |
| `evaluation_grid.csv` | The four policy scores and behavior in all 25 cells. Compare each action with the other policy on the **same state**, using each policy's own normalizer. Two holds always agree. |
| `training_seed_report.md` | All four policies' rewards, paired PPO gaps, intervals, seed counts and a grid by market. |
| `training_seed_pairs.csv` | One reward gap per seed and market group, with matched control gaps when available. Check which seeds support the result. |
| `training_seed_transfer_summary.csv` | Mean reward, change from the nominal point, worst cell, PnL, fees, gas and behavior by group. The gap is randomized minus nominal, so a positive penalty gap means higher costs for the randomized agent. |
| `training_seed_behavior_summary.csv` | Per-policy diagnostics in each cell. Use `agent_hold_decision_fraction` to exclude forced holds. |

The report also asks **whether the agents react differently to a market
change**. For `sigma_high_minus_low`, compare σ = 0.065 with 0.015 at
each of the three in-range arrival rates. For `arrival_rate_high_minus_low`,
compare 425 with 175 at each in-range volatility. Average the changes
within each training seed, then subtract the nominal policy's change from
the randomized policy's change. A width difference of +20 means the
randomized agent widened by 20 more ticks, on average, using full range
widths. Check the fraction never deployed alongside this number.
The endpoint comparisons hold the other parameter fixed. Distinct grid
cells have independent evaluation seeds.

`history_action_change_fraction` measures the fraction of decisions **after
the first** that change when replacing the two history inputs with zeros.
It holds the rest of that state fixed and never executes the alternative.
It measures action sensitivity. The saved-policy evaluator can also
execute those alternative decisions.
High action disagreement with small reward gaps can indicate a flat payoff
surface. Inspect deployment, width, fees and gas before interpreting a tie.

Intervals in the seed report resample whole training seeds after averaging
within each seed. The evaluation paths are fixed, and the per-cell intervals
are descriptive. An interval spanning zero leaves the direction uncertain.
For scale, one paid rebalance costs 2 token1 at the defaults. A wide interval
that includes gains and losses of several gas charges leaves room for a
meaningful effect in either direction. A narrow interval near zero supports
a smaller effect on these markets. Check cash and the periodic benchmark
before attributing economic value to a positive PPO gap.

The outside average can combine large gains in quiet markets with losses
in volatile ones. Three disjoint groups recover it by weighting each group
by its cell count. In the transfer grid these are the five cells below the
training volatility range, six with only arrivals outside, and five above
the volatility range. The two volatility groups include the corners.
The leave-one-out range in the report recomputes the outside gap after
dropping each pair once. It measures sensitivity to individual seeds.

### If the average rewards are close

| Evidence | What to check next |
| --- | --- |
| One market in both training logs, or identical draws at every reset | Check the domain count and ranges. The default randomized arm keeps its initial seed and draws new values every rollout. |
| Large gaps of opposite signs in different cells | Report which markets favor each policy. A pooled mean can hide this trade-off. |
| Almost identical commands on the same states | Check whether both stay undeployed, always hold after deployment, or repeatedly choose similar widths. Check the validation traces for a shared plateau. |
| Different commands but similar rewards | Compare fee income, gas and inventory penalty. Different choices can offset each other. |
| History changes actions but the reward effect is uncertain | Use the matched replay below on fresh batches. For uncertainty across independently trained models, use the seed report. |

## Checks without training

### Compare saved checkpoints

Point `RUN` at a completed run directory with the two ZIPs, `config.json`
and matching normalization files. To check fresh batches after a standard
ten-batch evaluation, use a separate output directory and a batch offset.

```bash
python experiments/domain_randomization_rl/evaluate_domain_randomization_lp_agents.py \
  --run-dirs "$RUN" --policies nominal_ppo domain_randomized_ppo \
  --sigma-values 0.015 0.04 0.065 --arrival-rate-values 175 300 425 \
  --n-eval-episodes 10 --episode-offset 20 --workers 2 \
  --output-dir experiments/results/domain_randomized_ppo/check_saved_pair
```

`paired_policy_summary.csv` reports randomized-minus-nominal reward and PnL
on matched batches within each saved pair, plus action disagreement averaged
over both policies' states. Its intervals resample evaluation batches because
trajectories can share swap-order randomness. This uncertainty is conditional
on the saved policies. The evaluator also supports compatible eight-feature
snapshot checkpoints and [resume and resolution checks](../../hpc/README.md#evaluate-higher-arrival-rates-without-training).

To test how much the **trained policies rely on history**, add
`--ablate-history` to the command for a market-history run. This doubles
the PPO evaluation simulations. Each model replays the same market seeds
with the history inputs fixed at zero. Its subsequent actions, pool and
portfolio can change.

- `evaluation_summary.csv` reports `history_reward_effect` as the policy's
  ordinary reward minus its reward with neutral history.
- `paired_policy_summary.csv` reports `history_reward_gap_effect` as the
  randomized policy's effect minus the nominal policy's effect. The same
  calculations are available for PnL. Intervals use matched batch differences.

This check holds weights fixed. The snapshot control above trains new
policies without history and answers the separate question of how making
history available throughout training changes the PPO gap.

Use `--saved-grid` in place of both axis lists for a complete replay of a
version 2 grid. Use `--decompose-history` to run four versions on each batch.
The ordinary policy sees both signals. The other versions see neither,
volatility only, or order flow only. A muted feature is set to its nominal
reference of zero after the snapshot is normalized. Every version executes
its own decisions from reset, so subsequent states can diverge.

The volatility contribution is the average gain from adding volatility
first and adding it after flow. Flow is defined symmetrically. This splits
any interaction equally so the two contributions add to the effect of
restoring both signals. It is an attribution under these specific input
interventions. Muted histories can be unusual given the rest of the state.

With both policies and at least two training seeds, start with
`training_seed_replay_summary.csv`. For each resolution, market group and
metric, the evaluator averages cells within seed, pairs policies, and
resamples training seeds with evaluation batches held fixed. In the
`out_of_support` rows, compare `reward` with `neutral_history_reward`.
The gap for `history_reward_effect` is the difference of those two gaps.
The rows for `volatility_reward_effect` and `flow_reward_effect` attribute
that difference. The same calculation covers PnL, active width and the
fraction of actual decision opportunities used to hold. The per-model and
per-pair summaries still resample batches with the models held fixed.

### Check the market mechanism

The following script scores both history signals just before the second decision.
It compares four fixed half-widths with a rule that starts at ±50 ticks and
recenters at ±100 when realized volatility exceeds 0.04, otherwise at ±50.
All five rules act every 100 steps on matched diagnostic seeds in all nine
in-range markets. No policy is fitted.

```bash
python experiments/domain_randomization_rl/check_market_response.py \
  --workers 2 --batches 10 --paths 100 --seed 3000042 \
  --output-dir experiments/results/domain_randomized_ppo/market_check
```

### What the simulator showed before training

At the second decision, each path had completed 100 steps after a common
±50 deployment. These [Pearson correlations](diagnostics/market_signals.json)
use 1,000 paths drawn from the randomized training rectangle with the
diagnostic seed above.

| Hidden parameter | Quantity available from the snapshot | Correlation | Added history signal | Correlation |
| --- | --- | ---: | --- | ---: |
| Volatility | Absolute tick distance from initial center | 0.450 | Realized volatility | 0.983 |
| Baseline arrivals | Pending fee share | 0.286 | Order flow on the side without an arbitrage boost | 0.822 |

Absolute pool mispricing also tracked volatility with a correlation of 0.362.
These single-variable comparisons show what each signal captures. A nonlinear
policy could use several snapshot features together.

**The payoff from widening changes sign.** Each entry below is mean reward
at ±100 minus mean reward at ±50, followed by one standard error across
ten paired batch differences. Each batch contains 100 paths. All other
strategy settings match.

| Volatility σ | α₁ = 175 | α₁ = 300 | α₁ = 425 |
| --- | ---: | ---: | ---: |
| 0.015 | −32.54 ± 0.44 | −47.13 ± 0.61 | −59.09 ± 0.70 |
| 0.040 | +0.18 ± 0.40 | −3.66 ± 0.46 | −7.45 ± 0.38 |
| 0.065 | +5.59 ± 0.20 | +3.90 ± 0.32 | +2.42 ± 0.36 |

The original action grid stopped at ±50 ticks. The added choices matter
most at high volatility, where wider positions can improve reward. At
σ = 0.065 and α₁ = 175, even the best of these four fixed widths has
negative mean reward, so cash is an important control. This is a property
of the simulated payoff surface. A PPO advantage requires separate evidence
from the paired training runs.

The [full results](diagnostics/width_response.csv) include the rule that
uses observed volatility. It earned **79.38** per path, compared with
**78.49** for fixed ±50, the best fixed width averaged equally across
the nine markets. The mean paired gain was **0.90** before rounding the
two rewards. The rule gained 5.07, 3.92 and 2.87 in the three high-volatility
markets, matched ±50 in the quiet markets and lost 1.28 at the nominal
point. It widened on 49.1% of decisions after the first at that point.
This trade-off motivates looking at both the grid and the overall mean.
