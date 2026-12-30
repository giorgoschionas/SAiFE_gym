#!/bin/bash
# Submit from the checkout root. The default preview never contacts Slurm.
set -euo pipefail

usage() {
  echo "Usage: bash hpc/submit_domain_randomization_transfer.sh [--dry-run | --submit] [--with-long-run] [--with-action-control]"
  echo "The core comparison trains 60 policies. The 30M-step and original-action checks add 20 each."
}
mode=
long_run=no
action_control=no
for arg in "$@"; do
  case "$arg" in
    --submit|--dry-run)
      if [[ -n "$mode" ]]; then usage >&2; exit 2; fi
      mode=$arg ;;
    --with-long-run) long_run=yes ;;
    --with-action-control) action_control=yes ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

cd "${SAIFE_PROJECT_DIR:-$PWD}"
export SAIFE_PROJECT_DIR="$PWD"
sweep=hpc/sbatch_domain_randomization_lp_seed_sweep_cpu.sh
aggregate=hpc/sbatch_aggregate_domain_randomized_seed_sweep.sh
replay=hpc/sbatch_replay_domain_randomized_seed_sweep.sh
for script in "$sweep" "$aggregate" "$replay" hpc/run_domain_randomization_lp.sh; do
  if [[ ! -r "$script" ]]; then echo "Missing $script in $PWD" >&2; exit 1; fi
done

# Preserve cluster, module and environment settings. Discard overrides from
# individual experiments, especially a shared output directory or stale grid.
unset INPUT_DIR OUTPUT_DIR SNAPSHOT_INPUT_DIR DR_PROFILE OBSERVATION_MODE SEED SEED_START \
  TOTAL_TIMESTEPS NUM_TRAJECTORIES TRAIN_DOMAINS_PER_RESET CONVERGENCE_EVAL_EVERY_ROLLOUTS \
  BACKGROUND_LIQUIDITY SEED_PROTOCOL DOMAIN_SAMPLING N_STEPS DECISION_STRIDE TAU TICK_STRIDE \
  ALPHA3 INITIAL_WEALTH INVENTORY_PHI EVALUATION_SEED N_EVAL_EPISODES CONVERGENCE_N_EVAL_EPISODES \
  LEARNING_RATE PERIODIC_REBALANCE_EVERY PERIODIC_WIDTH NOMINAL_SIGMA NOMINAL_ARRIVAL_RATE \
  NOMINAL_GAS_COST TRAIN_SIGMA_MIN TRAIN_SIGMA_MAX TRAIN_ARRIVAL_RATE_MIN TRAIN_ARRIVAL_RATE_MAX \
  EVAL_IN_DISTRIBUTION_SIGMA_VALUES EVAL_IN_DISTRIBUTION_ARRIVAL_RATE_VALUES \
  EVAL_STRESS_SIGMA_VALUES EVAL_STRESS_ARRIVAL_RATE_VALUES \
  EPISODE_OFFSET BOOTSTRAP_RESAMPLES BOOTSTRAP_SEED CONFIDENCE_LEVEL

base=experiments/results/domain_randomized_ppo/transfer
history_root=$base/market_history/seed_sweep
batch=(sbatch --parsable --export=ALL --kill-on-invalid-dep=yes)
array=("${batch[@]}" --array=0-9 -n 1 -t 08:00:00)
ledger=
if [[ "$mode" == --submit ]]; then
  mkdir -p logs
else
  echo "Preview only. Use --submit to queue these jobs."
fi

# Return the ID in job_id, and record each successful submission immediately.
submit_job() {
  local stage=$1 destination=$2 response
  shift 2
  if [[ "$mode" != --submit ]]; then
    job_id="PLAN_$stage"
    printf '%s  ' "$stage"
    printf '%q ' "$@"
    printf '\n'
    return
  fi
  if ! response=$("$@"); then
    echo "Submission failed for $stage. Earlier submissions remain in Slurm." >&2
    exit 1
  fi
  job_id=${response%%;*}
  if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
    echo "Unexpected sbatch response for $stage ($response). Check squeue before retrying." >&2
    exit 1
  fi
  if [[ -z "$ledger" ]]; then
    ledger="logs/transfer_$job_id.tsv"
    echo "Recording submissions in $ledger"
    (set -C; printf 'stage\tjob_id\tresult_directory\n' > "$ledger")
  fi
  printf '%s\t%s\t%s\n' "$stage" "$job_id" "${destination//@id/$job_id}" | tee -a "$ledger"
}

aggregate_after() {
  submit_job "$1" "$2/aggregate" env INPUT_DIR="$2" "${batch[@]}" --dependency="afterok:$3" "$aggregate"
}

submit_job history "$history_root/@id" env DR_PROFILE=transfer OBSERVATION_MODE=market_history \
  "${array[@]}" -J dr_history "$sweep"
history=$job_id
history_dir=$history_root/$history
aggregate_after history_summary "$history_dir" "$history"

submit_job snapshot "$base/snapshot/seed_sweep/@id" env DR_PROFILE=transfer OBSERVATION_MODE=snapshot \
  "${array[@]}" -J dr_snapshot "$sweep"
snapshot=$job_id
snapshot_dir=$base/snapshot/seed_sweep/$snapshot
aggregate_after snapshot_summary "$snapshot_dir" "$snapshot"
submit_job matched "$history_dir/with_snapshot_control" env INPUT_DIR="$history_dir" \
  SNAPSHOT_INPUT_DIR="$snapshot_dir" OUTPUT_DIR="$history_dir/with_snapshot_control" \
  "${batch[@]}" --dependency="afterok:$history:$snapshot" "$aggregate"

submit_job replication "$history_root/@id" env DR_PROFILE=transfer OBSERVATION_MODE=market_history \
  SEED_START=143 EVALUATION_SEED=4000042 \
  EVAL_IN_DISTRIBUTION_SIGMA_VALUES="0.02 0.04 0.06" EVAL_IN_DISTRIBUTION_ARRIVAL_RATE_VALUES="200 300 400" \
  EVAL_STRESS_SIGMA_VALUES="0.0075 0.075" EVAL_STRESS_ARRIVAL_RATE_VALUES="125 475" \
  "${array[@]}" -J dr_replication "$sweep"
aggregate_after replication_summary "$history_root/$job_id" "$job_id"

submit_job replay "$history_dir/replay/@id" env INPUT_DIR="$history_dir" \
  "${batch[@]}" --dependency="afterok:$history" "$replay"

if [[ "$long_run" == yes ]]; then
  submit_job longer "$history_root/@id" env DR_PROFILE=transfer OBSERVATION_MODE=market_history TOTAL_TIMESTEPS=30000000 \
    "${array[@]}" -J dr_budget "$sweep"
  aggregate_after longer_summary "$history_root/$job_id" "$job_id"
fi

if [[ "$action_control" == yes ]]; then
  # Match the primary sweep, changing only the action grid for both policies.
  submit_job actions "$history_root/@id" env DR_PROFILE=transfer OBSERVATION_MODE=market_history \
    TAU=50 TICK_STRIDE=5 "${array[@]}" -J dr_actions "$sweep"
  aggregate_after actions_summary "$history_root/$job_id" "$job_id"
fi
