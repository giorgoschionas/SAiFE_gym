#!/bin/bash
set -euo pipefail

mode=${1:?Expected smoke, full or seed_sweep}
cd "$PROJECT_DIR"
runner=experiments/domain_randomization_rl/train_domain_randomization_lp_agent.py
if [[ ! -f "$runner" || ! -f requirements.txt ]]; then
  echo "No SAiFE_gym checkout at $PWD. Set SAIFE_PROJECT_DIR or submit from the project root." >&2
  exit 1
fi
if [[ -n "${SAIFE_PYTHON_MODULE:-}" ]]; then
  if ! command -v module >/dev/null 2>&1; then
    echo "SAIFE_PYTHON_MODULE is set but 'module' is unavailable. Initialize the module system or unset SAIFE_PYTHON_MODULE." >&2
    exit 1
  fi
  module purge
  module load "$SAIFE_PYTHON_MODULE"
fi
venv_dir=${SAIFE_VENV_DIR:-venv}
if [[ ! -f "$venv_dir/bin/activate" ]]; then
  echo "No virtualenv found at $venv_dir. Run bash hpc/setup_env.sh or set SAIFE_VENV_DIR." >&2
  exit 1
fi
source "$venv_dir/bin/activate"

export OMP_NUM_THREADS=$SLURM_NTASKS MKL_NUM_THREADS=$SLURM_NTASKS
export OPENBLAS_NUM_THREADS=$SLURM_NTASKS NUMEXPR_NUM_THREADS=$SLURM_NTASKS
export PYTHONUNBUFFERED=1
if [[ -z "${MPLCONFIGDIR:-}" ]]; then
  MPLCONFIGDIR=$(mktemp -d "${TMPDIR:-/tmp}/saife_matplotlib.XXXXXX")
fi
export MPLCONFIGDIR
mkdir -p "$MPLCONFIGDIR" logs

profile=${DR_PROFILE:-original}
results=experiments/results/domain_randomized_ppo
case "$profile" in
  original)
    sigma_max=0.05
    arrival_min=200
    arrival_max=400
    smoke_domains=2
    ;;
  transfer)
    results="$results/transfer/${OBSERVATION_MODE:-market_history}"
    sigma_max=0.07
    arrival_min=150
    arrival_max=450
    smoke_domains=4
    ;;
  *) echo "Unknown DR_PROFILE $profile" >&2; exit 1 ;;
esac

args=(--profile "$profile" --seed "${SEED:-42}" --background-liquidity "${BACKGROUND_LIQUIDITY:-30000.0}")
case "$mode" in
  smoke)
    output=${OUTPUT_DIR:-$results/smoke}
    args+=(--smoke-test --convergence-eval-every-rollouts 1
           --train-domains-per-reset "${TRAIN_DOMAINS_PER_RESET:-$smoke_domains}")
    ;;
  full|seed_sweep)
    output=${OUTPUT_DIR:-$results/full}
    if [[ "$mode" == seed_sweep ]]; then
      sweep=$results/seed_sweep
      if [[ "$profile" == transfer ]]; then
        sweep="$sweep/$SLURM_ARRAY_JOB_ID"
      fi
      output="${OUTPUT_DIR:-$sweep}/seed_$SEED"
    fi
    trajectories=${NUM_TRAJECTORIES:-100}
    args+=(--total-timesteps "${TOTAL_TIMESTEPS:-10000000}" --num-trajectories "$trajectories"
           --train-domains-per-reset "${TRAIN_DOMAINS_PER_RESET:-$trajectories}"
           --convergence-eval-every-rollouts "${CONVERGENCE_EVAL_EVERY_ROLLOUTS:-10}")
    ;;
  *) echo "Unknown LP run type $mode" >&2; exit 1 ;;
esac

args+=(--output-dir "$output")
for name in OBSERVATION_MODE SEED_PROTOCOL DOMAIN_SAMPLING N_STEPS DECISION_STRIDE TAU TICK_STRIDE \
            ALPHA3 INITIAL_WEALTH INVENTORY_PHI EVALUATION_SEED N_EVAL_EPISODES \
            CONVERGENCE_N_EVAL_EPISODES LEARNING_RATE PERIODIC_REBALANCE_EVERY PERIODIC_WIDTH \
            NOMINAL_SIGMA NOMINAL_ARRIVAL_RATE NOMINAL_GAS_COST; do
  if [[ -n "${!name:-}" ]]; then
    option=${name,,}
    args+=("--${option//_/-}" "${!name}")
  fi
done
if [[ -n "${TRAIN_SIGMA_MIN:-}${TRAIN_SIGMA_MAX:-}" ]]; then
  args+=(--train-sigma-range "${TRAIN_SIGMA_MIN:-0.01}" "${TRAIN_SIGMA_MAX:-$sigma_max}")
fi
if [[ -n "${TRAIN_ARRIVAL_RATE_MIN:-}${TRAIN_ARRIVAL_RATE_MAX:-}" ]]; then
  args+=(--train-arrival-rate-range "${TRAIN_ARRIVAL_RATE_MIN:-$arrival_min}" "${TRAIN_ARRIVAL_RATE_MAX:-$arrival_max}")
fi
for name in EVAL_IN_DISTRIBUTION_SIGMA_VALUES EVAL_IN_DISTRIBUTION_ARRIVAL_RATE_VALUES \
            EVAL_STRESS_SIGMA_VALUES EVAL_STRESS_ARRIVAL_RATE_VALUES; do
  if [[ -n "${!name:-}" ]]; then
    option=${name,,}
    read -r -a values <<< "${!name}"
    args+=("--${option//_/-}" "${values[@]}")
  fi
done

echo "LP experiment on $(hostname) in $PWD with $(command -v python)"
printf 'python -u %q ' "$runner"
printf '%q ' "${args[@]}"
printf '\n'
exec python -u "$runner" "${args[@]}"
