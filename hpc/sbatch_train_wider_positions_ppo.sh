#!/bin/bash -l

# One fixed-market PPO policy using the wider-positions volatility experiment.
# Create logs/ before submission so Slurm can open the output files.
#SBATCH --job-name=lp_compact_ppo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --export=ALL

set -euo pipefail

PROJECT_DIR=${SAIFE_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
RUNNER=experiments/wider-positions-drivers/train_compact_ppo.py
if [[ ! -f "$PROJECT_DIR/$RUNNER" || ! -f "$PROJECT_DIR/requirements.txt" ]]; then
  echo "ERROR: no SAiFE_gym checkout with $RUNNER at $PROJECT_DIR. Set SAIFE_PROJECT_DIR or submit from the project root." >&2
  exit 1
fi
cd "$PROJECT_DIR"
VENV_DIR=${SAIFE_VENV_DIR:-venv}
if [[ -n "${SAIFE_PYTHON_MODULE:-}" ]]; then
  if ! command -v module >/dev/null 2>&1; then
    echo "ERROR: SAIFE_PYTHON_MODULE is set, but 'module' is unavailable." >&2
    exit 1
  fi
  module purge
  module load "$SAIFE_PYTHON_MODULE"
fi
if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
  echo "ERROR: no virtualenv at $VENV_DIR. Set SAIFE_VENV_DIR or run bash hpc/setup_env.sh." >&2
  exit 1
fi
source "$VENV_DIR/bin/activate"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export NUMEXPR_NUM_THREADS=$OMP_NUM_THREADS
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
# This job requests CPUs only; keep SB3's automatic device selection on CPU.
export CUDA_VISIBLE_DEVICES=""
if [[ -z "${MPLCONFIGDIR:-}" ]]; then
  MPLCONFIGDIR=$(mktemp -d "${TMPDIR:-/tmp}/saife_matplotlib.XXXXXX")
fi
export MPLCONFIGDIR
mkdir -p "$MPLCONFIGDIR"

OUTPUT_DIR=${OUTPUT_DIR:-experiments/results/wider_positions_ppo/bg30000_sigma003/${SLURM_JOB_ID:-local}}
echo "Compact PPO: one fixed-market policy; reward=net_pnl; CPUs=$OMP_NUM_THREADS"
echo "Source market: experiments/wider-positions-drivers/volatility/environment.json"
echo "Output: $OUTPUT_DIR"

# In resume mode the checkpoint supplies settings. Pass only explicit environment
# overrides, so fresh-job defaults cannot silently change the saved experiment.
resume_from=${RESUME_FROM:-}
for argument in "$@"; do
  if [[ "$argument" == --resume-from || "$argument" == --resume-from=* ]]; then
    resume_from=cli
  fi
done
arguments=(--output-dir "$OUTPUT_DIR")
if [[ -n "${RESUME_FROM:-}" ]]; then
  arguments+=(--resume-from "$RESUME_FROM")
fi
for setting in \
  NOMINAL_SIGMA:--nominal-sigma:0.03 \
  BACKGROUND_LIQUIDITY:--background-liquidity:30000 \
  N_STEPS:--n-steps:10000 \
  DECISION_STRIDE:--decision-stride:10 \
  TOTAL_TIMESTEPS:--total-timesteps:100000000 \
  NUM_TRAJECTORIES:--num-trajectories:100 \
  SEED:--seed:42 \
  EVALUATION_SEED:--evaluation-seed:100042 \
  N_EVAL_EPISODES:--n-eval-episodes:10 \
  CONVERGENCE_EVAL_EVERY_ROLLOUTS:--convergence-eval-every-rollouts:10 \
  CONVERGENCE_N_EVAL_EPISODES:--convergence-n-eval-episodes:1 \
  CHECKPOINT_EVERY_ROLLOUTS:--checkpoint-every-rollouts:5 \
  LEARNING_RATE:--learning-rate:0.0003; do
  IFS=: read -r variable flag fallback <<< "$setting"
  if [[ -z "$resume_from" || -n "${!variable+x}" ]]; then
    arguments+=("$flag" "${!variable:-$fallback}")
  fi
done
# Explicit CLI flags override the environment settings above.
exec python -u "$RUNNER" "${arguments[@]}" "$@"
