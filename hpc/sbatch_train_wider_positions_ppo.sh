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

# Additional CLI flags (e.g. --smoke-test) can be supplied after the script path
# to sbatch. Explicit CLI overrides take precedence over these environment defaults.
exec python -u "$RUNNER" \
  --output-dir "$OUTPUT_DIR" \
  --nominal-sigma "${NOMINAL_SIGMA:-0.03}" \
  --background-liquidity "${BACKGROUND_LIQUIDITY:-30000}" \
  --n-steps "${N_STEPS:-10000}" \
  --decision-stride "${DECISION_STRIDE:-10}" \
  --total-timesteps "${TOTAL_TIMESTEPS:-100000000}" \
  --num-trajectories "${NUM_TRAJECTORIES:-100}" \
  --seed "${SEED:-42}" \
  --evaluation-seed "${EVALUATION_SEED:-100042}" \
  --n-eval-episodes "${N_EVAL_EPISODES:-10}" \
  --convergence-eval-every-rollouts "${CONVERGENCE_EVAL_EVERY_ROLLOUTS:-10}" \
  --convergence-n-eval-episodes "${CONVERGENCE_N_EVAL_EPISODES:-1}" \
  --learning-rate "${LEARNING_RATE:-0.0003}" \
  "$@"
