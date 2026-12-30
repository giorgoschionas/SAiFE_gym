#!/bin/bash -l
#SBATCH -J dr_replay
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=10
#SBATCH --mem=16G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --export=ALL

set -euo pipefail
cd "${SAIFE_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
runner=experiments/domain_randomization_rl/evaluate_domain_randomization_lp_agents.py
if [[ ! -f "$runner" ]]; then
  echo "No saved-policy evaluator in $PWD. Set SAIFE_PROJECT_DIR to the checkout root." >&2
  exit 1
fi
if [[ -n "${SAIFE_PYTHON_MODULE:-}" ]]; then
  module purge
  module load "$SAIFE_PYTHON_MODULE"
fi
source "${SAIFE_VENV_DIR:-venv}/bin/activate"

: "${INPUT_DIR:?Set INPUT_DIR to a completed market_history sweep}"
shopt -s nullglob
runs=("$INPUT_DIR"/seed_*/run_*)
if (( ${#runs[@]} < 2 )); then
  echo "Expected at least two trained pairs under $INPUT_DIR/seed_*/run_*." >&2
  exit 1
fi
for run in "${runs[@]}"; do
  if [[ ! -s "$run/evaluation_grid.csv" ]]; then
    echo "Missing completed evaluation in $run. Submit with an afterok dependency." >&2
    exit 1
  fi
done

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ -z "${MPLCONFIGDIR:-}" ]]; then
  MPLCONFIGDIR=$(mktemp -d "${TMPDIR:-/tmp}/saife_replay.XXXXXX")
fi
export MPLCONFIGDIR
exec python -u "$runner" --run-dirs "${runs[@]}" --saved-grid \
  --policies nominal_ppo domain_randomized_ppo --decompose-history \
  --episode-offset "${EPISODE_OFFSET:-20}" --n-eval-episodes "${N_EVAL_EPISODES:-10}" \
  --workers "${SLURM_CPUS_PER_TASK:-1}" --bootstrap-resamples "${BOOTSTRAP_RESAMPLES:-10000}" \
  --reference-evaluator --no-plots --output-dir "${OUTPUT_DIR:-$INPUT_DIR/replay/$SLURM_JOB_ID}"
