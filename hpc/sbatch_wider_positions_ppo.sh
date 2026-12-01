#!/bin/bash -l
#SBATCH --job-name=wider_ppo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --export=ALL

set -euo pipefail
cd "${SAIFE_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
runner=experiments/wider-positions-drivers/ppo_sweep.py
[[ -f "$runner" ]] || { echo "Set SAIFE_PROJECT_DIR to the checkout root." >&2; exit 1; }

if [[ -n ${SAIFE_PYTHON_MODULE:-} ]]; then
    module purge
    module load "$SAIFE_PYTHON_MODULE"
fi
venv=${SAIFE_VENV_DIR:-venv}
[[ -f "$venv/bin/activate" ]] || { echo "Run bash hpc/setup_env.sh or set SAIFE_VENV_DIR." >&2; exit 1; }
source "$venv/bin/activate"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=$OMP_NUM_THREADS OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS NUMEXPR_NUM_THREADS=$OMP_NUM_THREADS
export MPLCONFIGDIR=${MPLCONFIGDIR:-${TMPDIR:-/tmp}/saife-mpl-${SLURM_JOB_ID:-$$}}
export MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=""
mkdir -p "$MPLCONFIGDIR"

stage=${1:?Expected list, train, evaluate or summarize}
shift
if [[ $stage == train || $stage == evaluate ]]; then
    set -- "$@" --task-index "${SLURM_ARRAY_TASK_ID:?Submit this stage as an array}"
fi
exec python -u "$runner" "$stage" "$@"
