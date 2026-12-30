#!/bin/bash -l
#SBATCH -J dr_ppo_seed_sweep
#SBATCH -N 1
#SBATCH -n 16
#SBATCH -t 2-00:00:00
#SBATCH --array=0-9
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err
#SBATCH --export=ALL

set -euo pipefail

PROJECT_DIR=${SAIFE_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
if [[ ! -f "$PROJECT_DIR/hpc/run_domain_randomization_lp.sh" ]]; then
  echo "No LP launcher in $PROJECT_DIR. Set SAIFE_PROJECT_DIR to the checkout root." >&2
  exit 1
fi
SEED_START=${SEED_START:-43}
if [[ ! "$SEED_START" =~ ^[0-9]{1,10}$ ]] || (( 10#$SEED_START + SLURM_ARRAY_TASK_ID >= 2**32 )); then
  echo "SEED_START plus the array index must be an unsigned 32-bit integer." >&2
  exit 1
fi
SEED=$((10#$SEED_START + SLURM_ARRAY_TASK_ID))
source "$PROJECT_DIR/hpc/run_domain_randomization_lp.sh" seed_sweep
