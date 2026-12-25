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
SEEDS=(43 44 45 46 47 48 49 50 51 52)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
source "$PROJECT_DIR/hpc/run_domain_randomization_lp.sh" seed_sweep
