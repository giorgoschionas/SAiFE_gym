#!/bin/bash -l
#SBATCH -J dr_ppo_train
#SBATCH -N 1
#SBATCH -n 16
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --export=ALL

set -euo pipefail

PROJECT_DIR=${SAIFE_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
if [[ ! -f "$PROJECT_DIR/hpc/run_domain_randomization_lp.sh" ]]; then
  echo "No LP launcher in $PROJECT_DIR. Set SAIFE_PROJECT_DIR to the checkout root." >&2
  exit 1
fi
source "$PROJECT_DIR/hpc/run_domain_randomization_lp.sh" full
