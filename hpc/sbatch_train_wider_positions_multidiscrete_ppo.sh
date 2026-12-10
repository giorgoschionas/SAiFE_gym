#!/bin/bash -l

# Match the compact PPO experiment, using center/half-width/hold action heads.
# Create logs/ before submission so Slurm can open the output files.
#SBATCH --job-name=lp_multidiscrete_ppo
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
if [[ ! -f "$PROJECT_DIR/hpc/sbatch_train_wider_positions_ppo.sh" ]]; then
  echo "ERROR: no SAiFE_gym launcher at $PROJECT_DIR. Set SAIFE_PROJECT_DIR or submit from the project root." >&2
  exit 1
fi
export OUTPUT_DIR=${OUTPUT_DIR:-experiments/results/wider_positions_ppo_multidiscrete/bg30000_sigma003/${SLURM_JOB_ID:-local}}

# Reuse the exact environment, resources at runtime, budget and resume handling.
# Source in this shell to preserve cluster module functions from the login shell.
# The last argument fixes this job to MultiDiscrete, including on resume.
source "$PROJECT_DIR/hpc/sbatch_train_wider_positions_ppo.sh" "$@" --action-mode structured
