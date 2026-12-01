#!/bin/bash -l
#SBATCH --job-name=wider_submit
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=00:05:00
#SBATCH --output=slurm-%j.out
#SBATCH --export=ALL

# Submit the training array, paired evaluation array and final comparison.
set -euo pipefail
cd "${SAIFE_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/..}}"
export SAIFE_PROJECT_DIR=$PWD
job=hpc/sbatch_wider_positions_ppo.sh
suite=all
smoke=()
output=${OUTPUT_DIR:-}
while (($#)); do
    case "$1" in
        --suite) suite=${2:?Expected a suite name}; shift 2 ;;
        --output-dir) output=${2:?Expected an output directory}; shift 2 ;;
        --smoke-test) smoke=(--smoke-test); shift ;;
        *) echo "Usage: $0 [--suite NAME] [--smoke-test] [--output-dir DIR]" >&2; exit 2 ;;
    esac
done
args=(--suite "$suite" "${smoke[@]}")
count=$(bash "$job" list "${args[@]}" --count)
limit=${MAX_CONCURRENT:-5}
[[ $limit =~ ^[1-9][0-9]*$ ]] || { echo "MAX_CONCURRENT must be positive." >&2; exit 2; }
mkdir -p logs
if [[ -z $output ]]; then
    mkdir -p experiments/results/wider_positions_ppo
    output=$(mktemp -d experiments/results/wider_positions_ppo/run_XXXXXXXX)
fi
args+=(--output-dir "$output")
array="0-$((count - 1))%$limit"
echo "Results under $output ($count training tasks)"
train=$(sbatch --parsable --job-name=wider_train --array="$array" "$job" train "${args[@]}")
echo "Training array ${train%%;*}"
evaluate=$(sbatch --parsable --job-name=wider_eval --array="$array" \
    --dependency="aftercorr:${train%%;*}" "$job" evaluate "${args[@]}")
echo "Evaluation array ${evaluate%%;*}"
summary=$(sbatch --parsable --job-name=wider_summary --dependency="afterok:${evaluate%%;*}" \
    --cpus-per-task=1 --time=00:10:00 "$job" summarize "${args[@]}")
echo "Summary job ${summary%%;*}"
