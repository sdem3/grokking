#!/usr/bin/env bash
#SBATCH --job-name=grokking
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
set -euo pipefail

notebook="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
shift
if [[ ! -f "$notebook" || "$notebook" != */code/*.ipynb ]]; then
    echo "Expected a notebook in code/: $notebook" >&2
    exit 1
fi

# Slurm may copy this script to its spool directory.
cd "$(dirname "$notebook")/.."
name=$(basename "$notebook" .ipynb)
mkdir -p runs
run=$(mktemp -d "$PWD/runs/${name}_${SLURM_JOB_ID:-local}_XXXXXX")
echo "$run"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export GROKKING_RUN="$run"
export GROKKING_NOTEBOOK="$notebook"

python -m papermill "$notebook" "$run/$name.ipynb" -k grokking "$@"
