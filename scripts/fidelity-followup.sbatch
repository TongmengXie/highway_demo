#!/bin/bash -l
#SBATCH --job-name=highway-fidelity
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
set -e -o pipefail
module load PyTorch/2.6.0-foss-2024a matplotlib/3.9.2-gfbf-2024a
export PYTHONPATH=".deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
python -u -m demo.fidelity_followup --out "$1"
