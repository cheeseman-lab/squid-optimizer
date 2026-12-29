#!/bin/bash
#SBATCH --job-name=squid_optimizer
#SBATCH --partition=20
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

# Usage:
#   CONDA_ENV=brieflow BRIEFLOW_WORKFLOW=/path/to/brieflow/workflow \
#     sbatch run_score.sbatch report <acquisition folder> --fields 4 --out out/<name>
eval "$(conda shell.bash hook)" && conda activate "${CONDA_ENV:-brieflow}"
cd "$SLURM_SUBMIT_DIR"
PYTHONPATH=src python -m squid_optimizer.cli "$@" --jobs 4
