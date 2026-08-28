#!/bin/bash
#SBATCH --job-name=cheminfo_train
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1           # remove this line for CPU-only clusters

# Usage:
#   sbatch slurm/train_job.sh configs/schnet.yaml
#   sbatch slurm/train_job.sh configs/comenet.yaml
#
# All settings (model, targets, CV, scaling, uncertainty, output dir) come
# from the YAML config — no CLI flags needed.

CONFIG=${1:-configs/schnet.yaml}

PROJECT_DIR="$HOME/projects/Cheminfo"
cd "$PROJECT_DIR" || exit 1

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate cheminfo

mkdir -p slurm_logs

python scripts/run.py "$CONFIG"
