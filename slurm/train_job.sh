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
#   sbatch slurm/train_job.sh schnet Mw configs/schnet.yaml
#   sbatch slurm/train_job.sh rf "Mw Mn" configs/baseline.yaml

MODEL=${1:-schnet}
TARGETS=${2:-Mw}
CONFIG=${3:-configs/schnet.yaml}
CV=${4:-loocv}

PROJECT_DIR="$HOME/projects/Cheminfo"
cd "$PROJECT_DIR" || exit 1

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate cheminfo

mkdir -p slurm_logs

python scripts/train.py \
    --model "$MODEL" \
    --target $TARGETS \
    --config "$CONFIG" \
    --xyz-dir data/xyz \
    --properties data/properties.csv \
    --cv "$CV" \
    --device cuda \
    --output-dir "results/${MODEL}/$(echo $TARGETS | tr ' ' '_')"
