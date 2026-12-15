#!/bin/bash
#SBATCH --job-name=cheminfo_array
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --error=slurm_logs/%x_%A_%a.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-7            # one task per model (8 models)

# Runs all 8 models in parallel as a SLURM job array.
# Each task reads everything (model, targets, CV, output dir) from its YAML.
# Adjust --array range if you add/remove models.
# Usage:
#   sbatch slurm/array_job.sh

CONFIGS=(
    "configs/baseline.yaml"    # 0  rf
    "configs/baseline.yaml"    # 1  xgboost  (model.name disambiguates inside YAML)
    "configs/schnet.yaml"      # 2
    "configs/dimenet.yaml"     # 3
    "configs/cgcnn.yaml"       # 4
    "configs/mpnn.yaml"        # 5
    "configs/spherenet.yaml"   # 6
    "configs/comenet.yaml"     # 7
)

CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}

PROJECT_DIR="$HOME/projects/Cheminfo"
cd "$PROJECT_DIR" || exit 1

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate cheminfo

mkdir -p slurm_logs

echo "Task $SLURM_ARRAY_TASK_ID: config=$CONFIG"

python scripts/run.py "$CONFIG"
