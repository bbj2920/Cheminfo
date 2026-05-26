#!/bin/bash
#SBATCH --job-name=cheminfo_array
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --error=slurm_logs/%x_%A_%a.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-5            # one task per model (6 models)

# Runs all 6 models in parallel as a SLURM job array.
# Adjust --array range if you add/remove models.
# Usage:
#   sbatch slurm/array_job.sh

MODELS=("rf" "xgboost" "schnet" "dimenet" "cgcnn" "mpnn")
CONFIGS=("configs/baseline.yaml" "configs/baseline.yaml" \
         "configs/schnet.yaml"   "configs/dimenet.yaml" \
         "configs/cgcnn.yaml"    "configs/mpnn.yaml")

MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}
TARGETS="Mw Mn comonomer_affinity"

PROJECT_DIR="$HOME/projects/Cheminfo"
cd "$PROJECT_DIR" || exit 1

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate cheminfo

mkdir -p slurm_logs

echo "Task $SLURM_ARRAY_TASK_ID: model=$MODEL config=$CONFIG"

python scripts/train.py \
    --model "$MODEL" \
    --target $TARGETS \
    --config "$CONFIG" \
    --xyz-dir data/xyz \
    --properties data/properties.csv \
    --cv loocv \
    --device cuda \
    --output-dir "results/${MODEL}/Mw_Mn_comonomer_affinity"
