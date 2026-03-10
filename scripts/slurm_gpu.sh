#!/bin/bash
#SBATCH --job-name=sense2say_gpu
#SBATCH --output=logs/slurm_gpu_%j.out
#SBATCH --error=logs/slurm_gpu_%j.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --nodelist=n3
#SBATCH --time=20:00:00

set -e

WORK_DIR=/mnt/beegfs/projects/gen_rec_jth/Sense2Say
cd "$WORK_DIR"

mkdir -p logs

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lumos

echo "[GPU] Starting Step 2 (concept refinement)..."
python pipeline.py --steps 2

echo "[GPU] Starting Step 4 (graph merge + filter)..."
python pipeline.py --steps 4

echo "[GPU] Starting Step 5 (inference selection)..."
python pipeline.py --steps 5

echo "[GPU] Starting Step 6 (response generation)..."
python pipeline.py --steps 6

echo "[GPU] All GPU steps completed."
