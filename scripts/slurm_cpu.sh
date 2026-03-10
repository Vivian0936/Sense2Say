#!/bin/bash
#SBATCH --job-name=sense2say_cpu
#SBATCH --output=logs/slurm_cpu_%j.out
#SBATCH --error=logs/slurm_cpu_%j.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --time=4:00:00

set -e

WORK_DIR=/mnt/beegfs/projects/gen_rec_jth/Sense2Say
cd "$WORK_DIR"

mkdir -p logs

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lumos

echo "[CPU] Starting Step 1 (ConceptNet graph construction)..."
python pipeline.py --steps 1

echo "[CPU] Starting Step 3 (SODA retrieval)..."
python pipeline.py --steps 3

echo "[CPU] All CPU steps completed."
