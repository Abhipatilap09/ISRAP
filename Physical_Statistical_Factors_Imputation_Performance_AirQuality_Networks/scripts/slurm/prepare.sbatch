#!/bin/bash
#SBATCH --job-name=imp_prepare
#SBATCH --partition=compute1,compute2,compute3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Step 1: fixed splits and artificial gaps (run once).  Submit from the project folder:  sbatch scripts/slurm/prepare.sbatch
module load anaconda3/2024.10-1
eval "$(conda shell.bash hook)"
conda activate pm25
cd "$SLURM_SUBMIT_DIR"
python scripts/imputation/prepare.py
