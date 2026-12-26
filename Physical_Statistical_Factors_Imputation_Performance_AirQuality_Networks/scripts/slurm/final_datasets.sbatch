#!/bin/bash
#SBATCH --job-name=imp_final_ds
#SBATCH --partition=compute1,compute2,compute3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Build the two final filled datasets (BRITS, GRIN), each the mean of its 5 runs.
module load anaconda3/2024.10-1
eval "$(conda shell.bash hook)"
conda activate pm25
cd "$SLURM_SUBMIT_DIR"
python scripts/imputation/final_datasets.py
