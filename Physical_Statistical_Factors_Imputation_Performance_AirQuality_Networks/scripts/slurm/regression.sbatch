#!/bin/bash
#SBATCH --job-name=imp_regr
#SBATCH --partition=compute1,compute2,compute3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --array=1-6
#SBATCH --output=logs/%x_%A_%a.out
# Same-hour regression (neighbours, weather, calendar), both splits, three stations (6 CPU tasks).
module load anaconda3/2024.10-1
eval "$(conda shell.bash hook)"
conda activate pm25
cd "$SLURM_SUBMIT_DIR"
IFS=, read METHOD SPLIT STATION SEED <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" scripts/slurm/runs_regression.txt)"
python scripts/imputation/run_method.py --method $METHOD --split $SPLIT --station $STATION --seed $SEED
