#!/bin/bash
#SBATCH --job-name=imp_deep
#SBATCH --partition=gpu1v100,gpu2v100,gpu1a100
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --array=1-60%8
#SBATCH --output=logs/%x_%A_%a.out
# Step 3b: BRITS and SAITS x 2 splits x 3 stations x 5 seeds (60 GPU tasks, at most 8 at a time).
# GRIN, TimeXer and Exformer: new_deep.sbatch (the TimeXer / Exformer results in the paper come from that job).
module load anaconda3/2024.10-1
eval "$(conda shell.bash hook)"
conda activate pm25
cd "$SLURM_SUBMIT_DIR"
IFS=, read METHOD SPLIT STATION SEED <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" scripts/slurm/runs_deep.txt)"
python scripts/imputation/run_method.py --method $METHOD --split $SPLIT --station $STATION --seed $SEED
