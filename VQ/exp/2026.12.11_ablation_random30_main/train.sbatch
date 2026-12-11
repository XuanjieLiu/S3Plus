#!/bin/bash
#SBATCH --job-name=elpis-laws
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --array=0-99%8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=20:00:00
#SBATCH --output=hpc_run_logs/elpis-laws-%A_%a.log
set -eu

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/VQ:$PWD" MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/elpis-laws-$SLURM_JOB_ID"
python_bin="$HOME/.conda/envs/xxxxj/bin/python"
groups=(order_a order_b main mixed all)
run=$((SLURM_ARRAY_TASK_ID / 5 + 1))
experiment="2026.12.11_ablation_random30_${groups[SLURM_ARRAY_TASK_ID % 5]}"
echo "experiment=$experiment run=$run commit=$(git rev-parse HEAD) host=$(hostname)"
"$python_bin" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name())'
"$python_bin" -u VQ/batch_train.py "$experiment" --run "$run"
"$python_bin" -u VQ/batch_other_task_eval.py "$experiment" --run "$run"
