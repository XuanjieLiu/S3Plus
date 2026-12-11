#!/bin/bash
#SBATCH --job-name=elpis-laws
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --array=0-3%2
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00
#SBATCH --output=hpc_run_logs/elpis-laws-%A_%a.log
set -eu

cd "$SLURM_SUBMIT_DIR"
if [[ $# == 0 ]]; then
    exec srun --ntasks=2 --gpus-per-task=1 --gpu-bind=single:1 \
        bash VQ/exp/2026.12.11_ablation_random30_main/train.sbatch worker
fi
export PYTHONPATH="$PWD/VQ:$PWD" MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/elpis-laws-$SLURM_JOB_ID"
python_bin="$HOME/.conda/envs/xxxxj/bin/python"
groups=(order_a order_b main mixed all)
worker=$((2 * SLURM_ARRAY_TASK_ID + SLURM_PROCID))
"$python_bin" -c 'import torch; assert torch.cuda.device_count() == 1, "Expected one assigned GPU"; print(torch.cuda.get_device_name())'
for ((item=worker; item<100; item+=8)); do
    run=$((item / 5 + 1))
    experiment="2026.12.11_ablation_random30_${groups[item % 5]}"
    echo "experiment=$experiment run=$run commit=$(git rev-parse HEAD) host=$(hostname) gpu=$CUDA_VISIBLE_DEVICES"
    "$python_bin" -u VQ/batch_train.py "$experiment" --run "$run"
    "$python_bin" -u VQ/batch_other_task_eval.py "$experiment" --run "$run"
done
