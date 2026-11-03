#!/bin/bash
#SBATCH --job-name=fa1-forward-check
#SBATCH --partition=GPU-shared
#SBATCH --gres=gpu:v100-16:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=forward-check-%j.out
set -euo pipefail
module load cuda/12.4.0
cd "$SLURM_SUBMIT_DIR"
# Reuse installed coursework dependencies read-only; do not alter that environment.
PROJECT_PYTHON=/jet/home/jnan/llmsys_hw2/.venv/bin/python
export OMP_NUM_THREADS=5
export PYTHONDONTWRITEBYTECODE=1
mkdir -p artifacts
nvidia-smi
nvcc --version
"$PROJECT_PYTHON" --version
bash -e compile_cuda.sh
"$PROJECT_PYTHON" -B experiments/check_attention_benchmark.py
"$PROJECT_PYTHON" -B experiments/test_project_flash_attention.py | tee "artifacts/correctness-${SLURM_JOB_ID}.log"
"$PROJECT_PYTHON" -B experiments/benchmark_attention_forward.py \
    --suite sweep --lengths 39 64 128 --warmup 1 --repeats 6 \
    --output-dir "artifacts/benchmark-${SLURM_JOB_ID}"
echo FORWARD_VALIDATION_COMPLETE
