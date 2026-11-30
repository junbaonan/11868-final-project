#!/usr/bin/env bash
set -euo pipefail

MODE=${1:-smoke}
if [[ "$MODE" != smoke && "$MODE" != --validate ]]; then
    echo "Usage: bash experiments/run_flash_backward_smoke.sh [--validate]" >&2
    exit 2
fi
command -v nvcc >/dev/null || { echo "CUDA toolkit (nvcc) is required." >&2; exit 2; }
python -c 'import torch; assert torch.cuda.is_available(), "A CUDA GPU is required"'

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
REPORT=$(mktemp -d "$ROOT/experiments/backward-smoke-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Reports: $REPORT"
trap 'code=$?; echo "$code" > "$REPORT/exit-code.txt"' EXIT

printf 'mode=%s\n' "$MODE" > "$REPORT/environment.txt"
python --version >> "$REPORT/environment.txt" 2>&1
nvcc --version >> "$REPORT/environment.txt" 2>&1
nvidia-smi >> "$REPORT/environment.txt" 2>&1 || true
sha256sum src/flash_attention.cu minitorch/{tensor_ops,tensor_functions,cuda_kernel_ops}.py \
    experiments/{check_flash_backward_wiring,smoke_flash_attention_backward}.py \
    experiments/{check_flash_backward_validation,validate_flash_attention_backward}.py \
    > "$REPORT/source-sha256.txt"

python -u experiments/check_flash_backward_wiring.py 2>&1 | tee "$REPORT/cpu-wiring.log"
if [[ "$MODE" == --validate ]]; then
    python -u experiments/check_flash_backward_validation.py 2>&1 | tee "$REPORT/cpu-validation.log"
fi
bash -e compile_cuda.sh 2>&1 | tee "$REPORT/build.log"
python -u experiments/smoke_flash_attention_backward.py 2>&1 | tee "$REPORT/gpu-smoke.log"
if [[ "$MODE" == --validate ]]; then
    python -u experiments/validate_flash_attention_backward.py --output "$REPORT/validation" \
        2>&1 | tee "$REPORT/gpu-validation.log"
fi
echo "PASS: backward checks ($MODE)"
