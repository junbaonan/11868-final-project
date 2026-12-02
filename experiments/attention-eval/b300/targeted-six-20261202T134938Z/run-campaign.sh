#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "$0")" && pwd)
. "$r/run-environment.sh"
project=/root/11868-final-project
h="$project/experiments/attention-eval/h100-nvl/targeted-six-20261202T014235Z"
cd "$p/source"
record() { printf '\n- %s — %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$PROGRESS_LOG"; }
trap 'record "Campaign launcher exited with status $? at line $LINENO. See $r/campaign-execution.log."' ERR
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF PYTORCH_NO_CUDA_MEMORY_CACHING CUDA_LAUNCH_BLOCKING
record "Starting isolated B300 campaign via $r/run-campaign.sh. CPU 4. Target 6900 seconds of timed rounds."
date -u +%FT%TZ > "$r/campaign-start.txt"
sha256sum -c SOURCES.sha256 > "$r/source-verification.txt"
(cd "$r" && sha256sum -c build.sha256)
python -m pip list --format=freeze --disable-pip-version-check > "$r/python-packages.txt"
python - <<'PY' > "$r/torch-build.txt"
import torch, numpy, numba, pycuda
print(torch.__version__, torch.version.cuda, torch.version.git_version)
assert torch.__version__ == '2.8.0+cu128'
assert (numpy.__version__, numba.__version__, pycuda.VERSION_TEXT) == ('2.3.5','0.63.1','2025.1.2')
print(torch.__config__.show())
PY
bash benchmark_attention_targeted/campaign.sh "$r" 4 6900 pilot > "$r/pilot-execution.log" 2>&1
python "$r/validate-and-plan.py" "$r" "$h" | tee -a "$PROGRESS_LOG"
if [[ ! -f "$r/memory.done" ]]; then
    start=$(date +%s)
    record "Started standalone warmed memory pass: taskset -c 4 python benchmark_attention_targeted/run.py memory $r"
    taskset -c 4 python benchmark_attention_targeted/run.py memory "$r" > "$r/memory.log" 2>&1
    printf '%s\n' "$(( $(date +%s) - start ))" > "$r/memory.done"
fi
python "$r/verify-memory.py" "$r" | tee -a "$PROGRESS_LOG"
record "Starting three independent timing repetitions via pinned campaign.sh measure. Validated all inputs, dispatch, correctness and memory."
bash benchmark_attention_targeted/campaign.sh "$r" 4 6900 measure > "$r/measurement-execution.log" 2>&1
date -u +%FT%TZ > "$r/campaign-end.txt"
