#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$CUDA_HOME/bin/nvcc" --version
"$CUDA_HOME/bin/nvcc" --list-gpu-code | grep -Fx sm_103
bash -x benchmark_attention/setup.sh > "$run/setup.log" 2>&1
"$py" -m pip check > "$run/pip-check.txt"
"$py" -m pip freeze --all > "$run/python-freeze.txt"
dpkg-query -W libc6 gcc g++ > "$run/system-toolchain.txt"
for library in flash_attention resident; do
    "$CUDA_HOME/bin/cuobjdump" -lelf "benchmark_attention/build/sm_103/$library.so"
done > "$run/native-architecture.txt"
taskset -c 64 "$py" -B experiments/smoke_flash_attention_backward.py > "$run/minitorch-smoke.log" 2>&1
