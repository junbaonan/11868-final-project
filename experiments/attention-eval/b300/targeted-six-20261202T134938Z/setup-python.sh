#!/usr/bin/env bash
set -euo pipefail
p=/root/targeted-six-pinned.Ravvry
python -m venv --system-site-packages "$p/venv"
CUDA_ROOT=/usr/local/cuda-12.8 PATH="/usr/local/cuda-12.8/bin:$PATH" \
    "$p/venv/bin/python" -m pip --isolated install --index-url https://pypi.org/simple \
    -c "$p/source/benchmark_attention_targeted/constraints.txt" \
    -r "$p/source/benchmark_attention_targeted/requirements.txt" \
    llvmlite Mako pytools siphash24
