#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out="$(realpath "$1")/build"
cuda="${CUDA_HOME:-/usr/local/cuda}"
cupti="${CUPTI_HOME:-$cuda}"
cupti_lib="$cupti/lib64"
if [[ ! -f "$cupti_lib/libcupti.so" ]]; then
    cupti_lib="$cupti/lib"
fi
arch="$(python -c 'import torch; print("sm_%d%d" % torch.cuda.get_device_capability())')"
mkdir -p "$out/minitorch/cuda_kernels"
set -x
for name in combine softmax_kernel layernorm_kernel; do
    "$cuda/bin/nvcc" -O3 -arch="$arch" --shared -Xcompiler=-fPIC \
        "baseline/hw4/src/$name.cu" -o "$out/minitorch/cuda_kernels/$name.so"
done
"$cuda/bin/nvcc" -O3 -arch="$arch" --shared -Xcompiler=-fPIC \
    src/flash_attention.cu -o "$out/flash_attention.so"
g++ -std=c++17 -O2 -shared -fPIC -pthread \
    -I"$cupti/include" -I"$cuda/include" -L"$cupti_lib" -Wl,-rpath,"$cupti_lib" \
    benchmark_forward/memory_trace.cpp -lcupti -o "$out/memory_trace.so"
