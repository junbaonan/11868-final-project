#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
here="$PWD/benchmark_attention"
venv="${BENCH_VENV:-$here/.venv}"
cuda="${CUDA_HOME:-/usr/local/cuda}"
if [[ ! -x "$venv/bin/python" ]]; then
    "${PYTHON:-python3}" -m venv --system-site-packages "$venv"
fi
python="$venv/bin/python"
if ! "$python" -c 'import torch; assert torch.cuda.is_available(); x = torch.ones(1, device="cuda"); x.add_(1); torch.cuda.synchronize()'; then
    "$python" -m pip install --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}" "torch==${TORCH_VERSION:-2.8.0}"
fi
"$python" -m pip install -r "$here/requirements.txt"
"$python" -m pip check
arch="$("$python" -c 'import torch; a,b=torch.cuda.get_device_capability(); print(f"sm_{a}{b}")')"
"$cuda/bin/nvcc" --list-gpu-code | grep -Fx "$arch"
build="$here/build/$arch"
mkdir -p "$build" minitorch/cuda_kernels
set -x
for name in combine flash_attention softmax_kernel layernorm_kernel; do
    "$cuda/bin/nvcc" -O3 -arch="$arch" --shared -Xcompiler=-fPIC "src/$name.cu" -o "$build/$name.so.tmp"
    mv "$build/$name.so.tmp" "$build/$name.so"
    install -m 755 "$build/$name.so" "minitorch/cuda_kernels/$name.so"
done
"$cuda/bin/nvcc" -O3 -lineinfo -Xptxas=-v -arch="$arch" --shared -Xcompiler=-fPIC "$here/resident.cu" -o "$build/resident.so.tmp"
mv "$build/resident.so.tmp" "$build/resident.so"
g++ -std=c++17 -O2 -shared -fPIC -pthread -I"$cuda/include" -L"$cuda/lib64" \
    -Wl,-rpath,"$cuda/lib64" "$here/kernel_trace.cpp" -lcupti -o "$build/kernel_trace.so"
