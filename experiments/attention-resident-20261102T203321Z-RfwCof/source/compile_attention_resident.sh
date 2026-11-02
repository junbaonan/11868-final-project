#!/usr/bin/env bash
set -euo pipefail

resident_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
resident_output_dir="$resident_root/minitorch/cuda_kernels"
resident_output="$resident_output_dir/attention_resident.so"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "nvcc was not found. Load your CUDA module first." >&2
    exit 1
fi
for resident_source in attention_resident.cu combine.cu softmax_kernel.cu flash_attention_forward.cu; do
    if [[ ! -f "$resident_root/src/$resident_source" ]]; then
        echo "Missing source: $resident_root/src/$resident_source" >&2
        exit 1
    fi
done

mkdir -p "$resident_output_dir"
resident_temporary="$(mktemp "$resident_output_dir/.attention_resident.so.XXXXXX")"
trap 'rm -f -- "$resident_temporary"' EXIT

# Include existing kernels and leave their original libraries alone.
resident_args=(
    -std=c++17 -O3 -lineinfo -Xcompiler -fPIC --shared
    -gencode arch=compute_70,code=sm_70
    -gencode arch=compute_70,code=compute_70
    "$resident_root/src/attention_resident.cu"
    -o "$resident_temporary"
)
nvcc --version
printf 'Build command: nvcc'
printf ' %q' "${resident_args[@]}"
printf '\n'
nvcc "${resident_args[@]}"
mv -f -- "$resident_temporary" "$resident_output"
trap - EXIT
printf 'Built: %s\n' "$resident_output"
