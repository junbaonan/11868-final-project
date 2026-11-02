#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source_file="$project_dir/src/flash_attention_forward.cu"
output_dir="$project_dir/minitorch/cuda_kernels"
output_file="$output_dir/flash_attention_forward.so"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "nvcc was not found. Load your CUDA module first." >&2
    exit 1
fi
if [[ ! -f "$source_file" ]]; then
    echo "Missing source: $source_file" >&2
    exit 1
fi

mkdir -p "$output_dir"
temporary_file="$(mktemp "$output_dir/.flash_attention_forward.so.XXXXXX")"
trap 'rm -f -- "$temporary_file"' EXIT

# Keep the previous library if this build fails.
build_args=(
    -std=c++17
    -O3
    -lineinfo
    -Xcompiler -fPIC
    --shared
    -gencode arch=compute_70,code=sm_70
    -gencode arch=compute_70,code=compute_70
    "$source_file"
    -o "$temporary_file"
)

nvcc --version
printf 'Build command: nvcc'
printf ' %q' "${build_args[@]}"
printf '\n'
nvcc "${build_args[@]}"
mv -f -- "$temporary_file" "$output_file"
trap - EXIT
printf 'Built: %s\n' "$output_file"
