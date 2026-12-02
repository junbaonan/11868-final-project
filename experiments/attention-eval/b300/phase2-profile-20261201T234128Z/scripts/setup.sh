#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "$0")/.." && pwd)
priv=${1:?private root}
repo=$(git -C "$run" rev-parse --show-toplevel)
archive="$repo/handoff/b300-phase1-20261201-logs-attempts-build"
cuda="$priv/tools/usr/local/cuda-12.9"
cd "$archive/toolkit/debs"
sha256sum -c ../debs.sha256
for package in cuda-{cccl,crt,cudart,cudart-dev,cuobjdump,driver-dev,nvcc,nvvm}-12-9_*.deb; do
    dpkg-deb -x "$package" "$priv/tools"
done
cd "$run/source"
"$cuda/bin/nvcc" --version
"$cuda/bin/nvcc" --list-gpu-code | rg -x sm_103
"$cuda/bin/nvcc" -O3 -arch=sm_103 --shared -Xcompiler=-fPIC src/flash_attention.cu -o "$priv/build/flash_attention.so"
"$cuda/bin/nvcc" -O3 -lineinfo -Xptxas=-v -arch=sm_103 --shared -Xcompiler=-fPIC benchmark_attention/resident.cu -o "$priv/build/resident.so"
(
    cd "$priv/build"
    sha256sum ./*.so
    for library in ./*.so; do
        "$cuda/bin/cuobjdump" --list-elf "$library" | tee /dev/stderr | rg sm_103 >/dev/null
        "$cuda/bin/cuobjdump" --dump-resource-usage "$library"
        ldd "$library"
    done
) > "$run/metadata/native-build.txt"
python -m venv --system-site-packages "$priv/venv"
"$priv/venv/bin/python" -m pip --disable-pip-version-check install --no-cache-dir 'numpy==2.3.5' 'matplotlib==3.10.7'
"$priv/venv/bin/python" -m pip --disable-pip-version-check check
