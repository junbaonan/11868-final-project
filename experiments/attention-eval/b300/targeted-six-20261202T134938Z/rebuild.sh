#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "$0")" && pwd)
. "$r/run-environment.sh"
cd "$p/source"
sha256sum -c SOURCES.sha256 > "$r/source-verification.txt"
bash benchmark_attention_targeted/build.sh "$r"
(cd "$r" && find build -type f -name '*.so' -print0 | sort -z | xargs -0 sha256sum > build.sha256)
ldd "$r/build/memory_trace.so" > "$r/cupti-link.txt"
for so in "$r/build/flash_attention.so" "$r/build/minitorch/cuda_kernels/"*.so; do
    /usr/local/cuda-12.8/bin/cuobjdump --list-elf "$so"
done > "$r/native-architecture.txt"
