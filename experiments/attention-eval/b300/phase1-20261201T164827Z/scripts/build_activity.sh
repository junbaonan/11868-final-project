#!/usr/bin/env bash
set -euxo pipefail
source "$(dirname "$0")/env.sh"
g++ -std=c++17 -O2 -shared -fPIC -pthread -I"$BENCH_CUPTI_INCLUDE" -I"$CUDA_HOME/include" \
    -L"$BENCH_CUPTI_LIBRARY" -Wl,-rpath,"$BENCH_CUPTI_LIBRARY" benchmark_attention/kernel_trace.cpp \
    -lcupti -o benchmark_attention/build/sm_103/kernel_trace.so
taskset -c 64 "$py" -B -c 'from benchmark_forward.memory_profile import build_tracker; print(build_tracker())'
readelf -d benchmark_attention/build/sm_103/kernel_trace.so
readelf -d benchmark_forward/.build/memory_trace.so
sha256sum benchmark_attention/build/sm_103/*.so benchmark_forward/.build/memory_trace.so
