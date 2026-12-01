#!/usr/bin/env bash
set -euo pipefail
while true; do
    date -u +%FT%TZ
    nvidia-smi --query-gpu=pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used,utilization.gpu --format=csv,noheader
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    for pressure in cpu memory io; do
        printf 'pressure %s\n' "$pressure"
        cat "/proc/pressure/$pressure"
    done
    sleep 30
done
