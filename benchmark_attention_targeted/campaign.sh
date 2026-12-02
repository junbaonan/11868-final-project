#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run="$(realpath "$1")"
cpu="$2"
target="${3:-6900}"
progress="${PROGRESS_LOG:-$PWD/log/progress.md}"
export PROGRESS_LOG="$progress"
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF PYTORCH_NO_CUDA_MEMORY_CACHING CUDA_LAUNCH_BLOCKING
mkdir -p "$(dirname "$progress")"
record() {
    printf '\n- %s — %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$progress"
}
worker() {
    local label="$1"
    shift
    if [[ -f "$run/$label.done" ]]; then
        return
    fi
    local logfile="$run/$label.log"
    if [[ -e "$logfile" ]]; then
        logfile="$run/$label-retry-$(date -u +%Y%m%dT%H%M%SZ).log"
    fi
    local start="$(date +%s)"
    record "Started $label: taskset -c $cpu $(command -v python) benchmark_attention_targeted/run.py $1 $run ${*:2}; log $logfile."
    if taskset -c "$cpu" python benchmark_attention_targeted/run.py "$1" "$run" "${@:2}" > "$logfile" 2>&1; then
        local seconds="$(( $(date +%s) - start ))"
        printf '%s\n' "$seconds" > "$run/$label.done"
        record "Completed $label in ${seconds}s. Log: $logfile."
    else
        record "Failed $label after $(( $(date +%s) - start ))s. See $logfile."
        return 1
    fi
}
case "${4:-all}" in
    pilot|all)
        worker validation validate
        worker calibration calibrate
        worker pilot pilot
        worker plan plan --target-seconds "$target"
        record "Adaptive sample counts recorded in $run/sample-plan.json."
        ;;
    measure) ;;
    *) exit 2 ;;
esac
if [[ "${4:-all}" != pilot ]]; then
    test -f "$run/sample-plan.json"
    worker memory memory
    for rep in 0 1 2; do
        worker "timing-rep$rep" timing --repetition "$rep"
    done
    python benchmark_attention_targeted/summarize.py "$run"
    record "Verified raw coverage and regenerated summary and speedup tables in $run."
fi
