#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
stage="${1:?usage: run_stage.sh pilot|full}"
case "$stage" in
    pilot) runner_stage=--pilot-only; budget=900 ;;
    full) runner_stage=--pilot-verified; budget=10800 ;;
    *) exit 2 ;;
esac
set -x
(cd "$run" && sha256sum -c h100-protocol.sha256) > "$run/protocol-verification-$stage.log"
taskset -c 64 "$py" -B "$run/scripts/check_dispatch.py" "$stage" --output "$run" > "$run/dispatch-$stage.log" 2>&1
taskset -c 64 "$py" -B benchmark_attention/run.py --output "$run" --progress-log "$progress" \
    "$runner_stage" --seed 11111 --target-seconds 18 --budget-seconds "$budget" > "$run/orchestrator-$stage.log" 2>&1
taskset -c 64 "$py" -B "$run/scripts/verify_results.py" "$stage" --output "$run" --h100 "$h100" \
    > "$run/verify-$stage.log" 2>&1
