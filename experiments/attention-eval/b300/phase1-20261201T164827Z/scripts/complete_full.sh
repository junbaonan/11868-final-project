#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
bash "$run/scripts/run_stage.sh" full > "$run/stage-full.log" 2>&1
taskset -c 64 "$run/.analysis-venv/bin/python" -B "$run/scripts/analyze.py" --output "$run" --h100 "$h100" > "$run/analysis.log" 2>&1
