#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "$0")/.." && pwd)
priv=${1:?private root}
repo=$(git -C "$run" rev-parse --show-toplevel)
results="$repo/experiments/attention-eval"
h100b="$results/h100-nvl/phase1-20261201T015719Z"
h100p="$results/h100-nvl/phase2-profile-20261201T160131Z"
b300="$results/b300/phase1-20261201T164827Z"
export MPLCONFIGDIR="$priv/cache/matplotlib"
p="$priv/venv/bin/python"
taskset -c 0 "$p" -B "$run/scripts/analyze.py" --h100-phase1 "$h100b" --h100-phase2 "$h100p" --b300-phase1 "$b300"
taskset -c 0 "$p" -B "$run/scripts/verify.py" "$priv" "$b300" "$h100p" "${@:2}"
