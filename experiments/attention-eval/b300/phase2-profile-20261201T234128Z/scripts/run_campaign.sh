#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "$0")/.." && pwd)
priv=${1:?private root}
repo=$(git -C "$run" rev-parse --show-toplevel)
archive="$repo/experiments/attention-eval/b300/phase1-20261201T164827Z"
notes="$repo/log/2026-12-01-b300-phase2-progress.md"
p="$priv/venv/bin/python"
ncu="$priv/tools/opt/nvidia/nsight-compute/2026.1.1/ncu"
mapfile -t selection < "$priv/selected-nsys"
[[ -s "$run/metadata/pilot-approved.json" ]]
note() {
    printf '\n- %s — %s\n' "$(date -u +%FT%TZ)" "$*" >> "$notes"
}
trap 'status=$?; note "Campaign exited $status at line $LINENO. Preserve the private logs and resume validated missing cases." ' ERR
note "All eight Systems 2025.6.3 pilot captures passed. Running the one-metric Nsight Compute availability probe using scripts/counters.py."
if ! [[ -s "$run/metadata/counter-probe.json" ]]; then
    "$p" -B "$run/scripts/counters.py" "$priv" "$archive" "$ncu" > "$priv/counters.log" 2>&1
fi
counter_status=$("$p" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["hardware_counters"])' "$run/metadata/counter-probe.json")
note "Counter access result: $counter_status. Details in metadata/counter-probe.json. Starting the 128-case manifest via scripts/capture.py full. Pilot outputs will be reused."
"$p" -B "$run/scripts/capture.py" full --private "$priv" --archive "$archive"     --nsys "${selection[0]}" --tool-id "${selection[1]}" > "$priv/full.log" 2>&1
note "128 validated Systems captures complete. Starting CPU-only comparison and evidence checks."
