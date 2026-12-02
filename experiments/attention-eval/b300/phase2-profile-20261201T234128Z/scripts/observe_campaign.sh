#!/usr/bin/env bash
# Log durable capture checkpoints and run CPU-only analysis when all traces exist.
set -euo pipefail
run=$(cd "$(dirname "$0")/.." && pwd)
priv=${1:?private root}
repo=$(git -C "$run" rev-parse --show-toplevel)
notes="$repo/log/2026-12-01-b300-phase2-progress.md"
last=0
while [[ ! -s "$run/metadata/capture-matrix.json" ]]; do
    count=$(find "$run/nsys/events" -name validation.json | wc -l)
    if (( count / 20 > last / 20 )); then
        printf '\n- %s — %d/128 event sets validated. Latest checkpoint from private full.log: %s\n'             "$(date -u +%FT%TZ)" "$count" "$(tail -1 "$priv/full.log")" >> "$notes"
        last=$count
    fi
    if ! tmux has-session -t b300-phase2 2>/dev/null; then
        # Recheck the atomic gate in case the campaign exited just after publishing it.
        [[ -s "$run/metadata/capture-matrix.json" ]] || exit 1
        break
    fi
    sleep 15
done
bash "$run/scripts/run_analysis.sh" "$priv" > "$priv/analysis.log" 2>&1
printf '\n- %s — CPU comparison, figures, and full raw-to-CSV validation passed. Final scientific report and hashes follow.\n'     "$(date -u +%FT%TZ)" >> "$notes"
