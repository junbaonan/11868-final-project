#!/usr/bin/env bash
# Resume missing, validated Nsight timeline cases in a dedicated Phase 2 directory.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
project=$PWD
run=$(realpath "${1:?Pass the Phase 2 output directory}")
archive=$(realpath "${2:?Pass the Phase 1 archive directory}")
cpu=${3:-0}
scratch=$(cat "$run/metadata/scratch-path.txt")
cuda=/usr/local/cuda
nsys=/opt/nvidia/nsight-compute/2025.1.1/host/target-linux-x64/nsys
py="$run/build/venv/bin/python"
clean=(env -i "HOME=$scratch/home" "TMPDIR=$scratch/tmp"
       "XDG_CACHE_HOME=$scratch/cache" "XDG_CONFIG_HOME=$scratch/config"
       "PATH=$cuda/bin:/usr/bin:/bin" LC_ALL=C.UTF-8 CUDA_VISIBLE_DEVICES=0)
worker=("$py" -B "$project/benchmark_attention/profile_case.py"
        --build-dir "$run/build" --input-manifest "$archive/input-manifest.json" --warmups 3)
notes=log/progress-2026-12-01-runpod-restart.md

if [[ ! -s "$run/metadata/pilot-approved.json" ]]; then
    echo 'Pilot validation gate missing' >&2
    exit 1
fi

telemetry() {
    local stage="$1" tag="$2"
    date -u +%FT%TZ
    printf '%s %s\n' "$tag" "$stage"
    nvidia-smi --query-gpu=utilization.gpu,memory.free,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw --format=csv
    if [[ "$tag" == b16-n1024-*-host-training-* ]]; then
        cat /proc/pressure/{cpu,memory}
        for path in /sys/fs/cgroup/{cpu,memory}.pressure; do
            if [[ -r "$path" ]]; then cat "$path"; fi
        done
    fi
}

capture() {
    local b="$1" n="$2" method="$3" scope="$4" phase="$5" rep="$6"
    local tag="b${b}-n${n}-${method}-${scope}-${phase}-r${rep}"
    local raw="$scratch/$tag" attempt status
    if [[ -s "$run/nsys/events/$tag/validation.json" && -s "$raw.nsys-rep" ]]; then
        printf '%s existing %s\n' "$(date -u +%FT%TZ)" "$tag"
        return
    fi
    # Preserve failed raw attempts. Retrying the downstream exporter uses the successful raw trace.
    if [[ ! -s "$raw.sqlite" && ! -f "$raw.captured" ]]; then
        if [[ -e "$raw.nsys-rep" || -e "$raw.log" ]]; then
            attempt=$(mktemp -d "$scratch/failed-$tag.XXXXXXXX")
            for file in "$raw".*; do [[ ! -e "$file" ]] || mv "$file" "$attempt/"; done
        fi
        telemetry before "$tag" > "$run/metadata/$tag-telemetry.txt"
        "${clean[@]}" timeout --kill-after=10s 120s taskset -c "$cpu" "$nsys" profile \
            --trace=cuda,nvtx --sample=none --cpuctxsw=none \
            --capture-range=cudaProfilerApi --capture-range-end=stop --export=none \
            --output="$raw" "${worker[@]}" --batch "$b" --length "$n" --method "$method" \
            --scope "$scope" --phase "$phase" --metadata "$run/metadata/$tag.json" > "$raw.log" 2>&1
        touch "$raw.captured"
        telemetry after "$tag" >> "$run/metadata/$tag-telemetry.txt"
    fi
    if [[ ! -s "$raw.sqlite" ]]; then
        "${clean[@]}" "$nsys" export --type=sqlite --output="$raw.sqlite" "$raw.nsys-rep" > "$raw-export.log" 2>&1
    fi
    "$py" -B benchmark_attention/export_profile_events.py --sqlite "$raw.sqlite" \
        --metadata "$run/metadata/$tag.json" --output "$run/nsys/events/$tag"
    printf '%s validated %s\n' "$(date -u +%FT%TZ)" "$tag"
}

trap 'status=$?; printf "\n- %s — Capture worker stopped with status %s on command `%s`. Raw attempts are in private scratch.\n" "$(date -u +%FT%TZ)" "$status" "$BASH_COMMAND" >> "$notes"' ERR
for shape in '1 39' '1 1024' '16 1024'; do
    read -r b n <<< "$shape"
    for group in resident-forward resident-backward resident-training host-forward host-training; do
        for method in v1 v2 math efficient; do
            capture "$b" "$n" "$method" "${group%-*}" "${group#*-}" 0
        done
    done
    printf '\n- %s — Completed and checked the 20 primary B%s/N%s capture exports.\n' "$(date -u +%FT%TZ)" "$b" "$n" >> "$notes"
done
for method in v2 math efficient v1; do capture 16 1024 "$method" host training 1; done
for method in math efficient v1 v2; do capture 16 1024 "$method" host training 2; done
printf '\n- %s — Completed the eight additional B16/N1024 host training captures and exports.\n' "$(date -u +%FT%TZ)" >> "$notes"
