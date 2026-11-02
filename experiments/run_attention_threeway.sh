#!/usr/bin/env bash
# Run both batch-size sweeps inside an existing GPU job.
set -euo pipefail

ATTN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ATTN_ROOT"
ATTN_PYTHON="$ATTN_ROOT/.venv/bin/python"
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Run this script inside your allocated PSC GPU job." >&2
    exit 2
fi
if [[ ! -x "$ATTN_PYTHON" ]]; then
    echo "Project Python is missing: $ATTN_PYTHON" >&2
    exit 2
fi

ATTN_RUN_DIR="$(mktemp -d "$ATTN_ROOT/experiments/attention-threeway-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
export ATTN_RUN_DIR
echo "Run directory: $ATTN_RUN_DIR"
trap 'ATTN_EXIT_CODE=$?; printf "%s\n" "$ATTN_EXIT_CODE" > "$ATTN_RUN_DIR/exit-code.txt"; exit "$ATTN_EXIT_CODE"' EXIT

# Check the project Python on this node before loading CUDA.
set +e
timeout 90 "$ATTN_PYTHON" -u -B experiments/check_attention_benchmark.py \
    2>&1 | tee "$ATTN_RUN_DIR/preflight.log"
ATTN_PREFLIGHT_CODES=("${PIPESTATUS[@]}")
set -e
printf '%s\n' "${ATTN_PREFLIGHT_CODES[0]}" > "$ATTN_RUN_DIR/preflight-exit-code.txt"
if (( ATTN_PREFLIGHT_CODES[0] != 0 )); then
    echo "CPU preflight failed or timed out; see $ATTN_RUN_DIR/preflight.log" >&2
    exit "${ATTN_PREFLIGHT_CODES[0]}"
fi
if (( ATTN_PREFLIGHT_CODES[1] != 0 )); then
    echo "Could not save the CPU preflight log." >&2
    exit "${ATTN_PREFLIGHT_CODES[1]}"
fi

"$ATTN_PYTHON" -B - <<'PY'
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

root = Path.cwd()
run = Path(os.environ["ATTN_RUN_DIR"])
source = run / "source"
source.mkdir()
hashes = {}
for name in ("benchmark_attention_forward.py", "check_attention_benchmark.py",
             "run_attention_threeway.sh", "ATTENTION_FORWARD_BENCHMARK.md"):
    data = (root / "experiments" / name).read_bytes()
    (source / name).write_bytes(data)
    hashes[name] = hashlib.sha256(data).hexdigest()

def query(args):
    try:
        result = subprocess.run(args, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=20)
        return {"exit_code": result.returncode, "output": result.stdout.strip()}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": str(exc)}

context = {
    "started_at_utc": datetime.now(timezone.utc).isoformat(),
    "cwd": str(root), "hostname": platform.node(), "python": sys.version,
    "slurm_job_id": os.getenv("SLURM_JOB_ID"),
    "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
    "source_sha256": hashes,
    "git_head": query(["git", "rev-parse", "HEAD"]),
    "git_status": query(["git", "status", "--short", "--branch"]),
    "nvcc": query(["nvcc", "--version"]),
    "gpu": query(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
    "planned_sweeps": {"batch_1": [39, 64, 128, 256, 512, 1024],
                       "batch_128": [39, 64, 128, 256, 512]},
    "warmup_per_method": 3, "repeats_per_method": 12,
}
(run / "context.json").write_text(json.dumps(context, indent=2) + "\n")
PY

run_sweep() {
    local batch="$1"
    shift
    local directory="$ATTN_RUN_DIR/batch_$batch"
    mkdir "$directory"
    set +e
    "$ATTN_PYTHON" -u -B experiments/benchmark_attention_forward.py \
        --suite sweep --sweep-batch-size "$batch" --lengths "$@" \
        --warmup 3 --repeats 12 --output-dir "$directory/results" \
        2>&1 | tee "$directory/run.log"
    local codes=("${PIPESTATUS[@]}")
    set -e
    printf '%s\n' "${codes[0]}" > "$directory/exit-code.txt"
    printf '%s\n' "${codes[1]}" > "$directory/tee-exit-code.txt"
    if (( codes[0] != 0 )); then
        echo "Batch $batch failed; reports and logs are in $directory" >&2
        return "${codes[0]}"
    fi
    if (( codes[1] != 0 )); then
        echo "Could not save the batch $batch log." >&2
        return "${codes[1]}"
    fi
}

run_sweep 1 39 64 128 256 512 1024
run_sweep 128 39 64 128 256 512

"$ATTN_PYTHON" -B - <<'PY'
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path

run = Path(os.environ["ATTN_RUN_DIR"])
snapshot_hash = hashlib.sha256(
    (run / "source" / "benchmark_attention_forward.py").read_bytes()).hexdigest()
spec = importlib.util.spec_from_file_location(
    "attention_summary", run / "source" / "benchmark_attention_forward.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)
cases, rows, fields = [], [], None
for batch, expected_count in ((1, 6), (128, 5)):
    results = run / f"batch_{batch}" / "results"
    report = json.loads((results / "results.json").read_text())
    if report["sha256"]["experiments/benchmark_attention_forward.py"] != snapshot_hash:
        raise RuntimeError("Benchmark source changed after the run snapshot")
    if (report["methods"] != ["unfused", "fused", "flash"]
            or report["dtype"] != "float32" or report["warmup_per_method"] != 3
            or report["repeats_per_method"] != 12):
        raise RuntimeError(f"Batch {batch} used an unexpected benchmark configuration")
    lengths = [39, 64, 128, 256, 512, 1024] if batch == 1 else [39, 64, 128, 256, 512]
    if [case["shape"] for case in report["cases"]] != [[batch, 8, n, 32] for n in lengths]:
        raise RuntimeError(f"Batch {batch} contains unexpected shapes")
    if (report["status"] != "passed" or report["passed_cases"] != expected_count
            or len(report["cases"]) != expected_count
            or any(case["status"] != "passed" for case in report["cases"])):
        raise RuntimeError(f"Batch {batch} did not complete all selected cases")
    cases.extend(report["cases"])
    with (results / "results.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        if fields is not None and reader.fieldnames != fields:
            raise RuntimeError("CSV columns differ between sweeps")
        fields = reader.fieldnames
        batch_rows = list(reader)
        if len(batch_rows) != expected_count or any(row["status"] != "passed" for row in batch_rows):
            raise RuntimeError(f"Batch {batch} CSV is incomplete")
        rows.extend(batch_rows)

table = benchmark.result_table({"cases": cases})
with (run / "summary.csv").open("x", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
with (run / "summary.md").open("x") as stream:
    stream.write("# Three-way attention forward benchmark\n\n")
    stream.write("Status: passed (11/11 shapes)\n\n" + table + "\n\n")
    stream.write("Times include allocation, CPU/GPU transfers, masking and output merging. "
                 "They are not isolated kernel times or full-training speedups. "
                 "Compare length trends only within the same batch size.\n\n")
    stream.write("Raw reports: [B=1](batch_1/results/results.json), "
                 "[B=128](batch_128/results/results.json).\n")
print(table)
print(f"Combined reports: {run / 'summary.md'} and {run / 'summary.csv'}")
PY

echo "PASS: both sweeps completed. Results: $ATTN_RUN_DIR"
