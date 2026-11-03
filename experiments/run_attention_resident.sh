#!/usr/bin/env bash
# Build and test inside an existing GPU job.
set -euo pipefail

AR_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$AR_ROOT"
AR_PYTHON="$AR_ROOT/.venv/bin/python"
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Run this script inside your allocated PSC GPU job." >&2
    exit 2
fi
if [[ ! -x "$AR_PYTHON" ]]; then
    echo "Project Python is missing: $AR_PYTHON" >&2
    exit 2
fi
if ! command -v nvcc >/dev/null 2>&1; then
    echo "nvcc is missing. Load the CUDA module first." >&2
    exit 2
fi

AR_RUN_DIR="$(mktemp -d "$AR_ROOT/experiments/attention-resident-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
export AR_RUN_DIR
echo "Run directory: $AR_RUN_DIR"
ar_finish() {
    local code="$?"
    trap - EXIT
    printf '%s\n' "$code" > "$AR_RUN_DIR/exit-code.txt"
    if (( code != 0 )); then
        echo "Stopped with exit code $code. Logs: $AR_RUN_DIR" >&2
    fi
    exit "$code"
}
trap ar_finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_logged() {
    local stage="$1"
    shift
    set +e
    "$@" 2>&1 | tee "$AR_RUN_DIR/$stage.log"
    local codes=("${PIPESTATUS[@]}")
    set -e
    printf '%s\n' "${codes[0]}" > "$AR_RUN_DIR/$stage-exit-code.txt"
    printf '%s\n' "${codes[1]}" > "$AR_RUN_DIR/$stage-tee-exit-code.txt"
    if (( codes[0] != 0 )); then
        echo "$stage failed; see $AR_RUN_DIR/$stage.log" >&2
        return "${codes[0]}"
    fi
    if (( codes[1] != 0 )); then
        echo "Could not save the $stage log." >&2
        return "${codes[1]}"
    fi
}

# Save the exact source before building.
run_logged context timeout 90 "$AR_PYTHON" -B - <<'PY'
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

root = Path.cwd()
run = Path(os.environ["AR_RUN_DIR"])
names = [
    "compile_attention_resident.sh", "src/attention_resident.cu",
    "src/combine.cu", "src/softmax_kernel.cu", "src/flash_attention_forward.cu",
    "experiments/benchmark_attention_resident.py",
    "experiments/check_attention_resident.py",
    "experiments/run_attention_resident.sh",
    "experiments/ATTENTION_RESIDENT_BENCHMARK.md",
]
names += [str(p.relative_to(root)) for p in sorted((root / "src/includes").rglob("*"))
          if p.is_file()]
hashes = {}
for name in names:
    data = (root / name).read_bytes()
    target = run / "source" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(data)
    hashes[name] = hashlib.sha256(data).hexdigest()

def query(args):
    try:
        result = subprocess.run(args, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=15)
        return {"exit_code": result.returncode, "output": result.stdout.strip()}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": str(exc)}

context = {
    "started_at_utc": datetime.now(timezone.utc).isoformat(),
    "cwd": str(root), "hostname": platform.node(), "python": sys.version,
    "slurm_job_id": os.getenv("SLURM_JOB_ID"),
    "slurm_cpus_per_task": os.getenv("SLURM_CPUS_PER_TASK"),
    "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
    "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
    "source_sha256": hashes,
    "git_head": query(["git", "rev-parse", "HEAD"]),
    "git_status": query(["git", "status", "--short", "--branch"]),
    "nvcc": query(["nvcc", "--version"]),
    "gpu": query(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
    "planned_shapes": [[1, 8, n, 32] for n in (39, 64, 128, 256, 512, 1024)]
                      + [[128, 8, n, 32] for n in (39, 64, 128, 256, 512)],
    "warmup_per_method": 3, "repeats_per_method": 12,
    "command": [str(root / ".venv/bin/python"), "-u", "-B",
                "experiments/benchmark_attention_resident.py", "--suite", "all",
                "--warmup", "3", "--repeats", "12", "--output-dir", str(run / "results")],
}
with (run / "context.json").open("x") as stream:
    stream.write(json.dumps(context, indent=2) + "\n")
print("Saved source snapshots and run context.")
PY

run_logged build bash compile_attention_resident.sh
run_logged preflight timeout 90 "$AR_PYTHON" -u -B experiments/check_attention_resident.py

# Keep the built library and reject source changes during preparation.
run_logged build_verify timeout 90 "$AR_PYTHON" -B - <<'PY'
import hashlib
import json
import os
from pathlib import Path

root = Path.cwd()
run = Path(os.environ["AR_RUN_DIR"])
context = json.loads((run / "context.json").read_text())
for name, expected in context["source_sha256"].items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
        raise RuntimeError("Source changed during preparation: " + name)
library = root / "minitorch/cuda_kernels/attention_resident.so"
data = library.read_bytes()
artifact = run / "build-artifact"
artifact.mkdir()
with (artifact / library.name).open("xb") as stream:
    stream.write(data)
manifest = {"library": str(library), "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data)}
with (run / "build-artifact.json").open("x") as stream:
    stream.write(json.dumps(manifest, indent=2) + "\n")
print("Build artifact SHA256:", manifest["sha256"])
PY

run_logged benchmark "$AR_PYTHON" -u -B experiments/benchmark_attention_resident.py \
    --suite all --warmup 3 --repeats 12 --output-dir "$AR_RUN_DIR/results"

run_logged verify timeout 90 "$AR_PYTHON" -B - <<'PY'
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

root = Path.cwd()
run = Path(os.environ["AR_RUN_DIR"])
context = json.loads((run / "context.json").read_text())
for name, expected in context["source_sha256"].items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
        raise RuntimeError("Source changed during the experiment: " + name)
artifact = json.loads((run / "build-artifact.json").read_text())
if hashlib.sha256(Path(artifact["library"]).read_bytes()).hexdigest() != artifact["sha256"]:
    raise RuntimeError("The compiled library changed during the experiment")
for name in ("results.json", "results.csv", "results.md"):
    if not (run / "results" / name).is_file():
        raise RuntimeError("Missing report: " + name)
report = json.loads((run / "results/results.json").read_text())
cases = report.get("cases", [])
if (report.get("status") != "passed" or len(cases) != 11
        or any(case.get("status") != "passed" for case in cases)
        or [case.get("shape") for case in cases] != context["planned_shapes"]):
    raise RuntimeError("The benchmark did not pass all 11 planned shapes")
with (run / "completed.json").open("x") as stream:
    stream.write(json.dumps({"status": "passed", "completed_at_utc":
                            datetime.now(timezone.utc).isoformat()}, indent=2) + "\n")
print("PASS: all 11 shapes and source-integrity checks passed.")
PY

echo "Results: $AR_RUN_DIR/results/results.md"
