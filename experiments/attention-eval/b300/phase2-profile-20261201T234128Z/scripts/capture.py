"""Run checkpointed, validated CUDA/NVTX captures in the archived H100 protocol."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone

RUN = Path(__file__).resolve().parents[1]
SOURCE = RUN / "source/benchmark_attention"
sys.path.insert(0, str(SOURCE))
from export_profile_events import TABLES, fields_and_rows, validate_events

SHAPES = ((1, 39), (1, 1024), (16, 1024), (1, 2048), (128, 39), (32, 2048))
METHODS = ("v1", "v2", "math", "efficient")
GROUPS = (("resident", "forward"), ("resident", "backward"), ("resident", "training"),
          ("host", "forward"), ("host", "training"))
PILOT = (
    (1, 39, "v1", "resident", "forward", 0),
    (1, 39, "v2", "resident", "backward", 0),
    (1, 39, "efficient", "host", "training", 0),
    (1, 2048, "v1", "resident", "forward", 0),
    (128, 39, "efficient", "resident", "training", 0),
    (32, 2048, "v2", "resident", "backward", 0),
    (32, 2048, "math", "host", "training", 0),
    (16, 1024, "v2", "host", "training", 0),
)
STATS = ("cuda_gpu_kern_gb_sum", "cuda_gpu_mem_time_sum", "cuda_gpu_mem_size_sum", "cuda_api_sum")
LOSS = re.compile(r"(?:dropped|lost|discarded)\s+[1-9]\d*\s+(?:records|events|activities)|"
                  r"[1-9]\d*\s+(?:CUDA\s+)?(?:records|events|activities)\s+(?:dropped|lost|discarded)|"
                  r"CUPTI_ERROR|CUDA tracing (?:is )?(?:unavailable|not supported|disabled)|"
                  r"collect(?:or|ion).*?(?:overflow|data loss)", re.I)


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def tag(case):
    b, n, method, scope, phase, rep = case
    return f"b{b}-n{n}-{method}-{scope}-{phase}-r{rep}"


def matrix():
    yield from ((b, n, m, s, p, 0) for b, n in SHAPES for s, p in GROUPS for m in METHODS)
    yield from ((16, 1024, m, "host", "training", 1) for m in ("v2", "math", "efficient", "v1"))
    yield from ((16, 1024, m, "host", "training", 2) for m in ("math", "efficient", "v1", "v2"))


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def execute(command, log, env, timeout=120):
    with log.open("w") as f:
        f.write("$ " + subprocess.list2cmdline([str(x) for x in command]) + "\n")
        f.flush()
        subprocess.run(command, check=True, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)


def validate_raw(database, capture_log, export_log, metadata):
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        assert db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for name in sorted(t for t in tables if t.startswith("DIAGNOSTIC")):
            assert re.fullmatch(r"[A-Z_0-9]+", name)
            for row in db.execute(f"SELECT * FROM {name}"):
                text = " ".join(str(value) for value in row)
                assert not LOSS.search(text), text
        exported = {kind: fields_and_rows(db, kind, tables) for kind in TABLES}
    for log in (capture_log, export_log):
        diagnostic = LOSS.search(log.read_text(errors="replace"))
        assert diagnostic is None, f"Trace diagnostics report failure or record loss in {log}: {diagnostic}"
    events = {kind: data for kind, (_, data) in exported.items()}
    validate_events(events, metadata)
    return exported


def duration(rows):
    total = end = 0
    for row in sorted(rows, key=lambda r: r["start"]):
        total += max(0, row["end"] - max(end, row["start"]))
        end = max(end, row["end"])
    return total / 1e6


def telemetry(env):
    keys = "utilization.gpu,memory.free,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw"
    return {"time_utc": stamp(), "gpu_csv": subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={keys}", "--format=csv"], env=env, text=True).strip(),
        "cpu_pressure": Path("/sys/fs/cgroup/cpu.pressure").read_text().strip()}


def capture(case, args, env, phase1):
    b, n, method, scope, phase, _ = case
    name = tag(case)
    raw = args.private / "raw" / args.tool_id / name
    raw.mkdir(parents=True, exist_ok=True)
    public = RUN / "nsys/events" / name
    metadata_file = RUN / "metadata" / f"{name}.json"
    checkpoint = public / "validation.json"
    if checkpoint.exists():
        val = json.loads(checkpoint.read_text())
        assert val["tool_id"] == args.tool_id
        return val
    report = raw / "capture.nsys-rep"
    database = raw / "capture.sqlite"
    log = raw / "capture.log"
    export_log = raw / "export.log"
    before, after = raw / "telemetry-before.json", raw / "telemetry-after.json"
    if not (report.exists() and (raw / "successful-capture").exists()):
        for child in list(raw.iterdir()):
            attempts = raw / "attempts" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            if child.name != "attempts":
                attempts.mkdir(parents=True, exist_ok=True)
                child.rename(attempts / child.name)
        write_json(before, telemetry(env))
        if b == 32 and n == 2048:
            free = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                       "--format=csv,noheader,nounits"], env=env, text=True).splitlines()[0])
            assert free >= 40 * 1024, f"Need 40 GiB free for the selected large shape, have {free} MiB"
        command = ["taskset", "-c", "64", args.nsys, "profile", "--trace=cuda,nvtx", "--sample=none",
                   "--cpuctxsw=none", "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                   "--export=none", f"--output={raw / 'capture'}", *args.nsys_option,
                   args.private / "venv/bin/python", "-B", SOURCE / "profile_case.py",
                   "--build-dir", args.private / "build", "--input-manifest", args.archive / "input-manifest.json",
                   "--warmups", "3", "--batch", str(b), "--length", str(n), "--method", method, "--scope", scope,
                   "--phase", phase, "--metadata", metadata_file]
        execute(command, log, env)
        write_json(after, telemetry(env))
        assert report.stat().st_size > 0
        (raw / "successful-capture").touch()
    if not (raw / "successful-export").exists():
        execute([args.nsys, "export", "--force-overwrite=true", "--type=sqlite", f"--output={database}", report],
                export_log, env)
        (raw / "successful-export").touch()
    metadata = json.loads(metadata_file.read_text())
    exported = validate_raw(database, log, export_log, metadata)
    kernel_ms = duration(exported["kernels"][1])
    prior = phase1[metadata["case"]["name"], method, scope, phase]
    ratio = kernel_ms / float(prior["kernel_active_ms"])
    output = public.with_suffix(".partial")
    if output.exists():
        shutil.rmtree(output)
    output.mkdir()
    for kind, (fields, rows) in exported.items():
        with (output / f"{kind}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(rows)
    counts = {kind: len(rows) for kind, (_, rows) in exported.items()}
    result = {"counts": counts, "tool_id": args.tool_id, "kernel_active_ms": kernel_ms,
              "phase1_kernel_active_ms": float(prior["kernel_active_ms"]), "ratio": ratio,
              "sqlite_quick_check": "ok", "loss_diagnostic": "none detected"}
    write_json(output / "validation.json", result)
    output.rename(public)
    write_json(RUN / "metadata" / f"{name}-telemetry.json",
               {k: json.loads(path.read_text()) for k, path in (("before", before), ("after", after))})
    print(stamp(), name, counts, f"phase1 activity ratio={ratio:.3f}", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("compat", "pilot", "full"))
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--nsys", type=Path, required=True)
    p.add_argument("--tool-id", required=True)
    p.add_argument("--nsys-option", action="append", default=[])
    args = p.parse_args()
    qualification = RUN / "metadata/validation/qualification.json"
    assert json.loads(qualification.read_text())["dispatch_checks"] == 60
    env = {"HOME": str(args.private / "home"), "TMPDIR": str(args.private / "tmp"),
           "XDG_CACHE_HOME": str(args.private / "cache"), "XDG_CONFIG_HOME": str(args.private / "config"),
           "PATH": "/usr/local/bin:/usr/bin:/bin", "LC_ALL": "C.UTF-8", "CUDA_VISIBLE_DEVICES": "0"}
    with (args.archive / "summary-full.csv").open(newline="") as f:
        phase1 = {(r["case"], r["method"], r["scope"], r["phase"]): r for r in csv.DictReader(f)}
    gate = RUN / "metadata/pilot-approved.json"
    fingerprint = hashlib.sha256(args.nsys.read_bytes()).hexdigest()
    tool = {"id": args.tool_id, "binary_sha256": fingerprint, "options": args.nsys_option,
            "version": subprocess.check_output([args.nsys, "--version"], env=env, text=True).strip()}
    if args.stage == "full":
        approval = json.loads(gate.read_text())
        assert approval["tool"] == tool and set(approval["captures"]) == {tag(c) for c in PILOT}
    results = {}
    for case in PILOT[:1] if args.stage == "compat" else PILOT if args.stage == "pilot" else matrix():
        results[tag(case)] = capture(case, args, env, phase1)
    if args.stage == "pilot":
        anomalous = [k for k, v in results.items() if not 0.5 <= v["ratio"] <= 2.0]
        assert not anomalous, f"Inspect pilot timing cross-checks: {anomalous}"
        write_json(gate, {"tool": tool, "captures": results})
    if args.stage == "full":
        assert len(results) == 128
        write_json(RUN / "metadata/capture-matrix.json", {"tool": tool, "captures": sorted(results)})


if __name__ == "__main__":
    main()
