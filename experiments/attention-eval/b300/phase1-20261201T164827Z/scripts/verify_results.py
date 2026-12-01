"""Check cross-GPU parity and verify raw B300 benchmark evidence."""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median
import sys

import numpy as np

PILOT = ((1, 39), (1, 128), (1, 512), (16, 512), (128, 39))
GRID = tuple(product((1, 2, 4, 8, 16, 32), (128, 256, 512, 1024, 2048))) + ((1, 39), (128, 39))
GROUPS = (("resident", "forward"), ("host", "forward"), ("resident", "backward"),
          ("resident", "training"), ("host", "training"))
METHODS = ("v1", "v2", "math", "efficient")
NATIVE_COUNTS = {"forward": 1, "backward": 2, "training": 3}


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def get_csv(path):
    with path.open(newline="") as file:
        data = csv.DictReader(file)
        return data.fieldnames, list(data)


def verify(stage, run, h100):
    errors = []
    failures = []

    def expect(condition, item):
        if not condition:
            errors.append(item)

    def count_status(field, rows):
        return dict(Counter(row[field] for row in rows.values()))

    def key(row):
        return (row["B"], row["N"], row["scope"], row["phase"], row["method"])

    filenames = {p.relative_to(run / "protocol") for p in (run / "protocol").glob("*/*.json")}
    expected_files = {Path(f"{scope}-{phase}/b{b}-n{n}.json") for b, n in GRID for scope, phase in GROUPS}
    expect(filenames == expected_files, "H100 protocol file coverage")
    for file in sorted(filenames):
        expect((run / "protocol" / file).read_bytes() == (h100 / "protocol" / file).read_bytes(),
               f"Archived H100 protocol bytes differ: {file}")

    columns, csv_rows = get_csv(run / f"summary-{stage}.csv")
    h_columns, _ = get_csv(h100 / f"summary-{stage}.csv")
    expect(columns == h_columns, "CSV schema differs")
    summary = load(run / f"summary-{stage}.json")
    rows = {key(row): row for row in summary["rows"]}
    names = PILOT if stage == "pilot" else GRID
    wanted = {(b, n, scope, phase, method) for b, n in names for scope, phase in GROUPS for method in METHODS}
    expect(set(rows) == wanted and len(summary["rows"]) == len(csv_rows) == len(wanted), "Summary row coverage")
    expect({(int(r["B"]), int(r["N"]), r["scope"], r["phase"], r["method"]) for r in csv_rows} == wanted,
           "CSV key coverage")
    correctness = run / "correctness"
    fingerprints = load(h100 / "input-manifest.json")
    h_cases = {item["case"]["name"]: item for item in fingerprints["cases"]}
    dispatch = load(run / f"backend-dispatch-{stage}.json")["rows"]
    expected_dispatch = {f"b{b}-n{n}/{scope}-{phase}/{method}"
                         for b, n in names for scope, phase in GROUPS for method in ("math", "efficient")}
    expect(set(dispatch) == expected_dispatch, "SDPA dispatch key coverage")
    expect(sum(v["status"] == "passed" for v in dispatch.values()) == len(expected_dispatch), "SDPA dispatch checks")
    edge = load(correctness / "fp64.json")
    base_edge = load(h100 / "correctness/fp64.json")
    expect(edge["gate"] == base_edge["gate"], "all 8 FP64 gates")
    expect(len(edge["reports"]) == len(base_edge["reports"]) == 27, "FP64 edge shape count")
    edge_counter = Counter()
    for current, base in zip(edge["reports"], base_edge["reports"]):
        label = current["case"]["name"]
        for field in ("case", "inputs_sha256"):
            expect(current[field] == base[field], f"FP64 {label}, {field}")
        for path, evidence in base["paths"].items():
            state = current["paths"][path]["status"]
            expect(state == evidence["status"], f"FP64 {label}, {path}")
            edge_counter[state] += 1
    calibration = load(run / f"memory-calibration-{stage}.json")
    expect(calibration["native_expected_bytes"] == calibration["native_observed"]["peak_live_bytes"] == 162240,
           "CUPTI allocation calibration bytes")
    expect(calibration["native_observed"]["allocation_count"] == 6, "CUPTI allocation calibration count")

    measured_samples = saved_records = host_memory_exact = reused = 0
    errors_by_output = {}
    for b, n in names:
        name = f"b{b}-n{n}"
        validated = load(correctness / f"{name}.json")
        case = h_cases[name]["case"]
        hashes = h_cases[name]["inputs_sha256"]
        expect(validated["case"] == case and validated["inputs_sha256"] == hashes, f"Correctness input parity {name}")
        for combination, result in validated["paths"].items():
            for metric, values in result.get("metrics", {}).items():
                expect(values["passed"], f"Correctness comparison: {name}/{combination}/{metric}")
                entry = errors_by_output.setdefault(combination + "/" + metric,
                                                    {"max_abs_error": 0.0, "max_tolerance_ratio": 0.0})
                for field in entry:
                    entry[field] = max(entry[field], values.get(field, 0.0))
        for scope, phase in GROUPS:
            group = f"{scope}-{phase}"
            raw = run / "raw" / stage
            rel = Path(group) / f"{name}.json"
            plan = {"warmup": 6, "iterations": 12} if stage == "pilot" else load(h100 / "protocol" / rel)
            captures = {kind: load(raw / kind / rel) for kind in ("kernel", "memory")}
            repeats = [load(raw / group / f"rep{rep}" / f"{name}.json") for rep in range(3)]
            saved_records += len(repeats)
            for record in [*captures.values(), *repeats]:
                expect(record["case"] == case and hashes == record["input_sha256"], f"Raw input parity {name}/{group}")
                expect(set(record["methods"]) == set(METHODS), f"Raw method coverage {name}/{group}")
            for rep, record in enumerate(repeats):
                expect(record["repetition"] == rep and all(record[k] == plan[k] for k in ("warmup", "iterations")),
                       f"Raw timing protocol {name}/{group}/rep{rep}")
            for method in METHODS:
                tag = f"{name}/{group}/{method}"
                row = rows[b, n, scope, phase, method]
                path = validated["paths"].get(f"{scope}/{method}", {})
                statuses = {k: row[k] for k in ("status", "kernel_status", "memory_status")}
                if any(value != "passed" for value in statuses.values()) or path.get("status") != "passed":
                    failures.append({"row": tag, "status": statuses, "correctness": path.get("status"),
                                     "reasons": [row.get("failures"), row.get("kernel_reason"),
                                                 row.get("memory_reason"), path.get("reason")]})
                    continue
                expect((row["H"], row["D"], row["dtype"], row["causal"]) == (8, 32, "FP32", True),
                       f"Input configuration {tag}")
                timings = [r["methods"][method] for r in repeats]
                samples = []
                for metrics in timings:
                    times = metrics["samples_ms"]
                    expect(metrics["status"] == "passed" and len(times) == plan["iterations"]
                           and all(isfinite(x) and x > 0 for x in times), f"Raw times {tag}")
                    expect(isclose(median(times), metrics["median_ms"]), f"Raw timing median {tag}")
                    samples.extend(times)
                measured_samples += len(samples)
                expect(isclose(median(samples), row["median_ms"]) and row["sample_count"] == len(samples)
                       and row["samples_per_rep"] == plan["iterations"] and row["warmup"] == plan["warmup"]
                       and row["repetitions"] == row["attempted_repetitions"] == 3 and row["matching_protocol"],
                       f"Summary timing and protocol {tag}")
                for q, field in ((5, "p05_ms"), (95, "p95_ms")):
                    expect(isclose(float(np.percentile(samples, q)), row[field]), f"Summary timing {field} {tag}")
                expect(all(isclose(metrics["median_ms"], value)
                           for metrics, value in zip(timings, row["repetition_medians_ms"])),
                       f"Summary repetition medians {tag}")

                kernel = captures["kernel"]["methods"][method]
                last = active = 0
                for start, end in sorted(kernel["spans_ns"]):
                    expect(0 < start < end, f"Valid CUPTI span {tag}")
                    active += max(0, end - max(start, last))
                    last = max(end, last)
                expect(active > 0 and isclose(active / 1e6, row["kernel_active_ms"])
                       and len(kernel["spans_ns"]) == kernel["kernel_count"] == row["kernel_count"], f"CUPTI activity {tag}")
                memory = captures["memory"]["methods"][method]
                for field in ("peak_live_bytes", "torch_peak_active_delta_bytes", "torch_peak_reserved_delta_bytes"):
                    expect(memory[field] == row[field] and memory[field] >= 0, f"Memory {field} {tag}")
                if memory["peak_live_bytes"] == 0:
                    expect(memory["capture_status"] == "no_new_driver_allocations_torch_reservation_unchanged"
                           and memory["torch_base_reserved_bytes"] > 0
                           and memory["torch_peak_reserved_delta_bytes"] == 0, f"Zero incremental allocation {tag}")
                    reused += 1
                if method in ("v1", "v2"):
                    expect(kernel["kernel_count"] == NATIVE_COUNTS[phase], f"Native kernel count {tag}")
                    if scope == "host":
                        n_tensors = 4 if phase == "forward" else 8
                        exact = b * 8 * n * 4 * (32 * n_tensors + 2)
                        expect(memory["peak_live_bytes"] == exact and memory["allocation_count"] > 0,
                               f"Native host peak {tag}")
                        host_memory_exact += int(memory["peak_live_bytes"] == exact)

    expect(measured_samples == (3600 if stage == "pilot" else 158280), "Exact measured sample count")
    expect(saved_records == len(names) * len(GROUPS) * 3, "Exact timing record count")
    env = load(run / "environment.json")
    for name, digest in env["source_sha256"].items():
        snapshot = run / "source" / name
        expect(hashlib.sha256(snapshot.read_bytes()).hexdigest() == digest, f"Source snapshot hash {name}")
        if name.startswith("src/"):
            h_digest = load(h100 / "environment.json")["source_sha256"][name]
            expect(digest == h_digest, f"Native archived source parity {name}")
    for name, digest in env["library_sha256"].items():
        binary = run / "worktree" / "benchmark_attention/build/sm_103" / name
        expect(hashlib.sha256(binary.read_bytes()).hexdigest() == digest, f"Built library hash {name}")
    result = {
        "status": "passed" if not errors and not failures else "failed",
        "stage": stage, "coverage": {field: count_status(field, rows)
                                     for field in ("status", "memory_status", "kernel_status")},
        "row_count": len(rows), "measured_samples": measured_samples, "timing_case_repetitions": saved_records,
        "archived_protocol_files": len(filenames), "dispatch_passes": sum(v["status"] == "passed" for v in dispatch.values()),
        "fp64_edge_statuses": dict(edge_counter), "max_errors_by_path_and_output": errors_by_output,
        "native_host_memory_exact": host_memory_exact, "torch_reservation_reuse_rows": reused,
        "errors": errors, "failures": failures,
    }
    name = "pilot-verification.json" if stage == "pilot" else "artifact-verification.json"
    save(run / name, result)
    if stage == "full":
        save(run / "input-manifest.json", {**fingerprints, "active_packages": {
            name: __import__(name).__version__ if name != "pycuda" else __import__(name).VERSION_TEXT
            for name in ("numpy", "torch", "numba", "pycuda", "pytest", "hypothesis")}})
    print({k: v for k, v in result.items() if k != "max_errors_by_path_and_output"}, flush=True)
    return int(result["status"] != "passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "full"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--h100", type=Path, required=True)
    args = parser.parse_args()
    return verify(args.stage, args.output, args.h100)


if __name__ == "__main__":
    sys.exit(main())
