"""Regenerate and verify CPU-to-CPU tables from raw artifacts without a GPU."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

METHODS = ("unfused", "hw4", "v1", "v2", "math", "efficient")
OPS = ("forward", "backward", "training")


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(file, headings, rows):
    for row in (headings, ["---"] * len(headings), *rows):
        print("| " + " | ".join(map(str, row)) + " |", file=file)


def summarize(run):
    samples = read(run / "sample-plan.json")
    manifest = read(run / "input-manifest.json")
    calibration = all(read(run / f"memory-calibration-{which}.json")["passed"]
                      for which in ("pilot", "before", "after"))
    rows, speedups = [], []
    for item in manifest:
        case = item["case"]["name"]
        correctness = read(run / "correctness" / f"{case}.json")
        assert correctness["inputs_sha256"] == item["inputs_sha256"]
        memory = read(run / "memory" / f"{case}.json")
        for op in OPS:
            valid = {m: [] for m in METHODS if correctness["methods"][m][op]["passed"]}
            common_count = 0
            if valid:
                common_count = samples["cells"][case][op]["samples_per_method_rep"]
                for rep in range(3):
                    raw = run / "timing" / f"rep{rep}-{case}-{op}.jsonl"
                    rounds = [json.loads(line) for line in raw.read_text().splitlines()]
                    assert len(rounds) == common_count, raw
                    for i, record in enumerate(rounds):
                        assert record["round"] == i, raw
                        calls = record["calls"]
                        assert len(calls) == len(valid) and {x["method"] for x in calls} == set(valid), raw
                        for call in calls:
                            assert math.isfinite(call["ms"]) and 0 < call["ms"] <= call["cost_ms"], raw
                            valid[call["method"]].append(call["ms"])
            medians = {}
            for method in METHODS:
                mem = memory[method][op]
                if method in valid:
                    p05, median, p95 = map(float, np.percentile(valid[method], (5, 50, 95)))
                    medians[method] = median
                else:
                    p05 = median = p95 = None
                    assert mem["status"] == "skipped_invalid"
                if mem["status"] == "verified_torch_allocator_reuse":
                    assert mem["peak_live_bytes"] == 0 and calibration
                    assert mem["torch_base_reserved_bytes"] > 0
                    assert mem["torch_peak_reserved_delta_bytes"] == 0
                    assert mem["torch_peak_active_delta_bytes"] > 0
                rows.append(dict(shape=case, operation=op, method=method,
                                 correctness="passed" if method in valid else "failed_or_unsupported",
                                 common_samples_per_method_rep=common_count,
                                 samples=len(valid.get(method, [])),
                                 median_ms=median, p05_ms=p05, p95_ms=p95,
                                 memory_status=mem["status"],
                                 driver_peak_incremental_bytes=mem.get("peak_live_bytes"),
                                 torch_peak_active_incremental_bytes=mem.get("torch_peak_active_delta_bytes")))
            for base in ("unfused", "hw4", "math", "efficient"):
                for flash in ("v1", "v2"):
                    if base in medians and flash in medians:
                        speedups.append(dict(shape=case, operation=op, baseline=base, method=flash,
                                             speedup=medians[base] / medians[flash]))
    assert len(rows) == len(manifest) * len(OPS) * len(METHODS)
    write_csv(run / "summary.csv", rows)
    if speedups:
        write_csv(run / "speedups.csv", speedups)
    with (run / "summary.md").open("w") as file:
        print("# CPU-to-CPU FP32 attention-call measurements\n", file=file)
        print("Pooled percentiles across three independent repetitions. Times include transfers "
              "and required layout conversion. Backward starts from fresh saved state prepared "
              "outside the interval. Memory is peak live device bytes allocated inside a separate "
              "warmed CUPTI window. A validated zero denotes allocator reuse.\n", file=file)
        for op in OPS:
            table = []
            for row in rows:
                if row["operation"] != op:
                    continue
                fmt = lambda x: f"{x:.4f}" if x is not None else "—"
                peak = row["driver_peak_incremental_bytes"]
                table.append([row["shape"], row["method"], row["samples"], fmt(row["median_ms"]),
                              fmt(row["p05_ms"]), fmt(row["p95_ms"]),
                              fmt(peak / 2**20 if peak is not None else None), row["memory_status"]])
            print(f"## {op.capitalize()}\n", file=file)
            markdown_table(file, ("Shape", "Method", "Samples", "Median ms", "p05 ms", "p95 ms",
                                  "Driver peak Δ MiB", "Memory status"), table)
            print(file=file)
        print("## FlashAttention speedups\n\nRatios are baseline median divided by Flash median.\n", file=file)
        for op in OPS:
            table = []
            for item in manifest:
                case = item["case"]["name"]
                for flash in ("v1", "v2"):
                    values = {x["baseline"]: x["speedup"] for x in speedups
                              if (x["shape"], x["operation"], x["method"]) == (case, op, flash)}
                    table.append([case, flash, *[f"{values[m]:.3f}×" if m in values else "—"
                                               for m in ("unfused", "hw4", "math", "efficient")]])
            print(f"### {op.capitalize()}\n", file=file)
            markdown_table(file, ("Shape", "Method", "vs unfused", "vs HW4", "vs Math", "vs Efficient"),
                           table)
            print(file=file)
    verification = {
        "latency_rows": len(rows), "speedup_rows": len(speedups),
        "raw_samples": sum(x["samples"] for x in rows),
        "memory_calibrations_passed": calibration,
        "correctness_failures": sum(x["correctness"] != "passed" for x in rows),
        "memory_failures": sum(x["memory_status"] == "failed" for x in rows),
        "worker_wall_seconds": {p.stem: int(p.read_text()) for p in sorted(run.glob("*.done"))
                                if p.read_text().strip().isdigit()},
    }
    (run / "artifact-verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps(verification))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("run", type=Path)
    summarize(arg.parse_args().run)
