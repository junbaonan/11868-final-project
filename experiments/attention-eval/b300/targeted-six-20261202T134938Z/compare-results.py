"""Verify timing rotation and produce matched H100/B300 CPU-to-CPU tables."""
import csv
import json
from pathlib import Path
import sys

run, h100, source = map(Path, sys.argv[1:])
sys.path.insert(0, str(source / "benchmark_attention_targeted"))
from summarize import METHODS, OPS, markdown_table, read, write_csv

assert (run / "SOURCES.sha256").read_bytes() == (h100 / "SOURCES.sha256").read_bytes()
assert read(run / "input-manifest.json") == read(h100 / "input-manifest.json")
assert read(run / "plan-decision.json")["backend_dispatch_passed"] == 30
assert read(run / "memory-verification.json")["status"] == "passed"
shapes = [item["case"]["name"] for item in read(run / "input-manifest.json")]

def verify_timing():
    plan = read(run / "sample-plan.json")["cells"]
    result = dict(raw_samples=0, full_round_wall_s=0.0, timed_call_window_s=0.0)
    for mode, repetitions in (("pilot", 1), ("timing", 3)):
        paths = set()
        for rep in range(repetitions):
            for shape_index, shape in enumerate(shapes):
                for op_index, op in enumerate(OPS):
                    path = run / mode / f"rep{rep}-{shape}-{op}.jsonl"
                    paths.add(path)
                    rows = [json.loads(line) for line in path.read_text().splitlines()]
                    expected = 12 if mode == "pilot" else plan[shape][op]["samples_per_method_rep"]
                    assert len(rows) == expected, path
                    for index, row in enumerate(rows):
                        offset = (rep * 2 + shape_index + op_index + index) % len(METHODS)
                        assert row["round"] == index
                        assert tuple(x["method"] for x in row["calls"]) == METHODS[offset:] + METHODS[:offset]
                        if mode == "timing":
                            result["raw_samples"] += len(METHODS)
                            result["full_round_wall_s"] += row["round_wall_ms"] / 1000
                            result["timed_call_window_s"] += sum(x["ms"] for x in row["calls"]) / 1000
        assert set((run / mode).glob("*.jsonl")) == paths
        result[f"{mode}_files"] = len(paths)
    assert result["raw_samples"] == read(run / "plan-decision.json")["planned_samples"]
    result["timing_worker_wall_s"] = sum(int((run / f"timing-rep{i}.done").read_text()) for i in range(3))
    result["full_measurement_worker_wall_s"] = result["timing_worker_wall_s"] + int((run / "memory.done").read_text())
    result["rotation_and_counts"] = "passed"
    (run / "timing-verification.json").write_text(json.dumps(result, indent=2) + "\n")

def summary(path):
    with (path / "summary.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 90 and all(row["correctness"] == "passed" for row in rows)
    return {(r["shape"], r["operation"], r["method"]): r for r in rows}

verify_timing()
hrows, brows = summary(h100), summary(run)
assert hrows.keys() == brows.keys()
comparison, versions = [], []
for shape in shapes:
    for op in OPS:
        versions.append(dict(shape=shape, operation=op, **{
            name + "_v2_vs_v1": float(rows[shape, op, "v1"]["median_ms"]) /
                                float(rows[shape, op, "v2"]["median_ms"])
            for name, rows in (("h100", hrows), ("b300", brows))}))
        for method in METHODS:
            key = shape, op, method
            h, b = hrows[key], brows[key]
            hm, bm = float(h["median_ms"]), float(b["median_ms"])
            row = dict(shape=shape, operation=op, method=method,
                       h100_median_ms=hm, b300_median_ms=bm, b300_vs_h100=hm / bm)
            for prefix, record in (("h100", h), ("b300", b)):
                for field in ("samples", "driver_peak_incremental_bytes",
                              "torch_peak_active_incremental_bytes", "memory_status"):
                    row[f"{prefix}_{field}"] = record[field]
            row["b300_minus_h100_driver_bytes"] = (
                int(b["driver_peak_incremental_bytes"]) - int(h["driver_peak_incremental_bytes"]))
            comparison.append(row)
write_csv(run / "cross-gpu.csv", comparison)
write_csv(run / "v2-vs-v1.csv", versions)
with (run / "cross-gpu.md").open("w") as output:
    print("# Matched CPU-to-CPU attention-call comparison\n", file=output)
    print("Cross-platform speedup is H100 median / B300 median. "
          "V2 speedup is V1 median / V2 median. The intervals include host work, "
          "transfers, synchronization and implementation-specific layout conversion. "
          "CPU, software and native build differences affect the platform ratio.\n", file=output)
    for op in OPS:
        print(f"## {op.capitalize()}\n", file=output)
        markdown_table(output, ("Shape", "Method", "H100 ms", "B300 ms", "Speedup",
                                "H100 driver Δ MiB", "B300 driver Δ MiB",
                                "H100 Torch active Δ MiB", "B300 Torch active Δ MiB"),
                       [[r["shape"], r["method"], f'{r["h100_median_ms"]:.4f}',
                         f'{r["b300_median_ms"]:.4f}', f'{r["b300_vs_h100"]:.3f}×',
                         *[f"{int(r[f'{gpu}_{field}_incremental_bytes']) / 2**20:.3f}"
                           for field in ("driver_peak", "torch_peak_active")
                           for gpu in ("h100", "b300")]]
                        for r in comparison if r["operation"] == op])
        print(file=output)
    print("Driver Δ represents peak live allocations issued in the warmed CUPTI window. "
          "Verified Torch allocator reuse can yield zero driver Δ while active memory increases.\n",
          file=output)
    print("## V2 speedup over V1\n", file=output)
    markdown_table(output, ("Shape", "Operation", "H100", "B300"),
                   [[r["shape"], r["operation"], f'{r["h100_v2_vs_v1"]:.3f}×',
                     f'{r["b300_v2_vs_v1"]:.3f}×'] for r in versions])
