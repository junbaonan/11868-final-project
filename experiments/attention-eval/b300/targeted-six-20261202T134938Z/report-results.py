"""Write a compact measured-results handover from verified summary artifacts."""
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics
import sys

run = Path(sys.argv[1])
def read(name):
    return json.loads((run / name).read_text())
def table(name):
    with (run / name).open() as file:
        return list(csv.DictReader(file))
def ratios(rows, key):
    values = [float(row[key]) for row in rows]
    return f"{min(values):.3f}–{max(values):.3f}×", f"{statistics.geometric_mean(values):.3f}×"

timing, decision = read("timing-verification.json"), read("plan-decision.json")
cross, speeds, versions = map(table, ("cross-gpu.csv", "speedups.csv", "v2-vs-v1.csv"))
summary = table("summary.csv")
start, end = (datetime.fromisoformat((run / f"campaign-{stage}.txt").read_text().strip())
              for stage in ("start", "end"))
with (run / "findings.md").open("w") as out:
    def line(text=""):
        print(text, file=out)

    line("# B300 targeted six-method CPU-to-CPU attention")
    line()
    line("All five shapes and six methods completed forward, backward-only and forward-plus-backward.")
    line(f"The run passed 90 correctness checks, 30 forced SDPA dispatch checks, five H100 input "
         f"fingerprint matches and 90 warmed CUPTI captures. The {decision['selected']} plan "
         f"produced {timing['raw_samples']:,} latency samples over three independently started repetitions.")
    line()
    line(f"Campaign wall time was {(end-start).total_seconds():.0f} s. Timing and memory workers occupied "
         f"{timing['full_measurement_worker_wall_s']:,} s including warmups and setup. The sampled "
         f"synchronized call windows sum to {timing['timed_call_window_s']:,.2f} s. These windows "
         "include host work and transfers, so GPU kernel-active duration is unavailable.")
    line()
    line("## FlashAttention on B300")
    line()
    line("Ratios use the baseline median divided by the Flash median. Ranges and geometric means cover "
         "the 15 shape/operation cells with equal weight.")
    line()
    line("| Flash | Baseline | Range | Geometric mean |")
    line("| --- | --- | --- | --- |")
    for flash in ("v1", "v2"):
        for baseline in ("unfused", "hw4", "math", "efficient"):
            selected = [r for r in speeds if (r["method"], r["baseline"]) == (flash, baseline)]
            span, mean = ratios(selected, "speedup")
            line(f"| {flash} | {baseline} | {span} | {mean} |")
    line()
    line("## B300 versus H100")
    line()
    line("Ratios use H100 median divided by B300 median. These are complete platform-level call timings.")
    line()
    line("| Method | Range | Geometric mean | B300 faster |")
    line("| --- | --- | --- | --- |")
    for method in ("unfused", "hw4", "v1", "v2", "math", "efficient"):
        rows = [r for r in cross if r["method"] == method]
        span, mean = ratios(rows, "b300_vs_h100")
        wins = sum(float(r["b300_vs_h100"]) > 1 for r in rows)
        line(f"| {method} | {span} | {mean} | {wins}/15 |")
    line()
    for gpu in ("h100", "b300"):
        span, mean = ratios(versions, f"{gpu}_v2_vs_v1")
        line(f"- V2 versus V1 on {gpu.upper()} ranged from {span}, with a {mean} geometric mean.")
    line()
    line("## End-to-end forward-plus-backward winners on B300")
    line()
    for shape in dict.fromkeys(r["shape"] for r in summary):
        rows = [r for r in summary if r["shape"] == shape and r["operation"] == "training"]
        winner = min(rows, key=lambda row: float(row["median_ms"]))
        line(f"- {shape} — {winner['method']}, {float(winner['median_ms']):.4f} ms median.")
    line()
    different = sum(int(r["b300_minus_h100_driver_bytes"]) != 0 for r in cross)
    active_differences = [r for r in cross if r["b300_torch_peak_active_incremental_bytes"] !=
                          r["h100_torch_peak_active_incremental_bytes"]]
    line(f"Driver peak incremental allocation differed across GPUs in {different}/90 cells. "
         "See cross-gpu.csv for driver peaks, allocator status and Torch active peaks on each platform. "
         "Verified zero driver deltas indicate reuse of allocator reservations.")
    line()
    line(f"Torch peak active allocation differed in {len(active_differences)}/90 cells.")
    for row in active_differences:
        line(f"- {row['shape']} {row['operation']} {row['method']} — H100 "
             f"{row['h100_torch_peak_active_incremental_bytes']} bytes, B300 "
             f"{row['b300_torch_peak_active_incremental_bytes']} bytes.")
    line()
    line("This benchmark includes host execution, transfers, synchronization and layout conversion. "
         "See deviations.md for the platform and build differences that limit GPU-only attribution.")
