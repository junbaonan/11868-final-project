"""Attach sampler observations to windows of variable B300 cases."""
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median

RUN = Path(__file__).resolve().parents[1]
summary = json.loads((RUN / "summary-full.json").read_text())["rows"]
observations = []
entry = {}
pressure = None
for line in (RUN / "gpu-host-observations.log").read_text().splitlines():
    if line.endswith("Z") and line[4:5] == "-":
        entry = {"utc": datetime.fromisoformat(line).timestamp()}
        observations.append(entry)
        pressure = None
    elif line.startswith("P") and "," in line:
        pstate, temp, sm, memory, watts, used, gpu_util = line.split(", ")
        entry.update({"pstate": pstate, "temp_c": float(temp), "sm_mhz": float(sm.split()[0]),
                      "memory_mhz": float(memory.split()[0]), "power_w": float(watts.split()[0]),
                      "used_mib": float(used.split()[0]), "util_pct": float(gpu_util.split()[0])})
    elif line.startswith("pressure "):
        pressure = line.split()[1]
    elif pressure and line.startswith("some "):
        entry[pressure + "_pressure_avg10"] = float(line.split()[1].split("=")[1])

fields = ("temp_c", "sm_mhz", "power_w", "used_mib", "util_pct",
          "cpu_pressure_avg10", "memory_pressure_avg10", "io_pressure_avg10")
columns = ("case", "scope", "phase", "method", "repetition", "rep_median_ms", "largest_sample_ms",
           "samples_above_twice_pooled_median", "pooled_median_ms",
           "rep_median_ratio", "approx_start_utc", "approx_end_utc", "case_wall_s",
           "in_window_observations", "nearest_observation_offset_s",
           *(field + "_in_window_max" for field in fields))
rows = []
def to_iso(t):
    return datetime.fromtimestamp(t, tz=timezone.utc).isoformat(timespec="milliseconds")

for row in summary:
    reps = row["repetition_medians_ms"]
    spread = max(reps) / min(reps)
    if spread <= 1.25:
        continue
    for rep in range(3):
        path = RUN / f'raw/full/{row["scope"]}-{row["phase"]}/rep{rep}/{row["case"]}.json'
        data = json.loads(path.read_text())
        method = data["methods"][row["method"]]
        end = path.stat().st_mtime
        start = end - data["elapsed_s"]
        within = [x for x in observations if start <= x["utc"] <= end]
        nearest = min(observations, key=lambda x: abs(x["utc"] - (start + end) / 2))
        item = {key: row[key] for key in ("case", "scope", "phase", "method")}
        item.update({
            "repetition": rep,
            "rep_median_ms": method["median_ms"], "largest_sample_ms": max(method["samples_ms"]),
            "samples_above_twice_pooled_median": sum(s > 2 * row["median_ms"] for s in method["samples_ms"]),
            "pooled_median_ms": row["median_ms"], "rep_median_ratio": spread,
            "approx_start_utc": to_iso(start), "approx_end_utc": to_iso(end), "case_wall_s": data["elapsed_s"],
            "in_window_observations": len(within),
            "nearest_observation_offset_s": nearest["utc"] - (start + end) / 2,
        })
        item.update({field + "_in_window_max": max((x[field] for x in within if field in x), default=None)
                     for field in fields})
        rows.append(item)

with (RUN / "analysis/anomaly-context.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)

active = [row for row in observations if row.get("util_pct", 0) > 0]
ranges = defaultdict(dict)
for label, values in (("all_snapshots", observations), ("gpu_active_snapshots", active)):
    for field in fields:
        samples = [entry[field] for entry in values if field in entry]
        if samples:
            ranges[label][field] = {"min": min(samples), "median": median(samples), "max": max(samples),
                                   "samples": len(samples)}
(RUN / "analysis/sampled-environment.json").write_text(json.dumps(ranges, indent=2) + "\n")
print("Variable B300 rows", len(rows) // 3, "case windows containing sampler observations",
      sum(row["in_window_observations"] > 0 for row in rows), "of", len(rows))
print("File mtime bounds are approximate. System observations are sampled every 30 s.")
