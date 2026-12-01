"""Generate machine-readable results and coverage from incrementally saved rows."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from bench import GROUPS, GRID, METHODS, PILOT, case_config, read, save
from measurement import distribution


def collect(output, stage, seed):
    root = output / "raw" / stage
    timing = defaultdict(list)
    for path in sorted(root.glob("*-*/rep*/*.json")):
        row = read(path)
        for method, metrics in row["methods"].items():
            timing[row["scope"], row["phase"], row["case"]["name"], method].append((row, metrics))
    captures = {
        (kind, row["scope"], row["phase"], row["case"]["name"], method): metrics
        for kind in ("kernel", "memory")
        for path in sorted((root / kind).glob("*-*/*.json"))
        for row in (read(path),)
        for method, metrics in row["methods"].items()
    }

    rows = []
    for scope, phase in GROUPS:
        for b, n in PILOT if stage == "pilot" else GRID:
            case = case_config(b, n, seed)
            for method in METHODS:
                records = timing[scope, phase, case["name"], method]
                good = [(r, m) for r, m in records if m["status"] == "passed"]
                failures = [{"repetition": r["repetition"], "status": m["status"], "reason": m.get("reason")}
                            for r, m in records if m["status"] != "passed"]
                status = ("passed" if len(good) == 3 else "partial" if good else
                          failures[0]["status"] if failures else "pending")
                record = {"case": case["name"], "scope": scope, "phase": phase,
                          "method": method, "B": b, "H": 8, "N": n, "D": 32,
                          "dtype": "FP32", "causal": True, "status": status,
                          "repetitions": len(good), "attempted_repetitions": len(records),
                          "failures": failures}
                if good:
                    samples = [sample for _, m in good for sample in m["samples_ms"]]
                    raw_counts = {(r["warmup"], r["iterations"]) for r, _ in good}
                    medians = [m["median_ms"] for _, m in good]
                    record.update(distribution(samples))
                    record.update(warmup=good[0][0]["warmup"], samples_per_rep=good[0][0]["iterations"],
                                  matching_protocol=len(raw_counts) == 1,
                                  repetition_medians_ms=medians,
                                  repetition_median_spread_ms=max(medians) - min(medians),
                                  sample_count=len(samples))
                    seconds = record["median_ms"] / 1000
                    pairs = b * 8 * n * (n + 1) / 2
                    flops = {"forward": 4, "backward": 10, "training": 14}[phase] * 32 * pairs
                    record.update(tokens_per_s=b*n/seconds, effective_tflops=flops/seconds/1e12)
                for kind in ("kernel", "memory"):
                    metrics = captures.get((kind, scope, phase, case["name"], method), {"status": "pending"})
                    record[f"{kind}_status"] = metrics["status"]
                    record[f"{kind}_reason"] = metrics.get("reason")
                    if kind == "kernel":
                        record["kernel_active_ms"] = metrics.get("active_ms")
                        record["kernel_count"] = metrics.get("kernel_count")
                    else:
                        for field in ("peak_live_bytes", "torch_peak_active_delta_bytes",
                                      "torch_peak_reserved_delta_bytes"):
                            record[field] = metrics.get(field)
                rows.append(record)

    base = {(r["scope"], r["phase"], r["case"], r["method"]): r for r in rows}
    for row in rows:
        key = (row["scope"], row["phase"], row["case"])
        for method in ("v1", "math", "efficient"):
            comparison = base[*key, method]
            if row["status"] == comparison["status"] == "passed" and (
                row["matching_protocol"] and comparison["matching_protocol"]
                and row["samples_per_rep"] == comparison["samples_per_rep"]
                and row["warmup"] == comparison["warmup"]
            ):
                row[f"speedup_vs_{method}"] = comparison["median_ms"] / row["median_ms"]
    return rows


def summarize(output, seed):
    for stage in ("pilot", "full"):
        rows = collect(output, stage, seed)
        coverage = {field: dict(Counter(r[field] for r in rows))
                    for field in ("status", "memory_status", "kernel_status")}
        save(output / f"summary-{stage}.json", {"coverage": coverage, "rows": rows})
        fields = list(dict.fromkeys(key for row in rows for key in row))
        destination = output / f"summary-{stage}.csv"
        temporary = destination.with_suffix(".tmp")
        with temporary.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})
        temporary.replace(destination)
        print(stage, coverage, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=11111)
    args = parser.parse_args()
    summarize(args.output, args.seed)
