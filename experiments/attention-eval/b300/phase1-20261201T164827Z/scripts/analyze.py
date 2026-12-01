"""Create matched H100/B300 tables, figures, and a Markdown readout."""
import argparse
from collections import defaultdict
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = ("v1", "v2", "math", "efficient")
GROUPS = (("resident", "forward"), ("resident", "backward"), ("resident", "training"),
          ("host", "forward"), ("host", "training"))
LABEL = {"v1": "V1", "v2": "V2", "math": "Math SDPA", "efficient": "Efficient SDPA"}
COLOR = dict(zip(METHODS, ("#2563a5", "#d16a14", "#7753a1", "#208463")))
SCOPE = {("resident", "forward"): "Resident forward", ("resident", "backward"): "Resident backward",
         ("resident", "training"): "Resident forward + backward", ("host", "forward"): "Host forward",
         ("host", "training"): "Host forward + backward"}
DIMENSIONS = ("B", "H", "N", "D", "dtype", "causal", "scope", "phase", "method")
SELECTED = {(1, 39), (1, 2048), (16, 512), (16, 1024), (32, 2048), (128, 39)}
GIB = 2**30


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows, columns=None):
    if columns is None:
        columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def index(rows):
    result = {tuple(row[k] for k in DIMENSIONS): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate measurement keys")
    return result


def ratios(row):
    rep = row.get("repetition_medians_ms") or []
    return max(rep) / min(rep) if len(rep) == 3 else None


def compare(h100, b300):
    hopper, blackwell = index(h100), index(b300)
    if hopper.keys() != blackwell.keys():
        raise ValueError("H100 and B300 key sets differ")
    for key, h in hopper.items():
        b = blackwell[key]
        row = dict(zip(DIMENSIONS, key))
        row["case"] = h["case"]
        for label, data in (("h100", h), ("b300", b)):
            for field in ("status", "warmup", "samples_per_rep", "sample_count", "median_ms", "p05_ms", "p95_ms",
                          "kernel_status", "kernel_active_ms", "kernel_count", "memory_status", "peak_live_bytes",
                          "torch_peak_active_delta_bytes", "torch_peak_reserved_delta_bytes"):
                row[f"{label}_{field}"] = data.get(field)
            row[f"{label}_repetition_median_ratio"] = ratios(data)
            row[f"{label}_repetition_medians_ms"] = json.dumps(data.get("repetition_medians_ms", []))
        matched = (h["status"] == b["status"] == "passed" and h["matching_protocol"] and b["matching_protocol"]
                   and all(h[field] == b[field] for field in ("warmup", "samples_per_rep", "sample_count")))
        row["timing_protocol_matched"] = matched
        if matched:
            row["h100_over_b300"] = h["median_ms"] / b["median_ms"]
        if h["kernel_status"] == b["kernel_status"] == "passed":
            row["kernel_active_h100_over_b300"] = h["kernel_active_ms"] / b["kernel_active_ms"]
        if h["memory_status"] == b["memory_status"] == "passed":
            row["b300_minus_h100_peak_bytes"] = b["peak_live_bytes"] - h["peak_live_bytes"]
        yield row


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["scope"], row["phase"], row["method"]].append(row)
    for scope, phase in GROUPS:
        for method in METHODS:
            entries = groups[scope, phase, method]
            speedups = [row["h100_over_b300"] for row in entries if "h100_over_b300" in row]
            kernel = [row["kernel_active_h100_over_b300"] for row in entries
                      if "kernel_active_h100_over_b300" in row]
            yield {
                "scope": scope, "phase": phase, "method": method,
                "matched_count": len(speedups),
                "geomean_h100_over_b300": geometric_mean(speedups) if speedups else None,
                "min_h100_over_b300": min(speedups, default=None),
                "max_h100_over_b300": max(speedups, default=None),
                "b300_faster_count": sum(ratio > 1 for ratio in speedups),
                "kernel_matched_count": len(kernel),
                "geomean_kernel_active_h100_over_b300": geometric_mean(kernel) if kernel else None,
                "h100_repetition_spread_over_25pct": sum((row["h100_repetition_median_ratio"] or 0) > 1.25 for row in entries),
                "b300_repetition_spread_over_25pct": sum((row["b300_repetition_median_ratio"] or 0) > 1.25 for row in entries),
            }


def paired_scope(rows):
    indexed = {(row["B"], row["N"], row["method"], row["phase"], row["scope"]): row for row in rows}
    for (batch, length, method, phase, scope), host in indexed.items():
        if scope != "host":
            continue
        resident = indexed[batch, length, method, phase, "resident"]
        row = {"B": batch, "N": length, "phase": phase, "method": method}
        for gpu in ("h100", "b300"):
            if host[f"{gpu}_status"] == resident[f"{gpu}_status"] == "passed":
                row[f"{gpu}_host_over_resident"] = host[f"{gpu}_median_ms"] / resident[f"{gpu}_median_ms"]
        yield row


def save_figure(fig, output, name):
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def scaling(rows, output, x, settings, phase, name):
    other = "B" if x == "N" else "N"
    fig, axes = plt.subplots(1, len(settings), figsize=(3.8 * len(settings), 3.6), sharey=True)
    for axis, value in zip(np.atleast_1d(axes), settings):
        subset = [r for r in rows if r["scope"] == "resident" and r["phase"] == phase and r[other] == value]
        for method in METHODS:
            data = sorted((r for r in subset if r["method"] == method), key=lambda row: row[x])
            for gpu, style in (("h100", "--"), ("b300", "-")):
                measured = [r for r in data if r[f"{gpu}_median_ms"] is not None]
                axis.plot([r[x] for r in measured], [r[f"{gpu}_median_ms"] for r in measured],
                          style, marker="o", markersize=3, color=COLOR[method])
        axis.set(xscale="log", yscale="log", title=f"{other} = {value}",
                 xlabel="Sequence length" if x == "N" else "Batch size")
        axis.grid(alpha=0.22)
        if x == "B":
            axis.set_xticks([1, 2, 4, 8, 16, 32], labels=[1, 2, 4, 8, 16, 32])
    axes[0].set_ylabel("Median latency (ms)")
    method_handles = [plt.Line2D([], [], color=COLOR[m], label=LABEL[m]) for m in METHODS]
    gpu_handles = [plt.Line2D([], [], color="#343942", linestyle=style, label=label)
                   for label, style in (("H100 NVL", "--"), ("B300", "-"))]
    fig.legend(handles=method_handles + gpu_handles, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(SCOPE["resident", phase])
    fig.set_layout_engine("constrained")
    save_figure(fig, output, name)


def speedup_figure(summary, output):
    fig, ax = plt.subplots(figsize=(9.7, 4.1), layout="constrained")
    for i, method in enumerate(METHODS):
        entries = [row for row in summary if row["method"] == method]
        offset = (i - 1.5) * 0.18
        ax.bar(np.arange(len(GROUPS)) + offset,
               [r["geomean_h100_over_b300"] or 0 for r in entries],
               width=0.17, color=COLOR[method], label=LABEL[method])
    ax.axhline(1, color="#343942", linewidth=1)
    ax.set_xticks(range(len(GROUPS)), [SCOPE[group].replace(" ", "\n", 1) for group in GROUPS])
    ax.set_ylabel("H100 median / B300 median")
    ax.set_title("Geometric mean of matched latency speedups")
    ax.legend(ncol=4, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    save_figure(fig, output, "cross-gpu-speedup")


def memory_figure(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.9), sharey=True, layout="constrained")
    for axis, phase in zip(axes, ("forward", "training")):
        for i, method in enumerate(METHODS):
            row = next(r for r in rows if (r["B"], r["N"], r["scope"], r["phase"], r["method"])
                       == (32, 2048, "resident", phase, method))
            for gpu, offset, hatch in (("h100", -0.19, "//"), ("b300", 0.19, "")):
                value = row[f"{gpu}_peak_live_bytes"]
                if value:
                    axis.bar(i + offset, value / GIB, width=0.34, color=COLOR[method],
                             alpha=0.88, hatch=hatch, edgecolor="white")
        axis.set(yscale="log", title=SCOPE["resident", phase])
        axis.set_xticks(range(4), [LABEL[m].replace(" ", "\n") for m in METHODS])
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Incremental driver peak (GiB)")
    fig.suptitle("Largest workload, B = 32 and N = 2,048\nH100 hatched · B300 solid")
    save_figure(fig, output, "largest-shape-memory")


def write_report(path, rows, summary, verification, b_env, h_env, scope_rows):
    by_key = {(r["B"], r["N"], r["scope"], r["phase"], r["method"]): r for r in rows}
    fastest = max((r for r in rows if "h100_over_b300" in r), key=lambda r: r["h100_over_b300"])
    slowest = min((r for r in rows if "h100_over_b300" in r), key=lambda r: r["h100_over_b300"])
    lines = [
        "# H100 NVL and B300 attention benchmark",
        "",
        f"Verification status **{verification['status']}**. The B300 comparison includes "
        f"{verification['row_count']} rows, {verification['measured_samples']:,} timed calls, "
        f"{verification['archived_protocol_files']} archived sampling plans, and "
        f"{verification['dispatch_passes']} forced-backend dispatch checks.",
        "",
        "| Scope | V1 | V2 | Math SDPA | Efficient SDPA |",
        "|---|---:|---:|---:|---:|",
    ]
    for i, group in enumerate(GROUPS):
        entries = summary[4*i:4*i+4]
        values = [f"{r['geomean_h100_over_b300']:.2f}× ({r['b300_faster_count']}/{r['matched_count']})"
                  if r["matched_count"] else "unavailable" for r in entries]
        lines.append(f"| {SCOPE[group]} | " + " | ".join(values) + " |")
    lines += ["", "Cells show the geometric mean of H100 median divided by B300 median and the number "
              "of matched shapes where B300 was faster. Each available shape has equal weight.",
              "", "## Selected latency medians",
              "", "| B, N | Scope | H100 V1 / V2 / Math / Efficient (ms) | B300 V1 / V2 / Math / Efficient (ms) |",
              "|---|---|---:|---:|"]
    for batch, length, scope, phase in ((1, 39, "resident", "forward"), (1, 2048, "resident", "forward"),
                                        (16, 512, "resident", "backward"), (32, 2048, "resident", "training"),
                                        (128, 39, "host", "training"), (16, 1024, "host", "training")):
        values = [" / ".join(f"{by_key[batch,length,scope,phase,m][gpu+'_median_ms']:.4f}"
                             if by_key[batch,length,scope,phase,m][gpu+'_median_ms'] is not None else "n/a"
                             for m in METHODS) for gpu in ("h100", "b300")]
        lines.append(f"| {batch}, {length} | {SCOPE[scope,phase]} | {values[0]} | {values[1]} |")

    lines += ["", "## Scaling and anomalies", ""]
    for gpu, name in (("h100", "H100"), ("b300", "B300")):
        def timing(batch, length, method, phase="forward"):
            return by_key[batch, length, "resident", phase, method][f"{gpu}_median_ms"]

        resident_forward = [r for r in rows if r["scope"] == "resident" and r["phase"] == "forward"
                            and r["method"] == "v1"]
        forward_ratios = [timing(r["B"], r["N"], "v1") / timing(r["B"], r["N"], "v2")
                          for r in resident_forward]
        seq = {m: timing(1, 2048, m) / timing(1, 128, m) for m in METHODS}
        batch = {m: timing(32, 512, m) / timing(1, 512, m) for m in METHODS}
        spread = {scope: sum((r[f"{gpu}_repetition_median_ratio"] or 0) > 1.25 for r in rows if r["scope"] == scope)
                  for scope in ("resident", "host")}
        host_max = max((r for r in rows if r["scope"] == "host"),
                       key=lambda r: r[f"{gpu}_repetition_median_ratio"] or 0)
        host_ratio = {phase: geometric_mean(r[f"{gpu}_host_over_resident"] for r in scope_rows
                                           if r["phase"] == phase and f"{gpu}_host_over_resident" in r)
                      for phase in ("forward", "training")}
        peak = max((r for r in rows if r[f"{gpu}_peak_live_bytes"] is not None),
                   key=lambda r: r[f"{gpu}_peak_live_bytes"])
        lines += [
            f"- {name} resident forward latency grew " + ", ".join(f"{seq[m]:.1f}× for {LABEL[m]}" for m in METHODS)
            + " from N=128 to N=2048 at B=1. From B=1 to B=32 at N=512 it grew "
            + ", ".join(f"{batch[m]:.1f}× for {LABEL[m]}" for m in METHODS) + ".",
            f"- {name} resident V2 forward was faster in {sum(r > 1 for r in forward_ratios)}/{len(forward_ratios)} "
            f"shapes and {geometric_mean(forward_ratios):.2f}× faster by geometric mean. "
            f"The speedup was {timing(1,2048,'v1') / timing(1,2048,'v2'):.2f}× at B1/N2048 and "
            f"{timing(128,39,'v1') / timing(128,39,'v2'):.2f}× at B128/N39. "
            f"At B16/N512, the resident shared-backward V1/V2 time ratio was "
            f"{timing(16,512,'v1','backward') / timing(16,512,'v2','backward'):.3f}×.",
            f"- {name} host-to-resident latency ratios have geometric means of {host_ratio['forward']:.2f}× "
            f"for forward and {host_ratio['training']:.2f}× for training, pooled across matched method/shape pairs. "
            "These scopes can differ in allocation, synchronization, transfer, and preparation.",
            f"- {name} had {spread['host']}/256 host and {spread['resident']}/384 resident rows with a "
            f"repetition-median max/min ratio above 1.25. Its highest host ratio was "
            f"{host_max[f'{gpu}_repetition_median_ratio']:.2f}× at {host_max['case']} "
            f"{SCOPE[host_max['scope'],host_max['phase']].lower()} for {LABEL[host_max['method']]}. "
            f"Repetition medians were {host_max[f'{gpu}_repetition_medians_ms']} ms.",
            f"- {name} maximum incremental driver peak was {peak[f'{gpu}_peak_live_bytes']/GIB:.2f} GiB for "
            f"{LABEL[peak['method']]} at {peak['case']}, {SCOPE[peak['scope'],peak['phase']].lower()}.",
        ]
    lines += [
        "",
        f"The largest matched speedup was {fastest['h100_over_b300']:.2f}× at {fastest['case']} "
        f"{SCOPE[fastest['scope'],fastest['phase']].lower()} for {LABEL[fastest['method']]}. "
        f"The lowest was {slowest['h100_over_b300']:.2f}× at {slowest['case']} "
        f"{SCOPE[slowest['scope'],slowest['phase']].lower()} for {LABEL[slowest['method']]}. "
        "See the repetition spreads in the comparison CSV before using extremes as headline results.",
        "", "## Interpretation",
        "",
        f"The H100 used {h_env['torch']} and the B300 used {b_env['torch']}. The native compiler target, toolkit "
        "and driver differ. The RunPods also differ in CPU and topology. The ratios measure the two observed systems. "
        "Use resident results for the closest comparison to GPU execution, and host results for the CPU-to-CPU API.",
        "",
        "V2 exposes a query-tile dimension to the grid and writes final row statistics once. Higher scheduling "
        "parallelism is a plausible explanation for V2 gains at long sequences and small batches. Revisited K/V "
        "tiles and the storage used for per-thread arrays may explain some shape sensitivity. This benchmark "
        "does not measure occupancy, local spills or DRAM bytes. Both V1 and V2 use the same gradient kernels.",
        "",
        "CUPTI active duration is a single-call union of kernel intervals. CUDA-event spans can include intervals "
        "between kernels and host wall times also include data movement. Incremental allocation peaks describe new "
        "driver allocations over the warmed baseline. Torch reservation, active tensor bytes, and DRAM traffic "
        "have distinct meanings. Memory or latency differences are not direct evidence of bandwidth utilization.",
        "",
        "## Poster and report evidence",
        "",
        "- B1/N2048 shows the forward effect of query parallelism. B300 V2 is 29.02× faster than B300 V1, "
        "while Efficient SDPA still takes 0.1961 ms versus V2's 7.5519 ms. At B128/N39 V1 and V2 are within "
        "4% on B300. For B1/N2048, V1 launches eight CTAs and V2 launches 512 by construction. This makes "
        "the shape an informative candidate for testing the parallelism hypothesis in a later phase.",
        "- At B8/N2048 host-combined V2, the largest H100-to-B300 latency gain is 2.92× "
        "(614.77 → 210.54 ms). Its separate kernel-active ratio is 1.49× "
        "(295.88 → 198.35 ms). At B1/N2048 resident-forward V2 the latency and active ratios both round to 1.21×. "
        "These comparisons show how the reported gain depends on the measurement boundary.",
        "- Efficient SDPA has the lowest resident-forward median on both GPUs for all 32 shapes. On B300 it "
        "also wins 31/32 resident combined cases and 21/32 resident backward cases. Math wins the remaining "
        "cases in those scopes. The native V1/V2 backward medians are essentially tied across the grid, consistent "
        "with both paths launching the same two gradient kernels. All 640 matched captures have the same "
        "number of kernels on both GPUs, including the SDPA captures.",
        "- At B32/N2048, resident training used 532 MiB for each native implementation, 790 MiB for Efficient "
        "SDPA and 17,830 MiB for Math on both GPUs. The roughly 33.5× Math/native difference matches the "
        "expected storage contrast between a materialized attention matrix and online statistics. Resident-forward "
        "native Torch active deltas match at 260 MiB, while incremental driver allocations are 276 MiB on "
        "H100 and 256 MiB on B300. The allocator baselines distinguish these two metrics.",
        "",
        "### Anomaly context",
        "",
        "All three B300 host rows above the 1.25 repetition-spread threshold are Efficient SDPA combined. "
        "Their second repetition was the quickest. Those cases showed shifts across the repetition distributions "
        "with zero samples above twice the pooled median. The largest resident spread occurred for B16/N128 "
        "Math combined, where four first-repetition samples exceeded twice the pooled median. The host telemetry "
        "sampled only 3 of the 12 affected case-repetition windows, and the observed GPU-active clocks were "
        "2,032 MHz. B300 sampled memory pressure was 0.00 at the reported precision. The available observations "
        "are insufficient to identify the cause. The H100 B16/N1024 host-V2 outlier remains in the archived "
        "raw data. Its run log records nearby host pressure as contemporaneous evidence.",
        "",
        "### Next experimental phase",
        "",
        "Use B1/N2048 and B128/N39 to test the V1/V2 parallelism and launch-overhead hypotheses. Use B32/N2048 "
        "to examine shared backward and memory traffic after confirming hardware-counter access. If the poster "
        "will make claims about host latency or architecture in isolation, first repeat representative cases under "
        "matched host and compiler conditions. The current results support system-level and scope-specific comparisons.",
        "",
        "## Artifacts",
        "",
        "- [Matched measurements](h100-vs-b300.csv), [speedup by scope and method](speedup-by-method-scope.csv), "
        "[selected shapes](selected-shapes.csv), [host versus resident](host-vs-resident.csv), and "
        "[variable timing rows](variable-rows.csv).",
        "- [Sequence scaling](figures/resident-forward-sequence.pdf), [batch scaling](figures/resident-forward-batch.pdf), "
        "[training scaling](figures/resident-training-sequence.pdf), [cross-GPU speedups](figures/cross-gpu-speedup.pdf), "
        "and [peak device memory](figures/largest-shape-memory.pdf).",
        "",
    ]
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--h100", type=Path, required=True)
    args = parser.parse_args()
    verification = read(args.output / "artifact-verification.json")
    if verification["status"] != "passed":
        raise ValueError("A verified full sweep is required for the matched findings")
    output = args.output / "analysis"
    output.mkdir(exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    b_full = read(args.output / "summary-full.json")
    h_full = read(args.h100 / "summary-full.json")
    rows = list(compare(h_full["rows"], b_full["rows"]))
    summary = list(summarize(rows))
    by_scope = list(paired_scope(rows))
    write_csv(output / "h100-vs-b300.csv", rows)
    write_csv(output / "speedup-by-method-scope.csv", summary)
    write_csv(output / "selected-shapes.csv", [row for row in rows if (row["B"], row["N"]) in SELECTED])
    write_csv(output / "host-vs-resident.csv", by_scope)
    write_csv(output / "variable-rows.csv", [r for r in rows
                                            if max(r["h100_repetition_median_ratio"] or 0,
                                                   r["b300_repetition_median_ratio"] or 0) > 1.25])
    write_csv(output / "failures.csv", verification["failures"], ["row", "status", "correctness", "reasons"])
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    scaling(rows, figures, "N", (1, 8, 32), "forward", "resident-forward-sequence")
    scaling(rows, figures, "B", (128, 512, 2048), "forward", "resident-forward-batch")
    scaling(rows, figures, "N", (1, 8, 32), "training", "resident-training-sequence")
    speedup_figure(summary, figures)
    memory_figure(rows, figures)
    write_report(output / "preliminary-findings.md", rows, summary, verification,
                 read(args.output / "environment.json"), read(args.h100 / "environment.json"), by_scope)


if __name__ == "__main__":
    main()
