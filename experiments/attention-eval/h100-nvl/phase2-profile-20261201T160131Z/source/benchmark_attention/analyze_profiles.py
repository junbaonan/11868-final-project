"""Summarize validated H100 Nsight Systems captures and draw poster figures."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHODS = ("v1", "v2", "math", "efficient")
LABELS = dict(zip(METHODS, ("V1", "V2", "Math SDPA", "Efficient SDPA")))
COLORS = dict(zip(METHODS, ("#ba4c38", "#167883", "#6c5c9e", "#3767a3")))
SHAPES = ("b1-n39", "b1-n1024", "b16-n1024")
SHAPE_LABELS = ("B1 · N39", "B1 · N1024", "B16 · N1024")
GROUPS = (("resident", "forward"), ("resident", "backward"), ("resident", "training"),
          ("host", "forward"), ("host", "training"))
GPU_LANES = {"kernels": 3, "h2d": 2, "d2h": 1, "runtime": 0, "driver": 0}
LANE_COLORS = {"kernels": "#167883", "h2d": "#b67426", "d2h": "#7554a2",
               "runtime": "#546275", "driver": "#546275"}


def read_csv(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def duration_ns(events, lower=None, upper=None):
    spans = sorted((int(row["start"]), int(row["end"])) for row in events)
    covered = 0
    previous = lower if lower is not None else -1
    for left, right in spans:
        if upper is not None:
            right = min(right, upper)
        covered += max(0, right - max(left, previous))
        previous = max(previous, right)
    return covered


def classify_api(row):
    name = row["nameId"].lower()
    if "synchroniz" in name:
        return "sync"
    if "memcpy" in name:
        return "copy"
    if "alloc" in name or "free" in name:
        return "alloc_free"
    if "launch" in name:
        return "launch"
    return "other"


def load_capture(path, metadata, archive):
    sources = {name: read_csv(path / f"{name}.csv") for name in
               ("nvtx", "kernels", "copies", "memsets", "runtime", "driver")}
    nvtx, = sources["nvtx"]
    left, right = int(nvtx["start"]), int(nvtx["end"])
    kernels, copies = sources["kernels"], sources["copies"]
    h2d = [r for r in copies if r["copyKind"] == "1"]
    d2h = [r for r in copies if r["copyKind"] == "2"]
    gpu = kernels + copies + sources["memsets"]
    api = sources["runtime"] + sources["driver"]
    gpu_active = duration_ns(gpu)
    kernel_active = duration_ns(kernels)
    case = metadata["case"]["name"]
    method, scope, phase = [metadata[k] for k in ("method", "scope", "phase")]
    old = archive[case, method, scope, phase]
    row = dict(
        capture=path.name, case=case, method=method, scope=scope, phase=phase,
        repeat=int(path.name.rsplit("-r", 1)[1]),
        nvtx_ms=(right-left)/1e6, gpu_active_ms=gpu_active/1e6,
        kernel_active_ms=kernel_active/1e6, copy_active_ms=duration_ns(copies)/1e6,
        h2d_active_ms=duration_ns(h2d)/1e6, d2h_active_ms=duration_ns(d2h)/1e6,
        h2d_bytes=sum(int(r["bytes"]) for r in h2d), d2h_bytes=sum(int(r["bytes"]) for r in d2h),
        other_copy_bytes=sum(int(r["bytes"]) for r in copies if r["copyKind"] not in ("1", "2")),
        gpu_event_span_ms=(max(int(r["end"]) for r in gpu)-min(int(r["start"]) for r in gpu))/1e6,
        nvtx_without_recorded_gpu_event_ms=((right-left)-gpu_active)/1e6,
        api_active_ms=duration_ns(api,left,right)/1e6, kernel_count=len(kernels),
        kernel_names=" | ".join(r["shortName"] for r in kernels),
        forward_ctas=grid_size(kernels[0]) if method in ("v1", "v2") and phase != "backward" else "",
        dq_ms=duration_ns([r for r in kernels if r["shortName"] == "flash_attention_backward_dq"])/1e6,
        dkv_ms=duration_ns([r for r in kernels if r["shortName"] == "flash_attention_backward_dkv"])/1e6,
        phase1_unprofiled_median_ms=float(old["median_ms"]),
        phase1_kernel_active_ms=float(old["kernel_active_ms"]),
        traced_vs_phase1_kernel_active_ratio=kernel_active / 1e6 / float(old["kernel_active_ms"]),
    )
    row.update({f"api_{category}_ms": duration_ns(
        [item for item in api if classify_api(item) == category], left, right)/1e6
        for category in ("sync", "copy", "alloc_free", "launch", "other")})
    return row, dict(kernels=kernels, h2d=h2d, d2h=d2h, runtime=sources["runtime"],
                     driver=sources["driver"], left=left, right=right)


def grid_size(row):
    return int(row["gridX"]) * int(row["gridY"]) * int(row["gridZ"])


def save_figure(fig, output, name):
    for extension in ("svg", "png"):
        fig.savefig(output / f"{name}.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def timeline_plot(traces, output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.5), layout="constrained")
    examples = (
        ("b1-n39-v1-resident-forward-r0", "A   B1/N39 · V1 resident forward"),
        ("b1-n39-v1-host-forward-r0", "B   B1/N39 · V1 host forward"),
        ("b1-n1024-v1-resident-forward-r0", "C   B1/N1024 · V1 resident forward"),
        ("b1-n1024-v2-resident-forward-r0", "D   B1/N1024 · V2 resident forward"),
    )
    small = max((traces[tag]["right"]-traces[tag]["left"])/1e6 for tag, _ in examples[:2])
    long = max((traces[tag]["right"]-traces[tag]["left"])/1e6 for tag, _ in examples[2:])
    for index, (ax, (tag, title)) in enumerate(zip(axes.flat, examples)):
        trace = traces[tag]
        lo, hi = trace["left"], trace["right"]
        for kind, lane in GPU_LANES.items():
            spans = [(max(int(e["start"]), lo), min(int(e["end"]), hi)) for e in trace[kind]]
            ax.broken_barh([((a-lo)/1e6, (b-a)/1e6) for a,b in spans if a<b],
                           (lane-0.30, 0.60), facecolors=LANE_COLORS[kind], alpha=0.9)
        ax.axvline((hi-lo)/1e6, color="#192432", linestyle=":", linewidth=1,
                   label="End of instrumented invocation")
        ax.set(xlim=(0, (small if index < 2 else long)*1.055), ylim=(-0.55, 3.65),
               yticks=range(4), yticklabels=("CUDA API", "Device → host", "Host → device", "GPU kernel"))
        ax.set_title(title, loc="left")
        ax.set_xlabel("Time from NVTX start (ms)")
        ax.grid(axis="x", alpha=.22)
    fig.suptitle("H100 attention timelines", fontsize=17, weight="bold")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", frameon=False)
    save_figure(fig, output, "representative-timelines")


def scaling_plot(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    ax = axes[0]
    for method in METHODS:
        values = [rows[shape,method,"resident","forward",0] for shape in SHAPES]
        ax.plot(range(3), [x["kernel_active_ms"] for x in values], color=COLORS[method],
                marker="o", lw=2, label=LABELS[method])
    ax.set(xticks=range(3), xticklabels=SHAPE_LABELS, yscale="log", ylabel="GPU kernel-active time (ms)")
    ax.set_title("A   Resident forward", loc="left")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=.22)
    ax = axes[1]
    for i, method in enumerate(("v1", "v2")):
        row = rows["b16-n1024",method,"resident","backward",0]
        ax.bar(i, row["dq_ms"], width=.48, color="#167883", label="dQ" if i==0 else None)
        ax.bar(i, row["dkv_ms"], width=.48, bottom=row["dq_ms"], color="#b67426",
               label="dK/dV" if i==0 else None)
        ax.annotate(f'{row["dq_ms"]+row["dkv_ms"]:.1f} ms',
                    (i, row["dq_ms"]+row["dkv_ms"]), xytext=(0,4),
                    textcoords="offset points", ha="center", fontsize=9)
    ax.set(xticks=range(2), xticklabels=("V1 saved state", "V2 saved state"), ylabel="GPU kernel duration (ms)")
    ax.set_ylim(top=ax.get_ylim()[1]*1.25)
    ax.set_title("B   Shared backward at B16/N1024", loc="left")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=.22)
    fig.suptitle("H100 kernel activity in one diagnostic trace per method and shape", fontsize=15, weight="bold")
    save_figure(fig, output, "resident-kernel-activity")


def repeats_plot(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    for ax, key, title in zip(axes, ("nvtx_ms", "kernel_active_ms"),
                              ("A   Instrumented NVTX range", "B   GPU kernel-active time")):
        for i, method in enumerate(METHODS):
            values = [rows["b16-n1024",method,"host","training",r][key] for r in range(3)]
            ax.scatter([i-.1, i, i+.1], values, color=COLORS[method], s=44, zorder=3)
            mid = median(values)
            ax.plot([i-.2, i+.2], [mid,mid], color=COLORS[method], lw=1.8)
        ax.set(xticks=range(4), xticklabels=[LABELS[m] for m in METHODS], ylabel="Time (ms)", yscale="log")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=.22)
    fig.suptitle("B16/N1024 host training · three independent H100 traces", fontsize=15, weight="bold")
    save_figure(fig, output, "host-training-repeats")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--phase1", type=Path, required=True)
    args = p.parse_args()
    archive = {(x["case"], x["method"], x["scope"], x["phase"]): x for x in read_csv(args.phase1)}
    rows, traces = {}, {}
    for path in sorted((args.run/"nsys/events").iterdir()):
        if not (path/"validation.json").is_file():
            continue
        metadata = json.loads((args.run/"metadata"/f"{path.name}.json").read_text())
        row, traces[path.name] = load_capture(path, metadata, archive)
        key = tuple(row[k] for k in ("case","method","scope","phase","repeat"))
        if key in rows:
            raise ValueError(f"Duplicate capture: {key}")
        rows[key] = row
    expected = {(case,method,scope,phase,0) for case in SHAPES for method in METHODS for scope,phase in GROUPS}
    expected |= {("b16-n1024",method,"host","training",r) for method in METHODS for r in (1,2)}
    if set(rows) != expected:
        raise ValueError(f"Unexpected coverage. Missing {sorted(expected-set(rows))}, extra {sorted(set(rows)-expected)}")
    out = args.run/"analysis"
    out.mkdir(exist_ok=True)
    write_csv(out/"profile-summary.csv", [rows[k] for k in sorted(rows)])
    repeats = []
    for method in METHODS:
        group = [rows["b16-n1024",method,"host","training",r] for r in range(3)]
        result = {"method":method, "captures":len(group)}
        for metric in ("nvtx_ms","kernel_active_ms","copy_active_ms"):
            values = [row[metric] for row in group]
            result.update({f"{metric}_median":median(values), f"{metric}_min":min(values),
                           f"{metric}_max":max(values)})
        repeats.append(result)
    write_csv(out/"host-training-repeats.csv", repeats)
    plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":"#192432", "axes.labelcolor":"#192432",
                         "axes.spines.top":False, "axes.spines.right":False, "axes.titlesize":11,
                         "svg.fonttype":"none", "figure.facecolor":"white"})
    timeline_plot(traces, out)
    scaling_plot(rows, out)
    repeats_plot(rows, out)


if __name__ == "__main__":
    main()
