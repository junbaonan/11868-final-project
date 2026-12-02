"""Create comparable H100/B300 summaries and figures from validated events and Phase 1 results."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import geometric_mean, median
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from capture import METHODS, RUN, SHAPES, SOURCE, matrix, tag
sys.path.insert(0, str(SOURCE))
from analyze_profiles import COLORS, LABELS, classify_api, duration_ns, load_capture, read_csv, write_csv

H100, B300 = "H100 NVL", "B300 PC"
GPUS = (H100, B300)
SHAPE_NAMES = [f"b{b}-n{n}" for b, n in SHAPES]
FOCUS = ("b1-n2048", "b128-n39", "b32-n2048")
GPU_STYLE = {H100: ("--", "o"), B300: ("-", "s")}


def caption_shape(case):
    return case.upper().replace("-", " / ")


def fs(fig, name):
    for suffix in ("pdf", "png"):
        fig.savefig(RUN / "analysis/figures" / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def benchmark(root):
    rows = read_csv(root / "summary-full.csv")
    indexed = {(r["case"], r["method"], r["scope"], r["phase"]): r for r in rows}
    assert len(rows) == len(indexed) == 640
    return indexed


def overlaps(api, kernel):
    """Find CPU launch intervals from matching GPU/CPU correlation IDs."""
    candidates = [r for r in api if classify_api(r) == "launch"
                  and r["correlationId"] == kernel["correlationId"]]
    if candidates:
        # Prefer the outer CPU interval when runtime and driver trace both contain a candidate.
        return min(candidates, key=lambda r: int(r["start"]))


def profiles(root, phase1, gpu):
    rows, traces, kernels, gaps = {}, {}, [], []
    for folder in sorted((root / "nsys/events").glob("*/validation.json")):
        path = folder.parent
        record = json.loads((root / "metadata" / f"{path.name}.json").read_text())
        row, timeline = load_capture(path, record, phase1)
        row["gpu"] = gpu
        gpu_events = [*timeline["kernels"], *read_csv(path / "copies.csv"), *read_csv(path / "memsets.csv")]
        start = min(int(x["start"]) for x in gpu_events)
        end = max(int(x["end"]) for x in gpu_events)
        row.update(leading_gap_ms=(start-timeline["left"])/1e6,
                   interior_gap_ms=row["gpu_event_span_ms"]-row["gpu_active_ms"],
                   trailing_gap_ms=(timeline["right"]-end)/1e6)
        enqueue = []
        start_ms = timeline["left"]
        api = timeline["runtime"] + timeline["driver"]
        for i, item in enumerate(timeline["kernels"]):
            launch = overlaps(api, item)
            delta = (int(item["start"]) - int(launch["end"]))/1e6 if launch else None
            if delta is not None:
                enqueue.append(delta)
            fields = {k: item[k] for k in ("shortName", "demangledName", "gridX", "gridY", "gridZ",
                       "blockX", "blockY", "blockZ", "registersPerThread", "staticSharedMemory",
                       "dynamicSharedMemory", "localMemoryPerThread", "correlationId")}
            kernels.append({"gpu": gpu, "capture": path.name, "kernel_ordinal": i, **fields,
                            "kernel_ms": (int(item["end"])-int(item["start"]))/1e6,
                            "kernel_start_from_nvtx_ms": (int(item["start"])-start_ms)/1e6,
                            "matched_launch_ms": (int(launch["end"])-int(launch["start"]))/1e6 if launch else "",
                            "kernel_start_minus_launch_end_ms": delta if delta is not None else ""})
        row["correlated_cuda_launches"] = len(enqueue)
        row["median_kernel_start_minus_launch_end_ms"] = median(enqueue) if enqueue else ""
        last_end = timeline["left"]
        for i, (left, right) in enumerate(sorted((int(x["start"]), int(x["end"])) for x in gpu_events)):
            if left > last_end:
                gaps.append({"gpu": gpu, "capture": path.name, "position": "leading" if i == 0 else "interior",
                             "start_from_nvtx_ms": (last_end-start_ms)/1e6, "duration_ms": (left-last_end)/1e6})
            last_end = max(right, last_end)
        if timeline["right"] > last_end:
            gaps.append({"gpu": gpu, "capture": path.name, "position": "trailing",
                         "start_from_nvtx_ms": (last_end-start_ms)/1e6, "duration_ms": (timeline["right"]-last_end)/1e6})
        rows[path.name] = row
        traces[path.name] = timeline
    return rows, traces, kernels, gaps


def tname(case, method, scope, phase, rep=0):
    return f"{case}-{method}-{scope}-{phase}-r{rep}"


def figure_forward(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), layout="constrained",
                             gridspec_kw={"width_ratios": (1.35, 1)})
    ax = axes[0]
    cases = ("b1-n39", "b1-n1024", "b1-n2048", "b128-n39")
    for gpu in GPUS:
        style, marker = GPU_STYLE[gpu]
        for m in METHODS:
            cases_for_gpu = [c for c in cases if tname(c,m,"resident","forward") in rows[gpu]]
            ax.plot([cases.index(c) for c in cases_for_gpu], [
                rows[gpu][tname(c,m,"resident","forward")]["kernel_active_ms"] for c in cases_for_gpu
            ], label=LABELS[m] if gpu == B300 else None, color=COLORS[m], linestyle=style, marker=marker)
    ax.set(yscale="log", xticks=range(len(cases)), xticklabels=[caption_shape(c) for c in cases],
           ylabel="GPU kernel-active time (ms)", title="Resident forward")
    style_handles = [Line2D([0], [0], color="#192432", linestyle=s, marker=m, label=g)
                     for g, (s,m) in GPU_STYLE.items()]
    ax.add_artist(ax.legend(handles=style_handles, frameon=False, loc="lower right", fontsize=9))
    ax.legend(handles=[Line2D([0], [0], color=COLORS[m], label=LABELS[m]) for m in METHODS],
              frameon=False, loc="upper right", fontsize=9)
    ax = axes[1]
    cases = ("b1-n1024", "b1-n2048", "b128-n39")
    x = np.arange(len(cases))
    for i, m in enumerate(("v1","v2")):
        counts = [rows[B300][tname(c,m,"resident","forward")]["forward_ctas"] for c in cases]
        bars = ax.bar(x + (i-.5)*.34, counts, width=.33, color=COLORS[m], label=LABELS[m])
        ax.bar_label(bars, padding=3, fontsize=9, labels=[f"{v:,}" for v in counts])
    ax.axhline(148, color="#243447", linestyle=":", label="B300 SMs (148)")
    ax.set(yscale="log", ylim=(5,4200), xticks=x, xticklabels=[caption_shape(c) for c in cases],
           ylabel="Thread blocks per launch", title="Exposed forward parallelism")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    for ax in axes:
        ax.grid(axis="y")
    fig.suptitle("Query tiling changes the forward grid", weight="bold")
    fs(fig, "forward-kernel-and-launch-geometry")


def figure_backward(rows):
    fig, (ax,share_ax) = plt.subplots(1,2,figsize=(10.1,4.6),layout="constrained",
                                     gridspec_kw={"width_ratios": (1.2,1)}, sharey=True)
    entries = [(H100,"b1-n1024"),(B300,"b1-n1024"),(H100,"b16-n1024"),
               (B300,"b16-n1024"),(B300,"b32-n2048")]
    positions = np.arange(len(entries))[::-1]
    for i,m in enumerate(("v1","v2")):
        r = [rows[g][tname(c,m,"resident","backward")] for g,c in entries]
        y = positions + (i-.5)*.22
        dq = np.array([x["dq_ms"] for x in r])
        dkv = np.array([x["dkv_ms"] for x in r])
        p = 100 * dkv / (dq + dkv)
        marker = "o" if i==0 else "s"
        for a,b,row_y in zip(dq,dkv,y):
            ax.hlines(row_y,a,b,color="#a4acb6",lw=1)
        ax.scatter(dq,y,marker=marker,color="#39818a",s=36,zorder=3)
        ax.scatter(dkv,y,marker=marker,color="#ac6329",s=36,zorder=3)
        share_ax.scatter(p,y,marker=marker,color="#ac6329",s=36,zorder=3)
    handles = [Line2D([0],[0],color="#39818a",marker="o",lw=0,label="dQ"),
               Line2D([0],[0],color="#ac6329",marker="o",lw=0,label="dK/dV"),
               Line2D([0],[0],color="#637083",marker="o",lw=0,label="V1 saved state"),
               Line2D([0],[0],color="#637083",marker="s",lw=0,label="V2 saved state")]
    fig.legend(handles=handles,loc="outside lower center",ncol=4,frameon=False)
    ax.set(xscale="log",yticks=positions,yticklabels=[f"{g} · {caption_shape(c)}" for g,c in entries],
           xlabel="Resident kernel duration (ms)",title="Kernel time by stage")
    share_ax.set(xlim=(0,100),xticks=(0,25,50,75,100),
                 xlabel="Share of total backward time (%)",title="dK/dV contribution")
    ax.grid(axis="x")
    share_ax.grid(axis="x")
    fig.suptitle("dK/dV dominates shared native backward",weight="bold")
    fs(fig, "shared-backward-decomposition")


def figure_timeline(traces):
    fig, axes = plt.subplots(2,2,figsize=(10.7,5.6),layout="constrained",sharey=True)
    lanes = ("kernel", "H2D", "D2H", "launch", "sync", "other API")
    colors = ("#167883","#c18a3e","#78619a","#314b6a","#4e7186","#8793a1")
    selected = ((H100,"resident"),(H100,"host"),(B300,"resident"),(B300,"host"))
    for ax,(g,scope) in zip(axes.flat,selected):
        data = traces[g][tname("b1-n39","v2",scope,"forward")]
        left,right = data["left"],data["right"]
        api = data["runtime"] + data["driver"]
        series = [data["kernels"],data["h2d"],data["d2h"],
                  *([r for r in api if classify_api(r)==class_] for class_ in ("launch","sync")),
                  [r for r in api if classify_api(r) not in ("launch","sync")]]
        for i, events in enumerate(series):
            spans = [(max(left,int(r["start"])),min(right,int(r["end"]))) for r in events]
            ax.broken_barh([((a-left)/1e6,(b-a)/1e6) for a,b in spans if b>a],
                           (5-i-.32,.64), facecolor=colors[i])
        ax.axvline((right-left)/1e6, color="#333d4d", linestyle=":", lw=1)
        ax.set(yticks=range(6),yticklabels=list(reversed(lanes)), title=f"{g} · {scope}",
               xlabel="Time from NVTX start (ms)")
        ax.grid(axis="x")
    for col in range(2):
        limit = max(axes[row,col].get_xlim()[1] for row in range(2))
        for ax in axes[:,col]:
            ax.set_xlim(0,limit)
    fig.suptitle("V2 forward at B1 / N39 · CUDA/NVTX traces", weight="bold")
    fs(fig, "host-versus-resident-timelines")


def figure_scaling(phase1):
    fig, axes = plt.subplots(2,2,figsize=(10.4,7.25),layout="constrained")
    lengths = (128,256,512,1024,2048)
    batches = (1,2,4,8,16,32)
    columns = (
        (lengths, [f"b1-n{n}" for n in lengths], [f"b32-n{n}" for n in lengths], "Sequence length"),
        (batches, [f"b{b}-n512" for b in batches], [f"b{b}-n512" for b in batches], "Batch size"),
    )
    for j,(sizes,latency_cases,peak_cases,xlabel) in enumerate(columns):
        for m in METHODS:
            for g in GPUS:
                style,marker = GPU_STYLE[g]
                rows = phase1[g]
                lat = [float(rows[c,m,"resident","forward"]["median_ms"]) for c in latency_cases]
                peak = [float(rows[c,m,"resident","training"]["peak_live_bytes"])/2**20 for c in peak_cases]
                axes[0,j].plot(sizes,lat,color=COLORS[m],ls=style,marker=marker,ms=4)
                axes[1,j].plot(sizes,peak,color=COLORS[m],ls=style,marker=marker,ms=4,alpha=.95)
        for ax in axes[:,j]:
            ax.set(xlabel=xlabel,xscale="log",yscale="log",xticks=sizes,
                   xticklabels=list(map(str,sizes)))
            ax.grid(axis="y")
    axes[0,0].set(ylabel="Uninstrumented median (ms)",title="Resident forward · B1")
    axes[0,1].set(title="Resident forward · N512")
    axes[1,0].set(ylabel="Incremental driver allocation peak (MiB)",title="Resident training · B32")
    axes[1,1].set(title="Resident training · N512")
    h = [Line2D([0],[0],color=COLORS[m],lw=2,label=LABELS[m]) for m in METHODS]
    h += [Line2D([0],[0],color="#435169",ls=s,marker=k,label=g) for g,(s,k) in GPU_STYLE.items()]
    fig.legend(handles=h,loc="outside lower center",ncol=6,frameon=False,fontsize=9)
    fig.suptitle("Phase 1 latency and memory scaling",weight="bold")
    fs(fig, "benchmark-latency-and-memory-scaling")


def figure_repeats(rows):
    fig, axes = plt.subplots(1,2,figsize=(10.2,4.5),layout="constrained")
    for ax,key,title in zip(axes,("nvtx_ms","kernel_active_ms"),("Instrumented NVTX range","GPU kernel-active time")):
        for j,g in enumerate(GPUS):
            style,marker=GPU_STYLE[g]
            for i,m in enumerate(METHODS):
                values=[rows[g][tname("b16-n1024",m,"host","training",r)][key] for r in range(3)]
                x=i+(-.16 if j==0 else .16)
                ax.scatter([x-.027,x,x+.027],values, c=COLORS[m], marker=marker,s=36,alpha=.8)
                ax.plot([x-.095,x+.095],[median(values)]*2,ls=style,color=COLORS[m])
        ax.set(yscale="log",xticks=range(4),xticklabels=[LABELS[m] for m in METHODS],
               ylabel="Time (ms)",title=title)
        ax.grid(axis="y")
    fig.legend(handles=[Line2D([0],[0],color="#435169",ls=s,marker=k,label=g)
                        for g,(s,k) in GPU_STYLE.items()],loc="outside lower center",ncol=2,frameon=False)
    fig.suptitle("Host training at B16 / N1024 · three independent traces per GPU",weight="bold")
    fs(fig, "host-training-repeat-variability")


def roofline(rows):
    """Compute native-forward scenarios using analytical global bytes and traced duration."""
    clocks = {H100: None, B300: 2032}
    ceilings = {H100: (60.0, 3.9), B300: (148 * 128 * 2 * clocks[B300]/1e6, 8.0)}
    points = []
    for g in GPUS:
        for b,n in SHAPES:
            c = f"b{b}-n{n}"
            bh, d = b*8, 32
            flops = 4*d*bh*n*(n+1)//2
            tiles = math.ceil(n/32)
            states = bh*n*(d+2)
            payload = 4*(3*bh*n*d+states)
            for m in ("v1","v2"):
                key = tname(c,m,"resident","forward")
                if key not in rows[g]:
                    continue
                # V1 fills K/V once, reloads all Q for each key tile, initializes O/m/l once,
                # and updates them once for each causal tile at or before the row's tile.
                # V2 fills Q once and K/V once per query CTA and writes O/m/l once.
                if m == "v1":
                    updates = sum(i//32+1 for i in range(n)) * bh
                    source_bytes = 4*(2*bh*n*d + tiles*bh*n*d + states + 2*updates*(d+2))
                else:
                    source_bytes = 4*((1+2*tiles)*bh*n*d+states)
                ms = rows[g][key]["kernel_active_ms"]
                peak,bw = ceilings[g]
                points.append(dict(gpu=g,case=c,method=m,estimated_useful_flops=flops,
                    kernel_ms=ms,effective_tflops=flops/ms/1e9,
                    modeled_unique_tensor_bytes=payload,modeled_source_global_bytes=source_bytes,
                    unique_tensor_flops_per_byte=flops/payload,source_global_flops_per_byte=flops/source_bytes,
                    reference_fp32_tflops=peak,reference_hbm_tb_per_s=bw,
                    reference_balance_flops_per_byte=peak/bw))
    write_csv(RUN/"analysis/analytical-roofline.csv",points)
    x = np.geomspace(0.3,380,350)
    fig,axes = plt.subplots(1,2,figsize=(10.2,4.5),layout="constrained",sharey=True)
    for ax,g in zip(axes,GPUS):
        fp32,bw=ceilings[g]
        ax.plot(x,np.minimum(x*bw,fp32),color="#303b50",lw=1.7,label="Reference FP32 / HBM")
        for r in points:
            if r["gpu"]!=g:
                continue
            a,b = (r[k] for k in ("source_global_flops_per_byte","unique_tensor_flops_per_byte"))
            y = r["effective_tflops"]
            m = r["method"]
            ax.plot([a,b],[y,y],color=COLORS[m],alpha=.51,lw=1)
            ax.scatter([a],[y],c=COLORS[m],s=24,marker="o")
            ax.scatter([b],[y],facecolors="white",edgecolors=COLORS[m],s=29,marker="o")
        ax.set(xscale="log",yscale="log",xlim=(.3,380),xlabel="Modeled useful FLOPs per byte",title=g)
        ax.grid(axis="both")
    axes[0].set_ylabel("Effective TFLOP/s from traced kernel time")
    handles = [Line2D([0],[0],marker="o",lw=0,color=COLORS[m],label=LABELS[m]) for m in ("v1","v2")]
    handles += [Line2D([0],[0],marker="o",lw=0,color="#414c64",label="Source references"),
                Line2D([0],[0],marker="o",markerfacecolor="white",lw=0,color="#414c64",label="Unique tensors"),
                Line2D([0],[0],lw=1.7,color="#303b50",label="Reference ceilings")]
    fig.legend(handles=handles,loc="outside lower center",ncol=5,frameon=False,fontsize=9)
    fig.suptitle("Analytical roofline scenarios · native resident forward",weight="bold")
    fs(fig,"analytical-native-forward-roofline")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h100-phase1",type=Path,required=True)
    p.add_argument("--h100-phase2",type=Path,required=True)
    p.add_argument("--b300-phase1",type=Path,required=True)
    args = p.parse_args()
    phase1={H100:benchmark(args.h100_phase1),B300:benchmark(args.b300_phase1)}
    old, new = phase1[H100], phase1[B300]
    assert old.keys()==new.keys()
    refs = {H100: args.h100_phase2, B300: RUN}
    captures, traces = {}, {}
    all_kernels, all_gaps = [], []
    for g in GPUS:
        captures[g],traces[g],k,gaps=profiles(refs[g],phase1[g],g)
        all_kernels.extend(k)
        all_gaps.extend(gaps)
    h, b = captures[H100], captures[B300]
    assert len(h)==68 and set(b)=={tag(c) for c in matrix()} and h.keys() <= b.keys()
    (RUN/"analysis/figures").mkdir(exist_ok=True)
    write_csv(RUN/"analysis/profile-summary.csv",list(b.values()))
    write_csv(RUN/"analysis/kernel-events-attributed.csv",all_kernels)
    write_csv(RUN/"analysis/recorded-gpu-gaps.csv",all_gaps)
    fields=("kernel_active_ms","nvtx_ms","gpu_active_ms","copy_active_ms","api_launch_ms","api_sync_ms",
            "interior_gap_ms","h2d_bytes","d2h_bytes","kernel_count","forward_ctas","dq_ms","dkv_ms",
            "phase1_unprofiled_median_ms","phase1_kernel_active_ms")
    matched=[]
    for key in sorted(h):
        prior,current = h[key],b[key]
        row={k:current[k] for k in ("capture","case","method","scope","phase","repeat")}
        for name in fields:
            row[f"h100_{name}"]=prior[name]
            row[f"b300_{name}"]=current[name]
        row["kernel_active_h100_over_b300"]=prior["kernel_active_ms"]/current["kernel_active_ms"]
        matched.append(row)
    write_csv(RUN/"analysis/matched-h100-b300-profiles.csv",matched)
    repeats=[]
    for g in GPUS:
        for m in METHODS:
            values=[captures[g][tname("b16-n1024",m,"host","training",r)] for r in range(3)]
            row={"gpu":g,"method":m}
            for field in ("nvtx_ms","kernel_active_ms","api_launch_ms","copy_active_ms"):
                numbers=[x[field] for x in values]
                row.update({f"{field}_{suffix}":agg(numbers) for suffix,agg in
                            (("median",median),("min",min),("max",max))})
            repeats.append(row)
    write_csv(RUN/"analysis/host-training-repeats.csv",repeats)
    comparisons=defaultdict(list)
    for k in old:
        _,m,s,ph=k
        comparisons[m,s,ph].append(float(old[k]["median_ms"])/float(new[k]["median_ms"]))
    write_csv(RUN/"analysis/phase1-speedup-by-scope.csv",[
        {"method":m,"scope":s,"phase":ph,"shapes":len(v),"geomean_h100_over_b300":geometric_mean(v),
         "b300_lower_median":sum(x>1 for x in v)} for (m,s,ph),v in comparisons.items()])
    plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","figure.facecolor":"white",
                         "axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold",
                         "text.color":"#253349","axes.labelcolor":"#253349","grid.alpha":.24,"pdf.fonttype":42})
    figure_forward(captures)
    figure_backward(captures)
    figure_timeline(traces)
    figure_scaling(phase1)
    figure_repeats(captures)
    roofline(captures)


if __name__ == "__main__":
    main()
