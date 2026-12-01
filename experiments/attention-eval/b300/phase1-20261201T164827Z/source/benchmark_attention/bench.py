"""Single-process worker for validation, timings, CUPTI captures, and provenance."""

import argparse
import ctypes as ct
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from adapters import METHODS, Native, Operation
from experiments.validate_flash_attention_backward import cases, inputs
from measurement import KernelTrace, Tracker, distribution, memory, timed, verify_memory
from validation import fingerprints, validate

PILOT = ((1, 39), (1, 128), (1, 512), (16, 512), (128, 39))
GRID = tuple((b, n) for b in (1, 2, 4, 8, 16, 32)
             for n in (128, 256, 512, 1024, 2048)) + ((1, 39), (128, 39))
GROUPS = (("resident", "forward"), ("host", "forward"),
          ("resident", "backward"), ("resident", "training"), ("host", "training"))


def case_config(b, n, seed):
    return {"name": f"b{b}-n{n}", "shape": [b, 8, n, 32], "causal": True,
            "kind": "random", "seed": seed + b * 10000 + n,
            "atol": 2e-4, "rtol": 2e-3}


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text())


def config_torch():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.init()
    torch.cuda.synchronize()


def runtime_libraries(action, tracker=None):
    prefixes = ("libcuda.so", "libcudart.so", "libcupti.so", "libcublas", "libnvrtc")
    libraries = sorted({row.split()[-1] for row in Path("/proc/self/maps").read_text().splitlines()
                        if len(row.split()) >= 6 and Path(row.split()[-1]).name.startswith(prefixes)})
    print("Runtime CUDA libraries", json.dumps(libraries), flush=True)
    if action in ("memory", "kernel") and os.environ.get("BENCH_CUPTI_OVERRIDE"):
        expected = Path(os.environ["BENCH_CUPTI_OVERRIDE"]).resolve()
        loaded = {Path(library).resolve() for library in libraries
                  if Path(library).name.startswith("libcupti.so")}
        if expected not in loaded:
            raise RuntimeError(f"Expected capture CUPTI {expected}, found {loaded}")
        revision = ct.c_uint32()
        status = tracker.lib.cuptiGetVersion(ct.byref(revision))
        if status:
            raise RuntimeError(f"CUPTI version query failed ({status})")
        if revision.value != 130202:
            raise RuntimeError(f"Unexpected activity helper CUPTI revision {revision.value}")
        print("Capture CUPTI API revision", revision.value, flush=True)


def command(*args):
    return subprocess.run(args, check=True, text=True, capture_output=True).stdout.strip()


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def provenance(build, paths):
    filenames = sorted(path for path in build.glob("*.so"))
    return {
        "gpu": torch.cuda.get_device_name(), "compute_capability": torch.cuda.get_device_capability(),
        "memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
        "platform": platform.platform(), "python": sys.version, "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "packages": sorted({(d.metadata["Name"], d.version) for d in importlib.metadata.distributions()
                            if d.metadata["Name"]}),
        "torch_allocator": torch.cuda.get_allocator_backend(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "autocast_cuda": torch.is_autocast_enabled("cuda"), "sdpa_dropout": 0.0,
        "source_commit": command("git", "rev-parse", "HEAD"),
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in paths},
        "library_sha256": {p.name: digest(p) for p in filenames},
        "nvcc": command(str(Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc"), "--version"),
        "nvidia_smi": command("nvidia-smi", "--query-gpu=name,driver_version,pstate,temperature.gpu,"
                             "clocks.sm,clocks.mem,power.limit,memory.total",
                             "--format=csv,noheader"),
    }


def gate_for(edge_reports):
    gate = {}
    for scope in ("resident", "host"):
        for method in METHODS:
            key = f"{scope}/{method}"
            statuses = [result["paths"][key]["status"] for result in edge_reports]
            # Small head widths and other edge cases may be ineligible for a fused backend.
            applicable = [status for report, status in zip(edge_reports, statuses)
                          if report["case"]["shape"][-1] == 32]
            gate[key] = ("failed" if "failed" in statuses else
                         "passed" if "passed" in applicable else "unsupported")
    return gate


def check_grid(native, args, selected):
    root = args.output / "correctness"
    edge_path = root / "fp64.json"
    if not edge_path.exists():
        reports = [validate(native, case, True, {}) for case in cases(args.seed)]
        edge = {"reports": reports, "gate": gate_for(reports)}
        save(edge_path, edge)
        print("FP64 gate", edge["gate"], flush=True)
    edge = read(edge_path)
    for b, n in selected:
        if time.time() >= args.deadline:
            return 75
        case = case_config(b, n, args.seed)
        path = root / f"{case['name']}.json"
        if path.exists():
            continue
        result = validate(native, case, False, edge["gate"])
        save(path, result)
        print("correctness", case["name"], {k: v["status"] for k, v in result["paths"].items()}, flush=True)


def eligibility(args, case, scope, phase):
    root = args.output / "correctness"
    gate = read(root / "fp64.json")["gate"]
    check = read(root / f"{case['name']}.json")
    eligible, rejected = [], {}
    for method in METHODS:
        key = f"{scope}/{method}"
        result = check["paths"].get(key, {})
        flag = result.get("forward" if phase == "forward" else "training", result.get("status"))
        if gate[key] == "passed" and flag == "passed":
            eligible.append(method)
        else:
            rejected[method] = {"status": "unsupported" if "unsupported" in (gate[key], flag) else "failed_correctness",
                                "reason": result.get("reason", check.get("reference_error", "See correctness report"))}
    return eligible, rejected, check["inputs_sha256"]


def timing(operations, warmups, count, repetition):
    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    samples = {}
    names = list(operations)
    offset = repetition % len(names)
    names = names[offset:] + names[:offset]
    if repetition % 2:
        names.reverse()
    # Warm once per method, then alternate order over short timing blocks.
    for name in names:
        with operations[name].policy():
            for _ in range(warmups):
                timed(operations[name], events)
        samples[name] = []
    for start in range(0, count, 10):
        offset = (start // 10) % len(names)
        for name in names[offset:] + names[:offset]:
            with operations[name].policy():
                samples[name].extend(timed(operations[name], events) for _ in range(min(10, count - start)))
    return {name: {"status": "passed", "samples_ms": values, **distribution(values)}
            for name, values in samples.items()}


def paths_for(args, case, scope, phase):
    group = f"{scope}-{phase}"
    if args.action == "time":
        return args.output / "raw" / args.stage / group / f"rep{args.rep}" / f"{case['name']}.json"
    return args.output / "raw" / args.stage / args.action / group / f"{case['name']}.json"


def do_case(native, args, tracker, case, scope, phase):
    path = paths_for(args, case, scope, phase)
    if path.exists():
        return
    started = time.monotonic()
    selected, rejected, hashes = eligibility(args, case, scope, phase)
    arrays = inputs(case)
    if fingerprints(arrays) != hashes:
        raise RuntimeError("Benchmark inputs differ from the validated inputs")

    def factory(method):
        return Operation(native, method, arrays, case["causal"], scope, phase)
    data = {"case": case, "scope": scope, "phase": phase, "input_sha256": hashes, "methods": rejected}
    if args.action == "time":
        warm, count = args.warmup, args.iterations
        if selected:
            protocol = args.output / "protocol" / f"{scope}-{phase}" / f"{case['name']}.json"
            warm, count = do_timing(data, factory, selected, warm, count, args.rep,
                                    protocol if args.stage == "full" else None, args.target_seconds)
        data.update(warmup=warm, iterations=count, repetition=args.rep)
    else:
        for method in selected:
            try:
                if args.action == "memory":
                    warmed = factory(method)
                    with warmed.policy():
                        prep = warmed.prepare_backward() if phase == "backward" else None
                        warmed.run(prep)
                        torch.cuda.synchronize()
                        del prep, warmed
                        metrics = memory(tracker, lambda: factory(method),
                                         allow_reuse=scope == "resident" or method in ("math", "efficient"))
                else:
                    op = factory(method)
                    with op.policy():
                        prep = op.prepare_backward() if phase == "backward" else None
                        op.run(prep)
                        del prep
                        metrics = tracker.measure(op)
                        if method in ("v1", "v2"):
                            expected = {"forward": 1, "backward": 2, "training": 3}[phase]
                            if metrics["kernel_count"] != expected:
                                raise RuntimeError(f"Expected {expected} project kernels; got {metrics['kernel_count']}")
                    del op
                data["methods"][method] = {"status": "passed", **metrics}
            except RuntimeError as error:
                data["methods"][method] = {"status": "failed", "reason": str(error)}
    data["elapsed_s"] = time.monotonic() - started
    save(path, data)
    print(args.stage, args.action, args.rep, scope, phase, case["name"],
          {k: round(v.get("median_ms", v.get("active_ms", 0)), 5) if v["status"] == "passed" and args.action != "memory"
           else v["status"] for k, v in data["methods"].items()}, flush=True)


def choose_protocol(operations, warm, count, target_seconds):
    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    costs = {}
    for name, operation in operations.items():
        with operation.policy():
            timed(operation, events)
            samples = []
            for _ in range(3):
                begin = time.perf_counter()
                timed(operation, events)
                samples.append(time.perf_counter() - begin)
            costs[name] = statistics.median(samples)
    cost = sum(costs.values())
    proposed = max(10, int(target_seconds / cost / 12) * 10)
    use_count = min(count, proposed) if (warm + count) * cost > target_seconds else count
    use_warm = min(warm, max(3, use_count // 4)) if use_count < count else warm
    return {"warmup": use_warm, "iterations": use_count, "scout_wall_s": costs,
            "default_protocol_estimate_s": (warm + count) * cost,
            "selected_protocol_estimate_s": (use_warm + use_count) * cost,
            "target_s_per_repetition": target_seconds,
            "reason": "Measured scout cost exceeds per-case runtime target" if use_count < count else "Default protocol"}


def do_timing(data, factory, selected, warm, count, repetition, protocol, target_seconds):
    operations = {}
    for method in selected:
        try:
            operations[method] = factory(method)
        except RuntimeError as error:
            data["methods"][method] = {"status": "failed", "reason": str(error)}
    if not operations:
        return warm, count
    if protocol is not None:
        if not protocol.is_file():
            raise RuntimeError(f"Missing archived H100 sampling plan: {protocol}")
        plan = read(protocol)
        warm, count = plan["warmup"], plan["iterations"]
    try:
        data["methods"].update(timing(operations, warm, count, repetition))
    except RuntimeError as error:
        # A runtime failure after validation is rare. Retain the error and try methods independently.
        data["interleave_error"] = str(error)
        for method, op in operations.items():
            try:
                data["methods"].update(timing({method: op}, warm, count, repetition))
            except RuntimeError as method_error:
                data["methods"][method] = {"status": "failed", "reason": str(method_error)}
    return warm, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("environment", "validate", "time", "memory", "kernel"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("pilot", "full"), default="full")
    parser.add_argument("--groups", nargs="+", choices=[f"{s}-{p}" for s, p in GROUPS])
    parser.add_argument("--seed", type=int, default=11111)
    parser.add_argument("--rep", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--target-seconds", type=float, default=18.0)
    parser.add_argument("--deadline", type=float, default=float("inf"))
    args = parser.parse_args()
    config_torch()
    major, minor = torch.cuda.get_device_capability()
    build = ROOT / "benchmark_attention" / "build" / f"sm_{major}{minor}"
    native = Native(build)
    if args.action not in ("memory", "kernel"):
        runtime_libraries(args.action)
    selected = PILOT if args.stage == "pilot" else GRID
    if args.action == "environment":
        source = ROOT / "benchmark_attention"
        files = sorted(p for p in source.iterdir() if p.suffix in {".cu", ".cpp", ".py", ".sh", ".txt", ".md"})
        files.extend(sorted((ROOT / "src").rglob("*.*")))
        files.extend(ROOT / name for name in (
            "benchmark_forward/memory_profile.py", "benchmark_forward/memory_trace.cpp",
            "experiments/pytorch_sdpa.py", "experiments/validate_flash_attention_backward.py"))
        save(args.output / "environment.json", provenance(build, files))
        for path in files:
            target = args.output / "source" / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
        return
    if args.action == "validate":
        return check_grid(native, args, selected)
    tracker = None
    if args.action == "memory":
        tracker = Tracker()
        runtime_libraries(args.action, tracker)
        shape = [1, 8, 39, 32]
        arrays = inputs(case_config(1, 39, args.seed))
        calibration = verify_memory(tracker, lambda: Operation(native, "v1", arrays, True, "host", "forward"), shape)
        save(args.output / f"memory-calibration-{args.stage}.json", calibration)
    elif args.action == "kernel":
        tracker = KernelTrace(build / "kernel_trace.so")
        runtime_libraries(args.action, tracker)
    for scope, phase in GROUPS:
        if args.groups and f"{scope}-{phase}" not in args.groups:
            continue
        for b, n in selected:
            if time.time() >= args.deadline:
                print("Budget reached before next case", flush=True)
                return 75
            do_case(native, args, tracker, case_config(b, n, args.seed), scope, phase)


if __name__ == "__main__":
    sys.exit(main())
