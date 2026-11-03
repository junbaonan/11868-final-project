#!/usr/bin/env python3
"""Compare three attention paths with inputs and scratch buffers on the GPU."""

import argparse
import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("unfused", "fused", "flash")
ORDERS = tuple(itertools.permutations(METHODS))
RATIOS = (("unfused", "fused"), ("unfused", "flash"), ("fused", "flash"))
SOURCE_FILES = (
    "experiments/benchmark_attention_resident.py",
    "experiments/check_attention_resident.py",
    "experiments/run_attention_resident.sh",
    "experiments/ATTENTION_RESIDENT_BENCHMARK.md",
    "compile_attention_resident.sh", "src/attention_resident.cu",
    "src/combine.cu", "src/softmax_kernel.cu", "src/flash_attention_forward.cu",
)


def validate_shape(shape):
    if not isinstance(shape, (list, tuple)) or len(shape) != 4:
        raise ValueError("Shape must be [B,H,N,D]")
    if any(type(x) is not int or not 1 <= x <= 2**31 - 1 for x in shape):
        raise ValueError("Dimensions must be positive int32 values")
    b, h, n, d = shape
    if d > 128 or n > 1024:
        raise ValueError("Use D <= 128 and N <= 1024 for this three-way comparison")
    if b * h > 65535:
        raise ValueError("The existing matmul grid requires B*H <= 65535")
    if max(b * h * n * n, b * h * n * d) > 2**31 - 1:
        raise ValueError("Existing kernel element indexing exceeds int32")


def make_case(shape, causal=True, mode="random", name=None):
    validate_shape(shape)
    return {"name": name or f"{mode}_{'x'.join(map(str, shape))}_{causal}",
            "shape": list(shape), "causal": causal, "mode": mode,
            "atol": 2e-3 if mode == "large_logits" else 2e-4,
            "rtol": 2e-4, "status": "not_run"}


def suite_cases(suite="all", batch_size=1, lengths=None):
    if suite not in ("all", "train", "sweep"):
        raise ValueError("Unknown suite")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch-size must be a positive integer")
    lengths = [39, 64, 128, 256, 512, 1024] if lengths is None else list(lengths)
    if (not lengths or any(type(n) is not int or n < 1 for n in lengths)
            or len(set(lengths)) != len(lengths)):
        raise ValueError("lengths must be distinct positive integers")
    if suite == "all":
        shapes = [(1, 8, n, 32) for n in (39, 64, 128, 256, 512, 1024)]
        shapes += [(128, 8, n, 32) for n in (39, 64, 128, 256, 512)]
    elif suite == "train":
        shapes = [(128, 8, 39, 32)]
    else:
        shapes = [(batch_size, 8, n, 32) for n in lengths]
    return [make_case(shape) for shape in shapes]


def edge_cases():
    shapes = [(1, 1, 1, 1), (1, 1, 3, 7), (1, 2, 31, 32), (2, 3, 32, 33),
              (1, 1, 33, 64), (1, 1, 63, 65), (1, 2, 64, 128),
              (2, 1, 65, 96), (1, 1, 127, 40), (1, 1, 128, 32),
              (1, 1, 129, 32), (1, 1, 255, 32), (1, 1, 256, 32),
              (1, 1, 257, 32), (1, 1, 512, 32), (1, 1, 513, 32),
              (1, 1, 1024, 32)]
    cases = [make_case(shape, causal) for shape in shapes for causal in (False, True)]
    cases += [make_case((1, 2, 65, 32), causal, mode)
              for mode in ("tied_scores", "zero_values", "large_logits")
              for causal in (False, True)]
    cases.append(make_case((1, 2, 65, 32), True, "masked_future"))
    return cases


def method_order(index):
    return ORDERS[index % len(ORDERS)]


def timing_summary(samples, expected_count):
    if expected_count < 1 or len(samples) != expected_count:
        raise ValueError("Incomplete timing samples")
    if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError("Timings must be finite and positive")
    return {"median_ms": statistics.median(samples), "min_ms": min(samples),
            "max_ms": max(samples), "sample_count": len(samples)}


def finalize_case(case, repeats):
    case.pop("speedups", None)
    case.pop("timing", None)
    case["status"] = "failed"
    if any(case.get("correctness", {}).get(m, {}).get("status") != "passed" for m in METHODS):
        raise ValueError("All three methods must pass correctness before publishing timings")
    timing = {scope: {m: timing_summary([s[f"{scope}_ms"] for s in case["raw_samples"][m]], repeats)
                      for m in METHODS} for scope in ("gpu", "host")}
    case["timing"] = timing
    case["speedups"] = {
        scope: {f"{a}_over_{b}": timing[scope][a]["median_ms"] / timing[scope][b]["median_ms"]
                for a, b in RATIOS} for scope in ("gpu", "host")}
    case["status"] = "passed"


def measure_forward(forward, stream, start_event, end_event, clock=time.perf_counter_ns):
    stream.synchronize()
    start_ns = clock()
    start_event.record(stream)
    forward()
    end_event.record(stream)
    end_event.synchronize()
    host_ms = (clock() - start_ns) / 1e6
    gpu_ms = float(start_event.elapsed_time(end_event))
    return {"gpu_ms": gpu_ms, "host_ms": host_ms}


def record_check(runtime, plan, method, reference, case):
    try:
        metrics = runtime.compare(plan.capture(), reference, case["atol"], case["rtol"])
    except BaseException as exc:
        case.setdefault("correctness", {}).setdefault(method, {}).update(
            status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    stats = case.setdefault("correctness", {}).setdefault(
        method, {"status": "passed", "checks": 0, "max_abs_error": 0.0, "max_tolerance_ratio": 0.0})
    stats["checks"] += 1
    for key in ("max_abs_error", "max_tolerance_ratio"):
        stats[key] = max(stats[key], metrics[key])


def run_case(runtime, case, warmup, repeats, seed):
    case.update(status="running", raw_samples={m: [] for m in METHODS}, orders=[], correctness={})
    plan = None
    try:
        arrays = runtime.inputs(case, seed)
        reference = runtime.reference(arrays, case["causal"])
        plan = runtime.create_plan(arrays, case["causal"])
        case["workspace_bytes"] = plan.workspace_bytes
        for method in METHODS:
            plan.prepare_output()
            plan.forward(method)
            plan.synchronize()
            record_check(runtime, plan, method, reference, case)
            plan.check_inputs()
        for index in range(warmup):
            for method in method_order(index):
                plan.forward(method)
        plan.synchronize()
        for index in range(repeats):
            order = method_order(index)
            case["orders"].append(list(order))
            for method in order:
                plan.prepare_output()
                sample = runtime.measure(plan, method)
                case["raw_samples"][method].append(sample)
                record_check(runtime, plan, method, reference, case)
            plan.check_inputs()
        case["inputs_unchanged"] = True
        finalize_case(case, repeats)
    except BaseException as exc:
        case["status"] = "failed"
        case["error"] = f"{type(exc).__name__}: {exc}"
        case.pop("speedups", None)
        case.pop("timing", None)
        raise
    finally:
        if plan is not None:
            already_failed = sys.exc_info()[0] is not None
            try:
                plan.close()
            except BaseException as exc:
                case.update(status="failed", cleanup_error=f"{type(exc).__name__}: {exc}")
                case.pop("speedups", None)
                case.pop("timing", None)
                if not already_failed:
                    raise


class Plan:
    def __init__(self, runtime, arrays, causal):
        self.runtime, self.arrays = runtime, arrays
        self.handle = ctypes.c_void_p()
        shape = tuple(arrays[0].shape)
        validate_shape(shape)
        np, torch = runtime.np, runtime.torch
        if type(causal) is not bool:
            raise ValueError("causal must be bool")
        if any(a.shape != shape or a.dtype != np.float32 or not a.flags.c_contiguous
               or not np.isfinite(a).all() for a in arrays):
            raise ValueError("Q/K/V must be matching contiguous, finite FP32 arrays")
        estimate = (4 * math.prod(shape) + shape[0] * shape[1] * shape[2] ** 2
                    + 2 * math.prod(shape[:3]) + shape[2] ** 2) * 4 + 4096
        free, _ = torch.cuda.mem_get_info(runtime.device)
        if estimate > free * 0.85:
            raise MemoryError(f"Estimated input/output/workspace {estimate} bytes exceeds 85% of free GPU memory {free}")
        self.inputs = [torch.from_numpy(a).to(runtime.device) for a in arrays]
        self.out = torch.empty(shape, dtype=torch.float32, device=runtime.device)
        runtime.stream.synchronize()
        runtime.check(runtime.lib.ar_create(
            ctypes.byref(self.handle), *(x.data_ptr() for x in self.inputs), self.out.data_ptr(),
            *shape, int(causal)))
        self.workspace_bytes = int(runtime.lib.ar_workspace_bytes(self.handle))

    def prepare_output(self):
        self.out.fill_(float("nan"))

    def forward(self, method):
        self.runtime.check(self.runtime.lib.ar_forward(
            self.handle, METHODS.index(method), self.runtime.stream.cuda_stream))

    def synchronize(self):
        self.runtime.stream.synchronize()

    def capture(self):
        return self.out.cpu().numpy()

    def check_inputs(self):
        for tensor, expected in zip(self.inputs, self.arrays):
            if not self.runtime.np.array_equal(tensor.cpu().numpy(), expected):
                raise AssertionError("A GPU path changed Q, K or V")

    def close(self):
        if self.handle.value:
            handle, self.handle = self.handle, ctypes.c_void_p()
            self.runtime.check(self.runtime.lib.ar_destroy(handle))


class Runtime:
    def __init__(self, library, device_index):
        import numpy as np
        import torch
        self.np, self.torch = np, torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; run inside your allocated GPU job")
        torch.cuda.set_device(device_index)
        self.device = torch.device("cuda", device_index)
        self.stream = torch.cuda.current_stream(self.device)
        affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1
        requested_cpus = int(os.getenv("SLURM_CPUS_PER_TASK", affinity))
        torch.set_num_threads(max(1, min(4, affinity, requested_cpus)))
        self.lib = ctypes.CDLL(str(library))
        self.lib.ar_abi_version.argtypes, self.lib.ar_abi_version.restype = [], ctypes.c_int
        if self.lib.ar_abi_version() != 1:
            raise RuntimeError("Unsupported resident attention ABI")
        self.lib.ar_error_string.argtypes = [ctypes.c_int]
        self.lib.ar_error_string.restype = ctypes.c_char_p
        self.lib.ar_create.argtypes = [ctypes.POINTER(ctypes.c_void_p)] + [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5
        self.lib.ar_create.restype = ctypes.c_int
        self.lib.ar_forward.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        self.lib.ar_forward.restype = ctypes.c_int
        self.lib.ar_destroy.argtypes, self.lib.ar_destroy.restype = [ctypes.c_void_p], ctypes.c_int
        self.lib.ar_workspace_bytes.argtypes, self.lib.ar_workspace_bytes.restype = [ctypes.c_void_p], ctypes.c_size_t
        self.start, self.end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        # Force event creation before any measured forward.
        self.start.record(self.stream)
        self.end.record(self.stream)
        self.end.synchronize()

    def check(self, status):
        if status:
            message = self.lib.ar_error_string(status).decode("utf-8", "replace")
            raise RuntimeError(f"CUDA status {status}: {message}")

    def inputs(self, case, seed):
        arrays = [self.np.random.default_rng(seed + i).normal(size=case["shape"]).astype(self.np.float32)
                  for i in range(3)]
        mode = case["mode"]
        if mode == "tied_scores":
            arrays[1].fill(0)
        elif mode == "zero_values":
            arrays[2].fill(0)
        elif mode == "large_logits":
            arrays[0] *= 20
            arrays[1] *= 20
        elif mode == "masked_future":
            arrays[0].fill(1)
            arrays[1][:, :, -1, :] = 10000
            arrays[2][:, :, -1, :] = 1000
        return arrays

    def reference(self, arrays, causal):
        # Bound temporary scores by four heads and 128 queries.
        np, torch = self.np, self.torch
        b, h, n, d = arrays[0].shape
        inputs = [a.reshape(b * h, n, d) for a in arrays]
        out = np.empty((b * h, n, d), dtype=np.float64)
        for head in range(0, b * h, 4):
            q, k, v = [torch.from_numpy(a[head:head + 4]).double() for a in inputs]
            for row in range(0, n, 128):
                scores = (q[:, row:row + 128] @ k.transpose(-2, -1)) / math.sqrt(d)
                if causal:
                    mask = torch.arange(n)[None, :] > torch.arange(row, min(row + 128, n))[:, None]
                    scores.masked_fill_(mask, -float("inf"))
                out[head:head + 4, row:row + 128] = (torch.softmax(scores, -1) @ v).numpy()
        return out.reshape(b, h, n, d)

    def compare(self, actual, expected, atol, rtol):
        np = self.np
        if actual.shape != expected.shape or not np.isfinite(actual).all():
            raise AssertionError("Output shape is wrong or contains NaN/infinity")
        # Keep comparison scratch small for the largest batch.
        a, e = actual.reshape(-1), expected.reshape(-1)
        max_abs, max_ratio = 0.0, 0.0
        for start in range(0, a.size, 1048576):
            error = np.abs(a[start:start + 1048576].astype(np.float64) - e[start:start + 1048576])
            limit = atol + rtol * np.abs(e[start:start + 1048576])
            max_abs = max(max_abs, float(error.max()))
            max_ratio = max(max_ratio, float((error / limit).max()))
        metrics = {"max_abs_error": max_abs, "max_tolerance_ratio": max_ratio}
        if max_ratio > 1:
            raise AssertionError(f"Mismatch against explicit FP64 CPU reference: {metrics}")
        return metrics

    def create_plan(self, arrays, causal):
        return Plan(self, arrays, causal)

    def measure(self, plan, method):
        return measure_forward(lambda: plan.forward(method), self.stream, self.start, self.end)

    def environment(self):
        props = self.torch.cuda.get_device_properties(self.device)
        return {"torch": self.torch.__version__, "numpy": self.np.__version__,
                "torch_cuda": self.torch.version.cuda, "device": str(self.device),
                "gpu_name": props.name, "compute_capability": [props.major, props.minor],
                "gpu_total_bytes": props.total_memory, "cpu_reference_threads": self.torch.get_num_threads(),
                "stream": self.stream.cuda_stream,
                "context": "PyTorch primary context only; no MiniTorch/PyCUDA import"}

    def check_rejections(self):
        buffers = [self.torch.empty(129, device=self.device) for _ in range(4)]
        pointers = [x.data_ptr() for x in buffers]
        checks = [((0, 1, 1, 1), 0), ((1, 1, 1025, 1), 0), ((1, 1, 1, 129), 0),
                  ((1, 1, 1, 1), 2), ((65536, 1, 1, 1), 0), ((65535, 1, 1024, 1), 0)]
        passed = []
        for shape, causal in checks:
            handle = ctypes.c_void_p()
            status = self.lib.ar_create(ctypes.byref(handle), *pointers, *shape, causal)
            if status == 0 or handle.value:
                if handle.value:
                    self.lib.ar_destroy(handle)
                raise AssertionError(f"Native create accepted invalid shape/causal {shape}, {causal}")
            passed.append({"shape": shape, "causal": causal})
        for label, bad in (("null_q", [None, *pointers[1:]]),
                           ("alias_output", pointers[:3] + [pointers[0]])):
            handle = ctypes.c_void_p()
            status = self.lib.ar_create(ctypes.byref(handle), *bad, 1, 1, 1, 1, 0)
            if status == 0 or handle.value:
                if handle.value:
                    self.lib.ar_destroy(handle)
                raise AssertionError(f"Native create accepted {label}")
            passed.append({"invalid": label})
        if self.lib.ar_forward(None, 0, self.stream.cuda_stream) == 0:
            raise AssertionError("Native forward accepted a null plan")
        passed.append({"invalid": "null_plan"})
        return {"status": "passed", "checks": passed}


def run_edge_case(runtime, case, seed):
    plan = None
    case["status"] = "running"
    try:
        arrays = runtime.inputs(case, seed)
        expected = runtime.reference(arrays, case["causal"])
        plan = runtime.create_plan(arrays, case["causal"])
        for method in METHODS:
            plan.prepare_output()
            plan.forward(method)
            plan.synchronize()
            record_check(runtime, plan, method, expected, case)
            plan.check_inputs()
        case.update(status="passed", inputs_unchanged=True)
    except BaseException as exc:
        case.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if plan is not None:
            already_failed = sys.exc_info()[0] is not None
            try:
                plan.close()
            except BaseException as exc:
                case.update(status="failed", cleanup_error=f"{type(exc).__name__}: {exc}")
                if not already_failed:
                    raise


def command_output(args):
    try:
        result = subprocess.run(args, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=20)
        return {"exit_code": result.returncode, "output": result.stdout.strip()}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": str(exc)}


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def claim_output_dir(path):
    directory = Path(path).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def result_table(report):
    lines = ["| B | H | N | D | Status | Unfused GPU ms | Fused GPU ms | Flash GPU ms | U/F | U/FA | F/FA |",
             "|---:|---:|---:|---:|:---|---:|---:|---:|---:|---:|---:|"]
    for case in report["cases"]:
        values = [str(x) for x in case["shape"]] + [case["status"]]
        if case["status"] == "passed":
            values += [f'{case["timing"]["gpu"][m]["median_ms"]:.6f}' for m in METHODS]
            values += [f'{case["speedups"]["gpu"][f"{a}_over_{b}"]:.3f}' for a, b in RATIOS]
        else:
            values += ["—"] * 6
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_reports(report, output_dir):
    output_dir = Path(output_dir)
    fields = ["name", "B", "H", "N", "D", "causal", "status", "error"]
    fields += [f"{scope}_{m}_{stat}" for scope in ("gpu", "host") for m in METHODS
               for stat in ("median_ms", "min_ms", "max_ms", "sample_count")]
    fields += [f"{scope}_{a}_over_{b}" for scope in ("gpu", "host") for a, b in RATIOS]
    fields += [f"{m}_max_abs_error" for m in METHODS]
    with (output_dir / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case in report["cases"]:
            row = dict(zip(("B", "H", "N", "D"), case["shape"]))
            row.update({key: case.get(key, "") for key in ("name", "causal", "status", "error")})
            if case["status"] == "passed":
                for scope in ("gpu", "host"):
                    for method in METHODS:
                        row.update({f"{scope}_{method}_{key}": value for key, value in case["timing"][scope][method].items()})
                    row.update({f"{scope}_{key}": value for key, value in case["speedups"][scope].items()})
                row.update({f"{m}_max_abs_error": case["correctness"][m]["max_abs_error"] for m in METHODS})
            writer.writerow(row)
    text = "# GPU-resident attention forward\n\n"
    text += f'Status: {report["status"]}\n\n' + result_table(report) + "\n\n"
    text += ("GPU times are CUDA-event intervals for the whole native forward sequence, including any launch gaps. "
             "Allocation, uploads, downloads and validation are outside timing. Host completion times "
             "include event recording, dispatch and waiting; see JSON/CSV. All outputs are GPU FP32 [B,H,N,D]. "
             "These are course-kernel adaptations, not cuBLAS/PyTorch optimized baselines or full-training results. "
             "The shared preallocated workspace is not a per-method peak-memory measurement.\n")
    (output_dir / "results.md").write_text(text)
    # Keep a complete previous JSON if writing is interrupted.
    temporary = output_dir / "results.json.tmp"
    temporary.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n")
    temporary.replace(output_dir / "results.json")


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "train", "sweep"), default="all")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lengths", nargs="+", type=int)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--library", type=Path, default=ROOT / "minitorch/cuda_kernels/attention_resident.so")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--list-cases", action="store_true")
    args = parser.parse_args(argv)
    if args.warmup < 1 or args.repeats < 6 or args.repeats % 6:
        parser.error("Use warmup >= 1 and repeats >= 6 divisible by 6 to balance all six orders")
    if args.seed < 0 or args.device < 0:
        parser.error("seed and device must be nonnegative")
    if args.suite != "sweep" and (args.lengths is not None or args.batch_size != 1):
        parser.error("--lengths and --batch-size apply only to --suite sweep")
    return args


def main(argv=None):
    args = parse_args(argv)
    selected = suite_cases(args.suite, args.batch_size, args.lengths)
    if args.list_cases:
        print(json.dumps(selected, indent=2))
        return 0
    if args.output_dir is None:
        raise ValueError("Pass a fresh --output-dir, or use run_attention_resident.sh")
    directory = claim_output_dir(args.output_dir)
    report = {"status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "cases": selected, "correctness_cases": edge_cases(), "methods": list(METHODS),
              "dtype": "float32", "layout": "B,H,N,D", "seed": args.seed,
              "warmup_per_method": args.warmup, "repeats_per_method": args.repeats,
              "ordering_balanced": True, "python": sys.version, "hostname": platform.node(),
              "slurm_job_id": os.getenv("SLURM_JOB_ID"),
              "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
              "git_head": command_output(["git", "rev-parse", "HEAD"]),
              "git_status": command_output(["git", "status", "--short", "--branch"]),
              "nvcc": command_output(["nvcc", "--version"]),
              "nvidia_smi": command_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
              "timing_scope": {"gpu": "CUDA event interval around native forward; includes launch gaps",
                               "host": "event recording + native dispatch + completion wait",
                               "excluded": ["allocations", "H2D/D2H copies", "reference", "validation", "head merge"]}}
    write_reports(report, directory)
    print(f"Reports: {directory}", flush=True)
    try:
        sources = list(SOURCE_FILES) + [str(p.relative_to(ROOT)) for p in sorted((ROOT / "src/includes").rglob("*")) if p.is_file()]
        report["source_sha256"] = {name: fingerprint(ROOT / name) for name in sources}
        report["library_sha256"] = fingerprint(args.library)
        runtime = Runtime(args.library.resolve(), args.device)
        report["environment"] = runtime.environment()
        report["native_rejections"] = runtime.check_rejections()
        for index, case in enumerate(report["correctness_cases"]):
            run_edge_case(runtime, case, args.seed + 10000 + index * 3)
            write_reports(report, directory)
        print(f'GPU correctness: {len(report["correctness_cases"])} cases passed for all three paths', flush=True)
        for index, case in enumerate(report["cases"]):
            print(f'Benchmark {index + 1}/{len(selected)}: {case["shape"]}', flush=True)
            run_case(runtime, case, args.warmup, args.repeats, args.seed + index * 3)
            write_reports(report, directory)
            print(result_table({"cases": [case]}), flush=True)
        if any(fingerprint(ROOT / name) != digest for name, digest in report["source_sha256"].items()):
            raise RuntimeError("Source files changed during this experiment")
        if fingerprint(args.library) != report["library_sha256"]:
            raise RuntimeError("CUDA library changed during this experiment")
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["passed_cases"] = sum(case["status"] == "passed" for case in report["cases"])
        write_reports(report, directory)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
