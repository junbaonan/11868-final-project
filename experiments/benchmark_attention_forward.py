#!/usr/bin/env python3
"""Compare complete CPU-to-CPU attention forward calls on one CUDA GPU."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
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
METHODS = ("unfused", "flash")
SOURCE_FILES = (
    "experiments/benchmark_attention_forward.py",
    "experiments/test_flash_attention_forward.py",
    "src/flash_attention_forward.cu", "compile_flash_attention.sh",
    "minitorch/modules_transfomer.py", "minitorch/cuda_kernel_ops.py",
    "minitorch/tensor.py", "minitorch/tensor_data.py",
    "minitorch/tensor_functions.py", "minitorch/tensor_ops.py",
    "minitorch/nn.py", "src/combine.cu",
    "minitorch/cuda_kernels/combine.so",
    "minitorch/cuda_kernels/softmax_kernel.so",
    "minitorch/cuda_kernels/layernorm_kernel.so",
)


def suite_cases(suite, sweep_batch_size=1, lengths=None):
    if suite not in ("all", "train", "sweep"):
        raise ValueError("Unknown suite")
    if type(sweep_batch_size) is not int or not 1 <= sweep_batch_size <= 2**31 - 1:
        raise ValueError("sweep-batch-size must be a positive int32")
    lengths = [39, 64, 128, 256, 512, 1024] if lengths is None else list(lengths)
    if not lengths or any(type(n) is not int or not 1 <= n <= 2**31 - 1 for n in lengths):
        raise ValueError("lengths must be positive int32 values")
    if len(lengths) != len(set(lengths)):
        raise ValueError("lengths must not contain duplicates")
    cases = []
    if suite in ("all", "train"):
        cases.append({"name": "train_shape", "group": "train",
                      "shape": [128, 8, 39, 32], "causal": True})
    if suite in ("all", "sweep"):
        prefix = "" if sweep_batch_size == 1 else f"batch_{sweep_batch_size}_"
        cases.extend({"name": f"{prefix}length_{n}", "group": "sweep",
                      "shape": [sweep_batch_size, 8, n, 32], "causal": True}
                     for n in lengths)
    return cases


def method_order(index):
    return METHODS if index % 2 == 0 else METHODS[::-1]


def timing_summary(samples, expected_count):
    if expected_count < 1 or len(samples) != expected_count:
        raise ValueError("Incomplete timing samples")
    if any(not isinstance(x, (float, int)) or isinstance(x, bool)
           or not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError("Timings must be finite and positive")
    return {"median_ms": statistics.median(samples), "min_ms": min(samples),
            "max_ms": max(samples), "sample_count": len(samples)}


def finalize_case(case, repeats):
    if case.get("correctness", {}).get("status") != "passed":
        raise ValueError("Correctness must pass before reporting speedup")
    timing = {name: timing_summary(case["samples_ms"][name], repeats) for name in METHODS}
    speedup = timing["unfused"]["median_ms"] / timing["flash"]["median_ms"]
    if not math.isfinite(speedup) or speedup <= 0:
        raise ValueError("Invalid speedup")
    case.update(timing=timing, speedup_unfused_over_flash=speedup, status="passed")


def measure_call(call, synchronize):
    synchronize()
    started = time.perf_counter_ns()
    output = call()
    synchronize()
    elapsed_ms = (time.perf_counter_ns() - started) / 1e6
    return output, elapsed_ms


def command_output(command):
    try:
        return subprocess.check_output(command, cwd=ROOT, text=True,
                                       stderr=subprocess.STDOUT, timeout=15).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {exc}"


def fingerprint(path):
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def result_table(report):
    lines = ["| Case | B | H | N | D | Unfused ms | Flash ms | Unfused / Flash | Status |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for case in report["cases"]:
        b, h, n, d = case["shape"]
        if case["status"] == "passed":
            old = f"{case['timing']['unfused']['median_ms']:.4f}"
            new = f"{case['timing']['flash']['median_ms']:.4f}"
            ratio = f"{case['speedup_unfused_over_flash']:.3f}x"
        else:
            old = new = ratio = "—"
        lines.append(f"| {case['name']} | {b} | {h} | {n} | {d} | {old} | {new} | {ratio} | {case['status']} |")
    return "\n".join(lines)


def write_reports(report, output_dir):
    # The directory is exclusively created by this run.
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    temporary = output_dir / ".results.json.tmp"
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(output_dir / "results.json")
    fields = ["case", "group", "B", "H", "N", "D", "causal", "dtype", "status",
              "unfused_median_ms", "flash_median_ms", "speedup_unfused_over_flash",
              "unfused_min_ms", "unfused_max_ms", "flash_min_ms", "flash_max_ms", "error"]
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case in report["cases"]:
            row = dict(zip(("B", "H", "N", "D"), case["shape"]))
            row.update(case=case["name"], group=case["group"], causal=case["causal"],
                       dtype="float32", status=case["status"], error=case.get("error", ""))
            if case["status"] == "passed":
                for method in METHODS:
                    for metric in ("median_ms", "min_ms", "max_ms"):
                        row[f"{method}_{metric}"] = case["timing"][method][metric]
                row["speedup_unfused_over_flash"] = case["speedup_unfused_over_flash"]
            writer.writerow(row)
    notes = ("Times are median wall-clock milliseconds per complete forward call. "
             "Both paths start with prepared CPU inputs and end with contiguous CPU [B,N,H*D] outputs.\n\n"
             "Allocation, CPU/GPU transfers, causal masking and output merging are included. "
             "Input preparation, initialization, validation, Q/K/V projections, backward and training are excluded.\n\n"
             "A ratio above 1 means Flash is faster; below 1 means it is slower. "
             "Compare the two methods within each row. Compare length trends only across rows with the same batch size. "
             "These are not isolated kernel timings or a full-training speedup. Peak memory is not measured.\n")
    (output_dir / "results.md").write_text(
        f"# Attention forward benchmark\n\nStatus: {report['status']}\n\n"
        + result_table(report) + "\n\n" + notes, encoding="utf-8")


class CudaRuntime:
    def __init__(self, library):
        # MiniTorch loads its libraries relative to the repository root.
        os.chdir(ROOT)
        sys.path.insert(0, str(ROOT))
        required = [ROOT / "minitorch/cuda_kernels" / name for name in
                    ("combine.so", "softmax_kernel.so", "layernorm_kernel.so")]
        missing = [str(path) for path in required + [library] if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing CUDA libraries: " + ", ".join(missing))
        import numpy as np
        import minitorch
        from minitorch.cuda_kernel_ops import CudaKernelOps
        import pycuda.driver as cuda
        from experiments import test_flash_attention_forward as flash

        context = cuda.Context.get_current()
        if context is None:
            raise RuntimeError("No CUDA context. Run inside your allocated GPU job.")
        device = context.get_device()
        # Use only the host API in the current PyCUDA context.
        flash.np = np
        self.api = flash.FlashAttention(library)
        self.np, self.mt, self.cuda = np, minitorch, cuda
        self.backend = minitorch.TensorBackend(CudaKernelOps)
        self.environment = {
            "numpy": np.__version__, "gpu": device.name(),
            "compute_capability": list(device.compute_capability()),
            "gpu_total_memory_bytes": device.total_memory(),
            "cuda_driver_version": cuda.get_driver_version(),
            "driver_query": command_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
            "nvcc": command_output(["nvcc", "--version"]),
            "cuda_context": "Existing MiniTorch/PyCUDA context; no torch.cuda operations",
            "baseline_max_reduce_module": sys.modules["minitorch.nn"].max_reduce.__module__,
        }

    def prepare(self, case, seed):
        np, mt = self.np, self.mt
        b, h, n, d = case["shape"]
        rng = np.random.default_rng(seed)
        arrays = [rng.normal(size=(b, h, n, d)).astype(np.float32) for _ in range(3)]
        initial_hashes = [hashlib.sha256(x.tobytes()).hexdigest() for x in arrays]
        tensors = [mt.tensor_from_numpy(x, backend=self.backend, requires_grad=False) for x in arrays]
        q, k, v = tensors
        k_transposed = k.permute(0, 1, 3, 2)
        if any(t.requires_grad() for t in (q, k_transposed, v)):
            raise RuntimeError("Benchmark inputs must not require gradients")
        module = mt.MultiHeadAttention(n_embd=h*d, n_head=h, causal=case["causal"],
                                      p_dropout=0.0, backend=self.backend, use_fused_kernel=False)
        module.eval()

        def unfused():
            output = module.self_attention(q, k_transposed, v)
            if output.requires_grad() or not output._tensor.is_contiguous():
                raise RuntimeError("Expected a contiguous forward-only baseline output")
            # to_numpy() would launch an extra CUDA copy in this repository.
            return output._tensor._storage.reshape(output.shape)

        def flash():
            output, _ = self.api.host(*arrays, causal=case["causal"], with_lse=False)
            return np.ascontiguousarray(output.transpose(0, 2, 1, 3)).reshape(b, n, h*d)

        def validate(outputs):
            for name in METHODS:
                value = outputs[name]
                if value.shape != (b, n, h*d) or value.dtype != np.float32:
                    raise AssertionError(f"Unexpected {name} output shape or dtype")
                if not value.flags.c_contiguous or not np.isfinite(value).all():
                    raise AssertionError(f"Invalid {name} output")
            error = np.abs(outputs["flash"].astype(np.float64) - outputs["unfused"])
            limit = 2e-4 + 2e-4 * np.abs(outputs["unfused"].astype(np.float64))
            metrics = {"status": "passed", "max_abs_error": float(error.max()),
                       "max_tolerance_ratio": float((error / limit).max()),
                       "atol": 2e-4, "rtol": 2e-4,
                       "reference": "Existing MiniTorch unfused FP32 self_attention"}
            if np.any(error > limit):
                raise AssertionError(f"Outputs disagree: {metrics}")
            for i, (array, tensor) in enumerate(zip(arrays, tensors)):
                if hashlib.sha256(array.tobytes()).hexdigest() != initial_hashes[i]:
                    raise AssertionError("Flash path modified an input")
                if not np.array_equal(tensor._tensor._storage.reshape(array.shape), array):
                    raise AssertionError("Baseline path modified an input")
            return metrics

        return {"unfused": unfused, "flash": flash}, validate, self.cuda.Context.synchronize


def run_case(runtime, case, warmup, repeats, seed):
    case.update(status="running", seed=seed, samples_ms={name: [] for name in METHODS},
                measurement_order=[], correctness_checks=0)
    calls, validate, synchronize = runtime.prepare(case, seed)
    outputs = {name: calls[name]() for name in METHODS}
    synchronize()
    case["correctness"] = validate(outputs)
    if case["correctness"].get("status") != "passed":
        raise AssertionError("Initial output validation failed")
    case["correctness_checks"] += 1
    del outputs
    for index in range(warmup):
        for name in method_order(index):
            output = calls[name]()
            synchronize()
            del output
    for index in range(repeats):
        outputs = {}
        order = method_order(index)
        case["measurement_order"].append(list(order))
        for name in order:
            output, elapsed_ms = measure_call(calls[name], synchronize)
            # Reject invalid samples before they can enter a JSON report.
            timing_summary([elapsed_ms], 1)
            case["samples_ms"][name].append(elapsed_ms)
            outputs[name] = output
        checked = validate(outputs)
        if checked.get("status") != "passed":
            case["correctness"] = checked
            raise AssertionError("Repeated output validation failed")
        case["correctness_checks"] += 1
        for key in ("max_abs_error", "max_tolerance_ratio"):
            case["correctness"][key] = max(case["correctness"][key], checked[key])
        del output, outputs
    finalize_case(case, repeats)


def main(argv=None, runtime_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "train", "sweep"), default="all")
    parser.add_argument("--sweep-batch-size", type=int, default=1)
    parser.add_argument("--lengths", type=int, nargs="+", help="Sweep lengths, in execution order")
    parser.add_argument("--list-cases", action="store_true", help="Print shapes without importing CUDA")
    parser.add_argument("--output-dir", type=Path, help="Create a new directory; never reuse one")
    parser.add_argument("--library", type=Path, default=ROOT / "minitorch/cuda_kernels/flash_attention_forward.so")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=11111)
    args = parser.parse_args(argv)
    if args.warmup < 1 or args.repeats < 2 or args.seed < 0:
        parser.error("Use warmup >= 1, repeats >= 2 and seed >= 0")
    try:
        cases = [{**case, "status": "not_run"} for case in
                 suite_cases(args.suite, args.sweep_batch_size, args.lengths)]
    except ValueError as exc:
        parser.error(str(exc))
    if args.list_cases:
        print(json.dumps(cases, indent=2))
        return 0
    output_dir = (args.output_dir or ROOT / "experiments" / (
        f"attention-forward-benchmark-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}")).resolve()
    library = args.library.resolve()
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"Output directory already exists: {output_dir}", file=sys.stderr)
        return 2
    report = {
        "status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv if argv is None else [str(Path(__file__)), *argv],
        "suite": args.suite, "seed": args.seed, "warmup_per_method": args.warmup,
        "sweep_batch_size": args.sweep_batch_size,
        "sweep_lengths": args.lengths if args.lengths is not None else [39, 64, 128, 256, 512, 1024],
        "repeats_per_method": args.repeats, "dtype": "float32", "cases": cases,
        "source_commit": command_output(["git", "rev-parse", "HEAD"]),
        "git_status": command_output(["git", "status", "--short", "--branch"]),
        "sha256": {name: fingerprint(ROOT / name) for name in SOURCE_FILES},
        "flash_library": str(library), "flash_library_sha256": fingerprint(library),
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "hostname": platform.node(), "slurm_job_id": os.getenv("SLURM_JOB_ID"),
                        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
                        "slurm_cpus_per_task": os.getenv("SLURM_CPUS_PER_TASK"),
                        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None},
        "timing_scope": {
            "clock": "perf_counter_ns wall time; synchronize before start and before stop",
            "inputs": "Prepared CPU tensors for MiniTorch and contiguous CPU NumPy arrays for Flash; identical FP32 values",
            "outputs": "Contiguous CPU NumPy [B,N,H*D]; both paths merge attention heads inside the timer",
            "included": ["Python call overhead", "output/intermediate allocation", "H2D/D2H copies", "attention math", "causal masking", "head merge", "ending synchronization"],
            "excluded": ["imports and initialization", "input generation and native input wrappers", "K transpose view setup", "warmup", "correctness checks", "QKV/output projections", "dropout", "autograd and backward", "training"],
            "ordering": "Alternate unfused-first and flash-first for each paired repetition",
            "summary": "Median per method; speedup = unfused median / Flash median",
            "memory": "Peak memory not measured; allocations are included in wall time",
        },
    }
    write_reports(report, output_dir)
    print(f"Reports: {output_dir}", flush=True)
    active = None
    code = 1
    try:
        runtime = (runtime_factory or CudaRuntime)(library)
        report["environment"].update(runtime.environment)
        for case in cases:
            active = case
            case["status"] = "running"
            write_reports(report, output_dir)
            print(f"Running {case['name']} {case['shape']} ...", flush=True)
            # Derive seeds from the case, so --suite does not change its inputs.
            offset = int.from_bytes(hashlib.sha256(case["name"].encode()).digest()[:4], "little")
            run_case(runtime, case, args.warmup, args.repeats, args.seed + offset)
            write_reports(report, output_dir)
            print(f"PASS {case['name']}: unfused={case['timing']['unfused']['median_ms']:.4f} ms, "
                  f"flash={case['timing']['flash']['median_ms']:.4f} ms, "
                  f"ratio={case['speedup_unfused_over_flash']:.3f}x", flush=True)
            active = None
        if not cases or any(case["status"] != "passed" for case in cases):
            raise RuntimeError("Not all selected cases completed")
        report["status"] = "passed"
        code = 0
    except (Exception, KeyboardInterrupt) as exc:
        code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        report.update(status="interrupted" if code == 130 else "failed",
                      error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        if active is not None:
            active.update(status="failed", error=report["error"])
            active.pop("timing", None)
            active.pop("speedup_unfused_over_flash", None)
        print(report["error"], file=sys.stderr, flush=True)
    finally:
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["passed_cases"] = sum(case["status"] == "passed" for case in cases)
        write_reports(report, output_dir)
    print(result_table(report), flush=True)
    print(f"{report['status'].upper()}: {report['passed_cases']}/{len(cases)} cases. Reports: {output_dir}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
