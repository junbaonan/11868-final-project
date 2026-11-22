#!/usr/bin/env python3
"""Compare complete CPU-to-CPU attention forward calls on one CUDA GPU."""

import argparse
import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import secrets
import statistics
import subprocess
import sys
import time
import traceback


HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent if (HERE.parent / "minitorch").is_dir() else HERE.parent / "11868-final-project"
ROOT = Path(os.environ.get("ATTENTION_PROJECT_ROOT", str(DEFAULT_ROOT))).resolve()
METHODS = ("unfused", "fused", "flash")
ORDERS = (
    ("unfused", "fused", "flash"), ("fused", "flash", "unfused"),
    ("flash", "unfused", "fused"), ("flash", "fused", "unfused"),
    ("fused", "unfused", "flash"), ("unfused", "flash", "fused"),
)
RATIOS = (("unfused", "fused"), ("unfused", "flash"), ("fused", "flash"))
COMPARISONS = ("fused_vs_unfused", "flash_vs_unfused")
SOURCE_FILES = (
    "experiments/benchmark_attention_forward.py",
    "experiments/test_flash_attention_forward.py",
    "experiments/project_flash_attention.py",
    "src/flash_attention.cu", "compile_cuda.sh",
    "minitorch/modules_transfomer.py", "minitorch/cuda_kernel_ops.py",
    "minitorch/tensor.py", "minitorch/tensor_data.py",
    "minitorch/tensor_functions.py", "minitorch/tensor_ops.py",
    "minitorch/nn.py", "src/combine.cu", "src/softmax_kernel.cu",
    "src/includes/block_reduce.h", "src/includes/kernels.h",
    "minitorch/cuda_kernels/combine.so",
    "minitorch/cuda_kernels/softmax_kernel.so",
    "minitorch/cuda_kernels/layernorm_kernel.so",
)


def validate_case_shape(case):
    b, h, n, d = case["shape"]
    if n > 1024:
        raise ValueError("Existing fused softmax supports sequence lengths up to 1024")
    if b > 65535:
        raise ValueError("Existing fused softmax requires batch size <= 65535")
    if b * h > 65535:
        raise ValueError("Existing matrix multiplication requires batch * heads <= 65535")
    if b * h * n * n * 4 > 2**31 - 1:
        raise ValueError("Existing fused softmax score byte count exceeds signed int32")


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
    for case in cases:
        validate_case_shape(case)
    return cases


def method_order(index):
    return ORDERS[index % len(ORDERS)]


def timing_summary(samples, expected_count):
    if expected_count < 1 or len(samples) != expected_count:
        raise ValueError("Incomplete timing samples")
    if any(not isinstance(x, (float, int)) or isinstance(x, bool)
           or not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError("Timings must be finite and positive")
    return {"median_ms": statistics.median(samples), "min_ms": min(samples),
            "max_ms": max(samples), "mean_ms": statistics.mean(samples),
            "stddev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0, "sample_count": len(samples)}


def finalize_case(case, repeats):
    correctness = case.get("correctness", {})
    if correctness.get("status") != "passed" or any(
        correctness.get("comparisons", {}).get(name, {}).get("status") != "passed"
        for name in COMPARISONS
    ):
        raise ValueError("Correctness must pass before reporting speedup")
    timing = {name: timing_summary(case["samples_ms"][name], repeats) for name in METHODS}
    ratios = {}
    for numerator, denominator in RATIOS:
        ratio = timing[numerator]["median_ms"] / timing[denominator]["median_ms"]
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError("Invalid speedup")
        ratios[f"speedup_{numerator}_over_{denominator}"] = ratio
    case.update(timing=timing, status="passed", **ratios)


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
    lines = ["| Case | B | H | N | D | Unfused ms | Fused ms | Flash ms | Unfused / Fused | Unfused / Flash | Fused / Flash | Status |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for case in report["cases"]:
        b, h, n, d = case["shape"]
        if case["status"] == "passed":
            times = [f"{case['timing'][method]['median_ms']:.4f}" for method in METHODS]
            ratios = [f"{case[f'speedup_{a}_over_{b}']:.3f}x" for a, b in RATIOS]
        else:
            times = ratios = ["—"] * 3
        values = " | ".join(times + ratios)
        lines.append(f"| {case['name']} | {b} | {h} | {n} | {d} | {values} | {case['status']} |")
    return "\n".join(lines)


def write_reports(report, output_dir):
    # The directory is exclusively created by this run.
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    temporary = output_dir / ".results.json.tmp"
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(output_dir / "results.json")
    fields = ["case", "group", "B", "H", "N", "D", "causal", "dtype", "status"]
    fields += [f"{method}_{metric}" for method in METHODS
               for metric in ("median_ms", "mean_ms", "stddev_ms", "min_ms", "max_ms")]
    fields += [f"{method}_peak_gpu_allocation_mib" for method in METHODS]
    fields += [f"speedup_{a}_over_{b}" for a, b in RATIOS] + ["error"]
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case in report["cases"]:
            row = dict(zip(("B", "H", "N", "D"), case["shape"]))
            row.update(case=case["name"], group=case["group"], causal=case["causal"],
                       dtype="float32", status=case["status"], error=case.get("error", ""))
            for method in METHODS:
                row[f"{method}_peak_gpu_allocation_mib"] = case.get("memory", {}).get(method, {}).get("peak_live_mib", "")
            if case["status"] == "passed":
                for method in METHODS:
                    for metric in ("median_ms", "mean_ms", "stddev_ms", "min_ms", "max_ms"):
                        row[f"{method}_{metric}"] = case["timing"][method][metric]
                for a, b in RATIOS:
                    key = f"speedup_{a}_over_{b}"
                    row[key] = case[key]
            writer.writerow(row)
    notes = ("Times are median wall-clock milliseconds per complete forward call. "
             "All three paths start with prepared CPU inputs and end with contiguous CPU [B,N,H*D] outputs.\n\n"
             "Allocation, CPU/GPU transfers, causal masking and output merging are included. "
             "Input preparation, initialization, validation, Q/K/V projections, backward and training are excluded.\n\n"
             "Each ratio divides the first method's median by the second method's median; above 1 means the second is faster. "
             "Compare methods within each row. Compare length trends only across rows with the same batch size. "
             "These are not isolated kernel timings or a full-training speedup. GPU memory, when available, is reported in a separate section.\n")
    if "memory_measurement" in report:
        memory = report["memory_measurement"]
        notes += ("\n\n## GPU allocation memory (separate untimed pass)\n\n"
                  + "Status: " + memory["status"] + "\n\n" + memory.get("scope", "") + "\n\n"
                  + "| Case | Standard peak MiB | Fused peak MiB | Flash peak MiB |\n"
                  + "|---|---:|---:|---:|\n")
        for case in report["cases"]:
            values = [case.get("memory", {}).get(method, {}).get("peak_live_mib") for method in METHODS]
            notes += "| " + case["name"] + " | " + " | ".join(
                "—" if value is None else f"{value:.6f}" for value in values) + " |\n"
    (output_dir / "results.md").write_text(
        f"# Attention forward benchmark\n\nStatus: {report['status']}\n\n"
        + result_table(report) + "\n\n" + notes, encoding="utf-8")


class SharedPrimaryContext:
    """Keep PyCUDA and the existing PyTorch stream on the same context."""

    def __init__(self, cuda, torch):
        self.cuda, self.torch = cuda, torch
        self.primary = None
        self.pushed = False
        self.driver = ctypes.CDLL("libcuda.so.1")
        for name, args in (
            ("cuCtxGetCurrent", [ctypes.POINTER(ctypes.c_void_p)]),
            ("cuCtxGetDevice", [ctypes.POINTER(ctypes.c_int)]),
            ("cuStreamGetCtx", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]),
        ):
            function = getattr(self.driver, name)
            function.argtypes, function.restype = args, ctypes.c_int
        original = cuda.Context.get_current()
        if original is None:
            raise RuntimeError("No CUDA context. Run inside your allocated GPU job.")
        ordinal = ctypes.c_int()
        self.call("cuCtxGetDevice", ctypes.byref(ordinal))
        self.device_ordinal = ordinal.value
        try:
            self.primary = original.get_device().retain_primary_context()
            self.primary.push()
            self.pushed = True
            self.handle = self.current_handle()
            # Initialize the stream used by the existing fused wrapper before timing.
            torch.cuda.set_device(self.device_ordinal)
            torch.cuda.init()
            self.check()
        except BaseException:
            self.close()
            raise

    def call(self, name, *args):
        status = getattr(self.driver, name)(*args)
        if status != 0:
            raise RuntimeError(f"{name} failed with CUDA driver status {status}")

    def current_handle(self):
        handle = ctypes.c_void_p()
        self.call("cuCtxGetCurrent", ctypes.byref(handle))
        if handle.value is None:
            raise RuntimeError("No active CUDA driver context")
        return handle.value

    def check(self):
        if self.current_handle() != self.handle:
            raise RuntimeError("CUDA context changed during the three-way benchmark")
        if self.torch.cuda.current_device() != self.device_ordinal:
            raise RuntimeError("PyTorch selected a different CUDA device")
        stream = self.torch.cuda.current_stream().cuda_stream
        owner = ctypes.c_void_p()
        self.call("cuStreamGetCtx", ctypes.c_void_p(stream), ctypes.byref(owner))
        if owner.value != self.handle or self.current_handle() != self.handle:
            raise RuntimeError("The fused stream does not share the active primary context")

    def close(self):
        if self.primary is None:
            return
        primary, self.primary = self.primary, None
        try:
            if self.pushed:
                try:
                    self.cuda.Context.synchronize()
                finally:
                    self.cuda.Context.pop()
                    self.pushed = False
        finally:
            primary.detach()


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
        import torch
        import project_flash_attention as flash

        self.context = SharedPrimaryContext(cuda, torch)
        try:
            device = cuda.Context.get_device()
            self.api = flash.FlashAttention(library)
            self.np, self.mt, self.cuda = np, minitorch, cuda
            self.backend = minitorch.TensorBackend(CudaKernelOps)
            self.environment = {
                "numpy": np.__version__, "torch": torch.__version__, "gpu": device.name(),
                "compute_capability": list(device.compute_capability()),
                "gpu_total_memory_bytes": device.total_memory(),
                "cuda_driver_version": cuda.get_driver_version(),
                "driver_query": command_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
                "nvcc": command_output(["nvcc", "--version"]),
                "cuda_context": "Shared active primary context for all three methods; original autoinit context retained until process exit",
                "cuda_context_handle": hex(self.context.handle),
                "cuda_device_ordinal": self.context.device_ordinal,
                "fused_torch_stream": int(torch.cuda.current_stream().cuda_stream),
                "context_stream_match_checked": True,
                "baseline_max_reduce_module": sys.modules["minitorch.nn"].max_reduce.__module__,
            }
        except BaseException:
            self.close()
            raise

    def check_context(self):
        self.context.check()

    def close(self):
        self.context.close()

    def prepare(self, case, seed):
        np, mt = self.np, self.mt
        if self.input_dir is None:
            raise ValueError("Use run_benchmark.py to generate temporary inputs first")
        b, h, n, d = case["shape"]
        with np.load(self.input_dir / (case["name"] + ".npz"), allow_pickle=False) as data:
            arrays = [data[key].copy() for key in ("q", "k", "v")]
        if any(x.shape != (b, h, n, d) or x.dtype != np.float32
               or not x.flags.c_contiguous or not np.isfinite(x).all() for x in arrays):
            raise ValueError("Invalid saved benchmark inputs")
        metadata = json.loads((self.input_dir / "manifest.json").read_text())
        entry = next(item for item in metadata["cases"] if item["name"] == case["name"])
        if entry["seed"] != seed:
            raise ValueError("Input seed does not match manifest")
        if any(hashlib.sha256(x.tobytes()).hexdigest() != entry["sha256"][key]
               for key, x in zip(("q", "k", "v"), arrays)):
            raise ValueError("Input hash does not match manifest")
        initial_hashes = [hashlib.sha256(x.tobytes()).hexdigest() for x in arrays]
        tensors = [mt.tensor_from_numpy(x, backend=self.backend, requires_grad=False) for x in arrays]
        q, k, v = tensors
        k_transposed = k.permute(0, 1, 3, 2)
        if any(t.requires_grad() for t in (q, k_transposed, v)):
            raise RuntimeError("Benchmark inputs must not require gradients")
        modules = {
            name: mt.MultiHeadAttention(n_embd=h*d, n_head=h, causal=case["causal"],
                                       p_dropout=0.0, backend=self.backend, use_fused_kernel=fused)
            for name, fused in (("unfused", False), ("fused", True))
        }
        for module in modules.values():
            module.eval()

        def minitorch_call(name):
            # Keep HW4 baselines independent of the project's replaced MHA.
            scores = (q @ k_transposed) / math.sqrt(d)
            if case["causal"]:
                scores = scores + modules[name].create_causal_mask(b, h, n)
            if name == "unfused":
                probabilities = mt.softmax(scores, dim=3)
            else:
                probabilities = scores.attn_softmax(scores.zeros((b, 1, 1, n)))
            output = (probabilities @ v).permute(0, 2, 1, 3).contiguous().view(b, n, h*d)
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
            reference = outputs["unfused"].astype(np.float64)
            limit = 2e-4 + 2e-4 * np.abs(reference)
            comparisons = {}
            for method in ("fused", "flash"):
                error = np.abs(outputs[method].astype(np.float64) - reference)
                comparisons[f"{method}_vs_unfused"] = {
                    "status": "passed" if np.all(error <= limit) else "failed",
                    "max_abs_error": float(error.max()),
                    "max_tolerance_ratio": float((error / limit).max()),
                }
            metrics = {"status": "passed", "comparisons": comparisons,
                       "max_abs_error": max(x["max_abs_error"] for x in comparisons.values()),
                       "max_tolerance_ratio": max(x["max_tolerance_ratio"] for x in comparisons.values()),
                       "atol": 2e-4, "rtol": 2e-4,
                       "reference": "Existing MiniTorch unfused FP32 self_attention"}
            if any(x["status"] != "passed" for x in comparisons.values()):
                metrics["status"] = "failed"
            for i, (array, tensor) in enumerate(zip(arrays, tensors)):
                if hashlib.sha256(array.tobytes()).hexdigest() != initial_hashes[i]:
                    raise AssertionError("Flash path modified an input")
                if not np.array_equal(tensor._tensor._storage.reshape(array.shape), array):
                    raise AssertionError("Baseline path modified an input")
            return metrics

        calls = {"unfused": lambda: minitorch_call("unfused"),
                 "fused": lambda: minitorch_call("fused"), "flash": flash}
        return calls, validate, self.cuda.Context.synchronize


def run_case(runtime, case, warmup, repeats, seed):
    case.update(status="running", seed=seed, samples_ms={name: [] for name in METHODS},
                measurement_order=[], correctness_checks=0)
    calls, validate, synchronize = runtime.prepare(case, seed)
    check_context = getattr(runtime, "check_context", lambda: None)
    outputs = {}
    for name in METHODS:
        check_context()
        outputs[name] = calls[name]()
        check_context()
    synchronize()
    case["correctness"] = validate(outputs)
    if case["correctness"].get("status") != "passed":
        raise AssertionError("Initial output validation failed")
    case["correctness_checks"] += 1
    del outputs
    for index in range(warmup):
        for name in method_order(index):
            check_context()
            output = calls[name]()
            synchronize()
            check_context()
            del output
    for index in range(repeats):
        outputs = {}
        order = method_order(index)
        case["measurement_order"].append(list(order))
        for name in order:
            check_context()
            output, elapsed_ms = measure_call(calls[name], synchronize)
            check_context()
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
            for comparison in COMPARISONS:
                current = case["correctness"]["comparisons"][comparison]
                current[key] = max(current[key], checked["comparisons"][comparison][key])
        del output, outputs
    finalize_case(case, repeats)


def main(argv=None, runtime_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, help="Temporary inputs prepared by run_benchmark.py")
    parser.add_argument("--suite", choices=("all", "train", "sweep"), default="all")
    parser.add_argument("--sweep-batch-size", type=int, default=1)
    parser.add_argument("--lengths", type=int, nargs="+", help="Sweep lengths, in execution order")
    parser.add_argument("--list-cases", action="store_true", help="Print shapes without importing CUDA")
    parser.add_argument("--output-dir", type=Path, help="Create a new directory; never reuse one")
    parser.add_argument("--library", type=Path, default=ROOT / "minitorch/cuda_kernels/flash_attention.so")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=12,
                        help="Use a multiple of 6 for balanced three-method ordering")
    parser.add_argument("--seed", type=int, default=None,
                        help="Reproduce inputs with this seed; default: fresh random seed saved in results.json")
    args = parser.parse_args(argv)
    if args.warmup < 1 or args.repeats < 2 or (args.seed is not None and args.seed < 0):
        parser.error("Use warmup >= 1, repeats >= 2 and seed >= 0")
    try:
        cases = [{**case, "status": "not_run"} for case in
                 suite_cases(args.suite, args.sweep_batch_size, args.lengths)]
    except ValueError as exc:
        parser.error(str(exc))
    if args.list_cases:
        print(json.dumps(cases, indent=2))
        return 0
    if args.seed is None:
        args.seed = secrets.randbits(64)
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
        "schema_version": 2, "methods": list(METHODS),
        "flash_implementation": "project src/flash_attention.cu via launch_flash_attention; host arrays",
        "ordering_balanced": args.repeats % len(ORDERS) == 0,
        "command": sys.argv if argv is None else [str(Path(__file__)), *argv],
        "suite": args.suite, "seed": args.seed, "warmup_per_method": args.warmup,
        "sweep_batch_size": args.sweep_batch_size,
        "sweep_lengths": args.lengths if args.lengths is not None else [39, 64, 128, 256, 512, 1024],
        "repeats_per_method": args.repeats, "dtype": "float32", "cases": cases,
        "source_commit": command_output(["git", "rev-parse", "HEAD"]),
        "git_status": command_output(["git", "status", "--short", "--branch"]),
        "workflow_sha256": {p.name: fingerprint(p) for p in HERE.glob("*.py")},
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
            "outputs": "Contiguous CPU NumPy [B,N,H*D]; all three paths merge attention heads inside the timer",
            "included": ["Python call overhead", "output/intermediate allocation", "H2D/D2H copies", "attention math", "causal masking", "head merge", "ending synchronization"],
            "excluded": ["imports and initialization", "input generation and native input wrappers", "K transpose view setup", "warmup", "correctness and context checks", "QKV/output projections", "dropout", "autograd and backward", "training"],
            "ordering": "Cycle all six permutations; positions and pair precedence balance every six repetitions",
            "summary": "Median per method; ratios = unfused/fused, unfused/Flash, fused/Flash",
            "memory": "Separate untimed CUPTI pass attached by run_benchmark.py; allocations remain included in latency",
        },
    }
    write_reports(report, output_dir)
    print(f"Reports: {output_dir}", flush=True)
    print(f"Input seed: {args.seed} (replay with --seed {args.seed})", flush=True)
    active = None
    runtime = None
    code = 1
    try:
        runtime = (runtime_factory or CudaRuntime)(library)
        runtime.input_dir = args.input_dir.resolve() if args.input_dir else None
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
            times = ", ".join(f"{name}={case['timing'][name]['median_ms']:.4f} ms" for name in METHODS)
            print(f"PASS {case['name']}: {times}", flush=True)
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
            for a, b in RATIOS:
                active.pop(f"speedup_{a}_over_{b}", None)
        print(report["error"], file=sys.stderr, flush=True)
    finally:
        if runtime is not None and hasattr(runtime, "close"):
            try:
                runtime.close()
            except Exception as exc:
                cleanup_error = f"Cleanup failed: {type(exc).__name__}: {exc}"
                report.update(status="failed", cleanup_error=cleanup_error)
                report.setdefault("error", cleanup_error)
                code = 1
                print(cleanup_error, file=sys.stderr, flush=True)
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["passed_cases"] = sum(case["status"] == "passed" for case in cases)
        write_reports(report, output_dir)
    print(result_table(report), flush=True)
    print(f"{report['status'].upper()}: {report['passed_cases']}/{len(cases)} cases. Reports: {output_dir}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
