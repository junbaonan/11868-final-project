#!/usr/bin/env python3
"""Check the standalone FP32 forward kernel; optionally measure its two APIs."""

import argparse
import ctypes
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
__test__ = False
np = None
torch = None


def command_output(command):
    try:
        return subprocess.check_output(
            command, cwd=ROOT, text=True, stderr=subprocess.STDOUT, timeout=15
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {exc}"


def fingerprint(path):
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def check_inputs(q, k, v, causal, device):
    expected_type = torch.Tensor if device else np.ndarray
    if not all(isinstance(x, expected_type) for x in (q, k, v)):
        raise TypeError("Q, K and V must all be CUDA tensors or all NumPy arrays")
    if type(causal) is not bool:
        raise TypeError("causal must be bool")
    if q.ndim != 4 or any(x.shape != q.shape for x in (k, v)):
        raise ValueError("Q, K and V must have the same [B,H,N,D] shape")
    if any(n <= 0 or n > 2**31 - 1 for n in q.shape) or q.shape[-1] > 128:
        raise ValueError("Use positive int32 dimensions and 1 <= D <= 128")
    dtype = torch.float32 if device else np.float32
    if any(x.dtype != dtype for x in (q, k, v)):
        raise TypeError("Only FP32 inputs are supported")
    if device:
        if any(not x.is_cuda or x.device != q.device for x in (q, k, v)):
            raise ValueError("Inputs must be on the same CUDA device")
        if any(not x.is_contiguous() for x in (q, k, v)):
            raise ValueError("Inputs must be contiguous")
        if any(x.requires_grad for x in (q, k, v)):
            raise ValueError("This forward-only API does not support autograd")
    elif any(not x.flags.c_contiguous for x in (q, k, v)):
        raise ValueError("Inputs must be C-contiguous")
    return tuple(q.shape)


class FlashAttention:
    """Keep Python buffers alive while the native call uses their pointers."""

    def __init__(self, library):
        self.library = Path(library).resolve()
        self.lib = ctypes.CDLL(str(self.library))
        self.lib.fa_abi_version.argtypes = []
        self.lib.fa_abi_version.restype = ctypes.c_int
        if self.lib.fa_abi_version() != 1:
            raise RuntimeError("Unsupported FlashAttention library ABI")
        self.lib.fa_error_string.argtypes = [ctypes.c_int]
        self.lib.fa_error_string.restype = ctypes.c_char_p
        args = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5
        self.lib.fa_forward_host.argtypes = args
        self.lib.fa_forward_host.restype = ctypes.c_int
        self.lib.fa_forward_device.argtypes = args + [ctypes.c_void_p]
        self.lib.fa_forward_device.restype = ctypes.c_int

    def check_status(self, status):
        if status:
            message = self.lib.fa_error_string(status).decode("utf-8", "replace")
            raise RuntimeError(f"CUDA error {status}: {message}")

    def host(self, q, k, v, causal=False, with_lse=True):
        shape = check_inputs(q, k, v, causal, device=False)
        out = np.empty(shape, dtype=np.float32)
        lse = np.empty(shape[:-1], dtype=np.float32) if with_lse else None
        self.check_status(self.lib.fa_forward_host(
            q.ctypes.data, k.ctypes.data, v.ctypes.data, out.ctypes.data,
            None if lse is None else lse.ctypes.data, *shape, int(causal)
        ))
        return out, lse

    def device(self, q, k, v, causal=False, with_lse=True, out=None, lse=None):
        shape = check_inputs(q, k, v, causal, device=True)
        with torch.cuda.device(q.device):
            if out is None:
                out = torch.empty_like(q)
            if with_lse and lse is None:
                lse = torch.empty(shape[:-1], dtype=q.dtype, device=q.device)
            if not with_lse and lse is not None:
                raise ValueError("Do not pass LSE storage when with_lse=False")
            outputs = [(out, shape)] + ([(lse, shape[:-1])] if with_lse else [])
            for tensor, expected_shape in outputs:
                if (not isinstance(tensor, torch.Tensor) or tensor.shape != expected_shape
                        or tensor.dtype != q.dtype or tensor.device != q.device
                        or not tensor.is_contiguous() or tensor.requires_grad):
                    raise ValueError("Output buffers must match shape, dtype and device")
            buffers = [q, k, v] + [x for x, _ in outputs]
            for n in range(3, len(buffers)):
                start = buffers[n].data_ptr()
                end = start + buffers[n].numel() * buffers[n].element_size()
                for other in buffers[:n]:
                    a = other.data_ptr()
                    b = a + other.numel() * other.element_size()
                    if start < b and a < end:
                        raise ValueError("Output buffers must not overlap any other buffer")
            stream = torch.cuda.current_stream(q.device)
            self.check_status(self.lib.fa_forward_device(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
                None if lse is None else lse.data_ptr(), *shape, int(causal),
                stream.cuda_stream
            ))
            for tensor in buffers:
                tensor.record_stream(stream)
        return out, lse


def reference(q, k, v, causal):
    # Use explicit FP64 CPU math, not another fused attention kernel.
    tq, tk, tv = (torch.from_numpy(x).double() for x in (q, k, v))
    scores = (tq @ tk.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if causal:
        mask = torch.ones(q.shape[-2], q.shape[-2], dtype=torch.bool).triu(1)
        scores.masked_fill_(mask, -float("inf"))
    return (torch.softmax(scores, -1) @ tv).numpy(), torch.logsumexp(scores, -1).numpy()


def compare(actual, expected, atol, rtol):
    if not np.isfinite(actual).all():
        raise AssertionError("Output contains NaN or infinity")
    error = np.abs(actual.astype(np.float64) - expected)
    limit = atol + rtol * np.abs(expected)
    result = {"max_abs_error": float(error.max()), "max_tolerance_ratio": float((error / limit).max())}
    if np.any(error > limit):
        raise AssertionError(f"Numerical mismatch: {result}")
    return result


def cases(seed):
    rng = np.random.default_rng(seed)
    shapes = [(1, 1, 1, 1), (1, 1, 3, 7), (1, 2, 31, 32), (2, 3, 32, 33),
              (1, 1, 33, 64), (1, 1, 63, 65), (1, 2, 65, 128),
              (2, 1, 127, 96), (1, 1, 129, 40), (1, 1, 1025, 32)]
    for shape in shapes:
        arrays = [rng.normal(size=shape).astype(np.float32) for _ in range(3)]
        for causal in (False, True):
            yield f"random_{'x'.join(map(str, shape))}_{causal}", arrays, causal, 2e-4
    for mode in ("tied_scores", "zero_values", "large_logits", "masked_future"):
        arrays = [rng.normal(size=(1, 2, 65, 32)).astype(np.float32) for _ in range(3)]
        if mode == "tied_scores":
            arrays[1].fill(0)
        elif mode == "zero_values":
            arrays[2].fill(0)
        elif mode == "large_logits":
            arrays[0] *= 20
            arrays[1] *= 20
        else:
            arrays[0].fill(1)
            arrays[1][:, :, -1, :] = 10000
            arrays[2][:, :, -1, :] = 1000
        for causal in ((True,) if mode == "masked_future" else (False, True)):
            yield f"{mode}_{causal}", arrays, causal, 2e-3 if mode == "large_logits" else 2e-4


def check_rejections(api):
    good = np.zeros((1, 1, 3, 7), dtype=np.float32)
    checks = [
        ("dtype", (good.astype(np.float64), good, good), False),
        ("shape", (good, good[:, :, :2], good), False),
        ("strides", (good[..., ::-1], good[..., ::-1], good[..., ::-1]), False),
        ("causal_type", (good, good, good), 2),
    ]
    for name, arrays, causal in checks:
        try:
            api.host(*arrays, causal=causal)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"Python wrapper accepted {name}")
    # Keep every pointer valid so each test isolates its bad argument.
    host_buffers = [np.zeros(129, dtype=np.float32) for _ in range(5)]
    device_buffers = [torch.zeros(129, dtype=torch.float32, device="cuda") for _ in range(5)]
    native_targets = [
        ("host", api.lib.fa_forward_host, [x.ctypes.data for x in host_buffers], []),
        ("device", api.lib.fa_forward_device, [x.data_ptr() for x in device_buffers],
         [torch.cuda.current_stream().cuda_stream]),
    ]
    for name, dims, causal, null_q in [
        ("D129", (1, 1, 1, 129), 0, False),
        ("negative_N", (1, 1, -1, 32), 0, False),
        ("zero_B", (0, 1, 1, 32), 0, False),
        ("bad_causal", (1, 1, 1, 32), 2, False),
        ("null_Q", (1, 1, 1, 32), 0, True),
    ]:
        for api_name, entry, pointers, extra in native_targets:
            args = [None if null_q else pointers[0], *pointers[1:], *dims, causal]
            status = entry(*args, *extra)
            if status == 0:
                # Finish any unexpected launch before these buffers go away.
                torch.cuda.synchronize()
            if status != 1:  # cudaErrorInvalidValue
                raise AssertionError(f"Native {api_name} API did not reject {name}: status={status}")
    gpu = torch.from_numpy(good).cuda()
    device_checks = [
        ("cpu_input", (gpu.cpu(), gpu, gpu), {}),
        ("device_dtype", (gpu.double(), gpu, gpu), {}),
        ("autograd", (gpu.clone().requires_grad_(), gpu, gpu), {}),
        ("output_alias", (gpu, gpu, gpu), {"out": gpu}),
    ]
    for name, arrays, kwargs in device_checks:
        try:
            api.device(*arrays, **kwargs)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"Python device wrapper accepted {name}")
    return {"status": "passed", "python_cases": len(checks) + len(device_checks), "native_cases": 10}


def run_correctness(api, report, seed):
    report["rejected_inputs"] = check_rejections(api)
    for name, arrays, causal, atol in cases(seed):
        entry = {"name": name, "shape": list(arrays[0].shape), "causal": causal,
                 "atol": atol, "rtol": 2e-4, "status": "running"}
        report["cases"].append(entry)
        try:
            saved = [x.copy() for x in arrays]
            expected, expected_lse = reference(*arrays, causal)
            host, host_lse = api.host(*arrays, causal)
            entry["host_output"] = compare(host, expected, atol, 2e-4)
            entry["host_lse"] = compare(host_lse, expected_lse, atol, 2e-5)
            tensors = [torch.from_numpy(x).cuda() for x in arrays]
            out, lse = api.device(*tensors, causal)
            torch.cuda.synchronize()
            entry["device_output"] = compare(out.cpu().numpy(), expected, atol, 2e-4)
            entry["device_lse"] = compare(lse.cpu().numpy(), expected_lse, atol, 2e-5)
            # Run again without LSE, on a separate stream and with poisoned output.
            with torch.cuda.stream(torch.cuda.Stream()):
                fresh = [torch.from_numpy(x).cuda() for x in arrays]
                repeat = torch.full_like(fresh[0], float("nan"))
                api.device(*fresh, causal, with_lse=False, out=repeat)
            torch.cuda.synchronize()
            entry["repeat_without_lse"] = compare(repeat.cpu().numpy(), expected, atol, 2e-4)
            for actual, original in zip(arrays, saved):
                if not np.array_equal(actual, original):
                    raise AssertionError("Host API modified an input")
            if name == "random_1x1x3x7_False":
                no_lse, _ = api.host(*arrays, causal, with_lse=False)
                entry["host_without_lse"] = compare(no_lse, expected, atol, 2e-4)
            entry["status"] = "passed"
            print(f"PASS {name}: host={entry['host_output']['max_abs_error']:.3g}, "
                  f"device={entry['device_output']['max_abs_error']:.3g}", flush=True)
        except Exception as exc:
            entry.update(status="failed", error=str(exc))
            raise


def run_benchmark(api, args):
    shape = (1, 4, args.benchmark_length, 64)
    rng = np.random.default_rng(args.seed + 1)
    arrays = [rng.normal(size=shape).astype(np.float32) for _ in range(3)]
    tensors = [torch.from_numpy(x).cuda() for x in arrays]
    out = torch.empty_like(tensors[0])
    lse = torch.empty(shape[:-1], device="cuda", dtype=torch.float32)
    for _ in range(args.warmup):
        api.device(*tensors, causal=True, out=out, lse=lse)
        api.host(*arrays, causal=True)
    torch.cuda.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    native_args = (*[x.data_ptr() for x in tensors], out.data_ptr(), lse.data_ptr(),
                   *shape, 1, torch.cuda.current_stream().cuda_stream)
    device_ms, host_ms = [], []
    for _ in range(args.repeats):
        start.record()
        api.check_status(api.lib.fa_forward_device(*native_args))
        end.record()
        end.synchronize()
        device_ms.append(start.elapsed_time(end))
        began = time.perf_counter()
        api.host(*arrays, causal=True)
        host_ms.append((time.perf_counter() - began) * 1000)
    return {"shape": shape, "causal": True, "dtype": "float32", "with_lse": True,
            "warmup": args.warmup, "repeats": args.repeats,
            "device_api_cuda_event_ms": {"median": statistics.median(device_ms), "samples": device_ms},
            "host_api_wall_ms": {"median": statistics.median(host_ms), "samples": host_ms},
            "timing_scope": {
                "device": "CUDA events around one launch with preallocated GPU inputs/output/LSE; no copies or allocation. Python enqueue gaps may affect very short kernels.",
                "host": "Python wall time including NumPy outputs, validation, ctypes, cudaMalloc, H2D, kernel, D2H and cudaFree.",
            }, "comparison": "No baseline speedup or peak-memory claim is made."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=ROOT / "minitorch/cuda_kernels/flash_attention_forward.so")
    parser.add_argument("--report", type=Path, help="Create a new JSON report; never overwrite")
    parser.add_argument("--seed", type=int, default=11111)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--benchmark-length", type=int, default=256)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1 or args.benchmark_length < 1:
        parser.error("Use warmup >= 0, repeats >= 1 and benchmark-length >= 1")
    report_path = args.report or ROOT / "experiments" / (
        f"flash-attention-forward-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x") as report_file:
        report = {"status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
                  "scope": "Standalone FP32 forward correctness; no backward, dropout or MiniTorch integration",
                  "command": sys.argv, "seed": args.seed, "cases": [],
                  "source_commit": command_output(["git", "rev-parse", "HEAD"]),
                  "git_status": command_output(["git", "status", "--short", "--branch"]),
                  "sha256": {name: fingerprint(ROOT / name) for name in (
                      "src/flash_attention_forward.cu", "compile_flash_attention.sh",
                      "experiments/test_flash_attention_forward.py")},
                  "library": str(args.library.resolve()), "library_sha256": fingerprint(args.library),
                  "environment": {"python": sys.version, "platform": platform.platform(),
                                  "hostname": platform.node(), "slurm_job_id": os.getenv("SLURM_JOB_ID"),
                                  "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES")}}
        code = 1
        try:
            global np, torch
            import numpy as np
            import torch
            report["environment"].update(numpy=np.__version__, torch=torch.__version__,
                                          torch_cuda_build=torch.version.cuda)
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA GPU unavailable. Run inside your allocated GPU job; no tests passed.")
            torch.set_num_threads(min(4, os.cpu_count() or 1))
            torch.cuda.set_device(0)
            report["environment"].update(
                gpu=torch.cuda.get_device_name(0), compute_capability=torch.cuda.get_device_capability(0),
                gpu_total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                driver_query=command_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
                nvcc=command_output(["nvcc", "--version"]))
            api = FlashAttention(args.library)
            run_correctness(api, report, args.seed)
            if args.benchmark:
                report["benchmark"] = run_benchmark(api, args)
            report["status"] = "passed"
            code = 0
        except Exception as exc:
            report.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
            print(f"FAIL: {report['error']}", file=sys.stderr, flush=True)
        finally:
            report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            report["passed_cases"] = sum(case["status"] == "passed" for case in report["cases"])
            json.dump(report, report_file, indent=2, allow_nan=False)
            report_file.write("\n")
    print(f"{report['status'].upper()}: {report['passed_cases']} numerical cases. Report: {report_path}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
