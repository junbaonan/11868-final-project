"""Compare native and MiniTorch gradients with CPU PyTorch FP64 autograd."""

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
import shutil
import subprocess
import sys
import tempfile
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
QUANTITIES = ("O", "dQ", "dK", "dV")
BASE = "46fa89e160d976c7b449f0a591ca2663b36e98f7"


def cases(seed=11111):
    result = []

    def add(name, shape, causal, kind="random"):
        result.append({"name": f"{name}_{'causal' if causal else 'full'}",
                       "shape": list(shape), "causal": causal, "kind": kind,
                       "seed": seed + len(result),
                       "atol": 2e-3 if kind == "large_logits" else 2e-4,
                       "rtol": 2e-3})

    for length in (1, 2, 31, 32, 33, 65, 129):
        for causal in (False, True):
            add(f"length_{length}", (1, 2, length, 32), causal)
    for shape in ((1, 1, 17, 1), (2, 3, 33, 16), (2, 2, 65, 64)):
        for causal in (False, True):
            add(f"shape_{'_'.join(map(str, shape))}", shape, causal)
    for kind in ("uniform_scores", "large_logits", "zero_upstream"):
        for causal in (False, True):
            add(kind, (1, 2, 65, 32), causal, kind)
    add("future_mask", (1, 2, 65, 32), True, "future_mask")
    return result


def inputs(case):
    rng = np.random.default_rng(case["seed"])
    q, k, v, upstream = [rng.normal(0, 0.5, case["shape"]).astype(np.float32)
                          for _ in range(4)]
    if case["kind"] == "uniform_scores":
        q.fill(0)
        k.fill(0)
    elif case["kind"] == "large_logits":
        q *= 16
        k *= 16
    elif case["kind"] == "zero_upstream":
        upstream.fill(0)
    elif case["kind"] == "future_mask":
        v[:, :, 1:, :] *= 100
        upstream[:, :, 1:, :] = 0
    return q, k, v, upstream


def attention(q, k, v, causal):
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if causal:
        future = torch.ones(scores.shape[-2:], dtype=torch.bool,
                            device=scores.device).triu(1)
        scores = scores.masked_fill(future, -torch.inf)
    return torch.softmax(scores, dim=-1) @ v


def reference(q, k, v, upstream, causal):
    tensors = [torch.tensor(x, dtype=torch.float64, device="cpu", requires_grad=True)
               for x in (q, k, v)]
    out = attention(*tensors, causal)
    grad_out = torch.tensor(upstream, dtype=torch.float64, device="cpu")
    # This is the gradient of sum(O * upstream), with no batch averaging.
    gradients = torch.autograd.grad(out, tensors, grad_outputs=grad_out)
    return {name: value.detach().numpy().copy()
            for name, value in zip(QUANTITIES, (out, *gradients))}


def compare(actual, expected, atol, rtol):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        return {"passed": False, "reason": "shape mismatch",
                "actual_shape": list(actual.shape), "expected_shape": list(expected.shape)}
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        return {"passed": False, "reason": "non-finite values"}
    error = np.abs(actual.astype(np.float64) - expected)
    allowed = atol + rtol * np.abs(expected)
    ratio = error / allowed
    worst = np.unravel_index(int(ratio.argmax()), ratio.shape)
    return {"passed": bool(np.all(error <= allowed)),
            "max_abs_error": float(error.max()),
            "rms_error": float(np.sqrt(np.mean(error ** 2))),
            "max_tolerance_ratio": float(ratio.max()),
            "worst_index": [int(x) for x in worst],
            "actual_at_worst": float(actual[worst]),
            "expected_at_worst": float(expected[worst])}


def compare_outputs(actual, expected, case):
    metrics = {name: compare(actual[name], expected[name], case["atol"], case["rtol"])
               for name in expected}
    return {"status": "passed" if all(x["passed"] for x in metrics.values()) else "failed",
            "metrics": metrics}


class NativeAttention:
    """Call Junbao's host launchers directly, without MiniTorch autograd."""

    def __init__(self, path, stream):
        self.lib = ctypes.CDLL(str(path))
        self.stream = stream
        ptr = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
        for name, count in (("launch_flash_attention", 6),
                            ("launch_flash_attention_backward", 10)):
            function = getattr(self.lib, name)
            function.argtypes = [ptr] * count + [ctypes.c_int] * 3 + [ctypes.c_bool, ctypes.c_void_p]
            function.restype = ctypes.c_int
        self.lib.flash_attention_error_string.argtypes = [ctypes.c_int]
        self.lib.flash_attention_error_string.restype = ctypes.c_char_p

    def check(self, status):
        if status:
            raise RuntimeError(self.lib.flash_attention_error_string(status).decode())

    def run(self, arrays, causal):
        q, k, v, upstream = arrays
        b, h, length, width = q.shape
        out = np.full_like(q, np.nan)
        m = np.full(q.shape[:-1], np.nan, dtype=np.float32)
        l = np.full_like(m, np.nan)
        flat = lambda x: x.reshape(-1)
        self.check(self.lib.launch_flash_attention(
            *map(flat, (q, k, v, out, m, l)), b * h, length, width, causal, self.stream))
        if not np.isfinite(m).all() or not np.isfinite(l).all() or not (l > 0).all():
            raise AssertionError("Invalid forward normalization statistics")
        gradients = [np.full_like(q, np.nan) for _ in range(3)]
        self.check(self.lib.launch_flash_attention_backward(
            *map(flat, (q, k, v, out, m, l, upstream, *gradients)),
            b * h, length, width, causal, self.stream))
        return dict(zip(QUANTITIES, (out, *gradients)))


def tensor_path(mt, backend, arrays, causal):
    def tensor(array, requires_grad=False):
        return mt.tensor_from_numpy(np.ascontiguousarray(array), backend=backend,
                                    requires_grad=requires_grad)

    # Exercise view gradients by starting from the projection layout [B,T,H,d].
    leaves = [tensor(a.transpose(0, 2, 1, 3), True) for a in arrays[:3]]
    q, k, v = [x.permute(0, 2, 1, 3) for x in leaves]
    upstream = tensor(arrays[3].transpose(0, 2, 1, 3)).permute(0, 2, 1, 3)
    out = q.flash_attention(k, v, causal)
    (out * upstream).sum().backward()
    gradients = []
    for name, leaf in zip(QUANTITIES[1:], leaves):
        if leaf.grad is None:
            raise AssertionError(f"Missing {name}")
        gradients.append(leaf.grad.to_numpy().transpose(0, 2, 1, 3).copy())
    return dict(zip(QUANTITIES, (out.to_numpy(), *gradients)))


def module_path(mt, backend, causal):
    """Compare a complete small attention module, including projection gradients."""
    rng = np.random.default_rng(20261130 + int(causal))
    b, length, heads, width = 2, 5, 2, 8
    embedding = heads * width
    layer = mt.MultiHeadAttention(embedding, heads, causal, p_dropout=0.0,
                                  bias=True, backend=backend)
    ref_params = {}
    for name, parameter in layer.named_parameters():
        array = rng.normal(0, 0.1, parameter.value.shape).astype(np.float32)
        parameter.update(mt.tensor_from_numpy(array, backend=backend, requires_grad=True))
        ref_params[name] = torch.tensor(array, dtype=torch.float64, requires_grad=True)
    x_array = rng.normal(0, 0.5, (b, length, embedding)).astype(np.float32)
    upstream = rng.normal(0, 0.5, x_array.shape).astype(np.float32)
    x = mt.tensor_from_numpy(x_array, backend=backend, requires_grad=True)
    out = layer(x)
    (out * mt.tensor_from_numpy(upstream, backend=backend)).sum().backward()
    actual = {"O": out.to_numpy(), "dX": x.grad.to_numpy()}
    for name, parameter in layer.named_parameters():
        if parameter.value.grad is None:
            raise AssertionError(f"Missing module gradient: {name}")
        actual[f"d_{name}"] = parameter.value.grad.to_numpy()

    ref_x = torch.tensor(x_array, dtype=torch.float64, requires_grad=True)
    projected = []
    for name in ("q_projection", "k_projection", "v_projection"):
        value = ref_x @ ref_params[f"{name}.weights"] + ref_params[f"{name}.bias"]
        projected.append(value.reshape(b, length, heads, width).transpose(1, 2))
    merged = attention(*projected, causal).transpose(1, 2).reshape(b, length, embedding)
    ref_out = merged @ ref_params["out_projection.weights"] + ref_params["out_projection.bias"]
    gradients = torch.autograd.grad(ref_out, (ref_x, *ref_params.values()),
                                    grad_outputs=torch.tensor(upstream, dtype=torch.float64))
    expected = {"O": ref_out.detach().numpy(), "dX": gradients[0].numpy()}
    expected.update({f"d_{name}": grad.numpy()
                     for name, grad in zip(ref_params, gradients[1:])})
    return actual, expected


def write_report(path, report):
    temporary = path / "results.json.tmp"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path / "results.json")
    rows = []
    for case in report["cases"]:
        for route in ("native", "minitorch"):
            result = case[route]
            for name, metric in result.get("metrics", {}).items():
                rows.append([case["name"], route, name, metric["passed"],
                             metric.get("max_abs_error", ""), metric.get("max_tolerance_ratio", "")])
    for case in report["modules"]:
        for name, metric in case.get("metrics", {}).items():
            rows.append([case["name"], "module", name, metric["passed"],
                         metric.get("max_abs_error", ""), metric.get("max_tolerance_ratio", "")])
    with (path / "errors.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "path", "quantity", "passed", "max_abs_error", "max_tolerance_ratio"])
        writer.writerows(rows)


def provenance():
    paths = ["src/flash_attention.cu", "minitorch/tensor_functions.py", "minitorch/tensor_ops.py",
             "minitorch/cuda_kernel_ops.py", "minitorch/modules_transfomer.py",
             "minitorch/tensor.py", "minitorch/autodiff.py", "minitorch/modules_basic.py",
             "src/combine.cu", "src/softmax_kernel.cu", "src/layernorm_kernel.cu", "compile_cuda.sh",
             "experiments/validate_flash_attention_backward.py",
             "experiments/benchmark_attention_forward.py"]
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}
    git = (subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
           if shutil.which("git") else None)
    return {"base_commit": BASE, "checkout_commit": git.stdout.strip() if git and git.returncode == 0 else None,
            "source_sha256": hashes, "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "torch": torch.__version__, "torch_cuda_build": torch.version.cuda}


def run(output, reference_only=False, seed=11111):
    torch.set_num_threads(1)
    report = {"status": "running", "mode": "cpu_reference_only" if reference_only else "gpu_validation",
              "started_utc": datetime.now(timezone.utc).isoformat(), "environment": provenance(),
              "reference": "CPU PyTorch FP64 explicit attention + autograd, identical FP32 inputs and dO",
              "cases": [dict(c, reference="not_run", native={"status": "not_run"},
                             minitorch={"status": "not_run"}) for c in cases(seed)],
              "modules": [{"name": f"module_{'causal' if c else 'full'}", "status": "not_run",
                           "causal": c, "shape_BTE": [2, 5, 16], "heads": 2,
                           "atol": 2e-4, "rtol": 2e-3}
                          for c in (False, True)]}
    context = None
    current_arrays = current_expected = current_actual = None
    active = None
    write_report(output, report)
    try:
        if not reference_only:
            os.chdir(ROOT)
            if not torch.cuda.is_available():
                raise RuntimeError("No CUDA GPU is available. Use --reference-only for CPU preparation.")
            import minitorch as mt
            from minitorch.cuda_kernel_ops import CudaKernelOps
            import pycuda.driver as cuda
            from experiments.benchmark_attention_forward import SharedPrimaryContext
            context = SharedPrimaryContext(cuda, torch)
            backend = mt.TensorBackend(CudaKernelOps)
            library = ROOT / "minitorch/cuda_kernels/flash_attention.so"
            native = NativeAttention(library, torch.cuda.current_stream().cuda_stream)
            report["environment"].update(gpu=torch.cuda.get_device_name(),
                compute_capability=list(torch.cuda.get_device_capability()),
                library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                libraries_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in (ROOT / "minitorch/cuda_kernels").glob("*.so")},
                driver_version=int(cuda.get_driver_version()))
        for case in report["cases"]:
            active = case
            current_actual = current_expected = None
            current_arrays = inputs(case)
            current_expected = reference(*current_arrays, case["causal"])
            if not all(np.isfinite(x).all() for x in current_expected.values()):
                raise AssertionError("Reference is not finite")
            case["reference"] = "ready"
            case["input_sha256"] = hashlib.sha256(b"".join(a.tobytes() for a in current_arrays)).hexdigest()
            if reference_only:
                print(f"REFERENCE READY {case['name']} (CUDA not run)", flush=True)
            else:
                for route in ("native", "minitorch"):
                    context.check()
                    arrays = tuple(a.copy() for a in current_arrays)
                    actual = (native.run(arrays, case["causal"]) if route == "native" else
                              tensor_path(mt, backend, arrays, case["causal"]))
                    context.check()
                    current_actual = actual
                    if any(not np.array_equal(a, original) for a, original in zip(arrays, current_arrays)):
                        raise AssertionError(f"{route} modified an input")
                    case[route] = compare_outputs(actual, current_expected, case)
                    print(f"{case[route]['status'].upper()} {case['name']} {route}", flush=True)
                    if case[route]["status"] == "failed":
                        np.savez_compressed(output / f"failure-{case['name']}-{route}.npz",
                            **dict(zip(("Q", "K", "V", "dO"), current_arrays)),
                            **{f"expected_{k}": v for k, v in current_expected.items()},
                            **{f"actual_{k}": v for k, v in actual.items()})
                if any(case[p]["status"] == "failed" for p in ("native", "minitorch")):
                    raise AssertionError(f"Gradient comparison failed: {case['name']}")
            write_report(output, report)
        if not reference_only:
            current_arrays = current_expected = current_actual = None
            for causal, result in zip((False, True), report["modules"]):
                active = result
                context.check()
                current_actual, current_expected = module_path(mt, backend, causal)
                result.update(compare_outputs(current_actual, current_expected, result))
                context.check()
                if result["status"] != "passed":
                    raise AssertionError(f"Module comparison failed: {result['name']}")
                print(f"PASS {result['name']} output, input gradient and all projection gradients", flush=True)
                write_report(output, report)
        report["status"] = "reference_ready_gpu_not_run" if reference_only else "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["failed_case"] = active["name"] if active else "initialization"
        if active is not None:
            active["error"] = report["error"]
            active["status"] = "failed"
        arrays = {} if current_arrays is None else dict(zip(("Q", "K", "V", "dO"), current_arrays))
        for prefix, values in (("expected", current_expected), ("actual", current_actual)):
            if values:
                arrays.update({f"{prefix}_{k}": v for k, v in values.items()})
        if arrays:
            np.savez_compressed(output / "failure-data.npz", **arrays)
        traceback.print_exc()
    finally:
        if context is not None:
            try:
                context.close()
            except Exception as exc:
                report["status"] = "failed"
                report["cleanup_error"] = str(exc)
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_report(output, report)
    print(f"Result: {report['status']}; reports: {output}", flush=True)
    return 1 if report["status"] == "failed" else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-only", action="store_true", help="Prepare CPU references without importing CUDA backends")
    parser.add_argument("--list-cases", action="store_true")
    parser.add_argument("--seed", type=int, default=11111)
    parser.add_argument("--output", type=Path, help="New report directory; existing directories are rejected")
    args = parser.parse_args()
    if args.list_cases:
        print(json.dumps(cases(args.seed), indent=2))
        return 0
    if args.output:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
    else:
        output = Path(tempfile.mkdtemp(prefix="backward-validation-", dir=ROOT / "experiments"))
    return run(output, args.reference_only, args.seed)


if __name__ == "__main__":
    raise SystemExit(main())
