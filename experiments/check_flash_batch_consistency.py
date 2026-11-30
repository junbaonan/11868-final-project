"""Check whether batching changes one sample's FlashAttention output."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.validate_flash_attention_backward import attention, compare, provenance

BATCH_SIZES = (2, 32, 128)
LENGTHS = (39, 65)
ATOL = 1e-6
RTOL = 1e-5
REFERENCE_ATOL = 2e-4
REFERENCE_RTOL = 2e-3


def input_hash(arrays):
    return hashlib.sha256(b"".join(a.tobytes() for a in arrays)).hexdigest()


def cpu_forward(arrays, causal):
    with torch.no_grad():
        return attention(*(torch.from_numpy(a) for a in arrays), causal).numpy()


def checked_forward(forward, arrays, causal):
    before = input_hash(arrays)
    out = np.asarray(forward(arrays, causal))
    if input_hash(arrays) != before:
        raise AssertionError("Attention modified an input")
    if out.shape != arrays[0].shape or out.dtype != np.float32:
        raise AssertionError(f"Unexpected output shape or dtype: {out.shape}, {out.dtype}")
    if not np.isfinite(out).all():
        raise AssertionError("Non-finite attention output")
    # Keep a copy in case the backend reuses its output buffer.
    return out.copy()


def consistency(actual, expected):
    return dict(compare(actual, expected, ATOL, RTOL),
                bitwise_equal=actual.tobytes() == expected.tobytes())


def check_case(forward, case):
    rng = np.random.default_rng(case["seed"])
    shape = (1, *case["shape_HTd"])
    probe = tuple(rng.normal(0, 0.5, shape).astype(np.float32) for _ in range(3))
    causal = case["causal"]
    case["probe_sha256"] = input_hash(probe)
    standalone = checked_forward(forward, probe, causal)
    case["standalone_repeat"] = consistency(checked_forward(forward, probe, causal), standalone)
    with torch.no_grad():
        expected = attention(*(torch.from_numpy(a).double() for a in probe), causal).numpy()
    case["standalone_vs_fp64"] = compare(standalone, expected, REFERENCE_ATOL, REFERENCE_RTOL)

    for row in case["placements"]:
        batch_size, index = row["batch_size"], row["index"]
        if index == 0:
            distractors = tuple(rng.normal(0, 0.5, (batch_size - 1, *shape[1:])).astype(np.float32)
                                for _ in probe)
        arrays = tuple(np.concatenate((other[:index], sample, other[index:]), axis=0)
                       for sample, other in zip(probe, distractors))
        if input_hash(tuple(a[index:index + 1] for a in arrays)) != case["probe_sha256"]:
            raise AssertionError("The embedded sample does not match the standalone input")
        row["input_sha256"] = input_hash(arrays)
        first = checked_forward(forward, arrays, causal)
        second = checked_forward(forward, arrays, causal)
        row["standalone_vs_batched"] = consistency(first[index:index + 1], standalone)
        row["standalone_vs_batched_repeat"] = consistency(second[index:index + 1], standalone)
        row["same_batch_repeat"] = consistency(second, first)
        comparisons = ("standalone_vs_batched", "standalone_vs_batched_repeat", "same_batch_repeat")
        row["status"] = "passed" if all(row[key]["passed"] for key in comparisons) else "failed"
    passed = (case["standalone_repeat"]["passed"] and case["standalone_vs_fp64"]["passed"]
              and all(row["status"] == "passed" for row in case["placements"]))
    case["status"] = "passed" if passed else "failed"


def make_cases():
    return [
        {"shape_HTd": [8, length, 32], "causal": causal, "seed": 20400 + length,
         "status": "not_run",
         "placements": [{"batch_size": b, "index": i, "status": "not_run"}
                        for b in BATCH_SIZES for i in sorted({0, b // 2, b - 1})]}
        for length in LENGTHS for causal in (False, True)
    ]


def run(output, cpu_only):
    torch.set_num_threads(1)
    context = None
    active = None
    environment = provenance()
    script = Path(__file__)
    environment["source_sha256"][str(script.relative_to(ROOT))] = hashlib.sha256(script.read_bytes()).hexdigest()
    report = {"status": "running", "mode": "cpu_harness" if cpu_only else "gpu_validation",
              "started_utc": datetime.now(timezone.utc).isoformat(), "environment": environment,
              "atol": ATOL, "rtol": RTOL,
              "fp64_reference_atol": REFERENCE_ATOL, "fp64_reference_rtol": REFERENCE_RTOL,
              "cases": make_cases()}
    try:
        forward = cpu_forward
        if not cpu_only:
            os.chdir(ROOT)
            if not torch.cuda.is_available():
                raise RuntimeError("A CUDA GPU is required. Use --cpu-only to check the harness.")
            import minitorch as mt
            from minitorch.cuda_kernel_ops import CudaKernelOps
            import pycuda.driver as cuda
            from experiments.benchmark_attention_forward import SharedPrimaryContext

            context = SharedPrimaryContext(cuda, torch)
            backend = mt.TensorBackend(CudaKernelOps)
            environment.update(gpu=torch.cuda.get_device_name(),
                driver_version=cuda.get_driver_version(),
                compute_capability=list(torch.cuda.get_device_capability()),
                library_sha256=hashlib.sha256(
                    (ROOT / "minitorch/cuda_kernels/flash_attention.so").read_bytes()).hexdigest())

            def forward(arrays, causal):
                context.check()
                q, k, v = (mt.tensor_from_numpy(a, backend=backend) for a in arrays)
                out = q.flash_attention(k, v, causal).to_numpy()
                context.check()
                return out

        for case in report["cases"]:
            active = case
            check_case(forward, case)
            passed = sum(row["status"] == "passed" for row in case["placements"])
            cross_batch = [row[key] for row in case["placements"]
                           for key in ("standalone_vs_batched", "standalone_vs_batched_repeat")]
            largest = max(metric["max_abs_error"] for metric in cross_batch)
            exact = sum(metric["bitwise_equal"] for metric in cross_batch)
            print(f"{case['status'].upper()} T={case['shape_HTd'][1]} causal={case['causal']} "
                  f"placements={passed}/{len(case['placements'])} "
                  f"cross_batch_max_abs={largest:.3g} bitwise_equal={exact}/{len(cross_batch)}",
                  flush=True)
        if all(case["status"] == "passed" for case in report["cases"]):
            report["status"] = "cpu_harness_passed_gpu_not_run" if cpu_only else "passed"
        else:
            report["status"] = "failed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        if active is not None:
            active["status"] = "failed"
        traceback.print_exc()
    finally:
        if context is not None:
            try:
                context.close()
            except Exception as exc:
                report["status"] = "failed"
                report["cleanup_error"] = str(exc)
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Result: {report['status']}; report: {output / 'results.json'}", flush=True)
    return int(report["status"] == "failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true", help="Check the harness with PyTorch CPU")
    parser.add_argument("--output", type=Path, help="New directory for the JSON report")
    args = parser.parse_args()
    output = args.output
    if output is None:
        output = Path(tempfile.mkdtemp(prefix="flash-batch-consistency-", dir=ROOT / "experiments"))
    else:
        output = output.resolve()
        output.mkdir(parents=True, exist_ok=False)
    return run(output, args.cpu_only)


if __name__ == "__main__":
    raise SystemExit(main())
