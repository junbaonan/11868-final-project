"""Validate the project kernel with Chen's FP64 reference and input cases."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import numpy as np
    import torch
    from experiments import test_flash_attention_forward as checks
    from experiments.benchmark_attention_forward import SharedPrimaryContext
    from experiments.project_flash_attention import FlashAttention
    # MiniTorch imports pycuda.autoinit; use the same primary-context handling
    # as the three-way benchmark before issuing calls through the CUDA runtime.
    import minitorch
    from minitorch.cuda_kernel_ops import CudaKernelOps
    import pycuda.driver as cuda

    checks.np, checks.torch = np, torch
    context = SharedPrimaryContext(cuda, torch)
    try:
        api = FlashAttention(ROOT / "minitorch/cuda_kernels/flash_attention.so")
        backend = minitorch.TensorBackend(CudaKernelOps)
        results = []
        for name, arrays, causal, tolerance in checks.cases(11111):
            if arrays[0].shape[-1] > 64:
                print(f"SKIP {name}: d > 64 exceeds initial shared-memory scope")
                continue
            expected, expected_lse = checks.reference(*arrays, causal)
            out, lse = api.host(*arrays, causal=causal)
            result = {"case": name,
                      "output": checks.compare(out, expected, tolerance, tolerance),
                      "lse": checks.compare(lse, expected_lse, tolerance, tolerance)}
            tensors = [minitorch.tensor_from_numpy(x.copy(), backend=backend,
                       requires_grad=False) for x in arrays]
            q, k, v = tensors
            actual = q.flash_attention(k, v, causal)
            result["minitorch"] = checks.compare(
                actual._tensor._storage.reshape(actual.shape), expected, tolerance, tolerance)
            results.append(result)
            print(f"PASS {name}", flush=True)
        print(json.dumps({"implementation": "src/flash_attention.cu",
                          "passed": len(results), "results": results}, indent=2))
    finally:
        context.close()


if __name__ == "__main__":
    main()
