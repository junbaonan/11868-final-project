"""Run a small GPU integration check, not the full gradient validation suite."""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    os.chdir(ROOT)
    import numpy as np
    import torch
    import minitorch
    from minitorch.cuda_kernel_ops import CudaKernelOps
    import pycuda.driver as cuda
    from experiments.benchmark_attention_forward import SharedPrimaryContext

    context = SharedPrimaryContext(cuda, torch)
    try:
        backend = minitorch.TensorBackend(CudaKernelOps)
        rng = np.random.default_rng(11111)
        results = []
        for length in (1, 33):
            for causal in (False, True):
                # Start with [B, T, H, d], as in the projection path.
                shape = (2, length, 2, 32)
                arrays = [rng.normal(0, 0.25, shape).astype(np.float32)
                          for _ in range(3)]
                leaves = [minitorch.tensor_from_numpy(
                    a, backend=backend, requires_grad=True) for a in arrays]
                q, k, v = [x.permute(0, 2, 1, 3) for x in leaves]
                weights = rng.normal(0, 0.25, shape).astype(np.float32)
                upstream = minitorch.tensor_from_numpy(
                    weights, backend=backend).permute(0, 2, 1, 3)
                out = q.flash_attention(k, v, causal=causal)
                loss = (out * upstream).sum()
                loss.backward()
                context.check()
                if not np.isfinite(loss.item()):
                    raise AssertionError("Loss is not finite")
                gradients = []
                for name, leaf in zip(("Q", "K", "V"), leaves):
                    if leaf.grad is None or leaf.grad.shape != leaf.shape:
                        raise AssertionError(f"Missing or wrong-shaped {name} gradient")
                    gradient = leaf.grad.to_numpy()
                    if not np.isfinite(gradient).all():
                        raise AssertionError(f"{name} gradient is not finite")
                    gradients.append(gradient)
                if length == 1:
                    # With one key, attention returns V regardless of Q and K.
                    np.testing.assert_allclose(out.to_numpy(),
                                               arrays[2].transpose(0, 2, 1, 3),
                                               atol=2e-5, rtol=2e-5)
                    np.testing.assert_allclose(gradients[0], 0, atol=2e-5)
                    np.testing.assert_allclose(gradients[1], 0, atol=2e-5)
                    np.testing.assert_allclose(gradients[2], weights,
                                               atol=2e-5, rtol=2e-5)
                result = {
                    "shape_BHTd": list(q.shape), "causal": causal,
                    "loss": float(loss.item()),
                    "gradient_max_abs": {
                        name: float(np.abs(gradient).max())
                        for name, gradient in zip(("dQ", "dK", "dV"), gradients)
                    },
                    "check": "single-key identity" if length == 1 else "finite gradients",
                }
                results.append(result)
                print(f"PASS T={length}, causal={causal}", flush=True)
        print(json.dumps({"status": "passed", "scope": "integration smoke only",
                          "gpu": torch.cuda.get_device_name(), "results": results}, indent=2))
    finally:
        context.close()


if __name__ == "__main__":
    main()
