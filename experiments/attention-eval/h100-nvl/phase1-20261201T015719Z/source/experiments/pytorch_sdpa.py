"""PyTorch SDPA forward adapters for the FP32 attention benchmark."""

from contextlib import contextmanager

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention


BACKENDS = {"math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION}


@contextmanager
def sdpa_policy(backend="math"):
    """Force one backend and use full FP32 precision for matmul."""
    selected = BACKENDS[backend]
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with sdpa_kernel(selected):
            yield
    finally:
        torch.set_float32_matmul_precision(precision)


def sdpa_forward(q, k, v, *, causal=False):
    """Run forward on FP32 [B,H,T,d] tensors using the active SDPA policy."""
    if q.ndim != 4 or min(q.shape) <= 0 or any(t.shape != q.shape for t in (k, v)):
        raise ValueError("Expected the same positive [B,H,T,d] shape for Q, K and V")
    if any(t.dtype != torch.float32 or t.device != q.device for t in (q, k, v)):
        raise ValueError("Expected FP32 Q, K and V on the same device")
    with torch.no_grad(), torch.autocast(device_type=q.device.type, enabled=False):
        return scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)


def prepare_sdpa_host_call(arrays, *, device, causal=False):
    """Prepare CPU inputs for a callable that includes both device transfers."""
    if len(arrays) != 3 or any(a.dtype != np.float32 or not a.flags.c_contiguous for a in arrays):
        raise ValueError("Expected three contiguous FP32 NumPy arrays")
    inputs = [torch.from_numpy(a) for a in arrays]

    def call():
        out = sdpa_forward(*(t.to(device, non_blocking=True) for t in inputs), causal=causal)
        b, h, length, width = out.shape
        out = out.cpu().numpy()
        return np.ascontiguousarray(out.transpose(0, 2, 1, 3)).reshape(b, length, h * width)

    return call
