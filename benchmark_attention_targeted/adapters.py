"""The six attention-call adapters, with contiguous FP32 BHND host boundaries."""

from contextlib import nullcontext
import ctypes as ct
from types import SimpleNamespace

import numpy as np
import torch

from benchmark_attention.adapters import Native
from experiments.pytorch_sdpa import sdpa_policy

METHODS = ("unfused", "hw4", "v1", "v2", "math", "efficient")
OPS = ("forward", "backward", "training")


def load_hw4():
    import sys

    # HW4 imports pycuda.autoinit and uses Torch's CUDA stream for fused
    # softmax. Keep both on the primary context used for synchronization and CUPTI.
    import pycuda.autoprimaryctx as primary
    sys.modules["pycuda.autoinit"] = primary
    from minitorch.modules_transfomer import MultiHeadAttention
    from minitorch.tensor_functions import tensor_from_numpy
    from minitorch.cuda_kernel_ops import CudaKernelOps
    from minitorch.tensor_ops import TensorBackend

    return MultiHeadAttention, tensor_from_numpy, TensorBackend(CudaKernelOps)


class HostNative(Native):
    def __init__(self, build):
        self.host = ct.CDLL(str(build / "flash_attention.so"))
        for name, pointers in (("launch_flash_attention", 6),
                               ("launch_flash_attention_query_parallel", 6),
                               ("launch_flash_attention_backward", 10)):
            function = getattr(self.host, name)
            function.argtypes = [ct.c_void_p] * pointers + [ct.c_int] * 3 + [
                ct.c_bool, ct.c_void_p
            ]
            function.restype = ct.c_int
        self.host.flash_attention_error_string.argtypes = [ct.c_int]
        self.host.flash_attention_error_string.restype = ct.c_char_p


def hw4_numpy(tensor):
    """Expose the course tensor's CPU storage without launching a copy kernel."""
    return np.ndarray(tensor.shape, dtype=np.float32, buffer=tensor._tensor._storage,
                      strides=tuple(4 * stride for stride in tensor._tensor.strides))


class Attention:
    def __init__(self, method, arrays, native, hw4):
        self.method = method
        self.arrays = arrays
        self.native = native
        self.course = method in ("unfused", "hw4")
        self.flash = method in ("v1", "v2")
        if self.course:
            self.module, self.wrap, self.backend = hw4
            self.layer = SimpleNamespace(backend=self.backend, causal=True,
                                         attn_hidden_dim=arrays[0].shape[-1],
                                         use_fused_kernel=method == "hw4")
            self.layer.create_causal_mask = self.module.create_causal_mask.__get__(self.layer)
        elif not self.flash:
            self.host_tensors = tuple(torch.from_numpy(x) for x in arrays)

    def policy(self):
        return nullcontext() if self.course or self.flash else sdpa_policy(self.method)

    def forward(self, training):
        if self.course:
            q, k, v = leaves = tuple(self.wrap(x, self.backend, requires_grad=training)
                                      for x in self.arrays[:3])
            result = self.module.self_attention(self.layer, q, k.permute(0, 1, 3, 2), v)
            b, h, n, d = self.arrays[0].shape
            output = np.ascontiguousarray(hw4_numpy(result).reshape(b, n, h, d).transpose(0, 2, 1, 3))
            return output, (leaves, result)
        if self.flash:
            shape = self.arrays[0].shape
            buffers = (np.empty(shape, np.float32), np.empty(shape[:-1], np.float32),
                       np.empty(shape[:-1], np.float32))
            self.native.forward(self.method, self.arrays[:3], buffers, True, False)
            return buffers[0], buffers
        leaves = tuple(x.to("cuda").requires_grad_(training) for x in self.host_tensors[:3])
        result = torch.nn.functional.scaled_dot_product_attention(
            *leaves, is_causal=True, dropout_p=0.0)
        return result.detach().cpu().contiguous().numpy(), (leaves, result)

    def backward(self, state):
        if self.course:
            leaves, result = state
            b, h, n, d = self.arrays[3].shape
            dout = np.ascontiguousarray(self.arrays[3].transpose(0, 2, 1, 3)).reshape(b, n, h * d)
            result.backward(self.wrap(dout, self.backend))
            return tuple(np.ascontiguousarray(hw4_numpy(x.grad)) for x in leaves)
        if self.flash:
            grads = tuple(np.empty_like(x) for x in self.arrays[:3])
            self.native.backward(self.arrays[:3], state, self.arrays[3], grads, True, False)
            return grads
        leaves, result = state
        grads = torch.autograd.grad(result, leaves, grad_outputs=self.host_tensors[3].to("cuda"))
        return tuple(x.detach().cpu().contiguous().numpy() for x in grads)

    def run(self, op, state=None):
        if op == "backward":
            return self.backward(state)
        output, state = self.forward(training=op == "training")
        return (output, *self.backward(state)) if op == "training" else (output,)
