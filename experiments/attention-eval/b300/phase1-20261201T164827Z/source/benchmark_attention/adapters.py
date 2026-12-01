"""CUDA and forced SDPA adapters for the benchmark's three measurement scopes."""

from contextlib import nullcontext
import ctypes as ct

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention

from experiments.pytorch_sdpa import sdpa_policy

METHODS = ("v1", "v2", "math", "efficient")


class UnsupportedBackend(RuntimeError):
    pass


class Native:
    def __init__(self, build):
        self.host = ct.CDLL(str(build / "flash_attention.so"))
        self.device = ct.CDLL(str(build / "resident.so"))
        signatures = (
            (self.host, "launch_flash_attention", 6, []),
            (self.host, "launch_flash_attention_query_parallel", 6, []),
            (self.host, "launch_flash_attention_backward", 10, []),
            (self.device, "bench_forward", 6, [ct.c_int]),
            (self.device, "bench_backward", 10, []),
        )
        for library, name, pointers, tail in signatures:
            function = getattr(library, name)
            function.argtypes = [ct.c_void_p] * pointers + [ct.c_int] * 3 + [
                ct.c_bool, ct.c_void_p, *tail
            ]
            function.restype = ct.c_int
        self.host.flash_attention_error_string.argtypes = [ct.c_int]
        self.host.flash_attention_error_string.restype = ct.c_char_p

    def call(self, function, buffers, causal, *tail):
        b, h, n, d = buffers[0].shape
        pointers = [x.ctypes.data if isinstance(x, np.ndarray) else x.data_ptr()
                    for x in buffers]
        stream = torch.cuda.current_stream().cuda_stream
        status = function(*pointers, b * h, n, d, causal, stream, *tail)
        if status:
            raise RuntimeError(self.host.flash_attention_error_string(status).decode())

    def forward(self, method, inputs, state, causal, resident):
        if resident:
            self.call(self.device.bench_forward, (*inputs, *state), causal, int(method[1]))
        else:
            function = (self.host.launch_flash_attention if method == "v1"
                        else self.host.launch_flash_attention_query_parallel)
            self.call(function, (*inputs, *state), causal)

    def backward(self, inputs, state, upstream, gradients, causal, resident):
        function = (self.device.bench_backward if resident
                    else self.host.launch_flash_attention_backward)
        self.call(function, (*inputs, *state, upstream, *gradients), causal)


class Operation:
    def __init__(self, native, method, arrays, causal, scope, phase):
        self.native = native
        self.method = method
        self.project = method in ("v1", "v2")
        self.arrays = arrays
        self.causal = causal
        self.resident = scope == "resident"
        self.phase = phase
        self.training = phase != "forward"
        self.inputs = self.upstream = self.state = self.gradients = None
        self.host_tensors = None
        if self.resident:
            self.inputs, self.upstream = self.upload()
            if self.project:
                self.state = self.forward_buffers()
                if self.training:
                    self.gradients = self.gradient_buffers()
        elif not self.project:
            self.host_tensors = tuple(torch.from_numpy(x) for x in arrays)

    def policy(self):
        return nullcontext() if self.project else sdpa_policy(self.method)

    def upload(self):
        host_tensors = self.host_tensors
        if host_tensors is None:
            host_tensors = tuple(torch.from_numpy(x) for x in self.arrays)
        tensors = tuple(x.to("cuda") for x in host_tensors[:3])
        if self.training and not self.project:
            for x in tensors:
                x.requires_grad_()
        upstream = host_tensors[3].to("cuda") if self.training else None
        return tensors, upstream

    def allocate(self, shape):
        if self.resident:
            return torch.empty(shape, device="cuda", dtype=torch.float32)
        return np.empty(shape, dtype=np.float32)

    def forward_buffers(self):
        shape = self.arrays[0].shape
        return self.allocate(shape), self.allocate(shape[:-1]), self.allocate(shape[:-1])

    def gradient_buffers(self):
        return tuple(self.allocate(self.arrays[0].shape) for _ in range(3))

    def check_eligibility(self):
        if self.method == "efficient":
            tensors = self.inputs
            if tensors is None:
                tensors, _ = self.upload()
            params = torch.backends.cuda.SDPAParams(*tensors, None, 0.0, self.causal, False)
            if not torch.backends.cuda.can_use_efficient_attention(params, debug=True):
                raise UnsupportedBackend("FP32 efficient SDPA is ineligible for these inputs")

    def forward(self, inputs, state):
        if self.project:
            self.native.forward(self.method, inputs, state, self.causal, self.resident)
            return state
        return (scaled_dot_product_attention(*inputs, dropout_p=0.0,
                                             is_causal=self.causal),)

    def backward(self, inputs, state, upstream, gradients):
        if self.project:
            self.native.backward(inputs, state, upstream, gradients, self.causal, self.resident)
            return gradients
        return torch.autograd.grad(state[0], inputs, grad_outputs=upstream)

    def prepare_backward(self):
        return self.forward(self.inputs, self.state)

    def run(self, prepared=None):
        if self.phase == "backward":
            return self.backward(self.inputs, prepared, self.upstream, self.gradients)
        if self.resident:
            inputs, upstream = self.inputs, self.upstream
            state, gradients = self.state, self.gradients
        elif self.project:
            inputs, upstream = self.arrays[:3], self.arrays[3]
            state = self.forward_buffers()
            gradients = self.gradient_buffers() if self.training else None
        else:
            inputs, upstream = self.upload()
            state = gradients = None
        state = self.forward(inputs, state)
        gradients = self.backward(inputs, state, upstream, gradients) if self.training else ()
        if not self.resident and not self.project:
            state = tuple(x.detach().cpu().contiguous() for x in state)
            gradients = tuple(x.detach().cpu().contiguous() for x in gradients)
        return state, gradients


def as_numpy(value):
    return value if isinstance(value, np.ndarray) else value.detach().cpu().numpy()
