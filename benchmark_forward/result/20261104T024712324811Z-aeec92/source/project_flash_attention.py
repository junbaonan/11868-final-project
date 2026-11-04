"""Host-array adapter for the project's launch_flash_attention entry point."""

import ctypes
from pathlib import Path

import numpy as np


class FlashAttention:
    def __init__(self, library):
        self.library = Path(library).resolve()
        self.lib = ctypes.CDLL(str(self.library))
        ptr = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
        self.lib.launch_flash_attention.argtypes = (
            [ptr] * 6 + [ctypes.c_int] * 3 + [ctypes.c_bool, ctypes.c_void_p]
        )
        self.lib.launch_flash_attention.restype = ctypes.c_int
        self.lib.flash_attention_error_string.argtypes = [ctypes.c_int]
        self.lib.flash_attention_error_string.restype = ctypes.c_char_p

    def host(self, q, k, v, causal=False, with_lse=True):
        if q.ndim != 4 or any(x.shape != q.shape for x in (k, v)):
            raise ValueError("Q, K and V must have the same [B,H,T,d] shape")
        if any(x.dtype != np.float32 or not x.flags.c_contiguous for x in (q, k, v)):
            raise ValueError("Q, K and V must be contiguous FP32 arrays")
        if any(n <= 0 for n in q.shape) or q.shape[-1] > 64:
            raise ValueError("Initial 32x32 tile supports positive dimensions and d <= 64")
        B, H, T, d = q.shape
        out = np.empty_like(q)
        m = np.empty((B, H, T), dtype=np.float32)
        l = np.empty_like(m)
        # Native code synchronizes before return; this is a host-array API.
        status = self.lib.launch_flash_attention(
            q.reshape(-1), k.reshape(-1), v.reshape(-1), out.reshape(-1),
            m.reshape(-1), l.reshape(-1), B * H, T, d, causal, None,
        )
        if status:
            raise RuntimeError(self.lib.flash_attention_error_string(status).decode())
        return out, m + np.log(l) if with_lse else None
