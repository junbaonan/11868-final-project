"""Probe CUPTI device/context support and activity registration."""
import argparse
import ctypes as ct
import os
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("cupti", type=Path)
parser.add_argument("kind", type=int, choices=(10, 49))
parser.add_argument("--torch", action="store_true")
args = parser.parse_args()

driver = ct.CDLL("libcuda.so.1")
context = ct.c_void_p()
device = ct.c_int()
if args.torch:
    import torch

    torch.cuda.init()
    print(torch.__version__, torch.cuda.get_device_name())
else:
    assert driver.cuInit(0) == 0
    assert driver.cuDeviceGet(ct.byref(device), 0) == 0
    assert driver.cuDevicePrimaryCtxRetain(ct.byref(context), device) == 0
    assert driver.cuCtxSetCurrent(context) == 0
assert driver.cuCtxGetCurrent(ct.byref(context)) == 0

cupti = ct.CDLL(str(args.cupti), mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
cupti.cuptiGetResultString.argtypes = (ct.c_int, ct.POINTER(ct.c_char_p))
cupti.cuptiGetContextId.argtypes = (ct.c_void_p, ct.POINTER(ct.c_uint32))


def report(label, status):
    message = ct.c_char_p()
    cupti.cuptiGetResultString(status, ct.byref(message))
    print(label, status, message.value.decode() if message.value else None, flush=True)
    return status


revision = ct.c_uint32()
report("version", cupti.cuptiGetVersion(ct.byref(revision)))
print("API revision", revision.value)
context_id = ct.c_uint32()
context_status = report("context ID", cupti.cuptiGetContextId(context, ct.byref(context_id)))
print("context ID", context_id.value)
buffers = {}
request_type = ct.CFUNCTYPE(None, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t))
complete_type = ct.CFUNCTYPE(None, ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.c_size_t, ct.c_size_t)


@request_type
def request(out, size, count):
    buffer = ct.create_string_buffer(1024 * 1024)
    address = ct.addressof(buffer)
    buffers[address] = buffer
    out[0] = address
    size[0] = len(buffer)
    count[0] = 0


@complete_type
def complete(ctx, stream, buffer, size, valid):
    buffers.pop(buffer, None)


registered = report("register", cupti.cuptiActivityRegisterCallbacks(request, complete))
enabled = report(f"enable {args.kind}", cupti.cuptiActivityEnable(args.kind))
if not enabled:
    report(f"disable {args.kind}", cupti.cuptiActivityDisable(args.kind))
    report("flush", cupti.cuptiActivityFlushAll(1))
print("library maps", sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                              if any(name in line for name in ("/libcuda.so", "/libcudart.so", "/libcupti.so"))}))
raise SystemExit(int(bool(context_status or registered or enabled)))
