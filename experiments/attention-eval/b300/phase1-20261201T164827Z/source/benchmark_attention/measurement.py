"""Uninstrumented timings and independent CUPTI measurements."""

import ctypes as ct
import os
import statistics
import time

import numpy as np
import torch

from benchmark_forward.memory_profile import Tracker


class Span(ct.Structure):
    _fields_ = [("start", ct.c_uint64), ("end", ct.c_uint64)]


class KernelTrace:
    def __init__(self, path):
        self.lib = ct.CDLL(str(path), mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
        self.lib.kernels_count.restype = ct.c_size_t
        self.lib.kernels_dropped.restype = ct.c_size_t
        self.lib.kernels_spans.restype = ct.POINTER(Span)

    def measure(self, operation):
        prepared = operation.prepare_backward() if operation.phase == "backward" else None
        torch.cuda.synchronize()
        status = self.lib.kernels_start()
        if status:
            raise RuntimeError(f"CUPTI kernel capture start failed ({status})")
        try:
            output = operation.run(prepared)
            torch.cuda.synchronize()
        finally:
            status = self.lib.kernels_stop()
        if status or self.lib.kernels_dropped():
            raise RuntimeError(f"CUPTI kernel capture failed or dropped records ({status})")
        spans = sorted((x.start, x.end) for x in
                       self.lib.kernels_spans()[:self.lib.kernels_count()])
        if not spans or any(start <= 0 or end <= start for start, end in spans):
            raise RuntimeError("Missing or invalid CUPTI kernel timestamps")
        active, last = 0, 0
        for start, end in spans:
            active += max(0, end - max(start, last))
            last = max(end, last)
        return {"active_ms": active / 1e6, "spans_ns": spans, "kernel_count": len(spans)}


def timed(operation, events):
    prepared = operation.prepare_backward() if operation.phase == "backward" else None
    if operation.resident:
        start, end = events
        start.record()
        output = operation.run(prepared)
        end.record()
        end.synchronize()
        return start.elapsed_time(end)
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    output = operation.run()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / 1e6


def distribution(samples):
    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "min_ms": min(samples), "max_ms": max(samples),
        "p05_ms": float(np.percentile(samples, 5)), "p95_ms": float(np.percentile(samples, 95)),
    }


def memory(tracker, factory, allow_reuse=False):
    # Capture from an empty cache with no benchmark-owned device input allocations.
    # Resident setup and saved state are included in the allocation footprint.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base_active = torch.cuda.memory_allocated()
    base_reserved = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()

    def call():
        operation = factory()
        prepared = operation.prepare_backward() if operation.phase == "backward" else None
        results = operation.run(prepared)
        return operation, prepared, results

    try:
        output, metrics = tracker.measure(call, torch.cuda.synchronize)
        metrics["capture_status"] = "device_allocations_observed"
    except RuntimeError as error:
        if (not allow_reuse
                or str(error) != "No device allocation events captured; refusing to report zero memory"
                or base_reserved == 0
                or torch.cuda.max_memory_reserved() != base_reserved):
            raise
        # A warmed Torch allocator can serve the call from existing segments.
        # Confirm that it acquired no additional reservation during the window.
        metrics = dict(peak_live_bytes=0, peak_live_mib=0.0, total_allocated_bytes=0,
                       allocation_count=0, retained_bytes=0,
                       capture_status="no_new_driver_allocations_torch_reservation_unchanged")
    metrics.update(
        torch_base_active_bytes=base_active,
        torch_base_reserved_bytes=base_reserved,
        torch_peak_active_delta_bytes=torch.cuda.max_memory_allocated() - base_active,
        torch_peak_reserved_delta_bytes=torch.cuda.max_memory_reserved() - base_reserved,
        torch_peak_active_total_bytes=torch.cuda.max_memory_allocated(),
        torch_peak_reserved_total_bytes=torch.cuda.max_memory_reserved(),
    )
    return metrics


def verify_memory(tracker, native_host_factory, shape):
    # H100 native allocations are issued as exact tensor sizes, with no intermediate scores.
    expected = 4 * (4 * int(np.prod(shape)) + 2 * int(np.prod(shape[:-1])))
    observed = memory(tracker, native_host_factory)
    if observed["peak_live_bytes"] != expected or observed["allocation_count"] != 6:
        raise RuntimeError(f"Native allocation check failed: expected {expected} bytes in six allocations, observed {observed}")
    return {"native_expected_bytes": expected, "native_observed": observed}
